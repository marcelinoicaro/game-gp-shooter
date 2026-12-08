"""JSONL telemetry analyzer for diagnosing and tuning GP/GA evolution sessions."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena_gp.logger import compute_pearson


def load_events(path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def find_latest_log(logs_dir: Path) -> Optional[Path]:
    if not logs_dir.exists():
        return None
    files = sorted(logs_dir.glob("session_*.jsonl"))
    return files[-1] if files else None


def build_report(path: Path) -> str:
    events = load_events(path)
    wave_ends = [e for e in events if e.get("event") == "wave_end"]
    evo_gens = [e for e in events if e.get("event") == "evolution_generation"]
    session_start = next((e for e in events if e.get("event") == "session_start"), {})

    out: List[str] = []
    out.append(f"# GP Session Diagnostics — {path.name}")
    out.append(f"Total events: {len(events)} | Waves recorded: {len(wave_ends)} | Generations evolved: {len(evo_gens)}")

    cfg = session_start.get("config", {})
    if cfg:
        out.append(
            f"Config: pop={cfg.get('population_size')} | gens/wave={cfg.get('headless_gens_per_wave')} | "
            f"max_depth={cfg.get('gp_max_depth')} | cross={cfg.get('gp_crossover_rate')} | "
            f"mut={cfg.get('gp_mutation_rate')} | elitism={cfg.get('gp_elitism')}"
        )
    out.append("")

    # 1. Per-wave live combat summary
    out.append("## 1. Per-Wave Summary (Live Combat)")
    if not wave_ends:
        out.append("No completed waves in this session.")
    else:
        out.append("Wave | Gen | Outcome   | Dur     | Plr Dmg  | Enemy Shots (Hits/Waste)  | GhostFit -> LiveFit")
        out.append("-----+-----+-----------+---------+----------+---------------------------+--------------------")
        ghost_vals: List[float] = []
        live_vals: List[float] = []
        live_actions = Counter()
        total_enemy_shots = 0
        total_enemy_hits = 0
        total_enemy_wasted = 0
        total_enemy_wall = 0

        for w in wave_ends:
            enemies = w.get("enemies", [])
            e_shots = sum(e.get("shots_fired", 0) for e in enemies)
            e_hits = sum(e.get("hits_landed", 0) for e in enemies)
            e_wasted = sum(e.get("wasted_shots", 0) for e in enemies)
            e_wall = sum(e.get("wall_shots", 0) for e in enemies)
            total_enemy_shots += e_shots
            total_enemy_hits += e_hits
            total_enemy_wasted += e_wasted + e_wall
            total_enemy_wall += e_wall

            for e in enemies:
                if e.get("ghost_fitness", 0.0) > 0.0:
                    ghost_vals.append(float(e["ghost_fitness"]))
                    live_vals.append(float(e["live_fitness"]))
                for act, cnt in e.get("action_counts", {}).items():
                    live_actions[act] += cnt

            avg_g = sum(e.get("ghost_fitness", 0.0) for e in enemies) / max(1, len(enemies))
            avg_l = sum(e.get("live_fitness", 0.0) for e in enemies) / max(1, len(enemies))
            p = w.get("player", {})
            out.append(
                f"{w['wave']:>4} | {w['generation']:>3} | {w['outcome']:<9} | "
                f"{w['duration_seconds']:>6.1f}s | {p.get('damage_taken', 0.0):>8.1f} | "
                f"{e_shots:>5} ({e_hits:>2} hit / {e_wasted + e_wall:>2} wst)   | "
                f"{avg_g:>7.1f} -> {avg_l:>7.1f}"
            )

        out.append("")
        out.append("## 2. Ghost Replay vs. Live Combat Alignment (Sim-to-Real)")
        corr = compute_pearson(ghost_vals, live_vals)
        if corr is not None:
            out.append(f"Pearson correlation (ghost_fitness vs live_fitness, n={len(ghost_vals)}): {corr:+.3f}")
        else:
            out.append("Insufficient samples with ghost_fitness > 0 (play at least 2 waves to measure correlation).")

        if total_enemy_shots > 0:
            acc_pct = 100.0 * total_enemy_hits / total_enemy_shots
            waste_pct = 100.0 * total_enemy_wasted / total_enemy_shots
            wall_note = f", including {total_enemy_wall} into walls" if total_enemy_wall > 0 else ""
            out.append(
                f"Live enemy ammo efficiency: {total_enemy_hits}/{total_enemy_shots} hits "
                f"({acc_pct:.1f}%) | {total_enemy_wasted} wasted shots ({waste_pct:.1f}%{wall_note})"
            )

        if live_actions:
            total_ticks = sum(live_actions.values())
            top_live = ", ".join(
                f"{act}: {100.0 * cnt / total_ticks:.1f}%" for act, cnt in live_actions.most_common(6)
            )
            out.append(f"Most executed live actions: {top_live}")

    # 3. Inter-wave headless evolution stats
    out.append("")
    out.append("## 3. Convergence, Diversity & Bloat (Headless Evolution)")
    if not evo_gens:
        out.append("No headless generations recorded yet (clear at least 1 wave).")
    else:
        by_wave: Dict[int, List[Dict[str, Any]]] = {}
        for g in evo_gens:
            by_wave.setdefault(int(g["wave_after"]), []).append(g)

        out.append("After Wave | Gens      | Avg (Start->End) | Best (Start->End) | Unique Trees | Avg Nodes | ms/gen")
        out.append("-----------+-----------+------------------+-------------------+--------------+-----------+-------")
        for w_num, gens in sorted(by_wave.items()):
            g0, g1 = gens[0], gens[-1]
            div = g1.get("diversity", {})
            avg_ms = sum(x.get("eval_ms", 0.0) for x in gens) / len(gens)
            out.append(
                f"{w_num:>10} | {g0['generation_completed']:>3} -> {g1['generation_completed']:<3} | "
                f"{g0['avg_fitness']:>6.1f} -> {g1['avg_fitness']:<6.1f} | "
                f"{g0['best_fitness']:>6.1f} -> {g1['best_fitness']:<6.1f}  | "
                f"{div.get('unique_trees', 0):>2}/{div.get('population_size', 0):<2} ({div.get('unique_tree_ratio', 0)*100:>4.0f}%)   | "
                f"{div.get('avg_tree_size', 0):>9.2f} | {avg_ms:>6.1f}"
            )

        last_gen = evo_gens[-1]
        sensors_top = ", ".join(
            f"{k}({v})" for k, v in list(last_gen.get("sensor_distribution", {}).items())[:6]
        )
        actions_top = ", ".join(
            f"{k}({v})" for k, v in list(last_gen.get("action_distribution", {}).items())[:6]
        )
        out.append("")
        out.append(f"Dominant sensors in last generation: {sensors_top}")
        out.append(f"Dominant actions in last generation: {actions_top}")

        best_g = max(evo_gens, key=lambda x: x["best_genome"]["fitness"])["best_genome"]
        out.append("")
        out.append(
            f"## 4. Best Genome of the Session (#{best_g['genome_id']} | Fit {best_g['fitness']:.1f} | "
            f"{best_g['hits']} hits, {best_g['dodges']} dodges | {best_g['trait_summary']})"
        )
        for line in best_g.get("tree_lines", []):
            out.append(f"  {line}")

        # 5. Automated tuning suggestions
        out.append("")
        out.append("## 5. Automated Tuning Suggestions")
        hints: List[str] = []
        last_div = last_gen.get("diversity", {})
        if last_div.get("unique_tree_ratio", 1.0) < 0.55:
            hints.append(
                "- Low diversity (<55% unique trees): increase GP_MUTATION_RATE, lower GP_TOURNAMENT_SIZE, or add more immigrants."
            )
        if last_div.get("avg_tree_size", 0.0) > 12.0:
            hints.append(
                "- Bloat detected (avg > 12 nodes): increase GP_PARSIMONY_PENALTY to keep strategies concise."
            )
        if last_div.get("avg_tree_size", 99.0) < 3.0:
            hints.append(
                "- Under-complexity (avg < 3 nodes): review GP_MIN_DEPTH and parsimony pressure to avoid trivial trees."
            )
        if wave_ends:
            e_shots = sum(e.get("shots_fired", 0) for w in wave_ends for e in w.get("enemies", []))
            e_wasted = sum(e.get("wasted_shots", 0) for w in wave_ends for e in w.get("enemies", []))
            if e_shots > 10 and (e_wasted / e_shots) > 0.55:
                hints.append(
                    "- High live ammo waste (>55%): increase wasted_shots penalty or accuracy bonus in fitness."
                )
            uneval = sum(
                1
                for w in wave_ends
                if w.get("wave", 1) > 1
                for e in w.get("enemies", [])
                if e.get("ghost_fitness", 0.0) == 0.0
            )
            if uneval > 0:
                hints.append(
                    f"- {uneval} enemy(ies) entered later waves with ghost_fitness=0.0 (incomplete evaluation before pick_wave_squad)."
                )
            if corr is not None and corr < 0.20:
                hints.append(
                    f"- Low Sim-to-Real correlation ({corr:+.3f}): review Ghost Replay reactivity and contact/survival weights."
                )
        if not hints:
            hints.append("- Healthy metrics in this session! Play more waves varying your playstyle to test adaptation.")
        out.extend(hints)

    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Adaptive Arena (GP) JSONL telemetry logs.")
    parser.add_argument("log_file", nargs="?", help="Path to a .jsonl log file (default: most recent session)")
    parser.add_argument("--md", help="Optional: save the diagnostic report to a Markdown file")
    args = parser.parse_args()

    if args.log_file:
        target = Path(args.log_file)
    else:
        target = find_latest_log(ROOT / "logs")
        if target is None:
            print("No log files found in logs/. Play a session first!")
            return

    report = build_report(target)
    print(report)
    if args.md:
        Path(args.md).write_text(report + "\n", encoding="utf-8")
        print(f"\nReport saved to: {args.md}")


if __name__ == "__main__":
    main()
