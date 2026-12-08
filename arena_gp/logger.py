"""Structured JSONL telemetry logging for GP/GA analysis and tuning."""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import config
from .gp import ActionNode, ConditionNode, GPEvolutionEngine, GPNode, Individual
from .simulation import ArenaWorld, EnemyState, PlayerProfile


def _collect_sensors_and_actions(node: GPNode, sensors: Dict[str, int], actions: Dict[str, int]) -> None:
    if isinstance(node, ConditionNode):
        sensors[node.sensor] = sensors.get(node.sensor, 0) + 1
        _collect_sensors_and_actions(node.true_branch, sensors, actions)
        _collect_sensors_and_actions(node.false_branch, sensors, actions)
    elif isinstance(node, ActionNode):
        actions[node.action] = actions.get(node.action, 0) + 1


def _tree_to_lines(tree: GPNode) -> List[str]:
    return [line for line, _ in tree.format_lines()]


class GameLogger:
    """Records sessions, waves, live vs. ghost performance, and per-generation stats in JSONL."""

    def __init__(self, logs_dir: Path, session_tag: Optional[str] = None) -> None:
        self.logs_dir = logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{session_tag}" if session_tag else ""
        self.filepath = self.logs_dir / f"session_{ts}{suffix}.jsonl"
        self._fp = self.filepath.open("a", encoding="utf-8")
        self._closed = False
        self._write_session_start()

    def _emit(self, event_type: str, payload: Dict[str, Any]) -> None:
        if self._closed:
            return
        record = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "event": event_type,
            **payload,
        }
        self._fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fp.flush()

    def _write_session_start(self) -> None:
        self._emit(
            "session_start",
            {
                "config": {
                    "population_size": config.POPULATION_SIZE,
                    "headless_gens_per_wave": config.HEADLESS_GENS_PER_WAVE,
                    "gp_max_depth": config.GP_MAX_DEPTH,
                    "gp_init_max_depth": config.GP_INIT_MAX_DEPTH,
                    "gp_tournament_size": config.GP_TOURNAMENT_SIZE,
                    "gp_elitism": config.GP_ELITISM,
                    "gp_crossover_rate": config.GP_CROSSOVER_RATE,
                    "gp_mutation_rate": config.GP_MUTATION_RATE,
                    "gp_parsimony_penalty": config.GP_PARSIMONY_PENALTY,
                    "player_max_hp": config.PLAYER_MAX_HP,
                    "player_max_ammo": config.PLAYER_MAX_AMMO,
                    "player_reload_time": config.PLAYER_RELOAD_TIME,
                    "enemy_max_hp": config.ENEMY_MAX_HP,
                    "enemy_max_ammo": config.ENEMY_MAX_AMMO,
                    "enemy_reload_time": config.ENEMY_RELOAD_TIME,
                    "sim_dt": config.SIM_DT,
                }
            },
        )

    def log_wave_start(
        self,
        wave: int,
        generation: int,
        enemies: Sequence[EnemyState],
        obstacles: Optional[Sequence[Any]] = None,
    ) -> None:
        squad_info = []
        for e in enemies:
            ind = e.individual
            squad_info.append(
                {
                    "enemy_uid": e.uid,
                    "genome_id": ind.genome_id,
                    "genome_generation": ind.generation,
                    "trait_summary": ind.trait_summary,
                    "ghost_fitness": round(ind.fitness, 2),
                    "tree_size": ind.tree.size(),
                    "tree_depth": ind.tree.depth(),
                    "spawn_pos": [round(e.x, 1), round(e.y, 1)],
                    "tree_lines": _tree_to_lines(ind.tree),
                    "tree": ind.tree.to_dict(),
                }
            )
        obs_list = [o.to_dict() for o in obstacles] if obstacles else []
        self._emit(
            "wave_start",
            {
                "wave": wave,
                "generation": generation,
                "enemy_count": len(enemies),
                "obstacle_count": len(obs_list),
                "obstacles": obs_list,
                "squad": squad_info,
            },
        )

    def log_wave_end(
        self,
        world: ArenaWorld,
        generation: int,
        outcome: str,
        profile: PlayerProfile,
    ) -> None:
        p = world.player
        player_acc = (world.wave_player_hits / world.wave_player_shots) if world.wave_player_shots > 0 else 0.0

        enemy_reports = []
        for e in world.enemies:
            ind = e.individual
            acc = (e.hits_landed / e.shots_fired) if e.shots_fired > 0 else 0.0
            enemy_reports.append(
                {
                    "enemy_uid": e.uid,
                    "genome_id": ind.genome_id,
                    "genome_generation": ind.generation,
                    "trait_summary": ind.trait_summary,
                    "tree_size": ind.tree.size(),
                    "tree_depth": ind.tree.depth(),
                    "ghost_fitness": round(ind.fitness, 2),
                    "live_fitness": round(ind.live_fitness, 2),
                    "alive_at_end": e.alive,
                    "hp_remaining": round(max(0.0, e.hp), 1),
                    "alive_seconds": round(e.alive_ticks * config.SIM_DT, 2),
                    "hits_landed": e.hits_landed,
                    "contact_hits": e.contact_hits,
                    "shots_fired": e.shots_fired,
                    "wasted_shots": e.wasted_shots,
                    "wall_shots": e.wall_shots,
                    "accuracy": round(acc, 3),
                    "near_miss_score": round(e.near_miss_score, 2),
                    "dodges": e.dodges,
                    "action_counts": dict(sorted(e.action_counts.items(), key=lambda kv: -kv[1])),
                }
            )

        self._emit(
            "wave_end",
            {
                "wave": world.wave,
                "generation": generation,
                "outcome": outcome,
                "duration_seconds": round(world.wave_elapsed, 2),
                "score": world.score,
                "total_kills": world.kills,
                "player": {
                    "hp_remaining": round(max(0.0, p.hp), 1),
                    "damage_taken": round(world.wave_player_damage_taken, 1),
                    "shots": world.wave_player_shots,
                    "hits": world.wave_player_hits,
                    "accuracy": round(player_acc, 3),
                    "reloads": world.wave_player_reloads,
                    "dashes": world.wave_player_dashes,
                },
                "detected_profile": {
                    "strafe_bias": profile.strafe_bias,
                    "range_style": profile.range_style,
                    "fire_rate": profile.fire_rate,
                    "dash_usage": profile.dash_usage,
                    "replay_seconds": round(profile.sample_seconds, 2),
                },
                "enemies": enemy_reports,
            },
        )

    def log_evolution_generation(
        self,
        wave_after: int,
        engine: GPEvolutionEngine,
        best_evaluated: Individual,
        avg_fitness: float,
        eval_ms: float,
        replay_frames_count: int,
    ) -> None:
        pop = engine.population
        sensors: Dict[str, int] = {}
        actions: Dict[str, int] = {}
        unique_trees = set()
        unique_traits = set()
        sizes = []
        depths = []

        for ind in pop:
            _collect_sensors_and_actions(ind.tree, sensors, actions)
            unique_trees.add(json.dumps(ind.tree.to_dict(), sort_keys=True))
            unique_traits.add(ind.trait_summary)
            sizes.append(ind.tree.size())
            depths.append(ind.tree.depth())

        n = max(1, len(pop))
        self._emit(
            "evolution_generation",
            {
                "wave_after": wave_after,
                "generation_completed": engine.generation - 1,
                "next_generation": engine.generation,
                "replay_frames": replay_frames_count,
                "eval_ms": round(eval_ms, 1),
                "avg_fitness": round(avg_fitness, 2),
                "best_fitness": round(best_evaluated.fitness, 2),
                "diversity": {
                    "population_size": len(pop),
                    "unique_trees": len(unique_trees),
                    "unique_tree_ratio": round(len(unique_trees) / n, 3),
                    "unique_traits": len(unique_traits),
                    "avg_tree_size": round(sum(sizes) / n, 2),
                    "avg_tree_depth": round(sum(depths) / n, 2),
                },
                "sensor_distribution": dict(sorted(sensors.items(), key=lambda kv: -kv[1])),
                "action_distribution": dict(sorted(actions.items(), key=lambda kv: -kv[1])),
                "best_genome": {
                    "genome_id": best_evaluated.genome_id,
                    "fitness": round(best_evaluated.fitness, 2),
                    "hits": best_evaluated.hits,
                    "dodges": best_evaluated.dodges,
                    "trait_summary": best_evaluated.trait_summary,
                    "tree_size": best_evaluated.tree.size(),
                    "tree_depth": best_evaluated.tree.depth(),
                    "tree_lines": _tree_to_lines(best_evaluated.tree),
                    "tree": best_evaluated.tree.to_dict(),
                },
            },
        )

    def log_session_end(self, reason: str, world: ArenaWorld, engine: GPEvolutionEngine) -> None:
        self._emit(
            "session_end",
            {
                "reason": reason,
                "final_wave": world.wave,
                "final_generation": engine.generation,
                "score": world.score,
                "kills": world.kills,
            },
        )

    def close(self) -> None:
        if not self._closed:
            self._fp.flush()
            self._fp.close()
            self._closed = True


def compute_pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Pearson correlation measuring Sim-to-Real alignment between ghost_fitness and live_fitness."""
    n = len(xs)
    if n < 3 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx < 1e-9 or vy < 1e-9:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)
