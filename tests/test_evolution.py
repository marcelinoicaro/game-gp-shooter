"""Automated tests for the GP evolution engine, headless simulation, rendering, and diagnostics."""

from __future__ import annotations

import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arena_gp.config import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    ENEMY_RADIUS,
    GP_MAX_DEPTH,
    GP_MIN_DEPTH,
    PLAYER_MAX_AMMO,
    PLAYER_RELOAD_TIME,
    SIM_DT,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from arena_gp.gp import (
    ActionNode,
    ConditionNode,
    GPEvolutionEngine,
    GPNode,
    Individual,
    crossover,
    mutate,
    random_tree,
    simplify_tree,
)
from arena_gp.simulation import (
    ArenaWorld,
    EnemyState,
    Obstacle,
    PlayerSnapshot,
    PlayerState,
    evaluate_individual_headless,
    execute_enemy_action,
    generate_random_obstacles,
    has_line_of_sight,
    resolve_circle_obstacles,
)


def make_synthetic_replay(pattern: str = "circle_right", steps: int = 180) -> list[PlayerSnapshot]:
    """Creates a synthetic replay mimicking a player who circle-strafes and dashes."""
    frames: list[PlayerSnapshot] = []
    cx, cy = ARENA_WIDTH * 0.5, ARENA_HEIGHT * 0.5
    rad = 150.0
    ang = 0.0
    last_dash = 9.0
    last_shot = 9.0

    for i in range(steps):
        omega = 1.6 if pattern == "circle_right" else -1.6
        is_dash = (i % 45) in (0, 1, 2, 3, 4)
        speed_mult = 2.4 if is_dash else 1.0
        ang += omega * SIM_DT * speed_mult
        x = cx + math.cos(ang) * rad
        y = cy + math.sin(ang) * rad
        vx = -math.sin(ang) * rad * omega * speed_mult
        vy = math.cos(ang) * rad * omega * speed_mult

        if is_dash:
            last_dash = 0.0
        else:
            last_dash += SIM_DT

        shot = (i % 9) == 0
        if shot:
            last_shot = 0.0
        else:
            last_shot += SIM_DT

        frames.append(
            PlayerSnapshot(
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                aim_x=1.0,
                aim_y=0.0,
                is_dashing=is_dash,
                time_since_dash=last_dash,
                time_since_shot=last_shot,
                shot_fired=shot,
            )
        )
    return frames


def test_gp_operators_and_serialization() -> None:
    rng = random.Random(123)
    for _ in range(40):
        t1 = random_tree(rng, max_depth=GP_MAX_DEPTH, grow=True)
        t2 = random_tree(rng, max_depth=GP_MAX_DEPTH, grow=False)
        child = crossover(t1, t2, rng, max_depth=GP_MAX_DEPTH)
        mut = mutate(child, rng, max_depth=GP_MAX_DEPTH)

        assert GP_MIN_DEPTH <= child.depth() <= GP_MAX_DEPTH, f"Invalid crossover depth: {child.depth()}"
        assert GP_MIN_DEPTH <= mut.depth() <= GP_MAX_DEPTH, f"Invalid mutation depth: {mut.depth()}"

        # Round-trip JSON serialization
        restored = GPNode.from_dict(mut.to_dict())
        assert restored.to_dict() == mut.to_dict()
        lines = restored.format_lines()
        assert len(lines) >= 1

    # Intron simplification (identical branches)
    redundant = ConditionNode(
        sensor="nearest_bullet",
        op=">",
        threshold=180.0,
        true_branch=ActionNode("CHARGE"),
        false_branch=ConditionNode(
            sensor="my_hp_pct",
            op=">",
            threshold=0.71,
            true_branch=ActionNode("FLANK_LEFT"),
            false_branch=ActionNode("FLANK_LEFT"),
        ),
    )
    cleaned = simplify_tree(redundant)
    assert cleaned.size() == 3, f"Expected 3 nodes after pruning intron, got {cleaned.size()}"
    assert isinstance(cleaned, ConditionNode) and isinstance(cleaned.false_branch, ActionNode)

    # Ancestor contradiction pruning (e.g., my_hp_pct < 0.28 repeated in ELSE branch)
    contradictory = ConditionNode(
        sensor="my_hp_pct",
        op="<",
        threshold=0.28,
        true_branch=ActionNode("FLANK_LEFT"),
        false_branch=ConditionNode(
            sensor="player_dist",
            op="<",
            threshold=104.0,
            true_branch=ActionNode("FLANK_RIGHT"),
            false_branch=ConditionNode(
                sensor="my_hp_pct",
                op="<",
                threshold=0.28,
                true_branch=ActionNode("DODGE_BULLET"),
                false_branch=ActionNode("SHOOT_LEAD", 0.5),
            ),
        ),
    )
    cleaned2 = simplify_tree(contradictory)
    assert cleaned2.size() == 5, f"Expected 5 nodes after pruning ancestor contradiction, got {cleaned2.size()}"
    assert "DODGE_BULLET" not in str(cleaned2.to_dict())
    print("[OK] GP operators (crossover, mutation, intron/contradiction pruning, depth bounds, JSON)")


def test_obstacles_and_line_of_sight() -> None:
    rng = random.Random(2026)
    obs = generate_random_obstacles(rng, count=5)
    assert len(obs) >= 4
    cx, cy = ARENA_WIDTH * 0.5, ARENA_HEIGHT * 0.5
    for o in obs:
        assert o.x >= 75.0 and o.right <= ARENA_WIDTH - 75.0
        assert o.y >= 75.0 and o.bottom <= ARENA_HEIGHT - 75.0
        qx = max(o.x, min(cx, o.right))
        qy = max(o.y, min(cy, o.bottom))
        assert math.hypot(cx - qx, cy - qy) >= 110.0

    wall = [Obstacle(300.0, 200.0, 60.0, 140.0)]
    assert has_line_of_sight(200.0, 270.0, 450.0, 270.0, wall) is False
    assert has_line_of_sight(200.0, 120.0, 450.0, 120.0, wall) is True

    nx, ny = resolve_circle_obstacles(310.0, 270.0, 16.0, wall)
    assert nx <= 300.0 - 15.9 or nx >= 360.0 + 15.9

    engine = GPEvolutionEngine(pop_size=8, seed=21)
    world = ArenaWorld(rng=random.Random(21))
    world.spawn_wave(engine.pick_wave_squad(2), wave_number=1)
    world.obstacles = [Obstacle(world.player.x + 48.0, world.player.y - 40.0, 40.0, 80.0)]
    saw_wall_hit = False
    for i in range(18):
        world.step(0.0, 0.0, world.player.x + 200.0, world.player.y, want_shoot=(i == 0), want_dash=False, dt=SIM_DT)
        if "wall_hit" in world.frame_events:
            saw_wall_hit = True
            break
    assert saw_wall_hit, "Projectile fired into an obstacle should emit wall_hit"

    blocked_enemy = EnemyState(
        uid=1,
        individual=Individual(tree=ActionNode("SHOOT_DIRECT")),
        x=120.0,
        y=270.0,
        shoot_cd=0.0,
    )
    target_player = PlayerState(x=460.0, y=270.0)
    bullet = execute_enemy_action(blocked_enemy, "SHOOT_DIRECT", 0.0, target_player, None, None, wall)
    assert bullet is None and blocked_enemy.shots_fired == 0, "Enemy should hold fire when a wall blocks LoS"
    assert abs(blocked_enemy.vy) > 50.0, "Blocked enemy should strafe laterally to open a firing angle"
    print("[OK] Random obstacles, line of sight, collision, obstructed shot steering, and wall hits")


def test_evolution_against_ghost_replay() -> None:
    rng = random.Random(7)
    engine = GPEvolutionEngine(pop_size=24, seed=7)
    replay = make_synthetic_replay("circle_right", steps=180)
    obstacles = generate_random_obstacles(random.Random(7), count=5)
    next_obstacles = generate_random_obstacles(random.Random(8), count=5)

    t0 = time.perf_counter()
    gens = 12
    for _ in range(gens):
        engine.step_generation(lambda ind: evaluate_individual_headless(ind, replay, rng, obstacles, next_obstacles))
    engine.evaluate_population(lambda ind: evaluate_individual_headless(ind, replay, rng, obstacles, next_obstacles))
    elapsed = time.perf_counter() - t0

    squad = engine.pick_wave_squad(5)
    assert all(ind.evaluated for ind in squad), "Squad contained an unevaluated individual"
    assert all(ind.tree.depth() >= GP_MIN_DEPTH for ind in squad), "Trivial 1-node tree found"
    root_sensors = {ind.niche_key[0] for ind in squad}
    assert len(root_sensors) >= 2, f"Insufficient root sensor diversity in squad: {root_sensors}"

    dumb_rush = Individual(tree=ActionNode("CHARGE"))
    rush_fit, rush_hits, _ = evaluate_individual_headless(dumb_rush, replay, rng, obstacles)
    best = engine.best_individual()
    assert rush_fit < best.fitness, f"Blind CHARGE ({rush_fit:.1f}) beat evolved champion ({best.fitness:.1f})"

    first_avg, first_best = engine.fitness_history[0]
    last_avg, last_best = engine.fitness_history[-1]

    assert last_best >= first_best, f"Best fitness regressed: {first_best} -> {last_best}"
    assert last_avg > first_avg, f"Average fitness did not improve: {first_avg:.1f} -> {last_avg:.1f}"
    print(
        f"[OK] Evolution vs. Ghost Replay ({gens} gens in {elapsed:.2f}s = {elapsed/gens*1000:.1f}ms/gen): "
        f"Avg {first_avg:.1f} -> {last_avg:.1f} | Best {first_best:.1f} -> {last_best:.1f} | "
        f"Blind rush={rush_fit:.1f} ({rush_hits} hits) vs Champ={best.fitness:.1f} ({best.trait_summary}, {best.tree.size()} nodes)"
    )


def test_live_world_and_headless_render() -> None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    import pygame
    from arena_gp.audio import SoundManager
    from arena_gp.game import wave_enemy_count
    from arena_gp.ui import GameRenderer

    pygame.init()

    t0 = time.perf_counter()
    sound = SoundManager()
    audio_ms = (time.perf_counter() - t0) * 1000.0
    assert sound.enabled, "SoundManager should initialize with dummy driver"
    sound.start_music()
    sound.set_ducked(True)
    sound.play("player_shoot")
    sound.play("wave_clear")
    assert sound.toggle_mute() is True
    assert sound.toggle_mute() is False

    screen = pygame.display.set_mode((1024, 576))
    renderer = GameRenderer(screen)
    vx, vy = renderer.screen_to_virtual(512, 288)
    assert abs(vx - WINDOW_WIDTH * 0.5) < 1.5 and abs(vy - WINDOW_HEIGHT * 0.5) < 1.5

    engine = GPEvolutionEngine(pop_size=16, seed=99)
    world = ArenaWorld(rng=random.Random(99))
    world.player.hp = 22.0
    world.spawn_wave(engine.pick_wave_squad(wave_enemy_count(1)), wave_number=1)

    assert world.player.hp == world.player.max_hp
    assert wave_enemy_count(1) == 4 and wave_enemy_count(5) == 4
    assert wave_enemy_count(6) == 5 and wave_enemy_count(10) == 5
    assert wave_enemy_count(11) == 6

    assert abs(world.player.x - ARENA_WIDTH * 0.5) < 1e-3
    assert abs(world.player.y - ARENA_HEIGHT * 0.5) < 1e-3
    margin = ENEMY_RADIUS + 4.0
    for e in world.enemies:
        on_border = (
            abs(e.x - margin) < 1e-3
            or abs(e.x - (ARENA_WIDTH - margin)) < 1e-3
            or abs(e.y - margin) < 1e-3
            or abs(e.y - (ARENA_HEIGHT - margin)) < 1e-3
        )
        assert on_border, f"Enemy did not spawn on arena border: ({e.x}, {e.y})"

    events_seen = set()
    for step_i in range(45):
        world.step(
            move_x=1.0 if step_i < 20 else -1.0,
            move_y=0.5,
            mouse_x=500.0,
            mouse_y=360.0,
            want_shoot=(step_i % 6 == 0),
            want_dash=(step_i == 15),
            dt=SIM_DT,
        )
        events_seen.update(world.frame_events)

    assert "player_shoot" in events_seen and "dash" in events_seen
    profile = world.recorder.analyze_profile()
    assert len(world.recorder.frames) == 45

    assert renderer.sprites.has_sprites, "SpriteBank should load PNG sprites from assets/sprites/"
    assert len(renderer.sprites.enemy_bases) == 3

    for _theme_idx in range(3):
        for _style_idx in range(2):
            renderer.render(
                world=world,
                engine=engine,
                profile=profile,
                state="PLAYING",
                muted=sound.muted,
            )
            renderer.cycle_style()
        renderer.cycle_theme()

    for st in ("COUNTDOWN", "PLAYING", "EVOLVING", "WAVE_READY", "GAME_OVER"):
        renderer.render(
            world=world,
            engine=engine,
            profile=profile,
            state=st,
            evo_progress=(5, 14),
            toast_msg="Test OK",
            paused=(st == "PLAYING"),
            muted=sound.muted,
            countdown_value=2.4,
        )

    screen2 = pygame.display.set_mode((960, 680))
    renderer.set_display(screen2)
    renderer.render(world=world, engine=engine, profile=profile, state="PLAYING")

    pygame.quit()
    print(f"[OK] Procedural audio ({audio_ms:.0f}ms), responsive scaling, and Pygame rendering")


def test_ammo_and_reload_mechanics() -> None:
    engine = GPEvolutionEngine(pop_size=8, seed=11)
    world = ArenaWorld(rng=random.Random(11))
    world.spawn_wave(engine.pick_wave_squad(2), wave_number=1)

    shots = 0
    saw_reload_start = False
    saw_dry_fire = False
    for _ in range(90):
        world.step(0.0, 0.0, 700.0, 360.0, want_shoot=True, want_dash=False, dt=SIM_DT)
        if "player_shoot" in world.frame_events:
            shots += 1
        if "reload_start" in world.frame_events:
            saw_reload_start = True
            break
    assert shots == PLAYER_MAX_AMMO, f"Expected {PLAYER_MAX_AMMO} shots before reload, got {shots}"
    assert saw_reload_start and world.player.reload_timer > 0.0

    for _ in range(12):
        world.step(0.0, 0.0, 700.0, 360.0, want_shoot=True, want_dash=False, dt=SIM_DT)
        assert "player_shoot" not in world.frame_events
        if "dry_fire" in world.frame_events:
            saw_dry_fire = True
    assert saw_dry_fire

    saw_reload_done = False
    steps_needed = int(PLAYER_RELOAD_TIME / SIM_DT) + 5
    for _ in range(steps_needed):
        world.step(0.0, 0.0, 700.0, 360.0, want_shoot=False, want_dash=False, dt=SIM_DT)
        if "reload_done" in world.frame_events:
            saw_reload_done = True
            break
    assert saw_reload_done and world.player.ammo == PLAYER_MAX_AMMO

    world.step(0.0, 0.0, 700.0, 360.0, want_shoot=True, want_dash=False, dt=SIM_DT)
    assert world.player.ammo == PLAYER_MAX_AMMO - 1
    world.step(0.0, 0.0, 700.0, 360.0, want_shoot=False, want_dash=False, want_reload=True, dt=SIM_DT)
    assert "reload_start" in world.frame_events and world.player.reload_timer > 0.0
    print("[OK] Limited ammo, dry fire, and automatic/manual reload mechanics")


def test_logger_and_analyzer() -> None:
    from arena_gp.logger import GameLogger
    from tools.analyze_logs import build_report, load_events

    rng = random.Random(55)
    engine = GPEvolutionEngine(pop_size=14, seed=55)
    world = ArenaWorld(rng=rng)
    replay = make_synthetic_replay("circle_right", steps=140)

    with tempfile.TemporaryDirectory() as tmp:
        logger = GameLogger(Path(tmp), session_tag="test")
        world.spawn_wave(engine.pick_wave_squad(4), wave_number=1)
        logger.log_wave_start(1, engine.generation, world.enemies)

        for i in range(35):
            world.step(1.0, 0.0, 620.0, 360.0, want_shoot=(i % 8 == 0), want_dash=(i == 10), dt=SIM_DT)

        profile = world.recorder.analyze_profile()
        logger.log_wave_end(world, engine.generation, "cleared", profile)

        for _ in range(4):
            t0 = time.perf_counter()
            avg_f, best_e = engine.step_generation(lambda ind: evaluate_individual_headless(ind, replay, rng))
            logger.log_evolution_generation(
                wave_after=1,
                engine=engine,
                best_evaluated=best_e,
                avg_fitness=avg_f,
                eval_ms=(time.perf_counter() - t0) * 1000.0,
                replay_frames_count=len(replay),
            )

        logger.log_session_end("quit", world, engine)
        logger.close()

        events = load_events(logger.filepath)
        ev_types = [e["event"] for e in events]
        assert ev_types[0] == "session_start"
        assert "wave_start" in ev_types and "wave_end" in ev_types
        assert ev_types.count("evolution_generation") == 4
        assert ev_types[-1] == "session_end"

        report = build_report(logger.filepath)
        assert "GP Session Diagnostics" in report
        assert "Convergence, Diversity & Bloat" in report
        assert "Best Genome of the Session" in report
    print("[OK] JSONL telemetry logger and diagnostic analyzer (tools/analyze_logs.py)")


if __name__ == "__main__":
    test_gp_operators_and_serialization()
    test_ammo_and_reload_mechanics()
    test_obstacles_and_line_of_sight()
    test_evolution_against_ghost_replay()
    test_live_world_and_headless_render()
    test_logger_and_analyzer()
    print("All tests passed successfully!")
