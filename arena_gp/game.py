"""Main game loop and window lifecycle for Adaptive Arena (GP)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time
from typing import List, Tuple

import pygame

from .audio import SoundManager
from .config import (
    ARENA_OFFSET_Y,
    ARENA_WIDTH,
    FPS,
    HEADLESS_GENS_PER_WAVE,
    POPULATION_SIZE,
    SIM_DT,
    WAVE_ENEMIES_BASE,
    WAVE_ENEMIES_MAX,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from .gp import GPEvolutionEngine
from .logger import GameLogger
from .simulation import (
    ArenaWorld,
    Obstacle,
    PlayerProfile,
    PlayerSnapshot,
    evaluate_individual_headless,
    generate_random_obstacles,
    norm,
)
from .ui import GameRenderer


def wave_enemy_count(wave: int) -> int:
    return min(WAVE_ENEMIES_MAX, WAVE_ENEMIES_BASE + (wave - 1) // 5)


def save_champion_json(engine: GPEvolutionEngine, base_dir: Path) -> Path:
    champ = engine.best_individual()
    out_dir = base_dir / "saved_genomes"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"champion_gen_{engine.generation}_id_{champ.genome_id}.json"
    payload = {
        "generation": engine.generation,
        "genome_id": champ.genome_id,
        "fitness": round(champ.fitness, 2),
        "trait_summary": champ.trait_summary,
        "hits_in_ghost_sim": champ.hits,
        "dodges_in_ghost_sim": champ.dodges,
        "tree": champ.tree.to_dict(),
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def compute_initial_window_size() -> Tuple[int, int]:
    """Computes an initial 16:9 window size that fits comfortably inside the user's monitor."""
    max_w, max_h = WINDOW_WIDTH, WINDOW_HEIGHT
    try:
        sizes = pygame.display.get_desktop_sizes()
        if sizes:
            desk_w, desk_h = sizes[0]
            avail_w = max(640, desk_w - 48)
            avail_h = max(360, desk_h - 110)
            scale = min(1.0, avail_w / WINDOW_WIDTH, avail_h / WINDOW_HEIGHT)
            max_w = max(640, int(WINDOW_WIDTH * scale))
            max_h = max(360, int(WINDOW_HEIGHT * scale))
    except pygame.error:
        pass
    return max_w, max_h


def run() -> None:
    pygame.init()
    pygame.display.set_caption("Adaptive Arena — Genetic Programming Enemies")
    windowed_size = compute_initial_window_size()
    fullscreen = False
    screen = pygame.display.set_mode(windowed_size, pygame.RESIZABLE)
    clock = pygame.time.Clock()

    sound = SoundManager()
    sound.start_music()

    rng = random.Random()
    engine = GPEvolutionEngine(pop_size=POPULATION_SIZE)
    world = ArenaWorld(rng=rng)
    base_dir = Path(__file__).resolve().parents[1]
    renderer = GameRenderer(screen, assets_dir=base_dir / "assets")

    COUNTDOWN_SECONDS = 3.0
    logger = GameLogger(base_dir / "logs")
    world.spawn_wave(engine.pick_wave_squad(wave_enemy_count(1)), wave_number=1)
    logger.log_wave_start(1, engine.generation, world.enemies, world.obstacles)

    state = "COUNTDOWN"  # COUNTDOWN | PLAYING | EVOLVING | WAVE_READY | GAME_OVER
    paused = False
    countdown_timer = COUNTDOWN_SECONDS
    last_countdown_int = 4
    profile = PlayerProfile()
    replay_snapshot_cache: List[PlayerSnapshot] = []
    replay_obstacles_cache: List[Obstacle] = list(world.obstacles)
    next_wave_obstacles: List[Obstacle] = []
    evo_done = 0
    evo_total = HEADLESS_GENS_PER_WAVE

    accumulator = 0.0
    dash_buffer = 0.0
    reload_buffer = 0.0
    toast_msg = ""
    toast_timer = 0.0

    running = True
    while running:
        frame_dt = min(0.05, clock.tick(FPS) / 1000.0)
        if toast_timer > 0.0:
            toast_timer = max(0.0, toast_timer - frame_dt)
            if toast_timer <= 0.0:
                toast_msg = ""
        dash_buffer = max(0.0, dash_buffer - frame_dt)
        reload_buffer = max(0.0, reload_buffer - frame_dt)

        click_start_wave = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE and not fullscreen:
                windowed_size = (max(640, event.w), max(360, event.h))
                screen = pygame.display.set_mode(windowed_size, pygame.RESIZABLE)
                renderer.set_display(screen)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if fullscreen:
                        fullscreen = False
                        screen = pygame.display.set_mode(windowed_size, pygame.RESIZABLE)
                        renderer.set_display(screen)
                    else:
                        running = False
                elif event.key == pygame.K_F11:
                    fullscreen = not fullscreen
                    if fullscreen:
                        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                    else:
                        screen = pygame.display.set_mode(windowed_size, pygame.RESIZABLE)
                    renderer.set_display(screen)
                elif event.key == pygame.K_m:
                    is_muted = sound.toggle_mute()
                    toast_msg = "Audio muted (M)" if is_muted else "Audio enabled (M)"
                    toast_timer = 1.8
                elif event.key == pygame.K_t:
                    new_theme = renderer.cycle_theme()
                    toast_msg = f"Theme: {new_theme.name}"
                    toast_timer = 1.8
                elif event.key == pygame.K_v:
                    new_style = renderer.cycle_style()
                    toast_msg = f"Style: {new_style}"
                    toast_timer = 1.8
                elif event.key == pygame.K_p and state == "PLAYING":
                    paused = not paused
                elif event.key in (pygame.K_SPACE, pygame.K_LSHIFT, pygame.K_RSHIFT, pygame.K_e):
                    if state == "PLAYING" and not paused:
                        dash_buffer = 0.16
                    elif state == "WAVE_READY" and event.key in (pygame.K_SPACE, pygame.K_LSHIFT, pygame.K_RSHIFT):
                        click_start_wave = True
                elif event.key == pygame.K_TAB and state in ("PLAYING", "COUNTDOWN"):
                    alive = [e for e in world.enemies if e.alive]
                    if alive:
                        uids = [e.uid for e in alive]
                        if world.selected_enemy_uid in uids:
                            nxt = (uids.index(world.selected_enemy_uid) + 1) % len(uids)
                            world.selected_enemy_uid = uids[nxt]
                        else:
                            world.selected_enemy_uid = uids[0]
                elif event.key == pygame.K_F5:
                    saved = save_champion_json(engine, base_dir)
                    toast_msg = f"Saved: {saved.name}"
                    toast_timer = 2.0
                elif event.key == pygame.K_r:
                    if state == "PLAYING" and not paused:
                        reload_buffer = 0.16
                    elif state == "GAME_OVER":
                        logger.close()
                        logger = GameLogger(base_dir / "logs")
                        engine.init_population()
                        world.reset_player_full()
                        profile = PlayerProfile()
                        world.spawn_wave(engine.pick_wave_squad(wave_enemy_count(1)), wave_number=1)
                        logger.log_wave_start(1, engine.generation, world.enemies, world.obstacles)
                        countdown_timer = COUNTDOWN_SECONDS
                        last_countdown_int = 4
                        dash_buffer = 0.0
                        reload_buffer = 0.0
                        state = "COUNTDOWN"
                elif event.key == pygame.K_c and state == "GAME_OVER":
                    world.reset_player_full()
                    world.spawn_wave(engine.pick_wave_squad(wave_enemy_count(1)), wave_number=1)
                    logger.log_wave_start(1, engine.generation, world.enemies, world.obstacles)
                    countdown_timer = COUNTDOWN_SECONDS
                    last_countdown_int = 4
                    dash_buffer = 0.0
                    reload_buffer = 0.0
                    state = "COUNTDOWN"
            elif event.type == pygame.MOUSEBUTTONDOWN:
                vx, vy = renderer.screen_to_virtual(*event.pos)
                ax, ay = renderer.virtual_to_arena(vx, vy)
                if event.button == 1 and renderer.theme_button_rect.collidepoint(vx, vy):
                    new_theme = renderer.cycle_theme()
                    toast_msg = f"Theme: {new_theme.name}"
                    toast_timer = 1.8
                elif event.button == 1 and renderer.style_button_rect.collidepoint(vx, vy):
                    new_style = renderer.cycle_style()
                    toast_msg = f"Style: {new_style}"
                    toast_timer = 1.8
                elif event.button == 1 and state == "PLAYING":
                    if renderer.pause_button_rect.collidepoint(vx, vy):
                        paused = not paused
                    elif paused and renderer.resume_button_rect.collidepoint(vx, vy):
                        paused = False
                elif event.button == 3 and state == "PLAYING" and not paused:
                    reload_buffer = 0.16
                elif event.button == 2 and state == "PLAYING" and vx < ARENA_WIDTH and ay >= 0.0:
                    world.select_enemy_at(ax, ay)
                elif event.button == 1 and state == "WAVE_READY" and vx < ARENA_WIDTH and vy >= ARENA_OFFSET_Y:
                    click_start_wave = True

        sound.set_ducked(paused or state not in ("PLAYING", "COUNTDOWN"))

        if state == "COUNTDOWN":
            vx, vy = renderer.screen_to_virtual(*pygame.mouse.get_pos())
            mouse_x, mouse_y = renderer.virtual_to_arena(vx, vy)
            ax, ay, adist = norm(mouse_x - world.player.x, mouse_y - world.player.y)
            if adist > 1.0:
                world.player.aim_x, world.player.aim_y = ax, ay

            cur_int = max(1, int(math.ceil(countdown_timer)))
            if cur_int < last_countdown_int:
                last_countdown_int = cur_int
                sound.play("countdown_tick")

            countdown_timer -= frame_dt
            if countdown_timer <= 0.0:
                accumulator = 0.0
                dash_buffer = 0.0
                reload_buffer = 0.0
                sound.play("countdown_go")
                state = "PLAYING"

        elif state == "PLAYING" and not paused:
            keys = pygame.key.get_pressed()
            move_x = (1.0 if keys[pygame.K_d] or keys[pygame.K_RIGHT] else 0.0) - (
                1.0 if keys[pygame.K_a] or keys[pygame.K_LEFT] else 0.0
            )
            move_y = (1.0 if keys[pygame.K_s] or keys[pygame.K_DOWN] else 0.0) - (
                1.0 if keys[pygame.K_w] or keys[pygame.K_UP] else 0.0
            )
            vx, vy = renderer.screen_to_virtual(*pygame.mouse.get_pos())
            mouse_x, mouse_y = renderer.virtual_to_arena(vx, vy)
            in_arena = vx < ARENA_WIDTH and vy >= ARENA_OFFSET_Y
            want_shoot = pygame.mouse.get_pressed()[0] and in_arena
            dash_held = bool(
                keys[pygame.K_SPACE]
                or keys[pygame.K_LSHIFT]
                or keys[pygame.K_RSHIFT]
                or keys[pygame.K_e]
            )

            accumulator += frame_dt
            while accumulator >= SIM_DT:
                accumulator -= SIM_DT
                wave_cleared, player_dead = world.step(
                    move_x=move_x,
                    move_y=move_y,
                    mouse_x=mouse_x,
                    mouse_y=mouse_y,
                    want_shoot=want_shoot,
                    want_dash=(dash_buffer > 0.0 or dash_held),
                    want_reload=(reload_buffer > 0.0),
                    dt=SIM_DT,
                )
                if "dash" in world.frame_events:
                    dash_buffer = 0.0
                if "reload_start" in world.frame_events:
                    reload_buffer = 0.0

                for evt_name in world.frame_events:
                    sound.play(evt_name)

                if player_dead:
                    profile = world.recorder.analyze_profile()
                    logger.log_wave_end(world, engine.generation, "player_dead", profile)
                    logger.log_session_end("game_over", world, engine)
                    sound.play("game_over")
                    state = "GAME_OVER"
                    break
                if wave_cleared:
                    profile = world.recorder.analyze_profile()
                    logger.log_wave_end(world, engine.generation, "cleared", profile)
                    replay_snapshot_cache = world.recorder.snapshot_list()
                    replay_obstacles_cache = list(world.obstacles)
                    next_wave_obstacles = generate_random_obstacles(rng)
                    engine.inject_live_champions([e.individual for e in world.enemies])
                    evo_done = 0
                    evo_total = HEADLESS_GENS_PER_WAVE
                    sound.play("wave_clear")
                    state = "EVOLVING"
                    break

            if len(world.recorder.frames) % 15 == 0:
                profile = world.recorder.analyze_profile()

        elif state == "EVOLVING":
            # Run 1 headless generation per frame so the UI stays smooth and animated
            if evo_done < evo_total and len(replay_snapshot_cache) >= 10:
                t0 = time.perf_counter()
                avg_fit, best_eval = engine.step_generation(
                    lambda ind: evaluate_individual_headless(
                        ind,
                        replay_snapshot_cache,
                        rng,
                        replay_obstacles_cache,
                        next_wave_obstacles,
                    )
                )
                eval_ms = (time.perf_counter() - t0) * 1000.0
                logger.log_evolution_generation(
                    wave_after=world.wave,
                    engine=engine,
                    best_evaluated=best_eval,
                    avg_fitness=avg_fit,
                    eval_ms=eval_ms,
                    replay_frames_count=len(replay_snapshot_cache),
                )
                evo_done += 1
            else:
                if len(replay_snapshot_cache) >= 10:
                    engine.evaluate_population(
                        lambda ind: evaluate_individual_headless(
                            ind,
                            replay_snapshot_cache,
                            rng,
                            replay_obstacles_cache,
                            next_wave_obstacles,
                        )
                    )
                sound.play("evo_done")
                state = "WAVE_READY"

        elif state == "WAVE_READY":
            if click_start_wave:
                next_wave = world.wave + 1
                squad = engine.pick_wave_squad(wave_enemy_count(next_wave))
                world.spawn_wave(squad, wave_number=next_wave, obstacles=next_wave_obstacles)
                logger.log_wave_start(next_wave, engine.generation, world.enemies, world.obstacles)
                countdown_timer = COUNTDOWN_SECONDS
                last_countdown_int = 4
                dash_buffer = 0.0
                reload_buffer = 0.0
                state = "COUNTDOWN"

        renderer.render(
            world=world,
            engine=engine,
            profile=profile,
            state=state,
            evo_progress=(evo_done, evo_total),
            toast_msg=toast_msg,
            paused=paused,
            muted=sound.muted,
            countdown_value=countdown_timer,
        )

    if state == "PLAYING" and world.wave_elapsed > 0.5:
        profile = world.recorder.analyze_profile()
        logger.log_wave_end(world, engine.generation, "aborted", profile)
    if state != "GAME_OVER":
        logger.log_session_end("quit", world, engine)
    logger.close()
    pygame.quit()
    sys.exit(0)
