"""Dark + Neon rendering for the arena, evolutionary sprites, glow, and Genetic Lab panel."""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import random
from typing import Deque, List, Optional, Tuple

import pygame

from .assets import SpriteBank, classify_enemy_chassis
from .config import (
    ARENA_HEIGHT,
    ARENA_OFFSET_Y,
    ARENA_WIDTH,
    ENEMY_RADIUS,
    ENEMY_RELOAD_TIME,
    PANEL_WIDTH,
    PLAYER_DASH_COOLDOWN,
    PLAYER_RADIUS,
    PLAYER_RELOAD_TIME,
    TOP_BAR_HEIGHT,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from .gp import GPEvolutionEngine, Individual
from .simulation import ArenaWorld, EnemyState, PlayerProfile
from .themes import RENDER_STYLES, THEMES, NeonTheme, RGB


class GameRenderer:
    """Renders the cyber-neon arena, sprites/vectors, and side panel onto a scalable virtual canvas."""

    def __init__(self, display_surface: pygame.Surface, assets_dir: Optional[Path] = None) -> None:
        self.display_surface = display_surface
        self.screen = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.viewport_rect = pygame.Rect(0, 0, WINDOW_WIDTH, WINDOW_HEIGHT)
        self.pause_button_rect = pygame.Rect(ARENA_WIDTH - 104, 14, 92, 32)
        self.resume_button_rect = pygame.Rect(0, 0, 0, 0)
        self.theme_button_rect = pygame.Rect(0, 0, 0, 0)
        self.style_button_rect = pygame.Rect(0, 0, 0, 0)
        self.scale = 1.0

        self.theme_index = 0
        self.style_index = 0  # 0 = NEON SPRITES, 1 = VECTOR GLOW
        self.anim_time = 0.0
        self._dash_trail: Deque[Tuple[float, float, float, float]] = deque(maxlen=8)

        base_assets = assets_dir if assets_dir is not None else Path(__file__).resolve().parents[1] / "assets"
        self.sprites = SpriteBank(base_assets)

        self.font_title = pygame.font.SysFont("dejavusans", 18, bold=True)
        self.font_sub = pygame.font.SysFont("dejavusans", 14, bold=True)
        self.font_ui = pygame.font.SysFont("dejavusans", 13)
        self.font_small = pygame.font.SysFont("dejavusans", 11)
        self.font_mono = pygame.font.SysFont("dejavusansmono", 12)
        self.font_big = pygame.font.SysFont("dejavusans", 32, bold=True)
        self.font_countdown = pygame.font.SysFont("dejavusans", 68, bold=True)
        self._rng = random.Random(42)
        self._update_viewport()

    @property
    def theme(self) -> NeonTheme:
        return THEMES[self.theme_index]

    @property
    def render_style(self) -> str:
        return RENDER_STYLES[self.style_index]

    def cycle_theme(self) -> NeonTheme:
        self.theme_index = (self.theme_index + 1) % len(THEMES)
        return self.theme

    def cycle_style(self) -> str:
        self.style_index = (self.style_index + 1) % len(RENDER_STYLES)
        return self.render_style

    def set_display(self, display_surface: pygame.Surface) -> None:
        self.display_surface = display_surface
        self._update_viewport()

    def _update_viewport(self) -> None:
        dw, dh = self.display_surface.get_size()
        scale = min(dw / WINDOW_WIDTH, dh / WINDOW_HEIGHT)
        self.scale = max(0.2, scale)
        vw = max(1, int(round(WINDOW_WIDTH * self.scale)))
        vh = max(1, int(round(WINDOW_HEIGHT * self.scale)))
        vx = (dw - vw) // 2
        vy = (dh - vh) // 2
        self.viewport_rect = pygame.Rect(vx, vy, vw, vh)

    def screen_to_virtual(self, mx: float, my: float) -> Tuple[float, float]:
        """Converts real window mouse coordinates into logical 1280x720 space."""
        vx = (mx - self.viewport_rect.left) / self.scale
        vy = (my - self.viewport_rect.top) / self.scale
        return vx, vy

    def virtual_to_arena(self, vx: float, vy: float) -> Tuple[float, float]:
        """Converts virtual canvas coordinates into internal arena coordinates."""
        return vx, vy - ARENA_OFFSET_Y

    def _blit_glow(self, cx: int, cy: int, color: RGB, radius: int, intensity: float = 0.55) -> None:
        glow = self.sprites.get_glow(color, radius, intensity)
        self.screen.blit(glow, (cx - radius, cy - radius), special_flags=pygame.BLEND_ADD)

    def render(
        self,
        world: ArenaWorld,
        engine: GPEvolutionEngine,
        profile: PlayerProfile,
        state: str,
        evo_progress: Tuple[int, int] = (0, 0),
        toast_msg: str = "",
        paused: bool = False,
        muted: bool = False,
        countdown_value: float = 0.0,
    ) -> None:
        self.anim_time += 1.0 / 60.0
        t = self.theme
        self.screen.fill(t.bg)

        # Update player dash afterimage trail
        if state == "PLAYING" and not paused and world.player.dash_timer > 0.0:
            ang = math.atan2(world.player.aim_y, world.player.aim_x)
            self._dash_trail.append((world.player.x, world.player.y, ang, 1.0))
        new_trail: Deque[Tuple[float, float, float, float]] = deque(maxlen=8)
        for tx, ty, tang, life in self._dash_trail:
            nl = life - 0.09
            if nl > 0.05:
                new_trail.append((tx, ty, tang, nl))
        self._dash_trail = new_trail

        # Subtle arena screen shake offset
        ox, oy = 0, 0
        if world.screen_shake > 0.2:
            amp = int(world.screen_shake)
            ox = self._rng.randint(-amp, amp)
            oy = self._rng.randint(-amp, amp)

        self._draw_top_bar(world, paused=paused, show_pause_btn=(state == "PLAYING"))
        self._draw_arena(world, ox, oy)
        inspected = world.get_inspected_enemy()
        champion = engine.best_individual()

        self._draw_panel(world, engine, profile, inspected, champion, state, muted=muted)

        if state == "COUNTDOWN":
            self._draw_countdown_overlay(world.wave, countdown_value)
        elif state == "EVOLVING":
            self._draw_evolving_overlay(evo_progress, engine, profile)
        elif state == "WAVE_READY":
            self._draw_wave_ready_overlay(world.wave + 1, engine, profile)
        elif state == "GAME_OVER":
            self._draw_game_over_overlay(world, engine)
        elif paused:
            self._draw_pause_overlay()

        if toast_msg:
            self._draw_toast(toast_msg)

        # Present proportionally scaled virtual surface on the real display
        dw, dh = self.display_surface.get_size()
        if dw == WINDOW_WIDTH and dh == WINDOW_HEIGHT:
            self.display_surface.blit(self.screen, (0, 0))
        else:
            self.display_surface.fill(t.bg)
            scaled = pygame.transform.smoothscale(self.screen, self.viewport_rect.size)
            self.display_surface.blit(scaled, self.viewport_rect.topleft)

        pygame.display.flip()

    def _draw_arena(self, world: ArenaWorld, ox: int, oy: int) -> None:
        t = self.theme
        arena_rect = pygame.Rect(0, ARENA_OFFSET_Y, ARENA_WIDTH, ARENA_HEIGHT)
        self.screen.set_clip(arena_rect)

        floor = self.sprites.get_arena_floor(t)
        self.screen.blit(floor, (0, ARENA_OFFSET_Y))

        base_oy = ARENA_OFFSET_Y + oy
        use_sprites = self.render_style == "NEON SPRITES" and self.sprites.has_sprites

        self._draw_obstacles(world, ox, base_oy, use_sprites)

        # Neon particles with additive glow
        for pt in world.particles:
            alpha = max(0.0, pt.life / max(0.01, pt.max_life))
            col = tuple(int(c * alpha) for c in pt.color)
            px, py = int(pt.x + ox), int(pt.y + base_oy)
            if alpha > 0.35:
                self._blit_glow(px, py, pt.color, max(6, int(pt.radius * 3.2)), intensity=0.45 * alpha)
            pygame.draw.circle(self.screen, col, (px, py), max(1, int(pt.radius * alpha)))

        # Neon projectiles with additive bloom and white core
        for b in world.bullets:
            col = t.player_bullet if b.from_player else t.enemy_bullet
            px, py = int(b.x + ox), int(b.y + base_oy)
            tail_x = int(b.x - b.vx * 0.032 + ox)
            tail_y = int(b.y - b.vy * 0.032 + base_oy)
            self._blit_glow(px, py, col, int(b.radius * 3.2), intensity=0.65)
            pygame.draw.line(self.screen, col, (px, py), (tail_x, tail_y), 3)
            pygame.draw.circle(self.screen, col, (px, py), int(b.radius))
            pygame.draw.circle(self.screen, (255, 255, 255), (px, py), max(2, int(b.radius * 0.55)))

        inspected = world.get_inspected_enemy()
        for e in world.enemies:
            if not e.alive:
                continue
            self._draw_enemy(
                e,
                ox,
                base_oy,
                is_selected=(inspected is not None and e.uid == inspected.uid),
                use_sprites=use_sprites,
            )

        self._draw_player(world, ox, base_oy, use_sprites)

        self.screen.set_clip(None)
        pygame.draw.rect(self.screen, t.border, arena_rect, 2)
        pygame.draw.rect(self.screen, t.accent, arena_rect.inflate(-2, -2), 1)

    def _draw_obstacles(self, world: ArenaWorld, ox: int, base_oy: int, use_sprites: bool) -> None:
        t = self.theme
        pulse = 0.78 + 0.22 * math.sin(self.anim_time * 2.6)
        glow_edge = tuple(min(255, int(c * pulse)) for c in t.obstacle_edge)

        for obs in world.obstacles:
            rect = pygame.Rect(int(obs.x + ox), int(obs.y + base_oy), int(obs.w), int(obs.h))
            pygame.draw.rect(self.screen, (0, 0, 0), rect.move(5, 6), border_radius=6)

            if use_sprites:
                spr = self.sprites.get_obstacle_sprite(rect.width, rect.height, t.obstacle_edge)
                if spr is not None:
                    pygame.draw.rect(self.screen, t.obstacle_fill, rect, border_radius=5)
                    self.screen.blit(spr, rect.topleft)
                    pygame.draw.rect(self.screen, glow_edge, rect, 1, border_radius=5)
                    continue

            # VECTOR GLOW mode
            pygame.draw.rect(self.screen, t.obstacle_fill, rect, border_radius=6)
            inner = rect.inflate(-10, -10)
            if inner.width > 6 and inner.height > 6:
                pygame.draw.rect(self.screen, t.bg, inner, border_radius=4)
                pygame.draw.line(self.screen, t.grid_node, inner.topleft, inner.bottomright, 1)
                pygame.draw.line(self.screen, t.grid_node, inner.topright, inner.bottomleft, 1)
            pygame.draw.rect(self.screen, t.border, rect.inflate(2, 2), 2, border_radius=7)
            pygame.draw.rect(self.screen, glow_edge, rect, 2, border_radius=6)

    def _draw_player(self, world: ArenaWorld, ox: int, base_oy: int, use_sprites: bool) -> None:
        t = self.theme
        p = world.player
        cx, cy = int(p.x + ox), int(p.y + base_oy)
        ang = math.atan2(p.aim_y, p.aim_x)

        for tx, ty, tang, life in self._dash_trail:
            gx, gy = int(tx + ox), int(ty + base_oy)
            self._blit_glow(gx, gy, t.player_dash, int(PLAYER_RADIUS * 1.6), intensity=0.35 * life)

        halo_col = t.danger if p.hit_flash > 0.0 else (t.player_dash if p.dash_timer > 0.0 else t.player_tint)
        self._blit_glow(cx, cy, halo_col, int(PLAYER_RADIUS * 2.8), intensity=0.85 if p.dash_timer > 0 else 0.72)

        ring_r = PLAYER_RADIUS + (10 if p.dash_timer > 0.0 else 6)
        pygame.draw.circle(self.screen, halo_col, (cx, cy), ring_r, 2)
        if p.dash_timer > 0.0:
            pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), ring_r + 3, 1)

        if abs(p.vx) + abs(p.vy) > 15.0 or p.dash_timer > 0.0:
            bx = int(cx - math.cos(ang) * (PLAYER_RADIUS + 6))
            by = int(cy - math.sin(ang) * (PLAYER_RADIUS + 6))
            self._blit_glow(bx, by, (220, 252, 255), 14, intensity=0.8)

        drawn_sprite = False
        if use_sprites:
            spr = self.sprites.get_player_sprite(t.danger if p.hit_flash > 0.0 else t.player_tint)
            if spr is not None:
                rot = pygame.transform.rotozoom(spr, -math.degrees(ang), 1.0)
                rect = rot.get_rect(center=(cx, cy))
                self.screen.blit(rot, rect.topleft)
                drawn_sprite = True

        if not drawn_sprite:
            tip = (cx + math.cos(ang) * (PLAYER_RADIUS + 7), cy + math.sin(ang) * (PLAYER_RADIUS + 7))
            left = (cx + math.cos(ang + 2.38) * (PLAYER_RADIUS + 2), cy + math.sin(ang + 2.38) * (PLAYER_RADIUS + 2))
            rear = (cx - math.cos(ang) * (PLAYER_RADIUS * 0.45), cy - math.sin(ang) * (PLAYER_RADIUS * 0.45))
            right = (cx + math.cos(ang - 2.38) * (PLAYER_RADIUS + 2), cy + math.sin(ang - 2.38) * (PLAYER_RADIUS + 2))
            poly = [tip, left, rear, right]
            pygame.draw.polygon(self.screen, (6, 8, 12), poly)
            pygame.draw.polygon(self.screen, halo_col, poly, 3)
            pygame.draw.polygon(self.screen, (240, 252, 255), poly, 1)

        pygame.draw.circle(self.screen, (245, 255, 255), (cx, cy), 3)
        lx0 = int(cx + math.cos(ang) * (PLAYER_RADIUS + 8))
        ly0 = int(cy + math.sin(ang) * (PLAYER_RADIUS + 8))
        lx1 = int(cx + math.cos(ang) * (PLAYER_RADIUS + 34))
        ly1 = int(cy + math.sin(ang) * (PLAYER_RADIUS + 34))
        pygame.draw.line(self.screen, (220, 252, 255), (lx0, ly0), (lx1, ly1), 2)

        if p.reload_timer > 0.0:
            rw, rh = 40, 5
            rx, ry = cx - rw // 2, cy + PLAYER_RADIUS + 11
            prog = 1.0 - min(1.0, p.reload_timer / max(0.01, PLAYER_RELOAD_TIME))
            pygame.draw.rect(self.screen, (18, 22, 32), (rx, ry, rw, rh), border_radius=2)
            pygame.draw.rect(self.screen, t.warn, (rx, ry, int(rw * prog), rh), border_radius=2)

    def _draw_enemy(
        self,
        e: EnemyState,
        ox: int,
        base_oy: int,
        is_selected: bool,
        use_sprites: bool,
    ) -> None:
        t = self.theme
        cx, cy = int(e.x + ox), int(e.y + base_oy)
        base_col = (255, 255, 255) if e.hit_flash > 0.0 else e.individual.species_color
        chassis = classify_enemy_chassis(e.individual)
        ang = math.atan2(e.facing_y, e.facing_x)

        self._blit_glow(cx, cy, base_col, int(ENEMY_RADIUS * 2.3), intensity=0.58)

        if is_selected:
            rad = ENEMY_RADIUS + 9 + int(2.0 * math.sin(self.anim_time * 6.0))
            pygame.draw.circle(self.screen, t.good, (cx, cy), rad, 2)

        drawn_sprite = False
        if use_sprites:
            spr = self.sprites.get_enemy_sprite(chassis, base_col)
            if spr is not None:
                rot = pygame.transform.rotozoom(spr, -math.degrees(ang), 1.0)
                rect = rot.get_rect(center=(cx, cy))
                self.screen.blit(rot, rect.topleft)
                drawn_sprite = True

        if not drawn_sprite:
            if chassis == "rusher":
                pts = [
                    (cx + math.cos(ang + 0.35) * (ENEMY_RADIUS + 4), cy + math.sin(ang + 0.35) * (ENEMY_RADIUS + 4)),
                    (cx + math.cos(ang + 2.25) * ENEMY_RADIUS, cy + math.sin(ang + 2.25) * ENEMY_RADIUS),
                    (cx - math.cos(ang) * (ENEMY_RADIUS * 0.55), cy - math.sin(ang) * (ENEMY_RADIUS * 0.55)),
                    (cx + math.cos(ang - 2.25) * ENEMY_RADIUS, cy + math.sin(ang - 2.25) * ENEMY_RADIUS),
                    (cx + math.cos(ang - 0.35) * (ENEMY_RADIUS + 4), cy + math.sin(ang - 0.35) * (ENEMY_RADIUS + 4)),
                    (cx + math.cos(ang) * (ENEMY_RADIUS * 0.45), cy + math.sin(ang) * (ENEMY_RADIUS * 0.45)),
                ]
            elif chassis == "striker":
                pts = [
                    (cx + math.cos(ang) * (ENEMY_RADIUS + 6), cy + math.sin(ang) * (ENEMY_RADIUS + 6)),
                    (cx + math.cos(ang + 1.9) * (ENEMY_RADIUS + 2), cy + math.sin(ang + 1.9) * (ENEMY_RADIUS + 2)),
                    (cx - math.cos(ang) * (ENEMY_RADIUS * 0.7), cy - math.sin(ang) * (ENEMY_RADIUS * 0.7)),
                    (cx + math.cos(ang - 1.9) * (ENEMY_RADIUS + 2), cy + math.sin(ang - 1.9) * (ENEMY_RADIUS + 2)),
                ]
            else:
                pts = [
                    (
                        cx + math.cos(ang + k * (math.tau / 6.0)) * (ENEMY_RADIUS + (3 if k == 0 else 0)),
                        cy + math.sin(ang + k * (math.tau / 6.0)) * (ENEMY_RADIUS + (3 if k == 0 else 0)),
                    )
                    for k in range(6)
                ]
            pygame.draw.polygon(self.screen, (6, 8, 12), pts)
            pygame.draw.polygon(self.screen, base_col, pts, 3)
            pygame.draw.polygon(self.screen, (245, 248, 255), pts, 1)

        bw = 36
        bh = 4
        bx = cx - bw // 2
        by = cy - ENEMY_RADIUS - 18
        pct = max(0.0, e.hp / max(1.0, e.max_hp))
        pygame.draw.rect(self.screen, (20, 24, 34), (bx, by, bw, bh))
        pygame.draw.rect(self.screen, t.good if pct > 0.45 else t.danger, (bx, by, int(bw * pct), bh))

        ay = by + 6
        if e.reload_timer > 0.0:
            rprog = 1.0 - min(1.0, e.reload_timer / max(0.01, ENEMY_RELOAD_TIME))
            pygame.draw.rect(self.screen, (20, 24, 34), (bx, ay, bw, 3))
            pygame.draw.rect(self.screen, t.accent, (bx, ay, int(bw * rprog), 3))
        else:
            pips = max(1, e.max_ammo)
            gap = 2
            pip_w = max(4, (bw - gap * (pips - 1)) // pips)
            for k in range(pips):
                px_pip = bx + k * (pip_w + gap)
                pip_col = t.warn if k < e.ammo else (34, 40, 54)
                pygame.draw.rect(self.screen, pip_col, (px_pip, ay, pip_w, 3))

        tag = self.font_small.render(f"#{e.individual.genome_id}", True, t.text_dim)
        self.screen.blit(tag, (cx - tag.get_width() // 2, cy + ENEMY_RADIUS + 6))

    def _draw_top_bar(
        self,
        world: ArenaWorld,
        paused: bool = False,
        show_pause_btn: bool = True,
    ) -> None:
        """Top HUD bar above the arena: HP, Dash, Ammo, Score, Wave, and Pause button."""
        t = self.theme
        p = world.player
        bar_rect = pygame.Rect(0, 0, ARENA_WIDTH, TOP_BAR_HEIGHT)
        pygame.draw.rect(self.screen, t.panel_bg, bar_rect)
        pygame.draw.line(self.screen, t.border, (0, TOP_BAR_HEIGHT - 1), (ARENA_WIDTH, TOP_BAR_HEIGHT - 1), 2)
        pygame.draw.line(self.screen, t.border, (ARENA_WIDTH - 1, 0), (ARENA_WIDTH - 1, TOP_BAR_HEIGHT), 2)

        # Block 1: HP + Dash
        hp_pct = max(0.0, p.hp / max(1.0, p.max_hp))
        hp_txt = self.font_sub.render(f"HP {int(p.hp)}/{int(p.max_hp)}", True, t.text)
        self.screen.blit(hp_txt, (14, 10))
        pygame.draw.rect(self.screen, (22, 26, 38), (104, 13, 134, 12), border_radius=3)
        hp_col = t.good if hp_pct > 0.5 else (t.warn if hp_pct > 0.25 else t.danger)
        pygame.draw.rect(self.screen, hp_col, (104, 13, int(134 * hp_pct), 12), border_radius=3)

        dash_ready = 1.0 - min(1.0, p.dash_cd / PLAYER_DASH_COOLDOWN)
        dash_txt = self.font_small.render("DASH", True, t.text_dim)
        self.screen.blit(dash_txt, (14, 36))
        pygame.draw.rect(self.screen, (22, 26, 38), (60, 38, 178, 8), border_radius=3)
        pygame.draw.rect(
            self.screen,
            t.accent if dash_ready >= 0.99 else t.grid_node,
            (60, 38, int(178 * dash_ready), 8),
            border_radius=3,
        )

        pygame.draw.line(self.screen, t.grid, (254, 10), (254, TOP_BAR_HEIGHT - 10), 1)

        # Block 2: Ammo / Reload + Score
        ammo_lbl = self.font_small.render("AMMO", True, t.text_dim)
        self.screen.blit(ammo_lbl, (268, 12))
        if p.reload_timer > 0.0:
            rprog = 1.0 - min(1.0, p.reload_timer / max(0.01, PLAYER_RELOAD_TIME))
            pygame.draw.rect(self.screen, (22, 26, 38), (316, 13, 112, 11), border_radius=3)
            pygame.draw.rect(self.screen, t.warn, (316, 13, int(112 * rprog), 11), border_radius=3)
            rtxt = self.font_small.render("RELOAD...", True, t.warn)
            self.screen.blit(rtxt, (434, 12))
        else:
            for k in range(p.max_ammo):
                rx = 316 + k * 14
                col = t.warn if k < p.ammo else (28, 34, 48)
                pygame.draw.rect(self.screen, col, (rx, 12, 10, 13), border_radius=2)
            atxt = self.font_small.render(f"{p.ammo}/{p.max_ammo}", True, t.text if p.ammo > 2 else t.danger)
            self.screen.blit(atxt, (434, 12))

        sc = self.font_small.render(f"SCORE: {world.score}", True, t.warn)
        self.screen.blit(sc, (268, 35))

        alive_count = sum(1 for e in world.enemies if e.alive)
        wave_surf = self.font_sub.render(f"WAVE {world.wave}  |  FOES: {alive_count}", True, t.text)
        self.screen.blit(wave_surf, (520, 21))

        # Block 3: Pause button
        btn_w, btn_h = 98, 34
        self.pause_button_rect = pygame.Rect(ARENA_WIDTH - btn_w - 14, (TOP_BAR_HEIGHT - btn_h) // 2, btn_w, btn_h)
        if show_pause_btn:
            bg_col = t.card_bg
            border_col = t.warn if paused else t.accent
            pygame.draw.rect(self.screen, bg_col, self.pause_button_rect, border_radius=6)
            pygame.draw.rect(self.screen, border_col, self.pause_button_rect, 1, border_radius=6)
            lbl = "RESUME" if paused else "PAUSE"
            ptxt = self.font_small.render(lbl, True, border_col)
            self.screen.blit(
                ptxt,
                (
                    self.pause_button_rect.centerx - ptxt.get_width() // 2,
                    self.pause_button_rect.centery - ptxt.get_height() // 2,
                ),
            )

    def _draw_panel(
        self,
        world: ArenaWorld,
        engine: GPEvolutionEngine,
        profile: PlayerProfile,
        inspected: Optional[EnemyState],
        champion: Individual,
        state: str,
        muted: bool = False,
    ) -> None:
        t = self.theme
        px = ARENA_WIDTH
        panel_rect = pygame.Rect(px, 0, PANEL_WIDTH, WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, t.panel_bg, panel_rect)

        x = px + 16
        w = PANEL_WIDTH - 32
        y = 10

        # Header + audio indicator
        title = self.font_title.render("GENETIC LAB (GP)", True, t.accent)
        self.screen.blit(title, (x, y))
        audio_lbl = self.font_small.render("MUTED" if muted else "SFX ON", True, t.danger if muted else t.good)
        self.screen.blit(audio_lbl, (x + w - audio_lbl.get_width(), y + 4))
        y += 26

        # Clickable design options (Neon Theme + Sprite/Vector render style)
        btn_h = 24
        half_w = (w - 8) // 2
        self.theme_button_rect = pygame.Rect(x, y, half_w, btn_h)
        self.style_button_rect = pygame.Rect(x + half_w + 8, y, w - half_w - 8, btn_h)

        pygame.draw.rect(self.screen, t.card_bg, self.theme_button_rect, border_radius=5)
        pygame.draw.rect(self.screen, t.accent, self.theme_button_rect, 1, border_radius=5)
        t_lbl = self.font_small.render(f"[T] THEME: {t.name}", True, t.accent)
        self.screen.blit(
            t_lbl,
            (
                self.theme_button_rect.centerx - t_lbl.get_width() // 2,
                self.theme_button_rect.centery - t_lbl.get_height() // 2,
            ),
        )

        pygame.draw.rect(self.screen, t.card_bg, self.style_button_rect, border_radius=5)
        pygame.draw.rect(self.screen, t.accent_alt, self.style_button_rect, 1, border_radius=5)
        s_lbl = self.font_small.render(f"[V] {self.render_style}", True, t.accent_alt)
        self.screen.blit(
            s_lbl,
            (
                self.style_button_rect.centerx - s_lbl.get_width() // 2,
                self.style_button_rect.centery - s_lbl.get_height() // 2,
            ),
        )
        y += btn_h + 10

        # Card 1: Evolution statistics + Fitness chart
        card1_h = 132
        pygame.draw.rect(self.screen, t.card_bg, (x, y, w, card1_h), border_radius=8)
        pygame.draw.rect(self.screen, t.border, (x, y, w, card1_h), 1, border_radius=8)

        gen_txt = self.font_sub.render(
            f"Generation: {engine.generation}   |   Pop: {engine.pop_size}   |   Kills: {world.kills}",
            True,
            t.text,
        )
        self.screen.blit(gen_txt, (x + 12, y + 8))

        best_fit = engine.fitness_history[-1][1] if engine.fitness_history else 0.0
        avg_fit = engine.fitness_history[-1][0] if engine.fitness_history else 0.0
        fit_txt = self.font_small.render(
            f"Best Fitness: {best_fit:.1f}   |   Avg: {avg_fit:.1f}",
            True,
            t.good,
        )
        self.screen.blit(fit_txt, (x + 12, y + 27))

        self._draw_fitness_chart(pygame.Rect(x + 12, y + 45, w - 24, 78), engine.fitness_history)
        y += card1_h + 10

        # Card 2: Detected Player Profile via Ghost Replay
        card2_h = 98
        pygame.draw.rect(self.screen, t.card_bg, (x, y, w, card2_h), border_radius=8)
        pygame.draw.rect(self.screen, t.border, (x, y, w, card2_h), 1, border_radius=8)

        hdr2 = self.font_sub.render(
            f"DETECTED STYLE (Replay: {profile.sample_seconds:.1f}s)",
            True,
            t.warn,
        )
        self.screen.blit(hdr2, (x + 12, y + 8))

        rows = [
            f"Movement: {profile.strafe_bias}",
            f"Range: {profile.range_style}",
            f"Offense: {profile.fire_rate}  |  {profile.dash_usage}",
        ]
        ry = y + 30
        for row in rows:
            s = self.font_ui.render(row, True, t.text)
            self.screen.blit(s, (x + 12, ry))
            ry += 21
        y += card2_h + 10

        # Card 3: Live GP Decision Tree
        footer_h = 46
        card3_h = WINDOW_HEIGHT - y - footer_h - 8
        pygame.draw.rect(self.screen, t.card_bg, (x, y, w, card3_h), border_radius=8)
        pygame.draw.rect(self.screen, t.border, (x, y, w, card3_h), 1, border_radius=8)

        show_live = inspected is not None and state in ("PLAYING", "COUNTDOWN")
        target_ind = inspected.individual if show_live and inspected is not None else champion
        active_ids = set(inspected.last_trace) if (state == "PLAYING" and inspected is not None) else None
        chassis_tag = classify_enemy_chassis(target_ind).upper()

        header_label = (
            f"TREE #{target_ind.genome_id} ({chassis_tag}, Gen {target_ind.generation})"
            if show_live
            else f"CHAMPION GEN {engine.generation} (#{target_ind.genome_id} {chassis_tag})"
        )
        pygame.draw.circle(self.screen, target_ind.species_color, (x + 18, y + 17), 6)
        hdr3 = self.font_sub.render(header_label, True, t.text)
        self.screen.blit(hdr3, (x + 30, y + 9))

        sub3 = self.font_small.render(
            f"Trait: {target_ind.trait_summary}  |  Nodes: {target_ind.tree.size()}  |  Fit: {target_ind.fitness:.1f}",
            True,
            t.text_dim,
        )
        self.screen.blit(sub3, (x + 12, y + 30))

        if show_live and inspected is not None:
            status_txt = (
                f"Executing: {inspected.last_action}"
                if state == "PLAYING"
                else "Waiting for wave start..."
            )
            act_s = self.font_small.render(status_txt, True, t.good if state == "PLAYING" else t.warn)
            self.screen.blit(act_s, (x + 12, y + 46))
            tree_y = y + 66
        else:
            tree_y = y + 50

        lines = target_ind.tree.format_lines(indent=0, active_ids=active_ids)
        max_lines = max(1, (y + card3_h - tree_y - 10) // 16)
        for idx, (line, is_active) in enumerate(lines[:max_lines]):
            prefix = "* " if is_active else "  "
            col = t.good if is_active else (t.text if "->" in line else t.text_dim)
            text = prefix + line
            if len(text) > 52:
                text = text[:51] + "..."
            surf = self.font_mono.render(text, True, col)
            self.screen.blit(surf, (x + 10, tree_y + idx * 16))

        if len(lines) > max_lines:
            more = self.font_small.render(f"... (+{len(lines) - max_lines} lines)", True, t.text_dim)
            self.screen.blit(more, (x + 12, y + card3_h - 17))

        # Controls footer
        fy = WINDOW_HEIGHT - footer_h + 2
        controls = [
            "WASD: Move | LMB: Shoot | RMB/R: Reload | Space/Shift: Dash",
            "Tab: Inspect | T: Theme | V: Style | F5: Save | M: Mute | F11: Full",
        ]
        for i, c in enumerate(controls):
            cs = self.font_small.render(c, True, t.text_dim)
            self.screen.blit(cs, (x + 2, fy + i * 17))

    def _draw_fitness_chart(self, rect: pygame.Rect, history: List[Tuple[float, float]]) -> None:
        t = self.theme
        pygame.draw.rect(self.screen, t.arena_bg, rect, border_radius=5)
        pygame.draw.rect(self.screen, t.grid, rect, 1, border_radius=5)

        if len(history) < 2:
            msg = self.font_small.render("Chart appears after 1st inter-wave evolution", True, t.text_dim)
            self.screen.blit(msg, (rect.centerx - msg.get_width() // 2, rect.centery - 7))
            return

        vals = [v for pair in history for v in pair]
        lo = min(vals)
        hi = max(vals)
        if hi - lo < 1.0:
            hi = lo + 1.0

        def to_pt(idx: int, val: float) -> Tuple[int, int]:
            tx = rect.left + 8 + int((rect.width - 16) * (idx / max(1, len(history) - 1)))
            norm_y = (val - lo) / (hi - lo)
            ty = rect.bottom - 8 - int((rect.height - 26) * norm_y)
            return tx, ty

        avg_pts = [to_pt(i, pair[0]) for i, pair in enumerate(history)]
        best_pts = [to_pt(i, pair[1]) for i, pair in enumerate(history)]

        pygame.draw.lines(self.screen, t.warn, False, avg_pts, 2)
        pygame.draw.lines(self.screen, t.good, False, best_pts, 2)

        l1 = self.font_small.render("Max", True, t.good)
        l2 = self.font_small.render("Avg", True, t.warn)
        self.screen.blit(l1, (rect.right - 64, rect.top + 4))
        self.screen.blit(l2, (rect.right - 32, rect.top + 4))

    def _draw_dimmed_arena_box(self, box_w: int, box_h: int) -> pygame.Rect:
        t = self.theme
        overlay = pygame.Surface((ARENA_WIDTH, ARENA_HEIGHT), pygame.SRCALPHA)
        overlay.fill((4, 5, 10, 185))
        self.screen.blit(overlay, (0, ARENA_OFFSET_Y))
        rect = pygame.Rect(
            (ARENA_WIDTH - box_w) // 2,
            ARENA_OFFSET_Y + (ARENA_HEIGHT - box_h) // 2,
            box_w,
            box_h,
        )
        pygame.draw.rect(self.screen, t.card_bg, rect, border_radius=12)
        pygame.draw.rect(self.screen, t.accent, rect, 2, border_radius=12)
        return rect

    def _draw_evolving_overlay(
        self,
        evo_progress: Tuple[int, int],
        engine: GPEvolutionEngine,
        profile: PlayerProfile,
    ) -> None:
        t = self.theme
        done, total = evo_progress
        rect = self._draw_dimmed_arena_box(540, 230)

        t1 = self.font_big.render("EVOLVING ENEMIES...", True, t.accent)
        self.screen.blit(t1, (rect.centerx - t1.get_width() // 2, rect.top + 26))

        t2 = self.font_ui.render(
            f"Simulating generations against your Ghost Replay ({profile.sample_seconds:.1f}s)",
            True,
            t.text,
        )
        self.screen.blit(t2, (rect.centerx - t2.get_width() // 2, rect.top + 74))

        pct = done / max(1, total)
        bar = pygame.Rect(rect.left + 44, rect.top + 114, rect.width - 88, 22)
        pygame.draw.rect(self.screen, t.arena_bg, bar, border_radius=6)
        pygame.draw.rect(self.screen, t.good, (bar.left, bar.top, int(bar.width * pct), bar.height), border_radius=6)
        pygame.draw.rect(self.screen, t.border, bar, 1, border_radius=6)

        t3 = self.font_sub.render(
            f"Generation {engine.generation}  ({done}/{total})  |  Best Fitness: {engine.best_individual().fitness:.1f}",
            True,
            t.warn,
        )
        self.screen.blit(t3, (rect.centerx - t3.get_width() // 2, rect.top + 154))

        t4 = self.font_small.render(
            f"Target profile: {profile.strafe_bias} | {profile.range_style}",
            True,
            t.text_dim,
        )
        self.screen.blit(t4, (rect.centerx - t4.get_width() // 2, rect.top + 188))

    def _draw_wave_ready_overlay(
        self,
        next_wave: int,
        engine: GPEvolutionEngine,
        profile: PlayerProfile,
    ) -> None:
        t = self.theme
        rect = self._draw_dimmed_arena_box(560, 260)
        champ = engine.best_individual()

        t1 = self.font_big.render(f"GENERATION {engine.generation} READY!", True, t.good)
        self.screen.blit(t1, (rect.centerx - t1.get_width() // 2, rect.top + 24))

        lines = [
            f"Enemies studied your style: {profile.strafe_bias}",
            f"New dominant trait: {champ.trait_summary}",
            f"Ghost training stats: {champ.hits} hits | {champ.dodges} dodges",
            "Inspect the full decision tree on the right panel ->",
        ]
        ly = rect.top + 80
        for line in lines:
            s = self.font_ui.render(line, True, t.text)
            self.screen.blit(s, (rect.centerx - s.get_width() // 2, ly))
            ly += 27

        cta = self.font_title.render(f"Press SPACE or CLICK to start Wave {next_wave}", True, t.warn)
        self.screen.blit(cta, (rect.centerx - cta.get_width() // 2, rect.bottom - 52))

    def _draw_game_over_overlay(self, world: ArenaWorld, engine: GPEvolutionEngine) -> None:
        t = self.theme
        rect = self._draw_dimmed_arena_box(540, 250)
        t1 = self.font_big.render("EVOLUTION PREVAILED!", True, t.danger)
        self.screen.blit(t1, (rect.centerx - t1.get_width() // 2, rect.top + 26))

        stats = [
            f"Wave reached: {world.wave}   |   Enemy generation: {engine.generation}",
            f"Score: {world.score}   |   Kills: {world.kills}",
            "Press [C] for a rematch against the current generation",
            "Press [R] to restart from scratch (Generation 1)",
        ]
        ly = rect.top + 86
        for i, line in enumerate(stats):
            col = t.warn if i >= 2 else t.text
            s = self.font_ui.render(line, True, col)
            self.screen.blit(s, (rect.centerx - s.get_width() // 2, ly))
            ly += 30

    def _draw_countdown_overlay(self, wave_num: int, remaining: float) -> None:
        t = self.theme
        num = max(1, int(math.ceil(remaining)))
        cx = ARENA_WIDTH // 2
        cy = ARENA_OFFSET_Y + ARENA_HEIGHT // 2 - 96

        pill_w, pill_h = 286, 126
        pill = pygame.Surface((pill_w, pill_h), pygame.SRCALPHA)
        pill.fill((*t.card_bg, 215))
        rect = pygame.Rect(cx - pill_w // 2, cy - pill_h // 2, pill_w, pill_h)
        self.screen.blit(pill, rect.topleft)
        pygame.draw.rect(self.screen, t.accent, rect, 2, border_radius=12)

        hdr = self.font_sub.render(f"WAVE {wave_num} — GET READY", True, t.warn)
        self.screen.blit(hdr, (rect.centerx - hdr.get_width() // 2, rect.top + 12))

        big = self.font_countdown.render(str(num), True, t.accent)
        self.screen.blit(big, (rect.centerx - big.get_width() // 2, rect.top + 34))

        sub = self.font_small.render("Enemies on borders | Tab: inspect", True, t.text_dim)
        self.screen.blit(sub, (rect.centerx - sub.get_width() // 2, rect.bottom - 20))

    def _draw_pause_overlay(self) -> None:
        t = self.theme
        rect = self._draw_dimmed_arena_box(360, 162)
        t1 = self.font_big.render("PAUSED", True, t.accent)
        self.screen.blit(t1, (rect.centerx - t1.get_width() // 2, rect.top + 22))
        t2 = self.font_ui.render("Press P or click below to resume", True, t.text_dim)
        self.screen.blit(t2, (rect.centerx - t2.get_width() // 2, rect.top + 68))

        btn_w, btn_h = 160, 36
        self.resume_button_rect = pygame.Rect(rect.centerx - btn_w // 2, rect.top + 104, btn_w, btn_h)
        pygame.draw.rect(self.screen, t.arena_bg, self.resume_button_rect, border_radius=8)
        pygame.draw.rect(self.screen, t.good, self.resume_button_rect, 2, border_radius=8)
        bt = self.font_sub.render("RESUME", True, t.good)
        self.screen.blit(
            bt,
            (
                self.resume_button_rect.centerx - bt.get_width() // 2,
                self.resume_button_rect.centery - bt.get_height() // 2,
            ),
        )

    def _draw_toast(self, message: str) -> None:
        t = self.theme
        surf = self.font_small.render(message, True, t.good)
        bw = min(PANEL_WIDTH - 32, surf.get_width() + 20)
        bx = ARENA_WIDTH + (PANEL_WIDTH - bw) // 2
        by = WINDOW_HEIGHT - 74
        pygame.draw.rect(self.screen, t.card_bg, (bx, by, bw, 24), border_radius=6)
        pygame.draw.rect(self.screen, t.good, (bx, by, bw, 24), 1, border_radius=6)
        self.screen.blit(surf, (bx + (bw - surf.get_width()) // 2, by + 5))
