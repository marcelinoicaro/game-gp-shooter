"""Sprite loading, transparency extraction, neon tinting, and additive glow effects."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pygame

from .config import ARENA_HEIGHT, ARENA_WIDTH, ENEMY_RADIUS, PLAYER_RADIUS
from .gp import Individual
from .themes import NeonTheme, RGB


def classify_enemy_chassis(individual: Individual) -> str:
    """Selects the enemy chassis sprite based on the archetype evolved in its GP tree."""
    actions: List[str] = []
    individual.tree.collect_actions(actions)
    rusher_score = sum(1 for a in actions if a in ("CHARGE", "ADVANCE"))
    striker_score = sum(
        1
        for a in actions
        if a in ("SHOOT_LEAD", "SHOOT_DIRECT", "AMBUSH_LEFT", "AMBUSH_RIGHT")
    )
    tactician_score = sum(
        1
        for a in actions
        if a in ("FLANK_LEFT", "FLANK_RIGHT", "DODGE_BULLET", "TAKE_COVER", "KEEP_RANGE", "RELOAD")
    )
    if rusher_score >= striker_score and rusher_score >= tactician_score and rusher_score > 0:
        return "rusher"
    if striker_score >= tactician_score and striker_score > 0:
        return "striker"
    return "tactician"


def make_neon_sprite_transparent(
    surf: pygame.Surface,
    target_size: Tuple[int, int],
    black_threshold: int = 34,
) -> pygame.Surface:
    """
    Resizes preserving aspect ratio, removes outer black background via border flood-fill
    (preserving the opaque inner dark hull), and softens outer neon glow edges.
    """
    w, h = surf.get_size()
    small = pygame.transform.smoothscale(surf.convert_alpha(), (min(256, w), min(256, h)))
    sw, sh = small.get_size()

    min_x, min_y, max_x, max_y = sw, sh, -1, -1
    for y in range(sh):
        for x in range(sw):
            r, g, b, _ = small.get_at((x, y))
            if max(r, g, b) > black_threshold:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y

    if max_x > min_x and max_y > min_y:
        pad = 6
        cx0 = max(0, min_x - pad)
        cy0 = max(0, min_y - pad)
        cx1 = min(sw, max_x + pad + 1)
        cy1 = min(sh, max_y + pad + 1)
        cropped = small.subsurface(pygame.Rect(cx0, cy0, cx1 - cx0, cy1 - cy0)).copy()
    else:
        cropped = small

    tw, th = target_size
    cw, ch = cropped.get_size()
    scale = min(tw / max(1, cw), th / max(1, ch))
    nw = max(4, int(round(cw * scale)))
    nh = max(4, int(round(ch * scale)))
    scaled = pygame.transform.smoothscale(cropped, (nw, nh))

    canvas = pygame.Surface((tw, th), pygame.SRCALPHA)
    canvas.fill((0, 0, 0, 0))
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas.blit(scaled, (ox, oy))

    # Border flood-fill removes only the external black background
    visited = bytearray(tw * th)
    queue: deque[Tuple[int, int]] = deque()
    for x in range(tw):
        queue.append((x, 0))
        queue.append((x, th - 1))
    for y in range(1, th - 1):
        queue.append((0, y))
        queue.append((tw - 1, y))

    while queue:
        x, y = queue.popleft()
        idx = y * tw + x
        if visited[idx]:
            continue
        visited[idx] = 1
        r, g, b, a = canvas.get_at((x, y))
        lum = max(r, g, b)
        if a == 0 or lum < black_threshold:
            canvas.set_at((x, y), (0, 0, 0, 0))
            if x > 0:
                queue.append((x - 1, y))
            if x + 1 < tw:
                queue.append((x + 1, y))
            if y > 0:
                queue.append((x, y - 1))
            if y + 1 < th:
                queue.append((x, y + 1))
        elif lum < black_threshold + 45:
            soft_a = int(255 * (lum - black_threshold) / 45.0)
            canvas.set_at((x, y), (r, g, b, max(0, min(255, soft_a))))

    return canvas


def boost_neon_contrast(surf: pygame.Surface, gamma: float = 0.48, floor_lum: int = 24) -> pygame.Surface:
    """
    Applies a gamma curve to lit pixels after downscaling to restore intense neon lines
    while keeping the inner matte-black hull intact.
    """
    w, h = surf.get_size()
    lut = [0] * 256
    for v in range(256):
        if v <= floor_lum:
            lut[v] = v
        else:
            norm_v = (v - floor_lum) / (255.0 - floor_lum)
            boosted = floor_lum + (255.0 - floor_lum) * (norm_v ** gamma)
            lut[v] = min(255, int(round(boosted)))

    out = surf.copy()
    for y in range(h):
        for x in range(w):
            r, g, b, a = out.get_at((x, y))
            if a == 0:
                continue
            if max(r, g, b) > floor_lum:
                out.set_at((x, y), (lut[r], lut[g], lut[b], min(255, int(a * 1.25))))
    return out


def tint_surface(base: pygame.Surface, color: RGB, brightness: float = 1.0) -> pygame.Surface:
    """Tints a monochrome neon sprite while preserving white-hot cores and high contrast."""
    w, h = base.get_size()
    out = pygame.Surface((w, h), pygame.SRCALPHA)
    cr, cg, cb = color
    for y in range(h):
        for x in range(w):
            r, g, b, a = base.get_at((x, y))
            if a == 0:
                continue
            lum = max(r, g, b) / 255.0
            if lum <= 0.10:
                out.set_at((x, y), (8, 10, 15, a))
            else:
                hot = max(0.0, (lum - 0.62) / 0.38) ** 1.3
                nr = min(255, int((cr * (1.0 - hot * 0.65) + 255 * hot * 0.65) * min(1.35, lum * 1.35 * brightness)))
                ng = min(255, int((cg * (1.0 - hot * 0.65) + 255 * hot * 0.65) * min(1.35, lum * 1.35 * brightness)))
                nb = min(255, int((cb * (1.0 - hot * 0.65) + 255 * hot * 0.65) * min(1.35, lum * 1.35 * brightness)))
                out.set_at((x, y), (nr, ng, nb, a))
    return out


def make_radial_glow(color: RGB, radius: int, intensity: float = 0.55) -> pygame.Surface:
    """
    Creates a smooth radial bloom halo over pure black (0, 0, 0) for BLEND_ADD.
    Since BLEND_ADD adds RGB directly, color is pre-multiplied by radial falloff.
    """
    size = max(6, radius * 2)
    surf = pygame.Surface((size, size))
    surf.fill((0, 0, 0))
    cx = radius
    steps = max(8, min(22, radius))
    for i in range(steps, 0, -1):
        frac = i / steps
        rad = max(1, int(radius * frac))
        weight = intensity * ((1.0 - frac) ** 2.2)
        col = (
            min(255, int(color[0] * weight)),
            min(255, int(color[1] * weight)),
            min(255, int(color[2] * weight)),
        )
        pygame.draw.circle(surf, col, (cx, cx), rad)
    return surf


class SpriteBank:
    """Loads and caches neon sprites, themed arena floors, and additive glow halos."""

    def __init__(self, assets_dir: Path) -> None:
        self.sprites_dir = assets_dir / "sprites"
        self.player_base: Optional[pygame.Surface] = None
        self.enemy_bases: Dict[str, pygame.Surface] = {}
        self.obstacle_base: Optional[pygame.Surface] = None
        self.floor_tile_raw: Optional[pygame.Surface] = None

        self._player_tinted_cache: Dict[RGB, pygame.Surface] = {}
        self._enemy_tinted_cache: Dict[Tuple[str, RGB], pygame.Surface] = {}
        self._obstacle_cache: Dict[Tuple[int, int, RGB], pygame.Surface] = {}
        self._floor_cache: Dict[str, pygame.Surface] = {}
        self._glow_cache: Dict[Tuple[RGB, int, int], pygame.Surface] = {}

        self._load_all()

    @property
    def has_sprites(self) -> bool:
        return self.player_base is not None or bool(self.enemy_bases)

    def _safe_load(self, filename: str) -> Optional[pygame.Surface]:
        path = self.sprites_dir / filename
        if not path.exists():
            return None
        try:
            return pygame.image.load(str(path))
        except pygame.error:
            return None

    def _load_all(self) -> None:
        p_raw = self._safe_load("player_ship.png")
        if p_raw is not None:
            p_sz = int(PLAYER_RADIUS * 3.55)
            p_clean = make_neon_sprite_transparent(p_raw, (p_sz, p_sz), black_threshold=28)
            self.player_base = boost_neon_contrast(p_clean, gamma=0.42, floor_lum=22)

        e_sz = int(ENEMY_RADIUS * 3.35)
        for key, fname in (
            ("striker", "enemy_striker.png"),
            ("rusher", "enemy_rusher.png"),
            ("tactician", "enemy_tactician.png"),
        ):
            raw = self._safe_load(fname)
            if raw is not None:
                e_clean = make_neon_sprite_transparent(raw, (e_sz, e_sz), black_threshold=28)
                self.enemy_bases[key] = boost_neon_contrast(e_clean, gamma=0.45, floor_lum=22)

        o_raw = self._safe_load("obstacle_block.png")
        if o_raw is not None:
            o_clean = make_neon_sprite_transparent(o_raw, (96, 96), black_threshold=24)
            self.obstacle_base = boost_neon_contrast(o_clean, gamma=0.72, floor_lum=26)

        f_raw = self._safe_load("arena_floor_tile.png")
        if f_raw is not None:
            self.floor_tile_raw = pygame.transform.smoothscale(f_raw.convert(), (164, 164))

    def get_player_sprite(self, tint: RGB) -> Optional[pygame.Surface]:
        if self.player_base is None:
            return None
        if tint not in self._player_tinted_cache:
            tinted = self.player_base.copy()
            mix = (
                min(255, int(tint[0] * 0.35 + 175)),
                min(255, int(tint[1] * 0.35 + 175)),
                min(255, int(tint[2] * 0.35 + 175)),
            )
            tinted.fill((*mix, 255), special_flags=pygame.BLEND_RGBA_MULT)
            self._player_tinted_cache[tint] = boost_neon_contrast(tinted, gamma=0.65, floor_lum=24)
        return self._player_tinted_cache[tint]

    def get_enemy_sprite(self, chassis: str, color: RGB) -> Optional[pygame.Surface]:
        base = self.enemy_bases.get(chassis) or next(iter(self.enemy_bases.values()), None)
        if base is None:
            return None
        qcol = (color[0] // 8 * 8, color[1] // 8 * 8, color[2] // 8 * 8)
        key = (chassis, qcol)
        if key not in self._enemy_tinted_cache:
            if len(self._enemy_tinted_cache) > 160:
                self._enemy_tinted_cache.clear()
            self._enemy_tinted_cache[key] = tint_surface(base, color, brightness=1.12)
        return self._enemy_tinted_cache[key]

    def get_obstacle_sprite(self, w: int, h: int, edge_color: RGB) -> Optional[pygame.Surface]:
        if self.obstacle_base is None:
            return None
        key = (w, h, edge_color)
        if key not in self._obstacle_cache:
            if len(self._obstacle_cache) > 64:
                self._obstacle_cache.clear()
            scaled = pygame.transform.smoothscale(self.obstacle_base, (max(8, w), max(8, h)))
            self._obstacle_cache[key] = tint_surface(scaled, edge_color, brightness=0.72)
        return self._obstacle_cache[key]

    def get_arena_floor(self, theme: NeonTheme) -> pygame.Surface:
        if theme.key in self._floor_cache:
            return self._floor_cache[theme.key]

        surf = pygame.Surface((ARENA_WIDTH, ARENA_HEIGHT))
        surf.fill(theme.arena_bg)

        if self.floor_tile_raw is not None:
            tile = self.floor_tile_raw.copy()
            tile.fill(theme.floor_tint, special_flags=pygame.BLEND_RGB_MULT)
            tile.set_alpha(95)
            tw, th = tile.get_size()
            for y in range(0, ARENA_HEIGHT, th):
                for x in range(0, ARENA_WIDTH, tw):
                    surf.blit(tile, (x, y))

        step = 52
        for x in range(0, ARENA_WIDTH, step):
            pygame.draw.line(surf, theme.grid, (x, 0), (x, ARENA_HEIGHT), 1)
        for y in range(0, ARENA_HEIGHT, step):
            pygame.draw.line(surf, theme.grid, (0, y), (ARENA_WIDTH, y), 1)
        for y in range(step, ARENA_HEIGHT, step):
            for x in range(step, ARENA_WIDTH, step):
                surf.set_at((x, y), theme.grid_node)
                if x + 1 < ARENA_WIDTH:
                    surf.set_at((x + 1, y), theme.grid_node)

        vignette = pygame.Surface((ARENA_WIDTH, ARENA_HEIGHT), pygame.SRCALPHA)
        for i in range(18):
            a = int((18 - i) * 3.5)
            pygame.draw.rect(vignette, (0, 0, 0, a), (i, i, ARENA_WIDTH - 2 * i, ARENA_HEIGHT - 2 * i), 1)
        surf.blit(vignette, (0, 0))

        self._floor_cache[theme.key] = surf
        return surf

    def get_glow(self, color: RGB, radius: int, intensity: float = 0.55) -> pygame.Surface:
        qcol = (color[0] // 16 * 16, color[1] // 16 * 16, color[2] // 16 * 16)
        qint = int(round(intensity * 20))
        key = (qcol, radius, qint)
        if key not in self._glow_cache:
            if len(self._glow_cache) > 120:
                self._glow_cache.clear()
            self._glow_cache[key] = make_radial_glow(color, radius, intensity)
        return self._glow_cache[key]
