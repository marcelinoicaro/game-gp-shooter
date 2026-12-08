"""Live-switchable Dark + Neon color themes for Adaptive Arena."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

RGB = Tuple[int, int, int]


@dataclass(frozen=True)
class NeonTheme:
    """Defines a complete visual identity (deep dark base + neon accents)."""

    key: str
    name: str
    bg: RGB
    arena_bg: RGB
    panel_bg: RGB
    card_bg: RGB
    grid: RGB
    grid_node: RGB
    border: RGB
    accent: RGB
    accent_alt: RGB
    good: RGB
    warn: RGB
    danger: RGB
    player_tint: RGB
    player_dash: RGB
    player_bullet: RGB
    enemy_bullet: RGB
    obstacle_fill: RGB
    obstacle_edge: RGB
    floor_tint: RGB
    text: RGB
    text_dim: RGB


THEMES: Tuple[NeonTheme, ...] = (
    NeonTheme(
        key="cyber_cyan",
        name="CYBER CYAN",
        bg=(4, 5, 9),
        arena_bg=(5, 7, 12),
        panel_bg=(8, 10, 16),
        card_bg=(13, 17, 27),
        grid=(16, 26, 40),
        grid_node=(28, 72, 102),
        border=(36, 92, 128),
        accent=(0, 240, 255),
        accent_alt=(255, 48, 168),
        good=(50, 255, 164),
        warn=(255, 206, 56),
        danger=(255, 62, 102),
        player_tint=(0, 245, 255),
        player_dash=(195, 252, 255),
        player_bullet=(70, 248, 255),
        enemy_bullet=(255, 72, 132),
        obstacle_fill=(14, 18, 28),
        obstacle_edge=(0, 212, 255),
        floor_tint=(130, 185, 225),
        text=(232, 242, 255),
        text_dim=(124, 146, 176),
    ),
    NeonTheme(
        key="synthwave",
        name="SYNTHWAVE",
        bg=(6, 3, 11),
        arena_bg=(8, 4, 14),
        panel_bg=(11, 6, 18),
        card_bg=(18, 10, 30),
        grid=(32, 15, 48),
        grid_node=(96, 36, 128),
        border=(128, 44, 168),
        accent=(255, 46, 154),
        accent_alt=(176, 68, 255),
        good=(64, 245, 216),
        warn=(255, 194, 62),
        danger=(255, 58, 92),
        player_tint=(64, 245, 255),
        player_dash=(255, 175, 232),
        player_bullet=(86, 246, 255),
        enemy_bullet=(255, 64, 168),
        obstacle_fill=(18, 10, 28),
        obstacle_edge=(255, 52, 162),
        floor_tint=(190, 110, 225),
        text=(244, 234, 255),
        text_dim=(154, 128, 178),
    ),
    NeonTheme(
        key="toxic_matrix",
        name="TOXIC MATRIX",
        bg=(3, 7, 5),
        arena_bg=(4, 9, 6),
        panel_bg=(6, 12, 9),
        card_bg=(10, 20, 14),
        grid=(14, 34, 22),
        grid_node=(34, 106, 56),
        border=(42, 134, 72),
        accent=(57, 255, 106),
        accent_alt=(255, 188, 32),
        good=(96, 255, 148),
        warn=(255, 204, 48),
        danger=(255, 76, 76),
        player_tint=(72, 255, 122),
        player_dash=(210, 255, 222),
        player_bullet=(116, 255, 146),
        enemy_bullet=(255, 166, 42),
        obstacle_fill=(10, 20, 14),
        obstacle_edge=(64, 240, 112),
        floor_tint=(120, 215, 145),
        text=(226, 252, 234),
        text_dim=(116, 158, 128),
    ),
)

RENDER_STYLES: Tuple[str, ...] = ("NEON SPRITES", "VECTOR GLOW")
