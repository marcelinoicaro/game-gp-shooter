"""Decoupled combat physics, Ghost Replay recorder, and headless GP evaluation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import random
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from .config import (
    ARENA_HEIGHT,
    ARENA_WIDTH,
    ENEMY_BULLET_DAMAGE,
    ENEMY_BULLET_RADIUS,
    ENEMY_BULLET_SPEED,
    ENEMY_CHARGE_SPEED,
    ENEMY_CONTACT_COOLDOWN,
    ENEMY_CONTACT_DAMAGE,
    ENEMY_MAX_AMMO,
    ENEMY_MAX_HP,
    ENEMY_RADIUS,
    ENEMY_RELOAD_TIME,
    ENEMY_SHOOT_COOLDOWN,
    ENEMY_SPEED,
    GP_PARSIMONY_FREE_NODES,
    GP_PARSIMONY_PENALTY,
    MAX_REPLAY_FRAMES,
    OBSTACLES_MAX,
    OBSTACLES_MIN,
    PLAYER_BULLET_DAMAGE,
    PLAYER_BULLET_RADIUS,
    PLAYER_BULLET_SPEED,
    PLAYER_DASH_COOLDOWN,
    PLAYER_DASH_DURATION,
    PLAYER_DASH_SPEED,
    PLAYER_MAX_AMMO,
    PLAYER_MAX_HP,
    PLAYER_RADIUS,
    PLAYER_RELOAD_TIME,
    PLAYER_SHOOT_COOLDOWN,
    PLAYER_SPEED,
    SIM_DT,
)
from .gp import Individual


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def norm(dx: float, dy: float) -> Tuple[float, float, float]:
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return 0.0, 0.0, 0.0
    return dx / dist, dy / dist, dist


@dataclass
class Obstacle:
    """Solid rectangular cover obstacle (pillar or wall) inside the arena."""

    x: float
    y: float
    w: float
    h: float
    right: float = field(init=False)
    bottom: float = field(init=False)
    cx: float = field(init=False)
    cy: float = field(init=False)

    def __post_init__(self) -> None:
        self.right = self.x + self.w
        self.bottom = self.y + self.h
        self.cx = self.x + self.w * 0.5
        self.cy = self.y + self.h * 0.5

    def to_dict(self) -> dict:
        return {"x": round(self.x, 1), "y": round(self.y, 1), "w": round(self.w, 1), "h": round(self.h, 1)}


def resolve_circle_obstacles(
    x: float,
    y: float,
    radius: float,
    obstacles: Sequence[Obstacle],
) -> Tuple[float, float]:
    """Resolves circle-vs-AABB collisions with smooth wall sliding."""
    for obs in obstacles:
        qx = clamp(x, obs.x, obs.right)
        qy = clamp(y, obs.y, obs.bottom)
        dx = x - qx
        dy = y - qy
        dist_sq = dx * dx + dy * dy
        if dist_sq < radius * radius:
            if dist_sq > 1e-8:
                dist = math.sqrt(dist_sq)
                push = radius - dist
                x += (dx / dist) * push
                y += (dy / dist) * push
            else:
                dl = x - obs.x
                dr = obs.right - x
                dt = y - obs.y
                db = obs.bottom - y
                m = min(dl, dr, dt, db)
                if m == dl:
                    x = obs.x - radius
                elif m == dr:
                    x = obs.right + radius
                elif m == dt:
                    y = obs.y - radius
                else:
                    y = obs.bottom + radius
    return clamp(x, radius, ARENA_WIDTH - radius), clamp(y, radius, ARENA_HEIGHT - radius)


def bullet_hits_obstacle(
    x: float,
    y: float,
    radius: float,
    obstacles: Sequence[Obstacle],
) -> Optional[Obstacle]:
    for obs in obstacles:
        qx = clamp(x, obs.x, obs.right)
        qy = clamp(y, obs.y, obs.bottom)
        dx = x - qx
        dy = y - qy
        if dx * dx + dy * dy <= radius * radius:
            return obs
    return None


def segment_intersects_rect(x1: float, y1: float, x2: float, y2: float, obs: Obstacle) -> bool:
    """Fast AABB rejection + Liang-Barsky segment-vs-rectangle intersection test."""
    if (x1 < obs.x and x2 < obs.x) or (x1 > obs.right and x2 > obs.right):
        return False
    if (y1 < obs.y and y2 < obs.y) or (y1 > obs.bottom and y2 > obs.bottom):
        return False

    dx = x2 - x1
    dy = y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x1 - obs.x),
        (dx, obs.right - x1),
        (-dy, y1 - obs.y),
        (dy, obs.bottom - y1),
    ):
        if -1e-9 < p < 1e-9:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def has_line_of_sight(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    obstacles: Sequence[Obstacle],
) -> bool:
    for obs in obstacles:
        if segment_intersects_rect(x1, y1, x2, y2, obs):
            return False
    return True


def generate_random_obstacles(rng: random.Random, count: Optional[int] = None) -> List[Obstacle]:
    """Generates random tactical cover while keeping the center spawn and all 4 borders clear."""
    target_count = count if count is not None else rng.randint(OBSTACLES_MIN, OBSTACLES_MAX)
    obstacles: List[Obstacle] = []
    border_margin = 80.0
    center_x, center_y = ARENA_WIDTH * 0.5, ARENA_HEIGHT * 0.5
    center_clear_radius = 112.0
    min_gap = 78.0

    for _ in range(target_count):
        for _attempt in range(60):
            shape = rng.choice(("pillar", "horiz", "vert"))
            if shape == "pillar":
                w = float(rng.randint(52, 74))
                h = float(rng.randint(52, 74))
            elif shape == "horiz":
                w = float(rng.randint(88, 128))
                h = float(rng.randint(28, 42))
            else:
                w = float(rng.randint(28, 42))
                h = float(rng.randint(88, 128))

            x = rng.uniform(border_margin, ARENA_WIDTH - border_margin - w)
            y = rng.uniform(border_margin, ARENA_HEIGHT - border_margin - h)
            cand = Obstacle(x=x, y=y, w=w, h=h)

            qx = clamp(center_x, cand.x, cand.right)
            qy = clamp(center_y, cand.y, cand.bottom)
            if math.hypot(center_x - qx, center_y - qy) < center_clear_radius:
                continue

            overlap = False
            for other in obstacles:
                if (
                    cand.x - min_gap < other.right
                    and cand.right + min_gap > other.x
                    and cand.y - min_gap < other.bottom
                    and cand.bottom + min_gap > other.y
                ):
                    overlap = True
                    break
            if not overlap:
                obstacles.append(cand)
                break

    return obstacles


@dataclass
class PlayerSnapshot:
    """Single fixed-step player telemetry frame stored in the Ghost Replay buffer."""

    x: float
    y: float
    vx: float
    vy: float
    aim_x: float
    aim_y: float
    is_dashing: bool
    time_since_dash: float
    time_since_shot: float
    shot_fired: bool
    is_reloading: bool = False


@dataclass
class PlayerProfile:
    """Human-readable summary of the player's recent tactical habits."""

    strafe_bias: str = "Collecting data..."
    range_style: str = "-"
    fire_rate: str = "-"
    dash_usage: str = "-"
    sample_seconds: float = 0.0


class ReplayRecorder:
    """Maintains a sliding window of recent player actions for Ghost Replay evolution."""

    def __init__(self, max_frames: int = MAX_REPLAY_FRAMES) -> None:
        self.frames: Deque[PlayerSnapshot] = deque(maxlen=max_frames)
        self._right_strafe_score: float = 0.0
        self._left_strafe_score: float = 0.0
        self._dist_samples: Deque[float] = deque(maxlen=max_frames)

    def clear(self) -> None:
        self.frames.clear()
        self._right_strafe_score = 0.0
        self._left_strafe_score = 0.0
        self._dist_samples.clear()

    def record(
        self,
        player: "PlayerState",
        shot_fired: bool,
        nearest_enemy_pos: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.frames.append(
            PlayerSnapshot(
                x=player.x,
                y=player.y,
                vx=player.vx,
                vy=player.vy,
                aim_x=player.aim_x,
                aim_y=player.aim_y,
                is_dashing=player.dash_timer > 0.0,
                time_since_dash=player.time_since_dash,
                time_since_shot=player.time_since_shot,
                shot_fired=shot_fired,
                is_reloading=player.reload_timer > 0.0,
            )
        )
        if nearest_enemy_pos is not None:
            ex, ey = nearest_enemy_pos
            tx, ty, dist = norm(player.x - ex, player.y - ey)
            self._dist_samples.append(dist)
            if dist > 1.0:
                rx, ry = -ty, tx
                lat = (player.vx * rx + player.vy * ry) / PLAYER_SPEED
                if lat > 0.18:
                    self._right_strafe_score = self._right_strafe_score * 0.992 + lat
                elif lat < -0.18:
                    self._left_strafe_score = self._left_strafe_score * 0.992 + (-lat)

    def snapshot_list(self) -> List[PlayerSnapshot]:
        return list(self.frames)

    def analyze_profile(self) -> PlayerProfile:
        n = len(self.frames)
        if n < 15:
            return PlayerProfile()

        secs = n * SIM_DT
        total_lat = self._right_strafe_score + self._left_strafe_score
        if total_lat < 3.0:
            strafe_bias = "Direct / stationary"
        else:
            right_pct = int(round(100.0 * self._right_strafe_score / total_lat))
            if right_pct >= 60:
                strafe_bias = f"Leans Right ({right_pct}%)"
            elif right_pct <= 40:
                strafe_bias = f"Leans Left ({100 - right_pct}%)"
            else:
                strafe_bias = f"Alternating strafe ({right_pct}% R)"

        avg_dist = sum(self._dist_samples) / len(self._dist_samples) if self._dist_samples else 280.0
        if avg_dist < 185:
            range_style = f"Close range ({avg_dist:.0f}px)"
        elif avg_dist < 320:
            range_style = f"Mid range ({avg_dist:.0f}px)"
        else:
            range_style = f"Kiting / Long ({avg_dist:.0f}px)"

        shots = sum(1 for f in self.frames if f.shot_fired)
        sps = shots / max(0.5, secs)
        if sps >= 2.8:
            fire_rate = f"Heavy fire ({sps:.1f}/s)"
        elif sps >= 1.3:
            fire_rate = f"Medium cadence ({sps:.1f}/s)"
        else:
            fire_rate = f"Selective shots ({sps:.1f}/s)"

        dash_frames = sum(1 for f in self.frames if f.is_dashing)
        dash_ratio = dash_frames / n
        if dash_ratio > 0.11:
            dash_usage = "Heavy Dash use"
        elif dash_ratio > 0.04:
            dash_usage = "Moderate Dash"
        else:
            dash_usage = "Rarely Dashes"

        return PlayerProfile(
            strafe_bias=strafe_bias,
            range_style=range_style,
            fire_rate=fire_rate,
            dash_usage=dash_usage,
            sample_seconds=secs,
        )


@dataclass
class PlayerState:
    x: float = ARENA_WIDTH * 0.5
    y: float = ARENA_HEIGHT * 0.5
    vx: float = 0.0
    vy: float = 0.0
    aim_x: float = 1.0
    aim_y: float = 0.0
    hp: float = PLAYER_MAX_HP
    max_hp: float = PLAYER_MAX_HP
    ammo: int = PLAYER_MAX_AMMO
    max_ammo: int = PLAYER_MAX_AMMO
    reload_timer: float = 0.0
    dry_fire_cd: float = 0.0
    shoot_cd: float = 0.0
    dash_cd: float = 0.0
    dash_timer: float = 0.0
    dash_dir_x: float = 1.0
    dash_dir_y: float = 0.0
    invuln_timer: float = 0.0
    time_since_dash: float = 9.9
    time_since_shot: float = 9.9
    hit_flash: float = 0.0


@dataclass
class Bullet:
    x: float
    y: float
    vx: float
    vy: float
    from_player: bool
    damage: float
    radius: float
    owner_id: int = -1
    ttl: float = 2.4
    min_dist_to_target: float = 9999.0
    near_miss_awarded: bool = False
    grazed_uids: set = field(default_factory=set)


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    color: Tuple[int, int, int]
    life: float
    max_life: float
    radius: float


@dataclass
class EnemyState:
    uid: int
    individual: Individual
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    hp: float = ENEMY_MAX_HP
    max_hp: float = ENEMY_MAX_HP
    ammo: int = ENEMY_MAX_AMMO
    max_ammo: int = ENEMY_MAX_AMMO
    reload_timer: float = 0.0
    shoot_cd: float = 0.35
    contact_cd: float = 0.0
    alive: bool = True
    last_action: str = "ADVANCE"
    last_trace: List[int] = field(default_factory=list)
    facing_x: float = 1.0
    facing_y: float = 0.0
    hit_flash: float = 0.0

    # Accumulated lifetime metrics (for live and headless fitness)
    alive_ticks: int = 0
    hits_landed: int = 0
    contact_hits: int = 0
    opportunistic_hits: int = 0
    shots_fired: int = 0
    wasted_shots: int = 0
    wall_shots: int = 0
    near_miss_score: float = 0.0
    dodges: int = 0
    engagement_score: float = 0.0
    action_counts: Dict[str, int] = field(default_factory=dict)


def compute_perception(
    enemy: EnemyState,
    player: PlayerState,
    bullets: Sequence[Bullet],
    allies: Sequence[EnemyState],
    obstacles: Sequence[Obstacle] = (),
    precomputed_los: Optional[bool] = None,
) -> Tuple[Dict[str, float], Optional[Bullet], Optional[EnemyState]]:
    """Computes the enemy's 13 tactical sensors from the current arena state."""
    dx_p = player.x - enemy.x
    dy_p = player.y - enemy.y
    dir_px, dir_py, dist_p = norm(dx_p, dy_p)
    if precomputed_los is not None:
        los = precomputed_los
    else:
        los = has_line_of_sight(enemy.x, enemy.y, player.x, player.y, obstacles) if obstacles else True

    # Lateral player velocity relative to the enemy -> player line
    # Positive = player strafing to the right from the enemy's perspective
    right_x, right_y = -dir_py, dir_px
    vel_lat = clamp((player.vx * right_x + player.vy * right_y) / PLAYER_SPEED, -1.5, 1.5)

    # Cosine alignment between player's aim vector and player -> enemy direction
    to_e_x, to_e_y = -dir_px, -dir_py
    aim_dot = player.aim_x * to_e_x + player.aim_y * to_e_y

    # Nearest incoming player bullet
    nearest_bullet: Optional[Bullet] = None
    nearest_bullet_dist = 999.0
    for b in bullets:
        if not b.from_player:
            continue
        bx = enemy.x - b.x
        by = enemy.y - b.y
        bdist = math.hypot(bx, by)
        if bdist < nearest_bullet_dist:
            bvx, bvy, _ = norm(b.vx, b.vy)
            if bdist < 50.0 or (bx * bvx + by * bvy) > 0.0:
                nearest_bullet_dist = bdist
                nearest_bullet = b

    # Nearest living ally
    nearest_ally: Optional[EnemyState] = None
    nearest_ally_dist = 999.0
    for other in allies:
        if other.uid == enemy.uid or not other.alive:
            continue
        adist = math.hypot(other.x - enemy.x, other.y - enemy.y)
        if adist < nearest_ally_dist:
            nearest_ally_dist = adist
            nearest_ally = other

    # Distance to the nearest arena boundary
    border_dist = min(
        enemy.x - ENEMY_RADIUS,
        ARENA_WIDTH - ENEMY_RADIUS - enemy.x,
        enemy.y - ENEMY_RADIUS,
        ARENA_HEIGHT - ENEMY_RADIUS - enemy.y,
    )

    perception = {
        "player_dist": dist_p,
        "line_of_sight": 1.0 if los else 0.0,
        "nearest_bullet": nearest_bullet_dist,
        "player_shooting": 1.0 if player.time_since_shot < 0.35 else 0.0,
        "player_dashing": 1.0 if (player.dash_timer > 0.0 or player.time_since_dash < 0.42) else 0.0,
        "player_reloading": 1.0 if player.reload_timer > 0.0 else 0.0,
        "player_aiming": aim_dot,
        "player_strafe": vel_lat,
        "my_hp_pct": enemy.hp / max(1.0, enemy.max_hp),
        "my_ammo_pct": enemy.ammo / max(1, enemy.max_ammo),
        "shot_ready": 1.0 if (enemy.shoot_cd <= 0.0 and enemy.reload_timer <= 0.0 and enemy.ammo > 0) else 0.0,
        "nearest_ally": nearest_ally_dist,
        "edge_dist": border_dist,
    }
    return perception, nearest_bullet, nearest_ally


def _steer_around_obstacles(
    enemy: EnemyState,
    move_x: float,
    move_y: float,
    obstacles: Sequence[Obstacle],
) -> Tuple[float, float]:
    """Gentle tangential steering so enemies slide around obstacles instead of getting stuck."""
    if not obstacles or (abs(move_x) < 1e-3 and abs(move_y) < 1e-3):
        return move_x, move_y
    probe_dist = ENEMY_RADIUS + 20.0
    px = enemy.x + move_x * probe_dist
    py = enemy.y + move_y * probe_dist
    hit = bullet_hits_obstacle(px, py, ENEMY_RADIUS * 0.9, obstacles)
    if hit is None:
        return move_x, move_y

    t1x, t1y = -move_y, move_x
    t2x, t2y = move_y, -move_x
    d1 = math.hypot((enemy.x + t1x * 24.0) - hit.cx, (enemy.y + t1y * 24.0) - hit.cy)
    d2 = math.hypot((enemy.x + t2x * 24.0) - hit.cx, (enemy.y + t2y * 24.0) - hit.cy)
    tx, ty = (t1x, t1y) if d1 >= d2 else (t2x, t2y)
    return norm(move_x * 0.25 + tx * 0.95, move_y * 0.25 + ty * 0.95)[:2]


def execute_enemy_action(
    enemy: EnemyState,
    action: str,
    param: float,
    player: PlayerState,
    nearest_bullet: Optional[Bullet],
    nearest_ally: Optional[EnemyState],
    obstacles: Sequence[Obstacle] = (),
) -> Optional[Bullet]:
    """Translates a GP leaf action into enemy velocity and an optional fired bullet."""
    dx_p = player.x - enemy.x
    dy_p = player.y - enemy.y
    dir_px, dir_py, dist_p = norm(dx_p, dy_p)
    if dist_p > 1e-3:
        enemy.facing_x, enemy.facing_y = dir_px, dir_py

    right_x, right_y = -dir_py, dir_px
    left_x, left_y = dir_py, -dir_px

    move_x, move_y = 0.0, 0.0
    speed = ENEMY_SPEED
    want_shoot = False
    aim_x, aim_y = dir_px, dir_py

    if action == "ADVANCE":
        move_x, move_y = dir_px, dir_py
        want_shoot = False
    elif action == "RETREAT":
        move_x, move_y = -dir_px, -dir_py
        want_shoot = False
    elif action == "FLANK_LEFT":
        radial = clamp((dist_p - 230.0) / 160.0, -0.55, 0.55)
        move_x, move_y, _ = norm(left_x + dir_px * radial, left_y + dir_py * radial)
        want_shoot = False
    elif action == "FLANK_RIGHT":
        radial = clamp((dist_p - 230.0) / 160.0, -0.55, 0.55)
        move_x, move_y, _ = norm(right_x + dir_px * radial, right_y + dir_py * radial)
        want_shoot = False
    elif action == "DODGE_BULLET":
        if nearest_bullet is not None:
            bvx, bvy, _ = norm(nearest_bullet.vx, nearest_bullet.vy)
            p1x, p1y = -bvy, bvx
            p2x, p2y = bvy, -bvx
            rel_x = enemy.x - nearest_bullet.x
            rel_y = enemy.y - nearest_bullet.y
            side = rel_x * p1x + rel_y * p1y
            move_x, move_y = (p1x, p1y) if side >= 0.0 else (p2x, p2y)
            speed = ENEMY_SPEED * 1.22
        else:
            move_x, move_y = right_x, right_y
        want_shoot = False
    elif action == "TAKE_COVER":
        if obstacles:
            best_obs = min(obstacles, key=lambda o: math.hypot(o.cx - enemy.x, o.cy - enemy.y))
            away_x, away_y, _ = norm(best_obs.cx - player.x, best_obs.cy - player.y)
            half_ext = max(best_obs.w, best_obs.h) * 0.5 + ENEMY_RADIUS + 12.0
            cover_x = clamp(best_obs.cx + away_x * half_ext, ENEMY_RADIUS + 6.0, ARENA_WIDTH - ENEMY_RADIUS - 6.0)
            cover_y = clamp(best_obs.cy + away_y * half_ext, ENEMY_RADIUS + 6.0, ARENA_HEIGHT - ENEMY_RADIUS - 6.0)
            cx_dir, cy_dir, cdist = norm(cover_x - enemy.x, cover_y - enemy.y)
            if cdist > 14.0:
                move_x, move_y = cx_dir, cy_dir
            else:
                move_x, move_y = 0.0, 0.0
                if enemy.ammo < enemy.max_ammo and enemy.reload_timer <= 0.0:
                    enemy.reload_timer = ENEMY_RELOAD_TIME
        else:
            move_x, move_y = -dir_px, -dir_py
        want_shoot = False
    elif action == "RELOAD":
        if enemy.ammo < enemy.max_ammo and enemy.reload_timer <= 0.0:
            enemy.reload_timer = ENEMY_RELOAD_TIME
        move_x, move_y, _ = norm(-dir_px * 0.7 + right_x * 0.6, -dir_py * 0.7 + right_y * 0.6)
        speed = ENEMY_SPEED * 0.9
        want_shoot = False
    elif action == "SHOOT_DIRECT":
        move_x, move_y = right_x * 0.35, right_y * 0.35
        want_shoot = True
    elif action == "SHOOT_LEAD":
        travel_time = dist_p / ENEMY_BULLET_SPEED
        lead_t = min(1.15, travel_time * param + 0.1 * param)
        pred_x = clamp(player.x + player.vx * lead_t, 20.0, ARENA_WIDTH - 20.0)
        pred_y = clamp(player.y + player.vy * lead_t, 20.0, ARENA_HEIGHT - 20.0)
        aim_x, aim_y, _ = norm(pred_x - enemy.x, pred_y - enemy.y)
        move_x, move_y = left_x * 0.45, left_y * 0.45
        want_shoot = True
    elif action == "AMBUSH_LEFT":
        ang = math.atan2(dir_py, dir_px) - math.radians(param)
        aim_x, aim_y = math.cos(ang), math.sin(ang)
        move_x, move_y = left_x * 0.5, left_y * 0.5
        want_shoot = True
    elif action == "AMBUSH_RIGHT":
        ang = math.atan2(dir_py, dir_px) + math.radians(param)
        aim_x, aim_y = math.cos(ang), math.sin(ang)
        move_x, move_y = right_x * 0.5, right_y * 0.5
        want_shoot = True
    elif action == "CHARGE":
        move_x, move_y = dir_px, dir_py
        speed = ENEMY_CHARGE_SPEED
        want_shoot = False
    elif action == "KEEP_RANGE":
        target_dist = param if param > 10.0 else 260.0
        err = dist_p - target_dist
        if abs(err) > 25.0:
            sign = 1.0 if err > 0 else -1.0
            move_x, move_y, _ = norm(dir_px * sign + right_x * 0.45, dir_py * sign + right_y * 0.45)
        else:
            move_x, move_y = right_x * 0.65, right_y * 0.65
        want_shoot = False
    elif action == "SPREAD_OUT":
        if nearest_ally is not None:
            ax, ay, _ = norm(enemy.x - nearest_ally.x, enemy.y - nearest_ally.y)
            move_x, move_y, _ = norm(ax + dir_px * 0.35, ay + dir_py * 0.35)
        else:
            move_x, move_y = left_x, left_y
        want_shoot = False

    # Gentle boundary avoidance
    margin = 34.0
    if enemy.x < margin and move_x < 0:
        move_x = 0.25
    elif enemy.x > ARENA_WIDTH - margin and move_x > 0:
        move_x = -0.25
    if enemy.y < margin and move_y < 0:
        move_y = 0.25
    elif enemy.y > ARENA_HEIGHT - margin and move_y > 0:
        move_y = -0.25

    move_x, move_y = _steer_around_obstacles(enemy, move_x, move_y, obstacles)

    if enemy.reload_timer > 0.0:
        speed *= 0.85

    enemy.vx = move_x * speed
    enemy.vy = move_y * speed

    if want_shoot and enemy.shoot_cd <= 0.0 and enemy.reload_timer <= 0.0 and dist_p > 1.0:
        # Hold fire and strafe around cover if a wall blocks the line of fire (~85% of distance)
        shot_probe = max(60.0, dist_p * 0.85)
        muzzle_blocked = bool(obstacles) and not has_line_of_sight(
            enemy.x,
            enemy.y,
            enemy.x + aim_x * shot_probe,
            enemy.y + aim_y * shot_probe,
            obstacles,
        )
        if muzzle_blocked:
            strafe_x, strafe_y = (right_x, right_y) if (enemy.uid % 2 == 0) else (left_x, left_y)
            sx, sy = _steer_around_obstacles(enemy, strafe_x, strafe_y, obstacles)
            enemy.vx = sx * speed
            enemy.vy = sy * speed
            return None

        if enemy.ammo > 0:
            enemy.ammo -= 1
            enemy.shots_fired += 1
            enemy.shoot_cd = ENEMY_SHOOT_COOLDOWN
            if enemy.ammo <= 0:
                enemy.reload_timer = ENEMY_RELOAD_TIME
            bx = enemy.x + aim_x * (ENEMY_RADIUS + 4)
            by = enemy.y + aim_y * (ENEMY_RADIUS + 4)
            return Bullet(
                x=bx,
                y=by,
                vx=aim_x * ENEMY_BULLET_SPEED,
                vy=aim_y * ENEMY_BULLET_SPEED,
                from_player=False,
                damage=ENEMY_BULLET_DAMAGE,
                radius=ENEMY_BULLET_RADIUS,
                owner_id=enemy.uid,
            )
        else:
            enemy.reload_timer = ENEMY_RELOAD_TIME
    return None


def _tick_enemy_reload(enemy: EnemyState, dt: float) -> None:
    if enemy.reload_timer > 0.0:
        enemy.reload_timer = max(0.0, enemy.reload_timer - dt)
        if enemy.reload_timer <= 0.0:
            enemy.ammo = enemy.max_ammo


def compute_enemy_fitness(enemy: EnemyState) -> float:
    """Calibrated fitness function rewarding hits, efficiency, and tactics without reward hacking."""
    score = 0.0
    score += enemy.hits_landed * 50.0
    # Diminishing returns on repeated contact hits (prevents ghost-hugging exploits)
    score += min(enemy.contact_hits, 2) * 30.0 + max(0, enemy.contact_hits - 2) * 6.0
    # Opportunistic bonus for punishing player reloads or post-dash windows
    score += enemy.opportunistic_hits * 18.0
    score += enemy.near_miss_score

    # Survival and dodging only pay full value when paired with offensive engagement
    has_offense = enemy.shots_fired > 0 or enemy.contact_hits > 0 or enemy.hits_landed > 0
    surv_mult = 1.0 if has_offense else 0.35
    score += (
        enemy.dodges * 6.0
        + enemy.alive_ticks * 0.08
        + (enemy.hp / max(1.0, enemy.max_hp)) * 14.0
    ) * surv_mult

    score += enemy.engagement_score
    # Resource economy: penalize wild misses and wall-blocked shots
    score -= enemy.wasted_shots * 6.5
    score -= enemy.wall_shots * 9.5
    if enemy.shots_fired >= 2:
        accuracy = enemy.hits_landed / enemy.shots_fired
        score += accuracy * 30.0

    # Gentle parsimony pressure: only penalize nodes beyond the healthy free allowance
    extra_nodes = max(0, enemy.individual.tree.size() - GP_PARSIMONY_FREE_NODES)
    score -= GP_PARSIMONY_PENALTY * extra_nodes
    return score


def _select_replay_window(frames: Sequence[PlayerSnapshot], max_steps: int = 200) -> Sequence[PlayerSnapshot]:
    """Selects the most recent replay window to keep headless evaluation fast and relevant."""
    if len(frames) <= max_steps:
        return frames
    return frames[-max_steps:]


def evaluate_individual_headless(
    individual: Individual,
    replay_frames: Sequence[PlayerSnapshot],
    rng: random.Random,
    obstacles: Sequence[Obstacle] = (),
    next_obstacles: Optional[Sequence[Obstacle]] = None,
) -> Tuple[float, int, int]:
    """
    Simulates an individual headlessly against the player's Ghost Replay.
    The ghost follows real player telemetry while reacting defensively to close rushes
    and telegraphed bullets (preventing blind-CHARGE reward hacking).
    When next_obstacles is provided, runs 1 trial on the recorded map and 1 trial on
    the pre-generated next-wave map to align training with upcoming arena geometry.
    """
    window = _select_replay_window(replay_frames, max_steps=200)
    if len(window) < 10:
        return 0.0, 0, 0

    first = window[0]
    margin = ENEMY_RADIUS + 4.0
    border_spawns = (
        (margin, ARENA_HEIGHT * 0.5),
        (ARENA_WIDTH - margin, ARENA_HEIGHT * 0.5),
    )
    trial_maps: Tuple[Sequence[Obstacle], Sequence[Obstacle]] = (
        obstacles,
        next_obstacles if next_obstacles is not None else obstacles,
    )
    total_fitness = 0.0
    total_hits = 0
    total_dodges = 0

    for trial_idx, (sx, sy) in enumerate(border_spawns):
        trial_obs = trial_maps[trial_idx]
        enemy = EnemyState(uid=1, individual=individual, x=sx, y=sy, shoot_cd=0.25)
        allies = [enemy]
        bullets: List[Bullet] = []
        ghost = PlayerState(x=first.x, y=first.y)
        ghost_ammo = PLAYER_MAX_AMMO
        ghost_reload = 0.0
        ghost_shoot_cd = 0.0
        kite_ox, kite_oy = 0.0, 0.0

        shots_in_window = sum(1 for f in window if f.shot_fired)
        synthetic_fire_period = 24 if shots_in_window < 3 else 0

        for step_idx, snap in enumerate(window):
            if not enemy.alive:
                break

            ghost_shoot_cd = max(0.0, ghost_shoot_cd - SIM_DT)
            if ghost_reload > 0.0:
                ghost_reload = max(0.0, ghost_reload - SIM_DT)
                if ghost_reload <= 0.0:
                    ghost_ammo = PLAYER_MAX_AMMO

            base_gx = clamp(snap.x + kite_ox, PLAYER_RADIUS, ARENA_WIDTH - PLAYER_RADIUS)
            base_gy = clamp(snap.y + kite_oy, PLAYER_RADIUS, ARENA_HEIGHT - PLAYER_RADIUS)
            to_ex, to_ey, dist_e = norm(enemy.x - base_gx, enemy.y - base_gy)

            reacted = False
            if dist_e < 120.0 and dist_e > 1.0:
                kite_ox = clamp(kite_ox - to_ex * PLAYER_SPEED * 0.65 * SIM_DT, -145.0, 145.0)
                kite_oy = clamp(kite_oy - to_ey * PLAYER_SPEED * 0.65 * SIM_DT, -145.0, 145.0)
                reacted = True

            # Human-like dodge reflex against slow, obvious straight-line enemy shots
            if not snap.is_dashing:
                threat_b: Optional[Bullet] = None
                threat_d = 115.0
                for b in bullets:
                    if b.from_player:
                        continue
                    rx = base_gx - b.x
                    ry = base_gy - b.y
                    bd = math.hypot(rx, ry)
                    if 1.0 < bd < threat_d:
                        bvx, bvy, _ = norm(b.vx, b.vy)
                        if (rx * bvx + ry * bvy) / bd > 0.4:
                            threat_d = bd
                            threat_b = b
                if threat_b is not None:
                    bvx, bvy, _ = norm(threat_b.vx, threat_b.vy)
                    p1x, p1y = -bvy, bvx
                    p2x, p2y = bvy, -bvx
                    side = (base_gx - threat_b.x) * p1x + (base_gy - threat_b.y) * p1y
                    dx_d, dy_d = (p1x, p1y) if side >= 0.0 else (p2x, p2y)
                    dodge_mult = 0.42 if (snap.is_reloading or ghost_reload > 0.0) else 0.64
                    kite_ox = clamp(kite_ox + dx_d * PLAYER_SPEED * dodge_mult * SIM_DT, -145.0, 145.0)
                    kite_oy = clamp(kite_oy + dy_d * PLAYER_SPEED * dodge_mult * SIM_DT, -145.0, 145.0)
                    reacted = True

            if not reacted:
                kite_ox *= 0.94
                kite_oy *= 0.94

            ghost.x, ghost.y = resolve_circle_obstacles(
                snap.x + kite_ox,
                snap.y + kite_oy,
                PLAYER_RADIUS,
                trial_obs,
            )
            ghost.vx = snap.vx
            ghost.vy = snap.vy
            ghost.dash_timer = PLAYER_DASH_DURATION if snap.is_dashing else 0.0
            ghost.reload_timer = (
                PLAYER_RELOAD_TIME * 0.5 if (snap.is_reloading or ghost_reload > 0.0) else 0.0
            )
            ghost.time_since_dash = snap.time_since_dash
            ghost.time_since_shot = snap.time_since_shot

            to_ex, to_ey, dist_e = norm(enemy.x - ghost.x, enemy.y - ghost.y)
            ghost.aim_x, ghost.aim_y = to_ex, to_ey

            ghost_los = has_line_of_sight(ghost.x, ghost.y, enemy.x, enemy.y, trial_obs) if trial_obs else True
            defensive_fire = ghost_los and dist_e < 175.0 and ghost_shoot_cd <= 0.0 and ghost_reload <= 0.0
            fire_now = (
                snap.shot_fired
                or defensive_fire
                or (synthetic_fire_period > 0 and step_idx > 12 and step_idx % synthetic_fire_period == 0)
            )
            if fire_now and dist_e > 1.0 and ghost_reload <= 0.0 and ghost_shoot_cd <= 0.0:
                ghost_shoot_cd = PLAYER_SHOOT_COOLDOWN
                ghost_ammo -= 1
                if ghost_ammo <= 0:
                    ghost_reload = PLAYER_RELOAD_TIME
                jitter = (trial_idx * 2 - 1) * (0.02 if defensive_fire else 0.045)
                ca, sa = math.cos(jitter), math.sin(jitter)
                avx = to_ex * ca - to_ey * sa
                avy = to_ex * sa + to_ey * ca
                bullets.append(
                    Bullet(
                        x=ghost.x + avx * (PLAYER_RADIUS + 4),
                        y=ghost.y + avy * (PLAYER_RADIUS + 4),
                        vx=avx * PLAYER_BULLET_SPEED,
                        vy=avy * PLAYER_BULLET_SPEED,
                        from_player=True,
                        damage=PLAYER_BULLET_DAMAGE,
                        radius=PLAYER_BULLET_RADIUS,
                    )
                )

            # Evaluate GP tree
            enemy.shoot_cd = max(0.0, enemy.shoot_cd - SIM_DT)
            enemy.contact_cd = max(0.0, enemy.contact_cd - SIM_DT)
            _tick_enemy_reload(enemy, SIM_DT)
            perception, near_b, near_a = compute_perception(
                enemy, ghost, bullets, allies, trial_obs, precomputed_los=ghost_los
            )
            action, param = individual.tree.evaluate(perception)
            new_bullet = execute_enemy_action(enemy, action, param, ghost, near_b, near_a, trial_obs)
            if new_bullet is not None:
                bullets.append(new_bullet)

            enemy.x, enemy.y = resolve_circle_obstacles(
                enemy.x + enemy.vx * SIM_DT,
                enemy.y + enemy.vy * SIM_DT,
                ENEMY_RADIUS,
                trial_obs,
            )
            enemy.alive_ticks += 1

            cur_dist = math.hypot(ghost.x - enemy.x, ghost.y - enemy.y)
            if 75.0 <= cur_dist <= 390.0:
                enemy.engagement_score += 0.07

            if cur_dist <= (ENEMY_RADIUS + PLAYER_RADIUS) and enemy.contact_cd <= 0.0 and not snap.is_dashing:
                enemy.contact_hits += 1
                if ghost.reload_timer > 0.0 or ghost.time_since_dash < 0.5:
                    enemy.opportunistic_hits += 1
                enemy.contact_cd = ENEMY_CONTACT_COOLDOWN

            next_bullets: List[Bullet] = []
            for b in bullets:
                b.x += b.vx * SIM_DT
                b.y += b.vy * SIM_DT
                b.ttl -= SIM_DT

                out_of_bounds = (
                    b.x < -10 or b.x > ARENA_WIDTH + 10 or b.y < -10 or b.y > ARENA_HEIGHT + 10 or b.ttl <= 0.0
                )

                if trial_obs and bullet_hits_obstacle(b.x, b.y, b.radius, trial_obs) is not None:
                    if not b.from_player:
                        if b.min_dist_to_target < 130.0:
                            enemy.near_miss_score += 13.0 * (1.0 - b.min_dist_to_target / 130.0)
                        else:
                            enemy.wall_shots += 1
                    continue

                if b.from_player:
                    d = math.hypot(enemy.x - b.x, enemy.y - b.y)
                    if d < b.min_dist_to_target:
                        b.min_dist_to_target = d
                    if d <= ENEMY_RADIUS + b.radius:
                        enemy.hp -= b.damage
                        if enemy.hp <= 0.0:
                            enemy.alive = False
                        continue
                    if out_of_bounds:
                        if b.min_dist_to_target < 46.0:
                            enemy.dodges += 1
                        continue
                else:
                    d = math.hypot(ghost.x - b.x, ghost.y - b.y)
                    if d < b.min_dist_to_target:
                        b.min_dist_to_target = d
                    if d <= PLAYER_RADIUS + b.radius and not snap.is_dashing:
                        enemy.hits_landed += 1
                        if ghost.reload_timer > 0.0 or ghost.time_since_dash < 0.5:
                            enemy.opportunistic_hits += 1
                        continue
                    if out_of_bounds:
                        if b.min_dist_to_target < 130.0:
                            enemy.near_miss_score += 13.0 * (1.0 - b.min_dist_to_target / 130.0)
                        else:
                            enemy.wasted_shots += 1
                        continue

                next_bullets.append(b)
            bullets = next_bullets

        for b in bullets:
            if not b.from_player and b.min_dist_to_target < 130.0:
                enemy.near_miss_score += 13.0 * (1.0 - b.min_dist_to_target / 130.0)

        total_fitness += compute_enemy_fitness(enemy)
        total_hits += enemy.hits_landed + enemy.contact_hits
        total_dodges += enemy.dodges

    return total_fitness / len(border_spawns), total_hits, total_dodges


class ArenaWorld:
    """Live match state controlled by the player and rendered in Pygame."""

    def __init__(self, rng: Optional[random.Random] = None) -> None:
        self.rng = rng or random.Random()
        self.player = PlayerState()
        self.enemies: List[EnemyState] = []
        self.bullets: List[Bullet] = []
        self.particles: List[Particle] = []
        self.obstacles: List[Obstacle] = []
        self.recorder = ReplayRecorder()
        self.wave = 1
        self.score = 0
        self.kills = 0
        self._next_enemy_uid = 1
        self.selected_enemy_uid: Optional[int] = None
        self.screen_shake = 0.0
        self.frame_events: List[str] = []
        self.wave_elapsed: float = 0.0
        self.wave_player_shots: int = 0
        self.wave_player_hits: int = 0
        self.wave_player_reloads: int = 0
        self.wave_player_dashes: int = 0
        self.wave_player_damage_taken: float = 0.0

    def reset_player_full(self) -> None:
        self.player = PlayerState()
        self.bullets.clear()
        self.particles.clear()
        self.enemies.clear()
        self.obstacles.clear()
        self.wave = 1
        self.score = 0
        self.kills = 0
        self.selected_enemy_uid = None
        self.recorder.clear()

    def spawn_wave(
        self,
        squad: Sequence[Individual],
        wave_number: int,
        obstacles: Optional[Sequence[Obstacle]] = None,
    ) -> None:
        self.wave = wave_number
        self.enemies.clear()
        self.bullets.clear()
        self.particles.clear()
        self.obstacles = list(obstacles) if obstacles is not None else generate_random_obstacles(self.rng)

        # Player always starts at the center of the arena with full HP and ammo
        self.player.x = ARENA_WIDTH * 0.5
        self.player.y = ARENA_HEIGHT * 0.5
        self.player.vx = 0.0
        self.player.vy = 0.0
        self.player.dash_timer = 0.0
        self.player.dash_cd = 0.0
        self.player.shoot_cd = 0.0
        self.player.hp = self.player.max_hp
        self.player.ammo = self.player.max_ammo
        self.player.reload_timer = 0.0

        self.wave_elapsed = 0.0
        self.wave_player_shots = 0
        self.wave_player_hits = 0
        self.wave_player_reloads = 0
        self.wave_player_dashes = 0
        self.wave_player_damage_taken = 0.0

        margin = ENEMY_RADIUS + 4.0
        placed_positions: List[Tuple[float, float]] = []

        for ind in squad:
            sx, sy = margin, margin
            for _ in range(30):
                side = self.rng.randint(0, 3)  # 0=top, 1=bottom, 2=left, 3=right
                if side == 0:
                    sx = self.rng.uniform(margin, ARENA_WIDTH - margin)
                    sy = margin
                elif side == 1:
                    sx = self.rng.uniform(margin, ARENA_WIDTH - margin)
                    sy = ARENA_HEIGHT - margin
                elif side == 2:
                    sx = margin
                    sy = self.rng.uniform(margin, ARENA_HEIGHT - margin)
                else:
                    sx = ARENA_WIDTH - margin
                    sy = self.rng.uniform(margin, ARENA_HEIGHT - margin)

                if all(math.hypot(sx - px, sy - py) >= ENEMY_RADIUS * 3.2 for px, py in placed_positions):
                    break

            placed_positions.append((sx, sy))
            fx, fy, _ = norm(self.player.x - sx, self.player.y - sy)
            enemy = EnemyState(
                uid=self._next_enemy_uid,
                individual=ind,
                x=sx,
                y=sy,
                shoot_cd=self.rng.uniform(0.35, 0.8),
                facing_x=fx,
                facing_y=fy,
            )
            self._next_enemy_uid += 1
            self.enemies.append(enemy)

        self.selected_enemy_uid = self.enemies[0].uid if self.enemies else None

    def _spawn_particles(
        self,
        x: float,
        y: float,
        color: Tuple[int, int, int],
        count: int = 10,
        speed: float = 160.0,
    ) -> None:
        for _ in range(count):
            ang = self.rng.uniform(0.0, math.tau)
            spd = self.rng.uniform(speed * 0.35, speed)
            life = self.rng.uniform(0.18, 0.45)
            self.particles.append(
                Particle(
                    x=x,
                    y=y,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    color=color,
                    life=life,
                    max_life=life,
                    radius=self.rng.uniform(2.0, 4.5),
                )
            )

    def get_inspected_enemy(self) -> Optional[EnemyState]:
        """Returns the manually inspected enemy or the highest-fitness living enemy."""
        alive_enemies = [e for e in self.enemies if e.alive]
        if not alive_enemies:
            return self.enemies[0] if self.enemies else None
        if self.selected_enemy_uid is not None:
            for e in alive_enemies:
                if e.uid == self.selected_enemy_uid:
                    return e
        best = max(alive_enemies, key=lambda e: e.individual.fitness)
        self.selected_enemy_uid = best.uid
        return best

    def select_enemy_at(self, mx: float, my: float) -> bool:
        for e in self.enemies:
            if e.alive and math.hypot(e.x - mx, e.y - my) <= ENEMY_RADIUS + 14:
                self.selected_enemy_uid = e.uid
                return True
        return False

    def step(
        self,
        move_x: float,
        move_y: float,
        mouse_x: float,
        mouse_y: float,
        want_shoot: bool,
        want_dash: bool,
        want_reload: bool = False,
        dt: float = SIM_DT,
    ) -> Tuple[bool, bool]:
        """
        Advances live simulation by one fixed step.
        Returns (wave_cleared, player_dead).
        """
        p = self.player
        self.frame_events.clear()
        self.wave_elapsed += dt
        p.shoot_cd = max(0.0, p.shoot_cd - dt)
        p.dash_cd = max(0.0, p.dash_cd - dt)
        p.invuln_timer = max(0.0, p.invuln_timer - dt)
        p.hit_flash = max(0.0, p.hit_flash - dt)
        p.dry_fire_cd = max(0.0, p.dry_fire_cd - dt)
        p.time_since_dash += dt
        p.time_since_shot += dt
        self.screen_shake = max(0.0, self.screen_shake - dt * 18.0)

        if p.reload_timer > 0.0:
            p.reload_timer = max(0.0, p.reload_timer - dt)
            if p.reload_timer <= 0.0:
                p.ammo = p.max_ammo
                self.frame_events.append("reload_done")
        elif want_reload and p.ammo < p.max_ammo:
            p.reload_timer = PLAYER_RELOAD_TIME
            self.wave_player_reloads += 1
            self.frame_events.append("reload_start")

        ax, ay, adist = norm(mouse_x - p.x, mouse_y - p.y)
        if adist > 1.0:
            p.aim_x, p.aim_y = ax, ay

        mx, my, mlen = norm(move_x, move_y)
        if want_dash and p.dash_cd <= 0.0:
            p.dash_cd = PLAYER_DASH_COOLDOWN
            p.dash_timer = PLAYER_DASH_DURATION
            p.invuln_timer = PLAYER_DASH_DURATION + 0.04
            p.time_since_dash = 0.0
            if mlen > 0.1:
                p.dash_dir_x, p.dash_dir_y = mx, my
            else:
                p.dash_dir_x, p.dash_dir_y = p.aim_x, p.aim_y
            self._spawn_particles(p.x, p.y, (140, 235, 255), count=8, speed=140.0)
            self.wave_player_dashes += 1
            self.frame_events.append("dash")

        if p.dash_timer > 0.0:
            p.dash_timer = max(0.0, p.dash_timer - dt)
            p.vx = p.dash_dir_x * PLAYER_DASH_SPEED
            p.vy = p.dash_dir_y * PLAYER_DASH_SPEED
        else:
            p.vx = mx * PLAYER_SPEED
            p.vy = my * PLAYER_SPEED

        p.x, p.y = resolve_circle_obstacles(
            p.x + p.vx * dt,
            p.y + p.vy * dt,
            PLAYER_RADIUS,
            self.obstacles,
        )

        shot_fired = False
        if want_shoot and p.shoot_cd <= 0.0:
            if p.reload_timer <= 0.0 and p.ammo > 0:
                p.ammo -= 1
                p.shoot_cd = PLAYER_SHOOT_COOLDOWN
                p.time_since_shot = 0.0
                shot_fired = True
                self.wave_player_shots += 1
                self.frame_events.append("player_shoot")
                self.bullets.append(
                    Bullet(
                        x=p.x + p.aim_x * (PLAYER_RADIUS + 4),
                        y=p.y + p.aim_y * (PLAYER_RADIUS + 4),
                        vx=p.aim_x * PLAYER_BULLET_SPEED,
                        vy=p.aim_y * PLAYER_BULLET_SPEED,
                        from_player=True,
                        damage=PLAYER_BULLET_DAMAGE,
                        radius=PLAYER_BULLET_RADIUS,
                    )
                )
                if p.ammo <= 0:
                    p.reload_timer = PLAYER_RELOAD_TIME
                    self.wave_player_reloads += 1
                    self.frame_events.append("reload_start")
            elif p.dry_fire_cd <= 0.0:
                p.dry_fire_cd = 0.28
                self.frame_events.append("dry_fire")
                if p.ammo <= 0 and p.reload_timer <= 0.0:
                    p.reload_timer = PLAYER_RELOAD_TIME
                    self.wave_player_reloads += 1
                    self.frame_events.append("reload_start")

        alive_enemies = [e for e in self.enemies if e.alive]
        nearest_enemy_pos = None
        if alive_enemies:
            ne = min(alive_enemies, key=lambda e: (e.x - p.x) ** 2 + (e.y - p.y) ** 2)
            nearest_enemy_pos = (ne.x, ne.y)

        self.recorder.record(p, shot_fired=shot_fired, nearest_enemy_pos=nearest_enemy_pos)

        enemy_by_uid: Dict[int, EnemyState] = {e.uid: e for e in self.enemies}
        for e in alive_enemies:
            e.shoot_cd = max(0.0, e.shoot_cd - dt)
            e.contact_cd = max(0.0, e.contact_cd - dt)
            e.hit_flash = max(0.0, e.hit_flash - dt)
            _tick_enemy_reload(e, dt)

            perception, near_b, near_a = compute_perception(e, p, self.bullets, alive_enemies, self.obstacles)
            trace: List[int] = []
            action, param = e.individual.tree.evaluate(perception, trace=trace)
            e.last_action = action
            e.last_trace = trace
            e.action_counts[action] = e.action_counts.get(action, 0) + 1

            new_b = execute_enemy_action(e, action, param, p, near_b, near_a, self.obstacles)
            if new_b is not None:
                self.bullets.append(new_b)
                if "enemy_shoot" not in self.frame_events:
                    self.frame_events.append("enemy_shoot")

            e.x, e.y = resolve_circle_obstacles(
                e.x + e.vx * dt,
                e.y + e.vy * dt,
                ENEMY_RADIUS,
                self.obstacles,
            )
            e.alive_ticks += 1

            dist_p = math.hypot(p.x - e.x, p.y - e.y)
            if 75.0 <= dist_p <= 390.0:
                e.engagement_score += 0.07

            # Soft enemy separation to prevent exact stacking
            for other in alive_enemies:
                if other.uid <= e.uid:
                    continue
                ox = e.x - other.x
                oy = e.y - other.y
                od = math.hypot(ox, oy)
                min_sep = ENEMY_RADIUS * 2.05
                if 0.01 < od < min_sep:
                    push = (min_sep - od) * 0.35
                    ux, uy = ox / od, oy / od
                    e.x, e.y = resolve_circle_obstacles(
                        e.x + ux * push, e.y + uy * push, ENEMY_RADIUS, self.obstacles
                    )
                    other.x, other.y = resolve_circle_obstacles(
                        other.x - ux * push, other.y - uy * push, ENEMY_RADIUS, self.obstacles
                    )

            if dist_p <= ENEMY_RADIUS + PLAYER_RADIUS and e.contact_cd <= 0.0:
                e.contact_cd = ENEMY_CONTACT_COOLDOWN
                if p.invuln_timer <= 0.0:
                    p.hp = max(0.0, p.hp - ENEMY_CONTACT_DAMAGE)
                    self.wave_player_damage_taken += ENEMY_CONTACT_DAMAGE
                    p.invuln_timer = 0.32
                    p.hit_flash = 0.2
                    e.contact_hits += 1
                    if p.reload_timer > 0.0 or p.time_since_dash < 0.5:
                        e.opportunistic_hits += 1
                    self.screen_shake = 6.0
                    self._spawn_particles(p.x, p.y, (255, 92, 112), count=12, speed=200.0)
                    self.frame_events.append("hit_player")

        next_bullets: List[Bullet] = []
        for b in self.bullets:
            b.x += b.vx * dt
            b.y += b.vy * dt
            b.ttl -= dt

            out = b.x < -12 or b.x > ARENA_WIDTH + 12 or b.y < -12 or b.y > ARENA_HEIGHT + 12 or b.ttl <= 0.0

            if self.obstacles and bullet_hits_obstacle(b.x, b.y, b.radius, self.obstacles) is not None:
                self._spawn_particles(b.x, b.y, (130, 160, 195), count=5, speed=110.0)
                if "wall_hit" not in self.frame_events:
                    self.frame_events.append("wall_hit")
                if b.from_player:
                    for uid in b.grazed_uids:
                        other = enemy_by_uid.get(uid)
                        if other is not None and other.alive:
                            other.dodges += 1
                else:
                    owner = enemy_by_uid.get(b.owner_id)
                    if owner is not None:
                        if b.min_dist_to_target < 130.0:
                            owner.near_miss_score += 13.0 * (1.0 - b.min_dist_to_target / 130.0)
                        else:
                            owner.wall_shots += 1
                continue

            if b.from_player:
                hit_someone = False
                for e in alive_enemies:
                    if not e.alive:
                        continue
                    d = math.hypot(e.x - b.x, e.y - b.y)
                    if d <= ENEMY_RADIUS + b.radius:
                        b.grazed_uids.discard(e.uid)
                        e.hp -= b.damage
                        e.hit_flash = 0.14
                        hit_someone = True
                        self.wave_player_hits += 1
                        self._spawn_particles(b.x, b.y, e.individual.species_color, count=6, speed=150.0)
                        if e.hp <= 0.0:
                            e.alive = False
                            e.individual.live_fitness = compute_enemy_fitness(e)
                            self.kills += 1
                            self.score += 100 + self.wave * 20
                            self._spawn_particles(e.x, e.y, e.individual.species_color, count=18, speed=240.0)
                            self.frame_events.append("enemy_kill")
                        else:
                            self.frame_events.append("hit_enemy")
                        break
                    if d < 46.0:
                        b.grazed_uids.add(e.uid)
                if hit_someone:
                    for uid in b.grazed_uids:
                        other = enemy_by_uid.get(uid)
                        if other is not None and other.alive:
                            other.dodges += 1
                    continue
                if out:
                    for uid in b.grazed_uids:
                        other = enemy_by_uid.get(uid)
                        if other is not None and other.alive:
                            other.dodges += 1
                    continue
            else:
                d = math.hypot(p.x - b.x, p.y - b.y)
                if d < b.min_dist_to_target:
                    b.min_dist_to_target = d
                if d <= PLAYER_RADIUS + b.radius and p.invuln_timer <= 0.0:
                    p.hp = max(0.0, p.hp - b.damage)
                    self.wave_player_damage_taken += b.damage
                    p.invuln_timer = 0.22
                    p.hit_flash = 0.18
                    self.screen_shake = 5.0
                    owner = enemy_by_uid.get(b.owner_id)
                    if owner is not None:
                        owner.hits_landed += 1
                        if p.reload_timer > 0.0 or p.time_since_dash < 0.5:
                            owner.opportunistic_hits += 1
                    self._spawn_particles(b.x, b.y, (255, 130, 90), count=10, speed=180.0)
                    self.frame_events.append("hit_player")
                    continue
                if out:
                    owner = enemy_by_uid.get(b.owner_id)
                    if owner is not None:
                        if b.min_dist_to_target < 130.0:
                            owner.near_miss_score += 13.0 * (1.0 - b.min_dist_to_target / 130.0)
                        else:
                            owner.wasted_shots += 1
                    continue

            next_bullets.append(b)
        self.bullets = next_bullets

        next_particles: List[Particle] = []
        for pt in self.particles:
            pt.x += pt.vx * dt
            pt.y += pt.vy * dt
            pt.vx *= 0.92
            pt.vy *= 0.92
            pt.life -= dt
            if pt.life > 0.0:
                next_particles.append(pt)
        self.particles = next_particles

        for e in self.enemies:
            e.individual.live_fitness = compute_enemy_fitness(e)

        wave_cleared = all(not e.alive for e in self.enemies)
        player_dead = p.hp <= 0.0
        return wave_cleared, player_dead
