"""Genetic Programming engine (typed Decision Trees) for adaptive enemy AI."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .config import (
    GP_CROSSOVER_RATE,
    GP_ELITISM,
    GP_IMMIGRANTS,
    GP_INIT_MAX_DEPTH,
    GP_MAX_DEPTH,
    GP_MIN_DEPTH,
    GP_MUTATION_RATE,
    GP_TOURNAMENT_SIZE,
    POPULATION_SIZE,
)

# Sensor specifications: (display_label, min_val, max_val, is_boolean)
SENSORS: Dict[str, Tuple[str, float, float, bool]] = {
    "player_dist": ("player_dist", 70.0, 520.0, False),
    "line_of_sight": ("line_of_sight", 0.5, 0.5, True),
    "nearest_bullet": ("nearest_bullet", 45.0, 220.0, False),
    "player_shooting": ("player_shooting", 0.5, 0.5, True),
    "player_dashing": ("player_dashing", 0.5, 0.5, True),
    "player_reloading": ("player_reloading", 0.5, 0.5, True),
    "player_aiming": ("player_aiming", 0.55, 0.96, False),
    "player_strafe": ("player_strafe", -0.65, 0.65, False),
    "my_hp_pct": ("my_hp%", 0.2, 0.85, False),
    "my_ammo_pct": ("my_ammo%", 0.2, 0.85, False),
    "shot_ready": ("shot_ready", 0.5, 0.5, True),
    "nearest_ally": ("nearest_ally", 55.0, 260.0, False),
    "edge_dist": ("edge_dist", 40.0, 180.0, False),
}

# Action specifications: (display_label, param_min, param_max, unit_or_None)
ACTIONS: Dict[str, Tuple[str, float, float, Optional[str]]] = {
    "ADVANCE": ("ADVANCE", 0.0, 0.0, None),
    "RETREAT": ("RETREAT", 0.0, 0.0, None),
    "FLANK_LEFT": ("FLANK_LEFT", 0.0, 0.0, None),
    "FLANK_RIGHT": ("FLANK_RIGHT", 0.0, 0.0, None),
    "DODGE_BULLET": ("DODGE_BULLET", 0.0, 0.0, None),
    "TAKE_COVER": ("TAKE_COVER", 0.0, 0.0, None),
    "RELOAD": ("RELOAD", 0.0, 0.0, None),
    "SHOOT_DIRECT": ("SHOOT_DIRECT", 0.0, 0.0, None),
    "SHOOT_LEAD": ("SHOOT_LEAD", 0.25, 0.95, "s"),
    "AMBUSH_LEFT": ("AMBUSH_LEFT", 12.0, 38.0, "°"),
    "AMBUSH_RIGHT": ("AMBUSH_RIGHT", 12.0, 38.0, "°"),
    "CHARGE": ("CHARGE", 0.0, 0.0, None),
    "KEEP_RANGE": ("KEEP_RANGE", 160.0, 380.0, "px"),
    "SPREAD_OUT": ("SPREAD_OUT", 0.0, 0.0, None),
}

SENSOR_KEYS = list(SENSORS.keys())
ACTION_KEYS = list(ACTIONS.keys())


class GPNode:
    """Base node of a Genetic Programming decision tree."""

    def evaluate(
        self,
        perception: Dict[str, float],
        trace: Optional[List[int]] = None,
    ) -> Tuple[str, float]:
        raise NotImplementedError

    def clone(self) -> "GPNode":
        raise NotImplementedError

    def size(self) -> int:
        raise NotImplementedError

    def depth(self) -> int:
        raise NotImplementedError

    def collect_actions(self, out: List[str]) -> None:
        raise NotImplementedError

    def format_lines(
        self,
        indent: int = 0,
        active_ids: Optional[set] = None,
    ) -> List[Tuple[str, bool]]:
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError

    @staticmethod
    def from_dict(data: dict) -> "GPNode":
        if data["type"] == "cond":
            return ConditionNode(
                sensor=data["sensor"],
                op=data["op"],
                threshold=float(data["threshold"]),
                true_branch=GPNode.from_dict(data["true"]),
                false_branch=GPNode.from_dict(data["false"]),
            )
        return ActionNode(action=data["action"], param=float(data.get("param", 0.0)))


@dataclass
class ActionNode(GPNode):
    """Tree leaf (terminal): chooses enemy movement and firing behavior."""

    action: str
    param: float = 0.0

    def evaluate(
        self,
        perception: Dict[str, float],
        trace: Optional[List[int]] = None,
    ) -> Tuple[str, float]:
        if trace is not None:
            trace.append(id(self))
        return self.action, self.param

    def clone(self) -> "ActionNode":
        return ActionNode(self.action, self.param)

    def size(self) -> int:
        return 1

    def depth(self) -> int:
        return 1

    def collect_actions(self, out: List[str]) -> None:
        out.append(self.action)

    def format_lines(
        self,
        indent: int = 0,
        active_ids: Optional[set] = None,
    ) -> List[Tuple[str, bool]]:
        label, _, _, unit = ACTIONS[self.action]
        prefix = "  " * indent + "-> "
        if unit == "s":
            txt = f"{prefix}{label}({self.param:.2f}s)"
        elif unit in ("°", "px"):
            txt = f"{prefix}{label}({self.param:.0f}{unit})"
        else:
            txt = f"{prefix}{label}"
        active = active_ids is not None and id(self) in active_ids
        return [(txt, active)]

    def to_dict(self) -> dict:
        return {"type": "action", "action": self.action, "param": round(self.param, 3)}


@dataclass
class ConditionNode(GPNode):
    """Internal node (function): compares a tactical sensor against a threshold."""

    sensor: str
    op: str  # "<" or ">"
    threshold: float
    true_branch: GPNode
    false_branch: GPNode

    def evaluate(
        self,
        perception: Dict[str, float],
        trace: Optional[List[int]] = None,
    ) -> Tuple[str, float]:
        if trace is not None:
            trace.append(id(self))
        val = perception.get(self.sensor, 0.0)
        cond = val < self.threshold if self.op == "<" else val > self.threshold
        if cond:
            return self.true_branch.evaluate(perception, trace)
        return self.false_branch.evaluate(perception, trace)

    def clone(self) -> "ConditionNode":
        return ConditionNode(
            sensor=self.sensor,
            op=self.op,
            threshold=self.threshold,
            true_branch=self.true_branch.clone(),
            false_branch=self.false_branch.clone(),
        )

    def size(self) -> int:
        return 1 + self.true_branch.size() + self.false_branch.size()

    def depth(self) -> int:
        return 1 + max(self.true_branch.depth(), self.false_branch.depth())

    def collect_actions(self, out: List[str]) -> None:
        self.true_branch.collect_actions(out)
        self.false_branch.collect_actions(out)

    def format_lines(
        self,
        indent: int = 0,
        active_ids: Optional[set] = None,
    ) -> List[Tuple[str, bool]]:
        label, _, _, is_bool = SENSORS[self.sensor]
        pad = "  " * indent
        active = active_ids is not None and id(self) in active_ids

        if is_bool:
            cond_str = label if self.op == ">" else f"NOT {label}"
        elif self.sensor in ("my_hp_pct", "my_ammo_pct"):
            cond_str = f"{label} {self.op} {int(self.threshold * 100)}%"
        elif self.sensor in ("player_aiming", "player_strafe"):
            cond_str = f"{label} {self.op} {self.threshold:+.2f}"
        else:
            cond_str = f"{label} {self.op} {self.threshold:.0f}"

        lines: List[Tuple[str, bool]] = [(f"{pad}IF {cond_str}:", active)]
        lines.extend(self.true_branch.format_lines(indent + 1, active_ids))
        lines.append((f"{pad}ELSE:", active))
        lines.extend(self.false_branch.format_lines(indent + 1, active_ids))
        return lines

    def to_dict(self) -> dict:
        return {
            "type": "cond",
            "sensor": self.sensor,
            "op": self.op,
            "threshold": round(self.threshold, 3),
            "true": self.true_branch.to_dict(),
            "false": self.false_branch.to_dict(),
        }


def random_action(rng: random.Random) -> ActionNode:
    action = rng.choice(ACTION_KEYS)
    _, pmin, pmax, _ = ACTIONS[action]
    param = rng.uniform(pmin, pmax) if pmax > pmin else 0.0
    return ActionNode(action=action, param=param)


def random_condition_params(rng: random.Random, sensor: Optional[str] = None) -> Tuple[str, str, float]:
    s = sensor if sensor is not None else rng.choice(SENSOR_KEYS)
    _, lo, hi, is_bool = SENSORS[s]
    if is_bool:
        return s, ">", 0.5
    op = rng.choice(["<", ">"])
    thr = rng.uniform(lo, hi)
    return s, op, thr


def random_tree(
    rng: random.Random,
    max_depth: int = GP_INIT_MAX_DEPTH,
    grow: bool = True,
    current_depth: int = 1,
) -> GPNode:
    if current_depth >= max_depth:
        return random_action(rng)
    if grow and current_depth > 1 and rng.random() < 0.32:
        return random_action(rng)

    sensor, op, thr = random_condition_params(rng)
    return ConditionNode(
        sensor=sensor,
        op=op,
        threshold=thr,
        true_branch=random_tree(rng, max_depth, grow, current_depth + 1),
        false_branch=random_tree(rng, max_depth, grow, current_depth + 1),
    )


def _iter_refs(
    node: GPNode,
    parent: Optional[ConditionNode] = None,
    attr: Optional[str] = None,
    depth: int = 1,
) -> List[Tuple[GPNode, Optional[ConditionNode], Optional[str], int]]:
    refs = [(node, parent, attr, depth)]
    if isinstance(node, ConditionNode):
        refs.extend(_iter_refs(node.true_branch, node, "true_branch", depth + 1))
        refs.extend(_iter_refs(node.false_branch, node, "false_branch", depth + 1))
    return refs


def prune_to_depth(node: GPNode, max_depth: int, rng: random.Random, depth: int = 1) -> GPNode:
    if isinstance(node, ActionNode):
        return node
    if depth >= max_depth:
        # Pick an existing leaf within the subtree or create a new random action
        actions: List[ActionNode] = []
        stack: List[GPNode] = [node]
        while stack:
            cur = stack.pop()
            if isinstance(cur, ActionNode):
                actions.append(cur)
            elif isinstance(cur, ConditionNode):
                stack.append(cur.true_branch)
                stack.append(cur.false_branch)
        return rng.choice(actions).clone() if actions else random_action(rng)
    assert isinstance(node, ConditionNode)
    node.true_branch = prune_to_depth(node.true_branch, max_depth, rng, depth + 1)
    node.false_branch = prune_to_depth(node.false_branch, max_depth, rng, depth + 1)
    return node


def _nodes_equivalent(a: GPNode, b: GPNode) -> bool:
    if isinstance(a, ActionNode) and isinstance(b, ActionNode):
        return a.action == b.action and abs(a.param - b.param) < 0.05
    if isinstance(a, ConditionNode) and isinstance(b, ConditionNode):
        return (
            a.sensor == b.sensor
            and a.op == b.op
            and abs(a.threshold - b.threshold) < 1e-3
            and _nodes_equivalent(a.true_branch, b.true_branch)
            and _nodes_equivalent(a.false_branch, b.false_branch)
        )
    return False


def simplify_tree(
    node: GPNode,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> GPNode:
    """
    Removes classic GP introns:
    - identical branches (IF cond: X ELSE: X -> X)
    - conditions already decided (tautologies or contradictions) by ancestor bounds.
    """
    if isinstance(node, ActionNode):
        return node
    assert isinstance(node, ConditionNode)

    cur_bounds = bounds if bounds is not None else {}
    lo, hi = cur_bounds.get(node.sensor, (-1e9, 1e9))
    eps = 1e-6

    # Check if condition is already implied or contradicted by ancestor intervals
    if node.op == "<":
        if hi <= node.threshold:
            return simplify_tree(node.true_branch, cur_bounds)
        if lo >= node.threshold:
            return simplify_tree(node.false_branch, cur_bounds)
        t_bounds = dict(cur_bounds)
        t_bounds[node.sensor] = (lo, min(hi, node.threshold))
        f_bounds = dict(cur_bounds)
        f_bounds[node.sensor] = (max(lo, node.threshold), hi)
    else:  # ">"
        if lo > node.threshold:
            return simplify_tree(node.true_branch, cur_bounds)
        if hi <= node.threshold + eps:
            return simplify_tree(node.false_branch, cur_bounds)
        t_bounds = dict(cur_bounds)
        t_bounds[node.sensor] = (max(lo, node.threshold + eps), hi)
        f_bounds = dict(cur_bounds)
        f_bounds[node.sensor] = (lo, min(hi, node.threshold + eps))

    t_branch = simplify_tree(node.true_branch, t_bounds)
    f_branch = simplify_tree(node.false_branch, f_bounds)

    # If both branches are functionally equivalent, the test is a redundant intron
    if _nodes_equivalent(t_branch, f_branch):
        return t_branch

    return ConditionNode(
        sensor=node.sensor,
        op=node.op,
        threshold=node.threshold,
        true_branch=t_branch,
        false_branch=f_branch,
    )


def ensure_min_depth(node: GPNode, min_depth: int, rng: random.Random) -> GPNode:
    """Prevents collapse into trivial 1-node trees with no IF...ELSE condition."""
    if min_depth <= 1 or node.depth() >= min_depth:
        return node
    sensor, op, thr = random_condition_params(rng)
    alt = random_action(rng)
    if isinstance(node, ActionNode):
        for _ in range(8):
            if alt.action != node.action:
                break
            alt = random_action(rng)
    if rng.random() < 0.5:
        return ConditionNode(sensor=sensor, op=op, threshold=thr, true_branch=node, false_branch=alt)
    return ConditionNode(sensor=sensor, op=op, threshold=thr, true_branch=alt, false_branch=node)


def normalize_tree(node: GPNode, rng: random.Random, max_depth: int = GP_MAX_DEPTH) -> GPNode:
    """Clamps max depth, prunes introns/contradictions, and enforces min depth."""
    cleaned = prune_to_depth(node, max_depth, rng)
    cleaned = simplify_tree(cleaned)
    return ensure_min_depth(cleaned, GP_MIN_DEPTH, rng)


def crossover(parent_a: GPNode, parent_b: GPNode, rng: random.Random, max_depth: int = GP_MAX_DEPTH) -> GPNode:
    """Subtree crossover between two GP decision trees."""
    child = parent_a.clone()
    refs_a = _iter_refs(child)
    refs_b = _iter_refs(parent_b)

    target_node, parent, attr, depth_a = rng.choice(refs_a)
    donor_node, _, _, _ = rng.choice(refs_b)
    replacement = donor_node.clone()

    if parent is None or attr is None:
        child = replacement
    else:
        setattr(parent, attr, replacement)

    return normalize_tree(child, rng, max_depth)


def mutate(tree: GPNode, rng: random.Random, max_depth: int = GP_MAX_DEPTH) -> GPNode:
    """Applies point mutation (Gaussian threshold/param tuning), subtree mutation, or hoist/prune mutation."""
    mutant = tree.clone()
    refs = _iter_refs(mutant)
    target, parent, attr, depth = rng.choice(refs)

    roll = rng.random()
    if roll < 0.48:
        # Point mutation (fine-tuning numerical gene via Gaussian noise, or swapping node)
        if isinstance(target, ConditionNode):
            if rng.random() < 0.55:
                _, lo, hi, is_bool = SENSORS[target.sensor]
                if is_bool:
                    target.op = "<" if target.op == ">" else ">"
                else:
                    span = (hi - lo) * 0.22
                    target.threshold = max(lo, min(hi, target.threshold + rng.gauss(0.0, span)))
                    if rng.random() < 0.2:
                        target.op = "<" if target.op == ">" else ">"
            else:
                s, op, thr = random_condition_params(rng)
                target.sensor = s
                target.op = op
                target.threshold = thr
        elif isinstance(target, ActionNode):
            _, pmin, pmax, _ = ACTIONS[target.action]
            if pmax > pmin and rng.random() < 0.5:
                span = (pmax - pmin) * 0.25
                target.param = max(pmin, min(pmax, target.param + rng.gauss(0.0, span)))
            else:
                new_leaf = random_action(rng)
                target.action = new_leaf.action
                target.param = new_leaf.param
    elif roll < 0.86:
        # Subtree mutation
        allowed = max(1, max_depth - depth + 1)
        new_sub = random_tree(rng, max_depth=min(allowed, 3), grow=True)
        if parent is None or attr is None:
            mutant = new_sub
        else:
            setattr(parent, attr, new_sub)
    else:
        # Prune / hoist mutation (non-root only to prevent collapse into a single leaf)
        if isinstance(target, ConditionNode) and parent is not None and attr is not None:
            kept = rng.choice([target.true_branch, target.false_branch]).clone()
            setattr(parent, attr, kept)
        else:
            s, op, thr = random_condition_params(rng)
            if isinstance(target, ConditionNode):
                target.sensor, target.op, target.threshold = s, op, thr
            else:
                new_leaf = random_action(rng)
                target.action = new_leaf.action
                target.param = new_leaf.param

    return normalize_tree(mutant, rng, max_depth)


@dataclass
class Individual:
    """A single individual in the evolutionary population."""

    tree: GPNode
    generation: int = 1
    fitness: float = 0.0
    live_fitness: float = 0.0
    evaluated: bool = False
    hits: int = 0
    dodges: int = 0
    genome_id: int = 0
    species_color: Tuple[int, int, int] = field(default=(255, 110, 96))
    trait_summary: str = ""
    niche_key: Tuple[str, str] = field(default=("none", "ADVANCE"))

    def refresh_metadata(self) -> None:
        actions: List[str] = []
        self.tree.collect_actions(actions)
        counts: Dict[str, int] = {}
        for a in actions:
            counts[a] = counts.get(a, 0) + 1
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:2]
        self.trait_summary = " + ".join(ACTIONS[k][0] for k, _ in top) if top else "BASIC"

        root_sensor = self.tree.sensor if isinstance(self.tree, ConditionNode) else "none"
        dom_action = top[0][0] if top else "ADVANCE"
        self.niche_key = (root_sensor, dom_action)

        # High-saturation neon palette to distinguish lineages on dark backgrounds
        neon_palette = (
            (255, 56, 138),   # Laser magenta
            (255, 118, 42),   # Neon orange
            (255, 224, 48),   # Acid yellow
            (184, 72, 255),   # Electric purple
            (255, 58, 76),    # Cyber red
            (64, 255, 168),   # Neon mint
            (168, 255, 56),   # Toxic lime
            (255, 92, 214),   # Hot pink
        )
        signature = f"{root_sensor}|" + "|".join(sorted(set(actions)))
        digest = hashlib.md5(signature.encode("utf-8")).digest()
        self.species_color = neon_palette[digest[0] % len(neon_palette)]

    def clone(self) -> "Individual":
        return Individual(
            tree=self.tree.clone(),
            generation=self.generation,
            fitness=self.fitness,
            live_fitness=self.live_fitness,
            evaluated=self.evaluated,
            hits=self.hits,
            dodges=self.dodges,
            genome_id=self.genome_id,
            species_color=self.species_color,
            trait_summary=self.trait_summary,
            niche_key=self.niche_key,
        )


class GPEvolutionEngine:
    """Manages the evolutionary population, GP generational loop, fitness history, and niche diversity."""

    def __init__(self, pop_size: int = POPULATION_SIZE, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)
        self.pop_size = pop_size
        self.generation = 1
        self._next_id = 1
        self.population: List[Individual] = []
        self.fitness_history: List[Tuple[float, float]] = []  # (avg, best)
        self.init_population()

    def _make_individual(self, tree: GPNode, generation: Optional[int] = None) -> Individual:
        ind = Individual(
            tree=tree,
            generation=generation if generation is not None else self.generation,
            genome_id=self._next_id,
        )
        self._next_id += 1
        ind.refresh_metadata()
        return ind

    def init_population(self) -> None:
        """Classic Koza Ramped Half-and-Half initialization."""
        self.population = []
        self.generation = 1
        self.fitness_history = []
        for i in range(self.pop_size):
            depth = 2 + (i % (GP_INIT_MAX_DEPTH - 1 + 1))
            grow = (i % 2 == 0)
            tree = random_tree(self.rng, max_depth=min(depth, GP_INIT_MAX_DEPTH), grow=grow)
            tree = normalize_tree(tree, self.rng, max_depth=GP_MAX_DEPTH)
            self.population.append(self._make_individual(tree, generation=1))

    def inject_live_champions(self, live_individuals: Sequence[Individual]) -> None:
        """Seeds the population with the top performers from live combat before headless evolution."""
        if not live_individuals:
            return
        sorted_live = sorted(live_individuals, key=lambda x: x.live_fitness, reverse=True)
        self.population.sort(key=lambda x: x.fitness, reverse=True)
        keep_count = min(len(sorted_live), max(2, self.pop_size // 4))
        for idx in range(keep_count):
            champ = sorted_live[idx].clone()
            champ.fitness = max(champ.fitness, champ.live_fitness)
            self.population[-(idx + 1)] = champ

    def _niche_counts(self) -> Dict[Tuple[str, str], int]:
        counts: Dict[Tuple[str, str], int] = {}
        for ind in self.population:
            counts[ind.niche_key] = counts.get(ind.niche_key, 0) + 1
        return counts

    def _tournament_select(self, niche_counts: Dict[Tuple[str, str], int]) -> Individual:
        contenders = self.rng.sample(self.population, k=min(GP_TOURNAMENT_SIZE, len(self.population)))

        def shared_score(ind: Individual) -> float:
            # Soft fitness sharing reduces overcrowded niches without penalizing champions
            crowd = max(1, niche_counts.get(ind.niche_key, 1))
            denom = 1.0 + 0.14 * (crowd - 1)
            return ind.fitness / denom if ind.fitness > 0.0 else ind.fitness * denom

        return max(contenders, key=shared_score)

    def evaluate_population(
        self,
        evaluator: Callable[[Individual], Tuple[float, int, int]],
    ) -> Tuple[float, Individual]:
        """Evaluates every individual in the current population without advancing generations."""
        for ind in self.population:
            fit, hits, dodges = evaluator(ind)
            ind.fitness = fit
            ind.hits = hits
            ind.dodges = dodges
            ind.evaluated = True
        self.population.sort(key=lambda ind: ind.fitness, reverse=True)
        best = self.population[0]
        avg_fit = sum(ind.fitness for ind in self.population) / max(1, len(self.population))
        return avg_fit, best

    def step_generation(
        self,
        evaluator: Callable[[Individual], Tuple[float, int, int]],
    ) -> Tuple[float, Individual]:
        """Evaluates the current population, logs fitness stats, and breeds the next generation."""
        avg_fit, best = self.evaluate_population(evaluator)
        self.fitness_history.append((avg_fit, best.fitness))

        next_gen_num = self.generation + 1
        next_pop: List[Individual] = []
        niche_counts = self._niche_counts()

        # Niche-aware elitism: preserve overall champion + distinct sensor/strategy champions
        seen_signatures = set()
        seen_niches = set()
        for ind in self.population:
            sig = str(ind.tree.to_dict())
            if sig not in seen_signatures and ind.niche_key not in seen_niches:
                next_pop.append(ind.clone())
                seen_signatures.add(sig)
                seen_niches.add(ind.niche_key)
            if len(next_pop) >= GP_ELITISM:
                break
        # Fill remaining elitism slots if fewer distinct niches exist
        for ind in self.population:
            if len(next_pop) >= GP_ELITISM:
                break
            sig = str(ind.tree.to_dict())
            if sig not in seen_signatures:
                next_pop.append(ind.clone())
                seen_signatures.add(sig)

        # Random immigrants each generation to maintain continuous exploration
        for _ in range(GP_IMMIGRANTS):
            if len(next_pop) < self.pop_size:
                tree = normalize_tree(
                    random_tree(self.rng, max_depth=GP_INIT_MAX_DEPTH, grow=True),
                    self.rng,
                    max_depth=GP_MAX_DEPTH,
                )
                next_pop.append(self._make_individual(tree, generation=next_gen_num))

        while len(next_pop) < self.pop_size:
            p1 = self._tournament_select(niche_counts)
            if self.rng.random() < GP_CROSSOVER_RATE:
                p2 = self._tournament_select(niche_counts)
                child_tree = crossover(p1.tree, p2.tree, self.rng, max_depth=GP_MAX_DEPTH)
            else:
                child_tree = p1.tree.clone()

            if self.rng.random() < GP_MUTATION_RATE:
                child_tree = mutate(child_tree, self.rng, max_depth=GP_MAX_DEPTH)

            next_pop.append(self._make_individual(child_tree, generation=next_gen_num))

        self.population = next_pop
        self.generation = next_gen_num
        return avg_fit, best

    def pick_wave_squad(self, count: int) -> List[Individual]:
        """Selects a strong, niche-diverse squad (distinct root sensor + dominant action)."""
        evaluated_pool = [ind for ind in self.population if ind.evaluated]
        pool = evaluated_pool if len(evaluated_pool) >= count else self.population
        ranked = sorted(pool, key=lambda ind: (ind.evaluated, ind.fitness), reverse=True)
        squad: List[Individual] = []
        used_niches = set()
        used_root_sensors = set()

        # Always include the overall champion first
        if ranked:
            squad.append(ranked[0].clone())
            used_niches.add(ranked[0].niche_key)
            used_root_sensors.add(ranked[0].niche_key[0])

        # Pass 1: champions with distinct root sensors (different tactical archetypes)
        for ind in ranked[1:]:
            if len(squad) >= count:
                break
            if ind.niche_key[0] not in used_root_sensors:
                squad.append(ind.clone())
                used_niches.add(ind.niche_key)
                used_root_sensors.add(ind.niche_key[0])

        # Pass 2: distinct (sensor, action) niches
        for ind in ranked[1:]:
            if len(squad) >= count:
                break
            if ind.niche_key not in used_niches and all(s.genome_id != ind.genome_id for s in squad):
                squad.append(ind.clone())
                used_niches.add(ind.niche_key)

        # Fill remaining slots by fitness rank
        for ind in ranked[1:]:
            if len(squad) >= count:
                break
            if all(s.genome_id != ind.genome_id for s in squad):
                squad.append(ind.clone())

        return squad[:count]

    def best_individual(self) -> Individual:
        return max(self.population, key=lambda ind: ind.fitness)
