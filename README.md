# Adaptive Arena — Evolutionary Top-Down Shooter (Genetic Programming)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Pygame-CE](https://img.shields.io/badge/Pygame--CE-2.5%2B-00C853?logo=python&logoColor=white)
![AI](https://img.shields.io/badge/AI-Genetic%20Programming-FF30A8)

**Adaptive Arena** is a 2D top-down tactical neon shooter built with Python and Pygame where **every enemy is controlled by an executable Decision Tree evolved online through Genetic Programming (GP)** — continuously adapting to *your* personal playstyle after every wave.

Instead of scripted state machines or static difficulty curves, the game records a sliding **Ghost Replay** of how you move, strafe, dash, aim, and reload, then runs fast headless evolutionary generations between waves to breed specialized counter-strategies — while displaying the **live decision tree**, **fitness curve**, and **detected player profile** right next to the arena.

![Adaptive Arena Gameplay — live combat, inter-wave evolution and theme switch](docs/images/gameplay.gif)

---

## Visual Showcase

| Inter-Wave Evolution Summary | Synthwave Theme (Neon Sprites) |
| :---: | :---: |
| ![Inter-Wave Evolution Summary](docs/images/evolution_wave_ready.png) | ![Synthwave Theme](docs/images/theme_synthwave.png) |

| Cyber Cyan Theme (Neon Sprites) | Toxic Matrix Theme (Vector Glow Mode) |
| :---: | :---: |
| ![Cyber Cyan Theme](docs/images/gameplay_cyber_cyan.png) | ![Toxic Matrix Vector Glow](docs/images/theme_toxic_matrix_vector.png) |

---

## How the Evolutionary AI Works (Genetic Programming)

Each enemy's genome is a single **executable decision tree**, evolved by one generational **Genetic Programming** loop. The same loop evolves both the *shape* of the program (which sensors are tested, in what order, leading to which actions) and the *numeric constants* inside it (thresholds and action parameters).

### What Evolves and How

| Aspect | Role in Adaptive Arena | Implementation |
| :--- | :--- | :--- |
| **Program structure** | Evolves the **variable-structure behavior program** of each enemy as a typed binary **Decision Tree** (`ConditionNode` internal nodes + `ActionNode` leaves). | Koza's **Ramped Half-and-Half** initialization, **subtree crossover**, **subtree & prune/hoist mutations**, depth clamping (`2..4`), parsimony pressure, and algebraic **intron/contradiction pruning** (`simplify_tree`). |
| **Numeric constants** | Fine-tunes the **real-valued constants** embedded in each tree: sensor thresholds and action parameters (lead time, ambush angle, target distance). | **Gaussian point mutation** on thresholds and parameters, clamped to each sensor's/action's valid range, alongside operator flips and node swaps. |
| **Generational loop** | Drives selection pressure and diversity across the population of 28 individuals. | **Tournament selection** (`k=3`) with **soft fitness sharing**, **niche-aware elitism** (`4` slots), and **random immigrants** (`3` per gen). |

### Closed-Loop Adaptation Architecture

```mermaid
flowchart LR
    A["Live Wave Combat<br/>(30 Hz Fixed Step)"] -->|"Records 26s sliding window:<br/>pos, vel, aim, dash, shots, reload"| B["Ghost Replay Buffer<br/>+ Player Profile"]
    A -->|"Top live performers<br/>injected as seeds"| C["Population (N = 28)<br/>GP Decision Trees"]
    B --> D["Headless Evolution Loop<br/>(14 Generations / Wave)"]
    C --> D
    D -->|"Dual-Map Trials<br/>(Current + Next Wave Cover)"| E["Fitness Evaluation<br/>(Reactive Ghost Player)"]
    E -->|"Tournament + Fitness Sharing<br/>Subtree Crossover & Mutation<br/>Intron Pruning + Elitism"| C
    C -->|"Niche-Diverse Squad<br/>(Distinct Root Sensors)"| A
```

### 1. Genome Representation (Typed GP Decision Trees)

Each enemy carries an executable decision tree evaluated at 30 Hz from its 13 live tactical sensors:

```text
IF player_dist > 217:
  IF player_dashing:
    IF nearest_bullet > 193:
      -> SHOOT_DIRECT
    ELSE:
      -> CHARGE
  ELSE:
    -> AMBUSH_RIGHT(30°)
ELSE:
  IF nearest_bullet < 184:
    -> SPREAD_OUT
  ELSE:
    -> SHOOT_LEAD(0.78s)
```

- **Internal nodes (`ConditionNode`)**: test one of **13 tactical sensors** against an evolvable threshold (or boolean flag) and branch to `true_branch` or `false_branch`.
- **Leaf nodes (`ActionNode`)**: execute one of **14 tactical actions**, some carrying continuous evolvable parameters (e.g., predictive lead factor in seconds, ambush offset in degrees, preferred engagement radius in pixels).
- **Intron & Contradiction Pruning (`simplify_tree`)**: after every crossover and mutation, the engine tracks ancestor sensor bounds down the tree and automatically eliminates dead branches, tautologies, contradictions, and redundant `IF cond: X ELSE: X` tests, keeping evolved programs compact and readable in the live inspector.

### 2. Evolutionary Operators & Anti-Bloat Controls

Between waves, the engine runs **14 headless generations** (1 generation per rendered frame so the UI stays smooth at 60 FPS):

1. **Live Seeding**: The best-performing enemies from the just-finished live wave are injected into the population so real combat breakthroughs are never lost.
2. **Niche-Aware Elitism (`4` elites)**: Preserves the absolute champion *plus* top genomes from distinct behavioral niches `(root_sensor, dominant_action)`.
3. **Random Immigrants (`3` per generation)**: Injects fresh Ramped Half-and-Half trees every generation to sustain exploration when you switch playstyles mid-run.
4. **Tournament Selection + Soft Fitness Sharing (`k=3`)**: Contenders are ranked by `fitness / (1 + 0.14 * (niche_count - 1))`, reducing overcrowding in a single strategy without penalizing the overall champion.
5. **Subtree Crossover (`72%`)**: Swaps randomly chosen subtrees between two parents, then normalizes depth and prunes introns.
6. **Hybrid Mutation (`36%`)**:
   - **Point / Gaussian Gene Mutation (`48%`)**: perturbs numerical sensor thresholds or action parameters with Gaussian noise (continuous fine-tuning of constants), flips boolean operators, or swaps a node.
   - **Subtree Mutation (`38%`)**: replaces a node with a newly grown subtree respecting depth limits.
   - **Hoist / Prune Mutation (`14%`)**: collapses a non-root condition into one of its child branches to fight bloat.

### 3. Ghost Replay & Sim-to-Real Alignment

Evaluating GP individuals against a naive static replay causes classic **reward hacking** (e.g., a 1-node `CHARGE` tree running straight into the recorded path). To align headless simulation with real human combat:

- **Sliding 26-second window**: Continuously records your recent movement, strafing bias, firing cadence, dashes, and reload windows.
- **Reactive Ghost Player**: Replays your real telemetry while adding human-like defensive reflexes — backing away when rushed at close range (`< 120px`), firing defensively when crowded with line of sight, and sidestepping slow telegraphed bullets (with reduced mobility while reloading).
- **Dual-Map Evaluation**: Each candidate is tested across two border spawns — one on the **just-played arena obstacle layout** and one on the **pre-generated obstacle layout of the upcoming wave** — so evolved strategies transfer cleanly to the next map.

### 4. Calibrated Fitness Function

Each enemy's fitness balances aggression, precision, opportunistic timing, survival, and tree simplicity:

| Component | Weight / Rule | Purpose |
| :--- | :--- | :--- |
| **Projectile Hits** | `+50.0` per hit | Primary offensive objective |
| **Contact Hits** | `+30.0` (first 2), `+6.0` thereafter | Diminishing returns prevent ghost-hugging exploits |
| **Opportunistic Hits** | `+18.0` bonus per hit | Rewards punishing player reloads and post-dash windows |
| **Near-Miss Shaping** | Up to `+13.0` (`< 130px`) | Smooth gradient guiding early aiming generations toward hits |
| **Survival & Dodges** | `+6.0/dodge`, `+0.08/tick`, `+14.0 * hp%` | Scaled by `0.35x` unless the enemy actively engages offensively |
| **Combat Engagement** | `+0.07/tick` (`75..390px`) | Encourages active tactical positioning |
| **Accuracy Bonus** | `+30.0 * accuracy` (`>= 2` shots) | Rewards disciplined shooting |
| **Ammo & Wall Waste** | `-6.5/wasted`, `-9.5/wall_shot` | Penalizes spamming and firing into cover |
| **Parsimony Pressure** | `-0.45` per node beyond `7` | Prevents tree bloat without collapsing to trivial 1-node trees |

### 5. Speciation, Squad Diversity & Visual Archetypes

- **Squad Selection (`pick_wave_squad`)**: Builds each wave's squad by selecting the top champion first, then prioritizing top individuals with **distinct root sensors** and **distinct `(sensor, action)` niches** — guaranteeing every wave fields complementary tactics instead of clones.
- **Dynamic Visual Identity**: Each enemy's sprite chassis is classified automatically from its evolved leaf actions into **`RUSHER`** (aggressive chargers), **`STRIKER`** (direct/predictive/ambush shooters), or **`TACTICIAN`** (flankers, dodgers, cover users), and tinted with a deterministic high-contrast neon species color derived from its genetic signature.

---

## Tactical Sensors & Actions Reference

<details>
<summary><strong>13 Tactical Sensors (ConditionNode inputs)</strong></summary>

| Sensor | Type / Range | Meaning |
| :--- | :--- | :--- |
| `player_dist` | `70 – 520 px` | Euclidean distance to the player |
| `line_of_sight` | Boolean | Clear unobstructed line of sight to the player |
| `nearest_bullet` | `45 – 220 px` | Distance to the closest incoming player bullet |
| `player_shooting` | Boolean | Player fired within the last `0.35s` |
| `player_dashing` | Boolean | Player is dashing or just finished dashing (`< 0.42s`) |
| `player_reloading` | Boolean | Player is currently reloading |
| `player_aiming` | `0.55 – 0.96` | Cosine alignment of the player's aim toward this enemy |
| `player_strafe` | `-0.65 – +0.65` | Player's lateral velocity relative to enemy-to-player axis |
| `my_hp_pct` | `20% – 85%` | Enemy's remaining health fraction |
| `my_ammo_pct` | `20% – 85%` | Enemy's remaining magazine fraction |
| `shot_ready` | Boolean | Weapon off cooldown, not reloading, ammo > 0 |
| `nearest_ally` | `55 – 260 px` | Distance to the nearest living squadmate |
| `edge_dist` | `40 – 180 px` | Distance to the nearest arena boundary |

</details>

<details>
<summary><strong>14 Tactical Actions (ActionNode leaves)</strong></summary>

| Action | Parameter | Behavior |
| :--- | :--- | :--- |
| `ADVANCE` | — | Move directly toward the player |
| `RETREAT` | — | Back away from the player |
| `FLANK_LEFT` | — | Orbit counter-clockwise around the player (~230px radius) |
| `FLANK_RIGHT` | — | Orbit clockwise around the player (~230px radius) |
| `DODGE_BULLET` | — | Burst perpendicular away from the nearest incoming bullet (`1.22x` speed) |
| `TAKE_COVER` | — | Move to the sheltered side of the nearest obstacle and reload if safe |
| `RELOAD` | — | Trigger tactical reload while strafing defensively |
| `SHOOT_DIRECT` | — | Fire directly at the player's current position while gently strafing |
| `SHOOT_LEAD` | `0.25 – 0.95 s` | Predictive lead shot anticipating player velocity |
| `AMBUSH_LEFT` | `12 – 38°` | Pre-fire angled to the left to punish left-strafe / dash habits |
| `AMBUSH_RIGHT` | `12 – 38°` | Pre-fire angled to the right to punish right-strafe / dash habits |
| `CHARGE` | — | High-speed rush toward the player (`275 px/s`) |
| `KEEP_RANGE` | `160 – 380 px` | Hold an evolved preferred standoff distance while strafing |
| `SPREAD_OUT` | — | Separate away from nearby allies to avoid grouped fire |

</details>

---

## Features

- **Live Genetic Lab HUD**: Watch the real-time fitness chart (`Max` & `Avg`), your detected playstyle profile, and the inspected enemy's GP decision tree with the active execution path highlighted in green every frame.
- **3 Live-Switchable Neon Themes**: Cycle seamlessly between `CYBER CYAN`, `SYNTHWAVE`, and `TOXIC MATRIX` (`T` key or top-right button).
- **2 Rendering Modes**: Toggle between `NEON SPRITES` (custom glow-processed sprites with archetype chassis) and `VECTOR GLOW` (pure procedural neon geometry) (`V` key or top-right button).
- **100% Procedural Synthwave Audio**: Looping 120 BPM synthwave BGM (kick, off-beat hi-hat, sidechained bass, stereo detuned pads, melodic arpeggio) and 15 synthesized SFX generated at startup in pure Python — zero external audio files required.
- **Genome Export (`F5`)**: Save the current champion's decision tree and stats to `saved_genomes/champion_gen_<N>_id_<ID>.json`.
- **JSONL Telemetry & Diagnostics CLI**: Every session logs detailed per-wave and per-generation metrics for offline analysis of convergence, bloat, diversity, and Sim-to-Real correlation.

---

## Getting Started

### Prerequisites

- Python **3.10+**
- `pygame-ce` (recommended) or `pygame`

### Installation

```bash
git clone https://github.com/marcelinoicaro/game-gp-shooter.git
cd game-gp-shooter

python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run the Game

```bash
python main.py
# or
python -m arena_gp
```

---

## Controls

| Input | Action |
| :--- | :--- |
| `W A S D` / Arrow Keys | Move |
| `Mouse` + `Left Click` | Aim and shoot (8-round magazine, auto-reloads when empty) |
| `Right Click` or `R` | Manual reload (also restarts from Gen 1 on Game Over) |
| `Space`, `Shift`, or `E` | Dash with brief invulnerability frames |
| `Tab` or `Middle Click` on enemy | Cycle / select enemy to inspect its live GP decision tree |
| `T` or `[T] THEME` button | Cycle neon theme (`CYBER CYAN`, `SYNTHWAVE`, `TOXIC MATRIX`) |
| `V` or `[V] STYLE` button | Toggle rendering mode (`NEON SPRITES` / `VECTOR GLOW`) |
| `F5` | Export current champion genome to `saved_genomes/*.json` |
| `M` | Mute / unmute soundtrack and SFX |
| `P` or `PAUSE` button | Pause / resume combat |
| `F11` | Toggle fullscreen (window is also freely resizable) |
| `C` (on Game Over) | Rematch against the current evolved generation |
| `Esc` | Exit fullscreen or quit |

---

## Telemetry Logs & Diagnostics

Every match automatically writes a structured JSONL session log to `logs/session_<timestamp>.jsonl` containing:
- `session_start`: GP hyperparameters and combat balance settings
- `wave_start` / `wave_end`: squad trees, live vs. ghost fitness, accuracy, wasted shots, wall shots, and detected player profile
- `evolution_generation`: per-generation `avg_fitness`, `best_fitness`, unique tree ratio, average tree size/depth (bloat tracking), sensor/action distributions, and evaluation latency

Generate a diagnostic report from your latest session (and optionally export it to Markdown):

```bash
python tools/analyze_logs.py
python tools/analyze_logs.py --md session_report.md
```

---

## Project Structure

```text
game-gp-shooter/
├── main.py                      # Top-level game entry point
├── requirements.txt             # Python dependencies
├── arena_gp/                    # Core game & evolutionary AI package
│   ├── __init__.py
│   ├── __main__.py              # Supports `python -m arena_gp`
│   ├── config.py                # Physics, wave, and GP hyperparameters
│   ├── gp.py                    # Typed GP decision trees, operators, intron pruning & evolution loop
│   ├── simulation.py            # Decoupled 30 Hz physics, Ghost Replay & headless evaluator
│   ├── game.py                  # Main Pygame loop, input handling & state machine
│   ├── ui.py                    # Neon arena renderer, overlays & Genetic Lab side panel
│   ├── assets.py                # Sprite transparency extraction, neon tinting & glow cache
│   ├── audio.py                 # Pure-Python procedural synthwave BGM & SFX synthesizer
│   ├── themes.py                # Cyber Cyan, Synthwave & Toxic Matrix palettes
│   └── logger.py                # Structured JSONL telemetry & Sim-to-Real Pearson metric
├── tools/
│   └── analyze_logs.py          # CLI diagnostics report generator for JSONL logs
├── assets/
│   └── sprites/                 # Neon ship, enemy archetype, obstacle & floor textures
├── docs/
│   └── images/                  # Game screenshots used in README
└── tests/
    └── test_evolution.py        # Automated tests for GP operators, physics, rendering & logs
```

---

## Running Tests

```bash
python tests/test_evolution.py
```

The test suite verifies:
- GP crossover, mutation, depth bounds, round-trip JSON serialization, and intron/contradiction pruning
- Limited ammo, dry fire, and automatic/manual reload mechanics
- Random obstacle generation, Liang-Barsky line of sight, collision sliding, and obstructed-shot steering
- Headless evolution convergence against a reactive Ghost Replay (confirming blind `CHARGE` cannot outscore evolved trees)
- Procedural audio synthesis, responsive viewport scaling, and headless rendering across all themes, styles, and game states
- JSONL telemetry logging and diagnostic report generation
