<div align="center">

# 🕹️ FrameGraph · an ARC-AGI-3 agent

**A training-free agent that maps each game as a graph of states while it plays. Late submission to the Kaggle ARC Prize 2026 · ARC-AGI-3 competition**

[Kaggle competition ↗](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3) &nbsp;·&nbsp; [official starter kit ↗](https://github.com/arcprize/ARC-AGI-3-Kaggle-Starter)

![ARC Prize](https://img.shields.io/badge/ARC%20Prize-2026-6c8ef5?style=flat-square)
![ARC-AGI-3](https://img.shields.io/badge/ARC--AGI--3-interactive%20games-2d333b?style=flat-square)
![late](https://img.shields.io/badge/submission-late%20(after%20deadline)-2d333b?style=flat-square)
![CPU](https://img.shields.io/badge/CPU%20only-no%20model%2C%20no%20training-2d333b?style=flat-square)
![tests](https://img.shields.io/badge/tests-pytest-2d333b?style=flat-square)
![license](https://img.shields.io/badge/license-MIT-2d333b?style=flat-square)

<br>

<img src="assets/framegraph.png" width="100%" alt="FrameGraph: perceive (clock mask, hash), map the level as a state graph, decide (replay win, untried action, walk to frontier, random safe move), act">
<br><sub>editable source: <a href="assets/framegraph.excalidraw"><code>assets/framegraph.excalidraw</code></a> (open at <a href="https://excalidraw.com">excalidraw.com</a>)</sub>

</div>

---

> **Status.** This is a **late submission**. It was built and submitted after the competition deadline, so it is scored by Kaggle but does **not** count on the leaderboard. Every number below was measured **locally, on the 25 public development games**, with [`scripts/evaluate_public.py`](scripts/evaluate_public.py). Public games are not the hidden evaluation set, so expect the hidden score to be different (usually lower).
>
> | | score |
> |---|---|
> | public games, leaderboard budget (5× human per level) | **0.31** (random: 0.19) |
> | Kaggle hidden set (late submission) | *added once Kaggle has scored it* |

## TL;DR

- **The task.** ARC-AGI-3 games come with no instructions. The agent sees a 64×64 frame, picks moves, clicks or undo, and has to work out the goal by playing. Each level is scored on **how many actions you need compared with a human**, squared, and the agent is stopped after 5× the human count.
- **The idea.** Treat every level as an unknown, mostly deterministic **state machine** and **map it while playing**. Each distinct frame becomes a node and each action that changes it becomes an edge. Try untried actions, walk back through the map to the nearest state that still has some, never repeat a move that killed you twice, and replay the winning move if the game drops you back to a level you already cleared.
- **What made it work at all.** Many games draw a **step counter** along an edge that grows by one pixel per action. Without masking it, every frame is new and the map never closes. A small clock detector fixes that.
- **Results (public games, offline).** At the leaderboard's 5× budget it clears 4 levels out of 183 (score 0.31), against 1 level for random play (0.19). Given 50× the budget it clears **15 levels in 12 games**, which shows where the method stands: it can solve levels, but too slowly for the leaderboard rule.

## Contents

1. [ARC-AGI-3 in one minute](#1--arc-agi-3-in-one-minute)
2. [How FrameGraph works](#2--how-framegraph-works)
3. [Results on the public games](#3--results-on-the-public-games)
4. [What I learned](#4--what-i-learned)
5. [Repository](#5--repository)
6. [Run it, and make a late submission](#6--run-it-and-make-a-late-submission)
7. [Next steps](#7--next-steps)
8. [Credits & license](#8--credits--license)

---

## 1 · ARC-AGI-3 in one minute

| | |
|---|---|
| **Observation** | a 64×64 grid, 16 colours, sometimes several animation frames per step |
| **Actions** | `ACTION1–4` (usually directions), `ACTION5` (interact), `ACTION6` (click at x, y), `ACTION7` (undo), `RESET`; each game advertises which ones it accepts |
| **Structure** | each game has 6–10 levels; level 1 is a tutorial, later levels build on it |
| **Level score** | $\min\left(1, (h/a)^2\right)$, with $h$ the human baseline actions and $a$ the agent's |
| **Game score** | level-weighted mean (level $k$ has weight $k$); unsolved levels count 0 |
| **Budget** | play stops after **5× the human action count** on a level |
| **Submission** | a Kaggle notebook. Kaggle reruns it offline against the hidden games |

Because of the square, a level solved in twice the human's actions is worth only 25 %. Exploring costs points, and failing to explore costs everything.

---

## 2 · How FrameGraph works

Everything lives in one file, [`agent/my_agent.py`](agent/my_agent.py) (about 380 lines, numpy only). `FrameGraphPolicy` is the algorithm. `MyAgent` adapts it to the official `ARC-AGI-3-Agents` interface used on Kaggle.

### 2.1 Perceive: frame → state id

1. Take the **last** grid of the step's animation.
2. **Clock mask.** Rows or columns within 4 px of the border that change on ≥ 60 % of steps are ignored, and so is any pixel that changes on ≥ 80 % of steps. These are step counters, timers and energy bars.
3. **Hash** the masked frame (`blake2b`) to get the state id.
4. If the mask grows, all known states are **re-hashed and merged**, because two states that differed only by the counter are the same state.

```text
ls20, ACTION2 into a wall:   changed 2 px · rows 61–62 · one new column each step   ← the counter
ls20, ACTION1 (a real move): changed 52 px                                           ← the game
```

### 2.2 Propose: what can be tried here

- The advertised keyboard actions.
- For click games, **one click per object**. An object is a connected component of one colour, with the dominant background colour skipped. Clicks are ordered **round-robin by colour, rarest colour first**, so every kind of object gets tried early. On `ft09` the clickable tiles are a common colour, and plain "rarest first" never reached them.
- Candidates are ordered by **what has changed the frame before in this game**: per-action and per-click-colour success counts.

### 2.3 Map: one graph per level

| element | meaning |
|---|---|
| node | a state id (masked frame) and the actions not tried yet |
| edge | an action that took state $s$ to $s'$ |
| dead edge | an action that ended in `GAME_OVER` **twice**. Once could have been the timer running out, so one death isn't enough to ban it |
| win edge | the (state, action) that cleared the level |

Maps are kept **per level**. Some games send you back to level 1 when you run out of lives. The agent then reuses the old map and replays the remembered win, instead of exploring it again.

### 2.4 Decide: the first rule that applies

1. **Replay the known win**: if this level was cleared before, BFS to the winning state and take the winning action.
2. **Try an untried action here.**
3. **Walk to the frontier**: BFS through the map to the nearest state that still has untried actions.
4. **Random safe move.** Never a voluntary `RESET`: on some games it restarts the whole game.

`GAME_OVER` → `RESET`, which returns to the start of the same level, with the map kept.

<p align="center">
  <img src="assets/state_map_tu93.png" width="62%" alt="state graph that the agent built for tu93 level 3">
  <br><sub>A real map built by the agent on public game <code>tu93</code>, level 3: 97 states. Blue = explored, pink = still has untried actions, green star = the state from which the agent cleared the level.</sub>
</p>

---

## 3 · Results on the public games

All 25 public development games, offline, same harness and scoring for every row. The harness ([`scripts/evaluate_public.py`](scripts/evaluate_public.py)) applies the rules from [§1](#1--arc-agi-3-in-one-minute) with the human baselines shipped in each game's `metadata.json`.

| agent | budget per level | score (0–100) | levels cleared | actions | CPU time |
|---|---|---|---|---|---|
| uniform random | 5× human | 0.19 | 1 / 183 | 4,437 | 1 s |
| **FrameGraph** | **5× human (leaderboard rule)** | **0.31** | **4 / 183** | 4,940 | 8 s |
| FrameGraph | 50× human | 0.35 | 15 / 183 | 65,026 | 87 s |

<p align="center"><img src="assets/results_levels.png" width="100%" alt="levels cleared per public game"></p>

Levels cleared with the 50× budget, and the actions needed compared with the human baseline:

| game | levels | agent actions per level | human |
|---|---|---|---|
| tu93 | 3 / 9 | 383 · 42 · 741 | 19 · 16 · 34 |
| vc33 | 2 / 7 | 65 · 732 | 7 · 18 |
| lp85 | 1 / 8 | **7** | 17 |
| tn36 | 1 / 7 | **14** | 32 |
| lf52 | 1 / 10 | 45 | 32 |
| sc25 | 1 / 6 | 109 | 36 |
| r11l · su15 · ls20 · cd82 · sp80 · m0r0 | 1 each | 189 – 1,479 | 22 – 55 |

On lp85 and tn36 the agent beats the human baseline on level 1. Everywhere else it is 1.4× to 50× slower than a human. That gap is exactly what the 5× rule punishes.

Raw per-game results: [`reports/`](reports/).

---

## 4 · What I learned

- **State identity is most of the problem.** The first version created a "new" state on every step because of the counters, and the map never closed. Masking edge clocks took ls20 from never clearing level 1 to clearing it.
- **`RESET` is not harmless.** On some games it restarts the whole game, not the level. The agent now resets only after `GAME_OVER`.
- **Deaths are ambiguous.** Dying right after an action doesn't mean the action was deadly, because a timer may have run out. Banning an edge after one death poisoned the map.
- **Click puzzles blow up.** In games like ft09, every click changes the board and creates a new state with dozens of new clicks to try. Blind graph search cannot find the right combination within 5× a human.
- **Being slower than a human costs a lot.** The score is squared, so clearing a level in 10× the human's actions earns 1 %. The bottleneck is **inferring the goal**, not navigating to it.

---

## 5 · Repository

```text
.
├── agent/my_agent.py            # FrameGraphPolicy (the algorithm) + MyAgent (framework adapter)
├── scripts/
│   ├── evaluate_public.py       # offline scoring on the public games (leaderboard-style budget)
│   ├── make_figures.py          # charts + state-map figure from a real run
│   ├── play_local.py            # run through the official framework, exactly like Kaggle   ┐
│   ├── build_notebook.py        # splice my_agent.py into the Kaggle notebook (CPU)          │ from the official
│   └── slim_framework.py        # trim the framework's LLM imports                           ┘ starter kit
├── notebooks/kernel-metadata.json
├── tests/test_policy.py         # synthetic game with a step counter and lava (no game files needed)
├── reports/                     # framegraph_5x.json · framegraph_50x.json · random_5x.json
├── assets/                      # diagram (+ .excalidraw), results chart, state map
├── Makefile
├── LICENSE · THIRD_PARTY_NOTICES.md
└── README.md
```

Not committed (see `.gitignore`): the public game files (`environment_files/`), the cloned framework (`vendor/`), Kaggle credentials, and the generated notebook.

---

## 6 · Run it, and make a late submission

Needs **Python 3.12** (required by `arc-agi`), git, and a Kaggle account that has accepted the competition rules.

```bash
make setup          # venv, arc-agi, kaggle CLI, clone the official ARC-AGI-3-Agents framework
make test           # unit tests on a synthetic game
make play-local     # play every public game through the official framework (downloads them once)
make eval-public    # leaderboard-style score on the public games  → reports/framegraph_5x.json
make eval-random    # same for a random baseline                    → reports/random_5x.json
```

**Late submission on Kaggle**

1. Put your Kaggle API token in `.kaggle/access_token` (Kaggle → Settings → API → Create New Token).
2. In `notebooks/kernel-metadata.json`, replace `REPLACE_WITH_YOUR_USERNAME` with your Kaggle username.
3. `make submit`: builds `notebooks/submission.ipynb` from `agent/my_agent.py` (CPU, internet off) and pushes it.
4. `make status` until the run is `complete`.
5. Open the notebook on kaggle.com → **Submit to Competition** → choose `submission.parquet`. If the competition accepts late submissions, Kaggle labels it **late**: it gets a score but no leaderboard rank.
6. Put the score in the Status table at the top of this README.

---

## 7 · Next steps

- **Goal inference.** Learn what "progress" looks like from the levels already cleared, such as which object moved where, and steer exploration toward similar changes instead of searching breadth-first.
- **Object-level states.** Describe a state by objects and their positions instead of raw pixels, so equivalent states merge and the maps get much smaller.
- **Click puzzles.** Learn which clicks act as toggles and treat the board as a constraint problem instead of a graph.
- **Cross-level transfer.** Later levels reuse earlier mechanics, so carry over the actions and click targets that worked.

---

## 8 · Credits & license

- The Kaggle plumbing (`Makefile`, `scripts/play_local.py`, `scripts/build_notebook.py`, `scripts/slim_framework.py`, `notebooks/kernel-metadata.json`) comes from ARC Prize's [ARC-AGI-3-Kaggle-Starter](https://github.com/arcprize/ARC-AGI-3-Kaggle-Starter), lightly adapted (CPU notebook, extra `make` targets).
- The agent interface is the official [ARC-AGI-3-Agents](https://github.com/arcprize/ARC-AGI-3-Agents) framework (MIT, © ARC Prize). It is cloned by `make setup` and not committed here.
- The games and the `arc-agi` / `arcengine` packages are by the ARC Prize Foundation. No game files are included in this repository.
- The agent, evaluation harness, tests and figures are my own work, released under the [MIT license](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<div align="center"><sub>Mohamed Sadok Aissaoui · ENSTA Paris / École Polytechnique</sub></div>
