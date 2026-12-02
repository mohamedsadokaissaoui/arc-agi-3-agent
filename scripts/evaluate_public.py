"""Evaluate the agent on the public ARC-AGI-3 development games, fully offline.

Mirrors the leaderboard rules as closely as the public data allows:
  * an agent is stopped on a level after 5x the human baseline actions for that level,
  * level score  = min(1, (human / agent)^2),
  * game score   = level-weighted mean (level k has weight k), unsolved levels count 0,
  * total score  = mean over games.

Usage (after `make setup` and placing the public games in ./environment_files):
    .venv/bin/python scripts/evaluate_public.py                  # all games, FrameGraph
    .venv/bin/python scripts/evaluate_public.py --policy random  # random baseline
    .venv/bin/python scripts/evaluate_public.py --game ls20,ft09 --out reports/run.json
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
logging.disable(logging.CRITICAL)

import arc_agi  # noqa: E402
from arc_agi import OperationMode  # noqa: E402
from arcengine import GameAction  # noqa: E402


def load_policy_module():
    spec = importlib.util.spec_from_file_location("my_agent", ROOT / "agent" / "my_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, grid, state, levels, available):
        if grid is None or state in ("NOT_PLAYED", "GAME_OVER"):
            return (0, None)
        a = self.rng.choice([x for x in available if x != 0] or [1])
        return (a, (self.rng.randrange(64), self.rng.randrange(64)) if a == 6 else None)


def baselines(env_dir: str) -> dict[str, list[int]]:
    out = {}
    for p in glob.glob(os.path.join(env_dir, "*", "*", "metadata.json")):
        m = json.load(open(p))
        out[m["game_id"].split("-")[0]] = m.get("baseline_actions") or []
    return out


def play(arc, gid, policy, human, mult=5.0):
    mod = sys.modules.get("my_agent")
    env = arc.make(gid)
    fr = env.reset()
    n_levels = int(fr.win_levels or len(human))
    level_actions, cur, total, t0 = [], 0, 0, time.time()
    while True:
        lvl = int(fr.levels_completed or 0)
        if fr.state.name == "WIN" or len(level_actions) >= n_levels:
            break
        k = len(level_actions)                      # the level we are trying to clear
        cap = mult * human[k] if k < len(human) else 1000
        if cur >= cap:
            break
        grid = mod.last_grid(fr.frame) if mod else np.asarray(fr.frame[-1])
        aid, xy = policy.act(grid, fr.state.name, lvl, [int(a) for a in fr.available_actions])
        data = {"x": int(xy[0]), "y": int(xy[1])} if (aid == 6 and xy) else None
        fr = env.step(GameAction.from_id(aid), data=data)
        cur += 1
        total += 1
        if int(fr.levels_completed or 0) > lvl and int(fr.levels_completed or 0) > len(level_actions):  # new level solved
            level_actions.append(cur)
            cur = 0
    scores = [min(1.0, (h / a) ** 2) for h, a in zip(human, level_actions)]
    weights = list(range(1, n_levels + 1))
    game_score = sum(w * s for w, s in zip(weights, scores)) / sum(weights)
    return dict(game=gid, levels=n_levels, solved=len(level_actions), level_actions=level_actions,
                human=human, level_scores=[round(s, 4) for s in scores], score=round(100 * game_score, 3),
                actions=total, seconds=round(time.time() - t0, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env-dir", default=str(ROOT / "environment_files"))
    p.add_argument("--policy", default="framegraph", choices=["framegraph", "random"])
    p.add_argument("--game", default=None)
    p.add_argument("--mult", type=float, default=5.0, help="per-level cap, x human baseline")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    mod = load_policy_module()
    sys.modules["my_agent"] = mod
    arc = arc_agi.Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=a.env_dir)
    human = baselines(a.env_dir)
    games = sorted(human) if not a.game else [g.strip() for g in a.game.split(",")]
    rows = []
    for g in games:
        pol = mod.FrameGraphPolicy() if a.policy == "framegraph" else RandomPolicy(0)
        r = play(arc, g, pol, human[g], a.mult)
        rows.append(r)
        print(f"{g:6s} levels {r['solved']}/{r['levels']}  score {r['score']:6.2f}  "
              f"actions {r['actions']:5d}  {r['seconds']:5.1f}s", flush=True)
    total = sum(r["score"] for r in rows) / len(rows)
    lv = sum(r["solved"] for r in rows)
    print(f"\nTOTAL  score {total:.2f}  levels {lv}/{sum(r['levels'] for r in rows)}  "
          f"games fully solved {sum(r['solved'] == r['levels'] for r in rows)}/{len(rows)}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(policy=a.policy, mult=a.mult, total=round(total, 3), games=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
