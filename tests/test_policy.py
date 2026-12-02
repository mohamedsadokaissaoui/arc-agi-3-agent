"""Policy tests on a tiny synthetic game: no ARC files, no framework, no Kaggle."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("my_agent", Path(__file__).resolve().parents[1] / "agent" / "my_agent.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


class Corridor:
    """A 12x12 room in a 64x64 frame: move the yellow pixel (actions 1-4) onto the green one.

    Row 63 is a step counter that grows by one pixel per action, like many
    ARC-AGI-3 games; touching red resets you (GAME_OVER).
    """

    def __init__(self, goal=(21, 30), lava=((25, 25), (22, 29))):
        self.goal, self.lava = goal, set(lava)
        self.reset()

    def reset(self):
        self.pos, self.t, self.over = [30, 21], 0, False

    def frame(self):
        g = np.zeros((64, 64), np.int16)
        for r, c in self.lava:
            g[r, c] = 2
        g[self.goal] = 3
        g[tuple(self.pos)] = 4
        g[63, : min(self.t, 64)] = 5
        return g

    def step(self, a):
        if a == 0:
            self.reset()
            return "NOT_FINISHED"
        dr, dc = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}.get(a, (0, 0))
        self.pos = [min(31, max(20, self.pos[0] + dr)), min(31, max(20, self.pos[1] + dc))]   # 12x12 room
        self.t += 1
        if tuple(self.pos) in self.lava:
            return "GAME_OVER"
        return "WIN" if tuple(self.pos) == self.goal else "NOT_FINISHED"


def run(env, steps=6000):
    pol, state = A.FrameGraphPolicy(), "NOT_FINISHED"
    for i in range(steps):
        a, _ = pol.act(env.frame(), state, 0, [1, 2, 3, 4])
        state = env.step(a)
        if state == "WIN":
            return i + 1, pol
    return None, pol


def test_ticker_mask_ignores_step_counter():
    t, g = A.TickerMask(), np.zeros((64, 64), np.int16)
    for i in range(10):
        h = g.copy()
        h[63, i] = 5
        t.update(g, h)
        g = h
    assert t.mask[63].all() and not t.mask[30].any()
    a, b = g.copy(), g.copy()
    b[63, 20] = 5
    assert t.key(a) == t.key(b)


def test_objects_finds_small_objects_and_skips_background():
    g = np.zeros((64, 64), np.int16)
    g[5:8, 5:8] = 3
    g[40, 40] = 7
    objs = A.objects(g)
    assert {o[2] for o in objs} == {3, 7}
    for x, y, c, _ in objs:
        assert g[y, x] == c


def test_agent_reaches_goal_despite_counter_and_lava():
    n, pol = run(Corridor())
    assert n is not None, "agent never reached the goal"
    assert len(pol.m.graph) <= 12 * 12, "state graph did not close (counter not masked?)"
