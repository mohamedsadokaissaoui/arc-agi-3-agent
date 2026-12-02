"""
FrameGraph: a training-free exploration agent for ARC-AGI-3.

The game gives no instructions, so the agent treats every level as an unknown
deterministic state machine and maps it as it plays:

  1. PERCEIVE   take the last 64x64 frame, mask pixels that change on almost
                every step (step counters, timers), and hash what is left
                -> one node per distinct game state.
  2. PROPOSE    list the actions worth trying in that state: the advertised
                keyboard actions, plus one click per visible object
                (connected components of one colour; background ignored).
  3. ORDER      try untried actions first, ordered by what has worked so far
                in this game (actions that changed the frame, objects whose
                clicks changed the frame).
  4. NAVIGATE   when the current state has nothing left to try, BFS through
                the known graph to the nearest state that does, and walk there.
  5. LEARN      remember edges that kill you (GAME_OVER) and never take them
                again; RESET when stuck; start a fresh graph on each new level
                while keeping the per-game action statistics.

No model, no GPU, no training data: everything is learned online, per game.

This file is self-contained because scripts/build_notebook.py splices it into
the Kaggle submission notebook. The policy (`FrameGraphPolicy`) has no
framework dependency, so it can be tested directly against the `arc-agi`
environments (scripts/evaluate_public.py); `MyAgent` adapts it to the official
ARC-AGI-3-Agents `Agent` interface.
"""
from __future__ import annotations

import hashlib
import time
from collections import deque
from typing import Any, Optional

import numpy as np

try:  # inside the official framework (locally via play_local.py, or on Kaggle)
    from arcengine import FrameData, GameAction, GameState
    from agents.agent import Agent
except Exception:  # pragma: no cover - lets the policy be imported on its own
    Agent = object  # type: ignore
    FrameData = GameAction = GameState = None  # type: ignore

RESET, CLICK = 0, 6
SIMPLE = (1, 2, 3, 4, 5, 7)


# --------------------------------------------------------------------- perception
def last_grid(frame: Any) -> Optional[np.ndarray]:
    """The newest 64x64 grid of a FrameData.frame (a list of animation grids)."""
    if frame is None or len(frame) == 0:
        return None
    g = np.asarray(frame[-1], dtype=np.int16)
    return g if g.ndim == 2 else None


def objects(grid: np.ndarray, max_objects: int = 96) -> list[tuple[int, int, int, int]]:
    """Connected components (4-neighbour, same colour), background ignored.

    Returns (x, y, colour, area) with (x, y) a pixel inside the object close to its
    centroid. Colours are visited round-robin (rarest colour first) so that every
    kind of object gets clicked early, instead of exhausting one colour first.
    """
    h, w = grid.shape
    seen = np.zeros_like(grid, dtype=bool)
    colour_area = np.bincount(grid.ravel(), minlength=16)
    background = set(np.argsort(colour_area)[::-1][:1].tolist())
    out = []
    for y0 in range(h):
        for x0 in range(w):
            if seen[y0, x0]:
                continue
            c = int(grid[y0, x0])
            stack, pix = [(y0, x0)], []
            seen[y0, x0] = True
            while stack:
                y, x = stack.pop()
                pix.append((y, x))
                for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if 0 <= yy < h and 0 <= xx < w and not seen[yy, xx] and grid[yy, xx] == c:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
            area = len(pix)
            if c in background or area > 0.25 * h * w:
                continue
            p = np.array(pix)
            cy, cx = p.mean(0)
            k = int(np.argmin((p[:, 0] - cy) ** 2 + (p[:, 1] - cx) ** 2))
            out.append((int(p[k, 1]), int(p[k, 0]), c, area))
    groups: dict[int, list] = {}
    for o in sorted(out, key=lambda o: o[3]):
        groups.setdefault(o[2], []).append(o)
    order = sorted(groups, key=lambda c: colour_area[c])
    rr = []
    while any(groups[c] for c in order) and len(rr) < max_objects:
        for c in order:
            if groups[c]:
                rr.append(groups[c].pop(0))
    return rr[:max_objects]


class TickerMask:
    """Clocks are not state.

    Many games draw a step counter / energy bar along an edge that grows by one
    pixel per action. Hashing it would make every frame unique and the state
    graph would never close. Two rules learn what to ignore:
      * edge band: rows/cols within 4 px of the border that change on >= 60%
        of transitions are masked entirely;
      * per pixel: pixels that change on >= 80% of transitions are masked.
    """

    EDGE = 4

    def __init__(self, shape=(64, 64)):
        self.shape = shape
        self.changes = np.zeros(shape, dtype=np.int32)
        self.row_changes = np.zeros(shape[0], dtype=np.int32)
        self.col_changes = np.zeros(shape[1], dtype=np.int32)
        self.n = 0
        self.mask = np.zeros(shape, dtype=bool)

    def update(self, before: np.ndarray, after: np.ndarray) -> None:
        if before.shape != after.shape or before.shape != self.shape:
            return
        d = before != after
        self.changes += d
        self.row_changes += d.any(1)
        self.col_changes += d.any(0)
        self.n += 1
        if self.n >= 6:
            m = self.changes >= 0.8 * self.n
            h, w = self.shape
            for r in range(h):
                if (r < self.EDGE or r >= h - self.EDGE) and self.row_changes[r] >= 0.6 * self.n:
                    m[r, :] = True
            for c in range(w):
                if (c < self.EDGE or c >= w - self.EDGE) and self.col_changes[c] >= 0.6 * self.n:
                    m[:, c] = True
            self.mask = m

    def changed(self, before: np.ndarray, after: np.ndarray) -> bool:
        if before.shape != after.shape:
            return True
        return bool(((before != after) & ~self.mask).any())

    def key(self, grid: np.ndarray) -> str:
        g = np.where(self.mask, -1, grid).astype(np.int8)
        return hashlib.blake2b(g.tobytes(), digest_size=12).hexdigest()


# --------------------------------------------------------------------- policy
Action = tuple[int, Optional[tuple[int, int]]]  # (action id, click xy or None)


class Node:
    __slots__ = ("untried", "edges", "grid")

    def __init__(self, untried: list[Action], grid: np.ndarray):
        self.untried = untried
        self.edges: dict[Action, str] = {}
        self.grid = grid


class LevelMap:
    """Everything the agent knows about one level."""

    def __init__(self) -> None:
        self.ticker = TickerMask()
        self.graph: dict[str, Node] = {}
        self.dead: set[tuple[str, Action]] = set()
        self.deaths: dict[tuple[str, Action], int] = {}
        self.win: Optional[tuple[str, Action]] = None   # (state, action) that cleared the level


class FrameGraphPolicy:
    def __init__(self, seed: int = 0) -> None:
        self.stats: dict[int, list[int]] = {}        # action id -> [tries, frame changed]
        self.click_colour: dict[int, list[int]] = {}  # colour -> [clicks, frame changed]
        self.maps: dict[int, LevelMap] = {}
        self.level = -1
        self.plan: deque[Action] = deque()
        self.prev: Optional[tuple[str, Action, np.ndarray]] = None
        self.rng = np.random.default_rng(seed)

    # ----------------------------------------------------------------- bookkeeping
    @property
    def m(self) -> LevelMap:
        return self.maps.setdefault(self.level, LevelMap())

    def _score(self, a: Action, grid: np.ndarray) -> float:
        aid, xy = a
        if aid == CLICK and xy is not None:
            t, ok = self.click_colour.get(int(grid[xy[1], xy[0]]), [0, 0])
        else:
            t, ok = self.stats.get(aid, [0, 0])
        prior = 0.6 if aid != 7 else 0.2          # undo last: rarely makes progress
        return (ok + prior) / (t + 1.0)

    def _candidates(self, grid: np.ndarray, available: list[int]) -> list[Action]:
        acts: list[Action] = [(a, None) for a in SIMPLE if a in available]
        if CLICK in available:
            acts += [(CLICK, (x, y)) for x, y, _, _ in objects(grid)]
        acts.sort(key=lambda a: -self._score(a, grid))
        return acts

    def _node(self, key: str, grid: np.ndarray, available: list[int]) -> Node:
        g = self.m.graph
        if key not in g:
            g[key] = Node(self._candidates(grid, available), grid)
        return g[key]

    def _rekey(self) -> None:
        """The clock mask changed: merge states that are now identical."""
        m = self.m
        remap = {k: m.ticker.key(n.grid) for k, n in m.graph.items()}
        graph: dict[str, Node] = {}
        for k, n in m.graph.items():
            nk = remap[k]
            if nk not in graph:
                graph[nk] = n
            else:
                tgt = graph[nk]
                tgt.untried = [a for a in tgt.untried if a not in n.edges]
                for a, v in n.edges.items():
                    tgt.edges.setdefault(a, v)
        for n in graph.values():
            n.edges = {a: remap.get(v, v) for a, v in n.edges.items()}
        m.graph = graph
        m.dead = {(remap.get(k, k), a) for k, a in m.dead}
        if m.win:
            m.win = (remap.get(m.win[0], m.win[0]), m.win[1])
        self.plan.clear()

    def _bfs(self, src: str, goal) -> Optional[list[Action]]:
        g, dead = self.m.graph, self.m.dead
        prev: dict[str, tuple[str, Action]] = {src: (src, (RESET, None))}
        q = deque([src])
        while q:
            u = q.popleft()
            if goal(u) and u != src:
                path = []
                while u != src:
                    p, a = prev[u]
                    path.append(a)
                    u = p
                return path[::-1]
            if u not in g:
                continue
            for a, v in g[u].edges.items():
                if v not in prev and (u, a) not in dead:
                    prev[v] = (u, a)
                    q.append(v)
        return None

    # ----------------------------------------------------------------- main step
    def act(self, grid: Optional[np.ndarray], state: str, levels: int,
            available: list[int]) -> Action:
        if grid is None or state == "NOT_PLAYED":
            self.prev = None
            return (RESET, None)

        if levels != self.level:
            if levels > self.level and self.prev is not None and self.level in self.maps:
                pkey, pact, _ = self.prev                  # the move that cleared the level
                self.maps[self.level].win = (pkey, pact)
            self.level = levels
            self.plan.clear()
            self.prev = None
        m = self.m

        # learn from the transition we just made
        if self.prev is not None:
            pkey, pact, pgrid = self.prev
            before = m.ticker.mask.sum()
            m.ticker.update(pgrid, grid)
            if m.ticker.mask.sum() != before:
                self._rekey()
                pkey = m.ticker.key(pgrid)
            changed = m.ticker.changed(pgrid, grid)
            if pact[0] == CLICK and pact[1] is not None:
                s = self.click_colour.setdefault(int(pgrid[pact[1][1], pact[1][0]]), [0, 0])
            else:
                s = self.stats.setdefault(pact[0], [0, 0])
            s[0] += 1
            s[1] += int(changed)
            if state == "GAME_OVER":
                # a death can also come from a timer running out, so an edge is only
                # banned once it has killed us twice
                m.deaths[(pkey, pact)] = m.deaths.get((pkey, pact), 0) + 1
                if m.deaths[(pkey, pact)] >= 2:
                    m.dead.add((pkey, pact))
            elif pkey in m.graph:
                m.graph[pkey].edges[pact] = m.ticker.key(grid)

        if state == "GAME_OVER":
            self.plan.clear()
            self.prev = None
            return (RESET, None)

        key = m.ticker.key(grid)
        node = self._node(key, grid, available)

        def go(a: Action) -> Action:
            self.prev = (key, a, grid)
            return a

        # follow a plan only while the world behaves as the map predicts
        if self.plan:
            a = self.plan.popleft()
            if a in node.edges or (m.win and m.win == (key, a)):
                return go(a)
            self.plan.clear()

        # 0. this level was solved before (we fell back to it): replay the win
        if m.win:
            wkey, wact = m.win
            if key == wkey:
                return go(wact)
            path = self._bfs(key, lambda u: u == wkey)
            if path:
                self.plan = deque(path[1:] + [wact])
                return go(path[0])

        # 1. something new to try right here
        while node.untried:
            a = node.untried.pop(0)
            if (key, a) not in m.dead:
                return go(a)

        # 2. walk to the nearest state with untried actions
        path = self._bfs(key, lambda u: bool(m.graph[u].untried) if u in m.graph else False)
        if path:
            self.plan = deque(path[1:])
            return go(path[0])

        # 3. nothing left reachable: random safe move (a voluntary RESET can restart the whole game)
        safe = [a for a in node.edges if (key, a) not in m.dead] or [(a, None) for a in available if a != RESET and a != CLICK] \
            or [(CLICK, (int(self.rng.integers(64)), int(self.rng.integers(64))))]
        return go(safe[int(self.rng.integers(len(safe)))])


# --------------------------------------------------------------------- framework adapter
class MyAgent(Agent):  # type: ignore[misc]
    """ARC-AGI-3-Agents wrapper around FrameGraphPolicy."""

    MAX_ACTIONS = 4000          # per game; the leaderboard also stops at 5x human per level
    TIME_BUDGET_S = 600         # per game, wall clock

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.policy = FrameGraphPolicy()
        self.t0 = time.time()

    @property
    def name(self) -> str:
        return f"{super().name}.framegraph"

    def is_done(self, frames: list, latest_frame) -> bool:
        return (latest_frame.state is GameState.WIN
                or time.time() - self.t0 > self.TIME_BUDGET_S)

    def choose_action(self, frames: list, latest_frame):
        aid, xy = self.policy.act(
            last_grid(latest_frame.frame),
            latest_frame.state.name,
            int(getattr(latest_frame, "levels_completed", 0) or 0),
            [int(getattr(a, "value", a)) for a in (latest_frame.available_actions or [])],
        )
        action = GameAction.from_id(aid) if hasattr(GameAction, "from_id") else GameAction(aid)
        if action.is_complex():
            x, y = xy if xy is not None else (32, 32)
            action.set_data({"x": int(x), "y": int(y)})
            action.reasoning = {"why": "framegraph: click object"}
        else:
            action.reasoning = "framegraph"
        return action
