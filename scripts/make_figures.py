"""Figures for the README, from the saved evaluation reports and one real exploration run.

    .venv/bin/python scripts/make_figures.py            # needs reports/*.json
    .venv/bin/python scripts/make_figures.py --map tu93 # also plays one game to draw its state map
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
matplotlib.rcParams["font.family"] = "DejaVu Sans"
OUT = ROOT / "assets"


def results_chart():
    runs = [("random actions · 5× budget", "random_5x.json", "#adb5bd"),
            ("FrameGraph · 5× budget (leaderboard rule)", "framegraph_5x.json", "#1971c2"),
            ("FrameGraph · 50× budget", "framegraph_50x.json", "#74c0fc")]
    data = {lab: {g["game"]: g for g in json.load(open(ROOT / "reports" / f))["games"]} for lab, f, _ in runs}
    games = sorted(data[runs[0][0]])
    n_lv = [data[runs[0][0]][g]["levels"] for g in games]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(games))
    w = 0.27
    ax.bar(x, n_lv, 0.85, color="#f1f3f5", zorder=0, label="levels in the game")
    for i, (lab, _, col) in enumerate(runs):
        ax.bar(x + (i - 1) * w, [data[lab][g]["solved"] for g in games], w, color=col, label=lab, zorder=2)
    ax.set_xticks(x, games, rotation=60, fontsize=8)
    ax.set_ylabel("levels cleared")
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "results_levels.png", dpi=200)
    plt.close(fig)


def state_map(game: str, env_dir: str, mult: float = 50.0):
    import networkx as nx
    sys.path.insert(0, str(ROOT / "scripts"))
    import evaluate_public as E  # noqa: E402
    import arc_agi
    from arc_agi import OperationMode

    logging.disable(logging.CRITICAL)
    mod = E.load_policy_module()
    sys.modules["my_agent"] = mod
    arc = arc_agi.Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=env_dir)
    human = E.baselines(env_dir)[game]
    pol = mod.FrameGraphPolicy()
    E.play(arc, game, pol, human, mult)
    lv = max(k for k, m in pol.maps.items() if m.win) if any(m.win for m in pol.maps.values()) else 0
    m = pol.maps[lv]
    G = nx.DiGraph()
    for u, n in m.graph.items():
        G.add_node(u)
        for a, v in n.edges.items():
            if v != u:
                G.add_edge(u, v)
    U = G.to_undirected()
    pos = nx.kamada_kawai_layout(U) if U.number_of_nodes() < 1500 else nx.spring_layout(U, seed=0)
    fig, ax = plt.subplots(figsize=(7, 7))
    nx.draw_networkx_edges(U, pos, ax=ax, width=0.5, edge_color="#adb5bd")
    frontier = [u for u, n in m.graph.items() if n.untried]
    nx.draw_networkx_nodes(U, pos, ax=ax, node_size=12, node_color="#1971c2", linewidths=0)
    nx.draw_networkx_nodes(U, pos, ax=ax, nodelist=[u for u in frontier if u in pos], node_size=14, node_color="#ff8787", linewidths=0)
    dead_src = {k for k, _ in m.dead if k in pos}
    nx.draw_networkx_nodes(U, pos, ax=ax, nodelist=list(dead_src), node_size=40, node_color="#e03131", node_shape="x")
    if m.win and m.win[0] in pos:
        nx.draw_networkx_nodes(U, pos, ax=ax, nodelist=[m.win[0]], node_size=160, node_color="#2f9e44", node_shape="*")
    ax.set_axis_off()
    ax.set_title(f"{game} · level {lv + 1}: {U.number_of_nodes()} states mapped "
                 f"({len(frontier)} still with untried actions)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"state_map_{game}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--map", default=None)
    p.add_argument("--env-dir", default=str(ROOT / "environment_files"))
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    results_chart()
    if a.map:
        state_map(a.map, a.env_dir)
