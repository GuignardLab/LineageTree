"""Helpers of ``reconstruction_quality.ipynb``.

The notebook shows how to use ``lineagetree.ReconstructionQuality``. This
module holds what is not about the class itself:

- the dataset: ``fetch_embryo`` downloads it on first use;
- the mistakes: functions that take a lineage tree and return a copy of it
  with one kind of mistake;
- the figures.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from scipy.spatial import KDTree

from lineagetree import LineageTree
from lineagetree.measure.quality_display import (
    PAST,
    SYMBOLS,
    anchor_of,
    by_name,
    lay_out,
    lineage_lines,
    wrong_past,
)

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent / "data"
EMBRYO_FILE = "c.elegans.smoothed.lT"
EMBRYO_URL = f"https://zenodo.org/records/17061487/files/{EMBRYO_FILE}"
EMBRYO_MD5 = "d5575e4f287253ba85c6aca387df932c"


def fetch_embryo(data_dir=DATA_DIR):
    """Return the path of the C. elegans embryo, downloaded on first use.

    Parameters
    ----------
    data_dir : pathlib.Path, default=DATA_DIR
        Where the file is kept.

    Returns
    -------
    pathlib.Path
        The path of the file, ready for ``LineageTree.load``.

    Raises
    ------
    RuntimeError
        If the downloaded file is not the expected one.
    """
    path = Path(data_dir) / EMBRYO_FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        print("downloading the embryo (42 MB) ...")
        urllib.request.urlretrieve(f"{EMBRYO_URL}?download=1", partial)
        if hashlib.md5(partial.read_bytes()).hexdigest() != EMBRYO_MD5:
            partial.unlink()
            raise RuntimeError("The downloaded file is not the expected one.")
        partial.rename(path)
    return path


# --------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------


def find_cell(lT, name, t):
    """Find the node of a cell at a time point.

    Parameters
    ----------
    lT : LineageTree
        A tree with the names of the cells as labels.
    name : str
        The name of the cell, for example ``"ABp"``.
    t : int
        The time point.

    Returns
    -------
    int
        The node.
    """
    return next(n for n in lT.time_nodes[t] if lT.labels[n] == name)


def ancestors(lT, node):
    """List a node and its ancestors.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    node : int
        The node.

    Returns
    -------
    list of int
        The node, then its ancestors, the closest first.
    """
    nodes = [node]
    while lT.predecessor[nodes[-1]]:
        nodes.append(lT.predecessor[nodes[-1]][0])
    return nodes


def time_apart(lT, a, b):
    """Count the time points since two cells had a common ancestor.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    a : int
        A node.
    b : int
        Another node, at the same time point and in the same tree.

    Returns
    -------
    int
        The number of time points.
    """
    common = set(ancestors(lT, a)) & set(ancestors(lT, b))
    return lT.time[a] - max(lT.time[n] for n in common)


def neighbours(lT, t):
    """Pair each cell of a time point with its closest neighbour.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    t : int
        The time point.

    Returns
    -------
    list of tuple of (int, int)
        The pairs, without repetition. Two sisters that were just born are
        left out: exchanging them changes nothing.
    """
    nodes = sorted(lT.time_nodes[t])
    positions = [lT.pos[n] for n in nodes]
    closest = KDTree(positions).query(positions, k=2)[1][:, 1]
    pairs = {
        tuple(sorted((node, nodes[i])))
        for node, i in zip(nodes, closest, strict=True)
    }
    return sorted(
        (a, b) for a, b in pairs if lT.predecessor[a] != lT.predecessor[b]
    )


def some_tracks(lT, number, seed=0):
    """Extract the whole past of a few cells, as an annotator would do.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    number : int
        The number of cells, drawn at random at the last time point.
    seed : int, default=0
        The seed of the draw.

    Returns
    -------
    LineageTree
        The part of the tree made of these cells and of their ancestors.
    """
    rng = np.random.default_rng(seed)
    last = sorted(lT.time_nodes[lT.t_e])
    drawn = rng.choice(last, number, replace=False).tolist()
    return lT.get_subtree({a for node in drawn for a in ancestors(lT, node)})


# --------------------------------------------------------------------------
# Mistakes
# --------------------------------------------------------------------------


def rebuild(lT, predecessor):
    """Build a tree with the cells of another one, and other links.

    Parameters
    ----------
    lT : LineageTree
        The tree the cells come from.
    predecessor : dict of {int: tuple of int}
        The parent of each cell to keep, an empty tuple if it has none.

    Returns
    -------
    LineageTree
        The new tree. The cells keep their ids, time points and positions.
    """
    return LineageTree(
        predecessor=predecessor,
        time={n: lT.time[n] for n in predecessor},
        pos={n: lT.pos[n] for n in predecessor},
    )


def swap(lT, *pairs):
    """Exchange the identities of pairs of cells, from their time point on.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    *pairs : tuple of (int, int)
        The pairs of nodes. The two nodes of a pair are at the same time
        point.

    Returns
    -------
    LineageTree
        A copy with two wrong links per pair.
    """
    parent = dict(lT.predecessor)
    for a, b in pairs:
        parent[a], parent[b] = parent[b], parent[a]
    return rebuild(lT, parent)


def cut(lT, nodes):
    """Remove the link between some nodes and their parents.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    nodes : iterable of int
        The nodes.

    Returns
    -------
    LineageTree
        A copy with one missing link per node.
    """
    return rebuild(lT, dict(lT.predecessor) | dict.fromkeys(nodes, ()))


def cut_tracks(lT, number, largest):
    """Cut some cells in the middle of their life.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    number : int
        The number of cells to cut.
    largest : bool
        Whether to cut the cells with the most descendants, or the ones with
        the fewest.

    Returns
    -------
    LineageTree
        A copy with ``number`` missing links.
    """
    middles = sorted(
        (chain[len(chain) // 2] for chain in lT.all_chains if len(chain) > 2),
        key=lambda n: (len(lT.get_subtree_nodes(n)), n),
        reverse=largest,
    )
    return cut(lT, middles[:number])


def miss(lT, nodes, close_gaps=False):
    """Remove some cells, as if they had not been detected.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    nodes : set of int
        The cells to remove.
    close_gaps : bool, default=False
        Whether the tracks continue over the missed cells.

    Returns
    -------
    LineageTree
        A copy without these cells.
    """
    predecessor = {}
    for node in lT.nodes - nodes:
        parent = lT.predecessor[node]
        while close_gaps and parent and parent[0] in nodes:
            parent = lT.predecessor[parent[0]]
        predecessor[node] = parent if nodes.isdisjoint(parent) else ()
    return rebuild(lT, predecessor)


def delay_divisions(lT, delay):
    """Detect the two daughters of every division as one cell for a while.

    The second daughter is missed for ``delay`` time points, and then starts
    from the first one.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    delay : int
        The number of time points.

    Returns
    -------
    LineageTree
        A copy with late divisions. A division closer than ``delay`` to the
        end of the movie is missed.
    """
    predecessor = dict(lT.predecessor)
    for daughters in lT.successor.values():
        if len(daughters) < 2:
            continue
        first, second = sorted(daughters, key=lT.labels.get)
        for _ in range(delay):
            del predecessor[second]
            if not lT.successor[first] or not lT.successor[second]:
                break
            second = lT.successor[second][0]
            predecessor[second] = (first,)
            first = lT.successor[first][0]
    return rebuild(lT, predecessor)


def add_false_tracks(lT, number, length=10, seed=0):
    """Add short tracks that are not real, starting from real cells.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    number : int
        The number of tracks.
    length : int, default=10
        Their duration, in time points.
    seed : int, default=0
        The seed of the random draws.

    Returns
    -------
    LineageTree
        A copy with ``number`` false divisions.
    """
    rng = np.random.default_rng(seed)
    predecessor = dict(lT.predecessor)
    time, pos = dict(lT.time), dict(lT.pos)
    starts = [
        node
        for node in sorted(lT.nodes)
        if len(lT.successor[node]) == 1 and time[node] <= lT.t_e - length
    ]
    new = max(lT.nodes) + 1
    for node in rng.choice(starts, number, replace=False).tolist():
        for _ in range(length):
            predecessor[new] = (node,)
            time[new] = time[node] + 1
            pos[new] = pos[node] + rng.normal(0, 2, 3)
            node, new = new, new + 1
    return LineageTree(predecessor=predecessor, time=time, pos=pos)


def imitate_tracking(lT, seed=0):
    """Make a copy with all the usual mistakes of an automatic tracking.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    seed : int, default=0
        The seed of the random draws.

    Returns
    -------
    LineageTree
        A copy in which 60 pairs of neighbours are exchanged, 2% of the cells
        are missed (the gaps are closed), 30 false tracks are added,
        positions are not exact, and the cells have other ids.
    """
    rng = np.random.default_rng(seed)
    pairs = []
    for t in rng.choice(np.arange(lT.t_b + 40, lT.t_e), 60, replace=False):
        possible = neighbours(lT, t)
        pairs.append(possible[rng.integers(len(possible))])
    copy = swap(lT, *pairs)
    missed = {n for n in sorted(lT.nodes) if rng.random() < 0.02}
    copy = add_false_tracks(miss(copy, missed, close_gaps=True), 30, seed=seed)
    ids = dict(
        zip(
            sorted(copy.nodes),
            (10**6 + rng.permutation(len(copy.nodes))).tolist(),
            strict=True,
        )
    )
    return LineageTree(
        predecessor={
            ids[n]: tuple(ids[p] for p in parent)
            for n, parent in copy.predecessor.items()
        },
        time={ids[n]: t for n, t in copy.time.items()},
        pos={ids[n]: p + rng.normal(0, 1, 3) for n, p in copy.pos.items()},
    )


def targeted_mistakes(lT):
    """Make nine copies of the C. elegans embryo, with one mistake each.

    Parameters
    ----------
    lT : LineageTree
        The embryo of ``fetch_embryo``.

    Returns
    -------
    dict of {str: LineageTree}
        The copies, by name of the mistake.
    """
    abp, ems, p2 = (find_cell(lT, name, 22) for name in ("ABp", "EMS", "P2"))
    late = max(neighbours(lT, 190), key=lambda pair: time_apart(lT, *pair))
    gut = set(lT.get_subtree_nodes(find_cell(lT, "E", 29)))
    lost = set(lT.time_nodes[100])
    return {
        "Early swap, ABp and EMS": swap(lT, (abp, ems)),
        "Early swap of sisters, EMS and P2": swap(lT, (ems, p2)),
        "Late swap of two neighbours": swap(lT, late),
        "One link cut in ABp": cut(lT, [abp]),
        "One time point lost, tracks cut": miss(lT, lost),
        "One time point lost, gaps closed": miss(lT, lost, close_gaps=True),
        "The gut (E) is not detected": miss(lT, gut),
        "Every division 2 time points late": delay_divisions(lT, 2),
        "100 false tracks": add_false_tracks(lT, 100),
    }


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
WRONG = LinearSegmentedColormap.from_list(
    "wrong", ["#cfcfcf", "#f7b48f", ORANGE, "#a83c08"]
)
LOSS = LinearSegmentedColormap.from_list(
    "loss", ["#ffffff", "#fbd3bd", ORANGE, "#a83c08"]
)
APART = LinearSegmentedColormap.from_list(
    "apart", ["#bcd8f7", BLUE, "#0b3468"]
)
SCORES = {
    "detection_recall": "cells\nfound",
    "detection_precision": "cells\nreal",
    "link_accuracy": "links",
    "division_f1": "divisions",
    "ancestry_score": "ancestry",
    "shape_similarity": "shape",
}
"""The fractions of ``ReconstructionQuality.summary``, with short names."""


def draw_tree(ax, quality, x):
    """Draw the gold standard with the errors of a reconstruction.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Where to draw; time goes down.
    quality : ReconstructionQuality
        The comparison.
    x : dict of {int: float}
        The horizontal position of each node of the gold standard.
    """
    gold = quality.gold_standard
    lines, levels = lineage_lines(gold, gold.nodes, x, wrong_past(quality))
    ax.add_collection(
        LineCollection(
            np.reshape(lines, (-1, 2, 2)),
            array=levels,
            cmap=PAST,
            clim=(0, 1),
            lw=0.7,
        )
    )
    places = {}
    for error in quality.errors(["cells", "links"]):
        point = (x[anchor_of(error)], error.time)
        places.setdefault(error.kind, []).append(point)
    for kind, points in places.items():
        size = 9 if len(points) < 5 else 3
        ax.plot(*np.transpose(points), **SYMBOLS[kind].style(size))
    ax.set(
        xlim=(min(x.values()) - 3, max(x.values()) + 3),
        ylim=(gold.t_e + 3, gold.t_b - 3),
    )
    ax.axis("off")


def plot_trees(qualities):
    """Draw the gold standard once per reconstruction, with its errors.

    Parameters
    ----------
    qualities : dict of {str: ReconstructionQuality}
        The comparisons to the same gold standard, by name.

    Returns
    -------
    matplotlib.figure.Figure
        The figure. The darker a cell, the larger the fraction of its
        ancestors that are wrong. The two lowest scores are written under each
        title.
    """
    gold = next(iter(qualities.values())).gold_standard
    x = lay_out(gold, by_name(gold, gold.roots), gold.nodes)
    n_rows = -(-len(qualities) // 3)
    fig, axes = plt.subplots(
        n_rows, 3, figsize=(13.33, 3 * n_rows + 0.6), squeeze=False
    )
    fig.subplots_adjust(
        0.035, 0.7 / (3 * n_rows + 0.6), 0.99, 0.93, 0.08, 0.32
    )
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, quality) in zip(
        axes.ravel(), qualities.items(), strict=False
    ):
        draw_tree(ax, quality, x)
        summary = quality.summary()
        lowest = sorted(SCORES, key=summary.get)[:2]
        text = [
            f"{SCORES[key]} {write_score(summary[key])}".replace("\n", " ")
            for key in lowest
            if summary[key] < 0.9995
        ]
        ax.set_title(name, fontsize=12.5, loc="left", pad=20)
        ax.text(0, 1.03, "   ".join(text), transform=ax.transAxes, color=SOFT)
    for ax in axes[:, 0]:
        for t in (gold.t_b, (gold.t_b + gold.t_e) // 2, gold.t_e):
            left = ax.get_xlim()[0]
            ax.text(left - 3, t, t, ha="right", va="center", color=SOFT)
    bar = fig.colorbar(
        plt.cm.ScalarMappable(cmap=PAST),
        cax=fig.add_axes([0.24, 0.028, 0.13, 0.013]),
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    bar.ax.set_xticklabels(["0", "half", "all"])
    bar.outline.set_visible(False)
    kinds = ["missed cell", "false cell", "missing link", "wrong link"]
    fig.text(0.23, 0.034, "Ancestors that are wrong", ha="right", va="center")
    fig.legend(
        handles=[Line2D([], [], **SYMBOLS[kind].style(8)) for kind in kinds],
        labels=kinds,
        loc="center left",
        bbox_to_anchor=(0.42, 0.034),
        ncols=len(kinds),
        frameon=False,
        handletextpad=0.1,
    )
    return fig


def write_score(value):
    """Write a score without rounding an imperfect one to 1.

    Parameters
    ----------
    value : float
        The score.

    Returns
    -------
    str
        Two decimals, or more when they are needed to differ from 1.
    """
    if value == 1:
        return "1"
    if round(value, 2) < 1:
        return f"{value:.2f}"
    return f"{value:.3f}" if round(value, 3) < 1 else ">.999"


def plot_scores(qualities):
    """Show the scores of several reconstructions as a table.

    Parameters
    ----------
    qualities : dict of {str: ReconstructionQuality}
        The comparisons, by name.

    Returns
    -------
    matplotlib.figure.Figure
        The figure. The further from 1, the darker.
    """
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(qualities) + 0.8))
    norm = PowerNorm(0.5, 0, 1)
    for i, (name, quality) in enumerate(qualities.items()):
        summary = quality.summary()
        ax.text(-0.15, i + 0.5, name, ha="right", va="center")
        for j, key in enumerate(SCORES):
            value = summary[key]
            color = "#f5f5f5" if value == 1 else LOSS(norm(1 - value))
            ax.add_patch(
                plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, color=color)
            )
            ink = "white" if value < 0.45 else SOFT if value == 1 else INK
            ax.text(
                j + 0.5,
                i + 0.5,
                write_score(value),
                ha="center",
                va="center",
                color=ink,
            )
    for j, label in enumerate(SCORES.values()):
        ax.text(j + 0.5, -0.12, label, ha="center", va="bottom")
    ax.set(xlim=(0, len(SCORES)), ylim=(len(qualities), -0.1))
    ax.axis("off")
    return fig


def plot_swaps(time, score, apart):
    """Show the ancestry score after swaps made at several time points.

    Parameters
    ----------
    time : list of int
        The time point of each swap.
    score : list of float
        The ancestry score after each swap.
    apart : list of int
        The number of time points since the two exchanged cells had a common
        ancestor.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))
    order = np.argsort(apart)
    points = ax.scatter(
        *(np.array(values)[order] for values in (time, score)),
        c=np.array(apart)[order],
        cmap=APART,
        s=28,
    )
    bar = fig.colorbar(points, label="Time points lived apart")
    bar.outline.set_visible(False)
    ax.set(xlabel="Time point of the swap", ylabel="Ancestry score")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    return fig
