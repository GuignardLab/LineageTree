"""Display of the errors of a reconstruction, in time, space and lineage.

These functions are the methods of
[`ReconstructionQuality`][lineagetree.ReconstructionQuality] that show where
the errors are and what they are. The same symbols are used everywhere: the
colour gives what is concerned (a cell, a link or a division) and the shape
gives what is wrong. A hollow circle is something real that was lost, a filled
one is something that is not real, and a cross is a wrong parent. When a cell
has several errors, their symbols are around one another.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from math import ceil
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .quality_errors import (
    Error,
    anchor_of,
    assign_clones,
    choose_kinds,
    is_inside,
    scaled_positions,
)

if TYPE_CHECKING:
    from ..lineage_tree import LineageTree
    from .quality import ReconstructionQuality

INK, SOFT, GRID, GOLD = "#191919", "#666666", "#e4e4e4", "#d6d6d6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
PAST = LinearSegmentedColormap.from_list("past", ["#cdcdcd", "#191919"])
"""From a cell whose past is right to one whose past is completely wrong."""


class _Symbol(NamedTuple):
    """The symbol of a kind of error.

    Attributes
    ----------
    color : str
        Its colour.
    marker : str
        Its shape.
    filled : bool
        Whether it is filled.
    scale : float, default=1
        How large it is compared to the others. The divisions are larger, not
        to be hidden by the other errors of the same cell.
    """

    color: str
    marker: str
    filled: bool
    scale: float = 1

    def style(self, size: float) -> dict:
        """Give the arguments of ``Axes.plot`` that draw the symbol.

        Parameters
        ----------
        size : float
            The diameter, in points, before ``scale`` is applied.

        Returns
        -------
        dict
            The arguments.
        """
        return {
            "ls": "",
            "marker": self.marker,
            "ms": size * self.scale,
            "mfc": self.color if self.filled else "none",
            "mec": "white" if self.filled else self.color,
            "mew": 0.08 * size if self.filled else 0.2 * size,
        }


SYMBOLS = {
    "missed cell": _Symbol(BLUE, "o", False),
    "false cell": _Symbol(BLUE, "o", True),
    "missing link": _Symbol(ORANGE, "o", False),
    "wrong link": _Symbol(ORANGE, "X", True),
    "spurious link": _Symbol(ORANGE, "o", True),
    "missed division": _Symbol(AQUA, "o", False, 1.9),
    "false division": _Symbol(AQUA, "o", True, 1.4),
}
"""The symbol of each kind of error."""
FOCUS = {"marker": "o", "ms": 25, "mfc": "none", "mec": INK, "mew": 1}
"""The circle around the error that is looked at."""


def cell_name(lT: LineageTree, node: int) -> str:
    """Give the name of a cell.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    node : int
        A node of the cell.

    Returns
    -------
    str
        The label of the node, or of the first node of its chain. If there is
        none, the id of this first node, so that a cell always has the same
        name.
    """
    first = lT.get_chain_of_node(node)[0]
    for known in (node, first):
        if (name := lT.labels.get(known, "Unlabeled")) != "Unlabeled":
            return str(name)
    return str(first)


def _shorten(name: str, longest: int = 16) -> str:
    """Cut a name that is too long to be written next to others.

    Parameters
    ----------
    name : str
        The name.
    longest : int, default=16
        The largest number of letters.

    Returns
    -------
    str
        The name, or its beginning.
    """
    return name if len(name) <= longest else name[: longest - 1] + "…"


def by_name(lT: LineageTree, nodes: Iterable[int]) -> list[int]:
    """Sort nodes by label, then by id.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    nodes : iterable of int
        The nodes.

    Returns
    -------
    list of int
        The sorted nodes.
    """
    return sorted(nodes, key=lambda n: (str(lT.labels.get(n, "")), n))


def lay_out(
    lT: LineageTree, clones: Iterable[int], shown: Collection[int]
) -> dict[int, float]:
    """Give a horizontal position to the cells of some clones.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    clones : iterable of int
        The first node of each clone, from left to right.
    shown : collection of int
        The nodes that will be drawn.

    Returns
    -------
    dict of {int: float}
        The position of the nodes that are drawn and of their ancestors. The
        last cells are regularly spaced, a mother is in the middle of her
        daughters, sisters are sorted by name, and there is an empty space
        between two clones.
    """
    last = max((lT.time[n] for n in shown), default=0)
    x, column = {}, 0
    for clone in clones:
        order, stack = [], [clone]
        while stack:
            node = stack.pop()
            if lT.time[node] <= last:
                order.append(node)
                stack += by_name(lT, lT.successor[node])
        for node in reversed(order):  # the daughters before their mother
            below = [x[d] for d in lT.successor[node] if d in x]
            if below:
                x[node] = sum(below) / len(below)
            elif node in shown:
                x[node] = column
                column += 1
        column += clone in x
    return x


def _split(
    lT: LineageTree,
    clones: list[int],
    shown: Collection[int],
    at_least: int = 8,
) -> list[int]:
    """Choose the clones to compare.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    clones : list of int
        The first node of each clone that is shown.
    shown : collection of int
        The nodes that are shown.
    at_least : int, default=8
        The number of clones wanted when there is only one to split.

    Returns
    -------
    list of int
        The clones. If there is only one, the clones of its cells as soon as
        they are enough, with the branches that ended before. There are fewer
        if they would hold less than half of the cells that are shown.
    """
    if len(clones) != 1:
        return clones
    n_before = 0
    while len(clones) < at_least:
        following = []
        for cell in clones:
            following += lT.successor[cell] or [cell]
            n_before += bool(lT.successor[cell]) and cell in shown
        if following == clones or n_before > len(shown) / 2:
            break
        clones = following
    return clones


def span(lT: LineageTree, errors: Iterable[Error]) -> tuple[int, int]:
    """Give the first and last time points to show.

    Parameters
    ----------
    lT : LineageTree
        The gold standard.
    errors : iterable of Error
        The errors. Some may be out of the time points of the gold standard.

    Returns
    -------
    tuple of (int, int)
        The time points.
    """
    times = {lT.t_b, lT.t_e, *(e.time for e in errors)}
    return min(times), max(times)


def wrong_past(quality: ReconstructionQuality) -> dict[int, float]:
    """Give the part of the past of each cell that is wrong.

    Parameters
    ----------
    quality : ReconstructionQuality
        The comparison.

    Returns
    -------
    dict of {int: float}
        The fraction of its ancestors that are wrong, for each matched cell
        of the gold standard that has some.
    """
    right = quality.ancestry.per_cell
    return {n: 1 - v for n, v in right.items() if not np.isnan(v)}


def lineage_lines(
    lT: LineageTree,
    shown: Collection[int],
    x: dict[int, float],
    wrong: dict[int, float],
) -> tuple[list[tuple[float, float, float, float]], list[float]]:
    """Give the lines that draw the trees, time being vertical.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    shown : collection of int
        The nodes to draw.
    x : dict of {int: float}
        The horizontal position of the nodes.
    wrong : dict of {int: float}
        The fraction of the past of each cell that is wrong.

    Returns
    -------
    list of tuple of (float, float, float, float)
        The lines, as ``(x, time)`` of the start and of the end. There is one
        for all the successive cells whose past is about as wrong.
    list of float
        For each line, the fraction of the past that is wrong, rounded to one
        decimal. The largest ones come last, to be drawn on top.
    """
    time = lT.time
    lines, levels = [], []
    top, level = {}, {}  # of the vertical line that goes through each node
    for node in sorted(shown, key=time.get):
        mother = next(iter(lT.predecessor[node]), None)
        if mother not in level:
            mother = None
        level[node] = round(wrong.get(node, 0), 1)
        if node not in wrong and mother is not None:
            level[node] = level[mother]
        top[node] = time[node] if mother is None else time[mother]
        if mother is not None and len(lT.successor[mother]) > 1:
            lines.append((x[mother], top[node], x[node], top[node]))
            levels.append(level[node])
        elif mother is not None and level[mother] == level[node]:
            top[node] = top.pop(mother)  # the same line, longer
    for node, start in top.items():
        lines.append((x[node], start, x[node], time[node]))
        levels.append(level[node])
    order = sorted(range(len(lines)), key=levels.__getitem__)
    return [lines[i] for i in order], [levels[i] for i in order]


def _draw_symbols(
    ax: plt.Axes,
    errors: Sequence[Error],
    points: Sequence[Sequence[float]],
) -> None:
    """Draw the symbols of some errors.

    Parameters
    ----------
    ax : plt.Axes
        Where to draw.
    errors : sequence of Error
        The errors.
    points : sequence of sequence of float
        Where each of them is.
    """
    of_kind = {}
    for error, point in zip(errors, points, strict=True):
        of_kind.setdefault(error.kind, []).append(point)
    # The rarest kinds are larger, and the largest symbols are below
    styles = {
        kind: SYMBOLS[kind].style(np.clip(9 - 2 * np.log10(len(at)), 2, 9))
        for kind, at in of_kind.items()
    }
    for kind in sorted(of_kind, key=lambda kind: -styles[kind]["ms"]):
        ax.plot(*np.transpose(of_kind[kind]), **styles[kind], zorder=4)


def _draw_bars(
    ax: plt.Axes,
    errors: Sequence[Error],
    error_groups: Iterable[int],
    cell_groups: Iterable[int],
    edges: Sequence[tuple[float, float]],
    rate: bool,
    horizontal: bool = False,
) -> None:
    """Draw how many errors there are in some groups of cells.

    Parameters
    ----------
    ax : plt.Axes
        Where to draw. The bars are stacked, one colour for the links, one for
        the divisions and one for the cells.
    errors : sequence of Error
        The errors.
    error_groups : iterable of int
        The group of each error, -1 if it is in none.
    cell_groups : iterable of int
        The group of each cell of the gold standard, -1 if it is in none.
    edges : sequence of tuple of (float, float)
        The two sides of the bar of each group.
    rate : bool
        Whether to draw the number of errors per 100 cells instead of the
        number of errors. There is then no bar for the groups without cells.
    horizontal : bool, default=False
        Whether the bars are horizontal.
    """

    def count(groups):
        """Count the elements of each group."""
        groups = np.array([g for g in groups if g >= 0], dtype=int)
        return np.bincount(groups, minlength=len(edges))

    groups_of = {color: [] for color in (ORANGE, AQUA, BLUE)}
    for error, group in zip(errors, error_groups, strict=True):
        groups_of[SYMBOLS[error.kind].color].append(group)
    n_cells = count(cell_groups)
    unit = (n_cells > 0) * 100 / np.maximum(n_cells, 1) if rate else 1
    start, stop = np.transpose(edges)
    base = np.zeros(len(edges))
    for color, groups in groups_of.items():
        value = count(groups) * unit
        place = ((start + stop) / 2, value, (stop - start) * 0.92)
        if horizontal:
            ax.barh(*place, left=base, color=color)
        else:
            ax.bar(*place, bottom=base, color=color)
        base = base + value
    highest = 1.05 * max(base) or 1
    label = "Errors per\n100 cells" if rate else "Errors"
    if horizontal:
        ax.set(xlim=(0, highest), xlabel=label)
    else:
        ax.set(ylim=(0, highest), ylabel=label)


def _strip(ax: plt.Axes, *sides: str) -> None:
    """Remove some sides of the frame of a plot.

    Parameters
    ----------
    ax : plt.Axes
        The plot.
    *sides : str
        The sides to remove.
    """
    ax.spines[list(sides)].set_visible(False)
    ax.spines[:].set_color(SOFT)
    ax.tick_params(colors=SOFT, labelsize=9)
    ax.xaxis.label.set_color(SOFT)
    ax.yaxis.label.set_color(SOFT)


def _draw_space(
    ax: plt.Axes,
    lT: LineageTree,
    errors: Sequence[Error],
    layers: Sequence[tuple[Collection[int], str]],
    axes: tuple[int, int],
    region: Sequence[tuple[float, float] | None] | None,
) -> None:
    """Draw the errors among the cells, in space.

    Parameters
    ----------
    ax : plt.Axes
        Where to draw.
    lT : LineageTree
        The gold standard.
    errors : sequence of Error
        The errors.
    layers : sequence of tuple of (collection of int, str)
        Groups of cells and their colours, the ones behind first.
    axes : tuple of (int, int)
        The horizontal and vertical axes, 0 for x, 1 for y and 2 for z.
    region : sequence of tuple of (float, float), optional
        The part of space to show.
    """
    for nodes, color in layers:
        nodes = [n for n in nodes if n in lT.pos]
        # Enough points to see where the cells are
        nodes = nodes[:: ceil(len(nodes) / 30_000) or 1]
        if nodes:
            points = scaled_positions(lT, nodes)[:, list(axes)]
            size = np.clip(60 / np.sqrt(len(nodes)), 0.7, 5)
            ax.plot(*points.T, ".", ms=size, mew=0, color=color, zorder=0)
    known = [e for e in errors if e.position is not None]
    _draw_symbols(ax, known, [[e.position[i] for i in axes] for e in known])
    ax.set(xlabel="xyz"[axes[0]], ylabel="xyz"[axes[1]])
    ax.set_aspect("equal")
    _strip(ax, "top", "right")
    limits = [ax.get_xlim(), ax.get_ylim()]
    for i, axis in enumerate(axes):
        if region is not None and axis < len(region) and region[axis]:
            limits[i] = [
                asked if np.isfinite(asked) else automatic
                for asked, automatic in zip(
                    region[axis], limits[i], strict=True
                )
            ]
    # Not too flat, even if the cells are all in a plane
    thinnest = 0.2 * max(stop - start for start, stop in limits)
    for (start, stop), set_limits in zip(
        limits, (ax.set_xlim, ax.set_ylim), strict=True
    ):
        lacking = max(0, thinnest - (stop - start)) / 2
        set_limits(start - lacking, stop + lacking)


def _draw_lineages(
    ax: plt.Axes,
    quality: ReconstructionQuality,
    errors: Sequence[Error],
    shown: Collection[int],
    x: dict[int, float],
    times: tuple[int, int],
) -> None:
    """Draw the errors on the trees of the gold standard.

    Parameters
    ----------
    ax : plt.Axes
        Where to draw.
    quality : ReconstructionQuality
        The comparison.
    errors : sequence of Error
        The errors.
    shown : collection of int
        The cells to draw.
    x : dict of {int: float}
        The horizontal position of the cells.
    times : tuple of (int, int)
        The first and last time points.
    """
    gold, (first, last) = quality.gold_standard, times
    widest = max(x.values(), default=0)
    lines, levels = lineage_lines(gold, shown, x, wrong_past(quality))
    trees = LineCollection(
        np.reshape(lines, (-1, 2, 2)),
        array=levels,
        cmap=PAST,
        clim=(0, 1),
        lw=np.clip(150 / (1 + widest), 0.4, 1.2),
    )
    ax.add_collection(trees)
    aside = widest * 1.03 + 2
    points = [(x.get(anchor_of(e), aside), e.time) for e in errors]
    _draw_symbols(ax, errors, points)
    if any(point[0] == aside for point in points):
        text = "coming from\nno cell shown"
        ax.text(aside, first, text, ha="center", va="bottom")
    # From the parent in the reconstruction to the cell
    exchanges = [
        [(x[e.reconstructed_parent], gold.time[e.reconstructed_parent]), point]
        for e, point in zip(errors, points, strict=True)
        if e.kind in ("wrong link", "spurious link")
        and e.reconstructed_parent in x
    ]
    alpha = np.clip(3 / np.sqrt(len(exchanges) or 1), 0.05, 0.8)
    ax.add_collection(
        LineCollection(exchanges, color=ORANGE, lw=1, alpha=alpha, zorder=3)
    )
    margin = max(0.5, 0.02 * (last - first + 1))
    ax.set(
        xlabel="The darker, the larger the part of its past that is wrong",
        ylabel="Time point",
        ylim=(last + margin, first - margin),
    )
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    ax.tick_params(bottom=False, labelbottom=False)
    _strip(ax, "top", "right", "bottom")


def _draw_times(
    ax: plt.Axes,
    lT: LineageTree,
    errors: Sequence[Error],
    cells: Iterable[int],
    times: tuple[int, int],
    rate: bool,
) -> None:
    """Draw how many errors there are through time.

    Parameters
    ----------
    ax : plt.Axes
        Where to draw. The time is vertical, as for the trees.
    lT : LineageTree
        The gold standard.
    errors : sequence of Error
        The errors.
    cells : iterable of int
        The cells among which the errors are.
    times : tuple of (int, int)
        The first and last time points. They are grouped in 50 bars at most.
    rate : bool
        Whether to draw the number of errors per 100 cells.
    """
    first, last = times
    width = ceil((last - first + 1) / 50)
    _draw_bars(
        ax,
        errors,
        [(e.time - first) // width for e in errors],
        [(lT.time[n] - first) // width for n in cells],
        [
            (start - 0.5, start + width - 0.5)
            for start in range(first, last + 1, width)
        ],
        rate,
        horizontal=True,
    )
    ax.tick_params(left=False, labelleft=False)
    _strip(ax, "top", "right")


def _draw_clones(
    ax: plt.Axes,
    lT: LineageTree,
    errors: Sequence[Error],
    cells: Iterable[int],
    clones: Iterable[int],
    x: dict[int, float],
    rate: bool,
) -> None:
    """Draw how many errors there are in each clone.

    Parameters
    ----------
    ax : plt.Axes
        Where to draw. Each clone is below its cells. The number of errors
        that are in none of them is written above.
    lT : LineageTree
        The gold standard.
    errors : sequence of Error
        The errors.
    cells : iterable of int
        The cells among which the errors are.
    clones : iterable of int
        The first node of each clone.
    x : dict of {int: float}
        The horizontal position of the cells.
    rate : bool
        Whether to draw the number of errors per 100 cells.
    """
    clones = sorted((c for c in clones if c in x), key=x.get)
    clone_of = assign_clones(lT, clones)
    rank = {clone: i for i, clone in enumerate(clones)}
    sides = [[x[clone]] for clone in clones]
    for node, clone in clone_of.items():
        if node in x:
            sides[rank[clone]].append(x[node])
    groups = [rank.get(clone_of.get(anchor_of(e)), -1) for e in errors]
    if n_outside := groups.count(-1):
        text = f"+ {n_outside} errors out of these clones"
        ax.set_title(text, loc="right", fontsize=9, color=SOFT)
    _draw_bars(
        ax,
        errors,
        groups,
        [rank.get(clone_of.get(n), -1) for n in cells],
        [(min(side) - 0.5, max(side) + 0.5) for side in sides],
        rate,
    )
    # Only the names that have enough room, around 100 letters in total
    names, busy = {}, -np.inf
    letter = (max(x.values()) + 1) / 100
    for clone, side in zip(clones, sides, strict=True):
        name, middle = cell_name(lT, clone), (min(side) + max(side)) / 2
        half = letter * (len(name) + 1) / 2
        if middle - half >= busy:
            names[middle], busy = name, middle + half
    ax.set_xticks(list(names), list(names.values()))
    _strip(ax, "top", "right")


def plot_errors(
    quality: ReconstructionQuality,
    kinds: str | Iterable[str] | None = None,
    clones: Iterable[int] | None = None,
    times: tuple[int, int] | None = None,
    region: Sequence[tuple[float, float] | None] | None = None,
    rate: bool = True,
) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    """Map the errors in lineage, time and space.

    The same errors are shown in linked panels:

    - ``"lineage"``: on the trees of the gold standard, time going down. The
      darker a branch, the larger the part of its past that is wrong: it shows
      the consequences of the errors. What is only in the reconstruction is
      drawn on the real cell it comes from, or on the right if it comes from
      none.
    - ``"time"``: how many there are at each time point, on the same time
      axis.
    - ``"clones"``: how many there are in each clone, below its cells, and how
      many are in none of them: before these clones, or coming from no cell.
    - ``"space"`` and, in 3D, ``"depth"``: where they are among the cells,
      seen along the third axis and along the second one.

    By default the whole dataset is shown. Give ``clones``, ``times`` or
    ``region`` to look closer at a part of it, and
    [`plot_close_up`][lineagetree.measure.quality_display.plot_close_up] to
    look at one error.

    Parameters
    ----------
    quality : ReconstructionQuality
        The comparison.
    kinds : str or iterable of str, optional
        The kinds of errors to show: ``"cells"``, ``"links"``,
        ``"divisions"`` or any kind of
        [`Error`][lineagetree.measure.quality_errors.Error]. All by default.
    clones : iterable of int, optional
        The clones to show, given by the node of the gold standard they start
        from. By default, all the trees. If there is only one, the errors are
        counted in the clones of its cells, eight of them if possible.
    times : tuple of (int, int), optional
        The first and last time points to show.
    region : sequence of tuple of (float, float), optional
        The part of space to show; see
        [`errors`][lineagetree.measure.quality.ReconstructionQuality.errors].
    rate : bool, default=True
        Whether to count the errors per 100 cells of the gold standard, which
        can be compared between time points and between clones. If False, the
        number of errors is shown. There is no rate where the gold standard
        has no cell.

    Returns
    -------
    plt.Figure
        The figure.
    dict of {str: plt.Axes}
        The panels. Those of space are missing if the cells have no position.

    Raises
    ------
    ValueError
        If a clone is inside another one, or if there is no cell to show. See
        also [`errors`][lineagetree.measure.quality.ReconstructionQuality.errors].
    """
    gold, kinds = quality.gold_standard, choose_kinds(kinds)
    if clones is not None:
        clones = list(dict.fromkeys(clones))
    errors = quality.errors(kinds, clones, times, region)
    if clones is None:
        clones = list(gold.roots)
    first, last = times = span(gold, errors) if times is None else times
    cells = gold.get_subtree_nodes(clones, end_time=last)
    if len(set(cells)) < len(cells):
        raise ValueError("`clones` should not be inside one another.")
    shown = {n for n in cells if gold.time[n] >= first}
    if not shown:
        raise ValueError("The gold standard has no cell there.")
    cells = shown  # the ones among which the errors are
    if region is not None:
        located = [n for n in shown if n in gold.pos]
        positions = scaled_positions(gold, located)
        cells = {
            n
            for n, position in zip(located, positions, strict=True)
            if is_inside(position, region)
        }
    x = lay_out(gold, by_name(gold, clones), shown)

    fig = plt.figure(figsize=(14, 8), layout="constrained")
    grid = fig.add_gridspec(4, 3, width_ratios=[4, 0.8, 2.6])
    trees = fig.add_subplot(grid[:3, 0])
    axes = {
        "lineage": trees,
        "time": fig.add_subplot(grid[:3, 1], sharey=trees),
        "clones": fig.add_subplot(grid[3, 0], sharex=trees),
    }
    _draw_lineages(trees, quality, errors, shown, x, times)
    _draw_times(axes["time"], gold, errors, cells, times, rate)
    groups = _split(gold, clones, shown)
    _draw_clones(axes["clones"], gold, errors, cells, groups, x, rate)

    n_dimensions = len(next(iter(gold.pos.values()), ()))
    others = {n for n in gold.nodes - shown if first <= gold.time[n] <= last}
    layers = [(others, "#e9e9e9"), (shown, "#bdbdbd")]
    for i, name in enumerate(("space", "depth")[: max(n_dimensions - 1, 0)]):
        axes[name] = fig.add_subplot(
            grid[2 * i : 2 * i + 2, 2], sharex=axes.get("space")
        )
        _draw_space(axes[name], gold, errors, layers, (0, i + 1), region)

    count = Counter(e.kind for e in errors)
    if kinds:
        fig.legend(
            handles=[
                Line2D([], [], **SYMBOLS[kind].style(7)) for kind in kinds
            ],
            labels=[f"{kind} ({count[kind]})" for kind in kinds],
            loc="outside upper left",
            ncols=len(kinds),
            frameon=False,
            handletextpad=0.1,
        )
    return fig, axes


def describe(quality: ReconstructionQuality, error: Error) -> str:
    """Say what an error is, in one sentence.

    Parameters
    ----------
    quality : ReconstructionQuality
        The comparison.
    error : Error
        The error.

    Returns
    -------
    str
        The sentence.
    """
    gold, auto = quality.gold_standard, quality.reconstruction
    nodes = (error.cell, error.parent, error.reconstructed_parent)
    cell, parent, found = (
        None if node is None else cell_name(gold, node) for node in nodes
    )
    # A cell is the same one at the previous time point, except after a
    # division. Two cells can have the same name
    own, true, wrong = (
        None if node is None else gold.get_chain_of_node(node)[0]
        for node in nodes
    )
    divides = f"{cell} does not divide into the right daughters"
    divided = (
        error.cell is not None and len(gold.successor[error.cell]) > 1,
        error.node is not None and len(auto.successor[error.node]) > 1,
    )
    text = {
        "missed cell": f"{cell} is not detected",
        "false cell": "This cell is not real"
        + (f", it comes from {found}" if found else ""),
        "missing link": f"{cell} is not linked to "
        + ("its past" if true == own else f"{parent}"),
        "wrong link": f"{cell} is linked to "
        + ("itself " if wrong == own else f"{found} ")
        + (
            "at a wrong time point"
            if wrong == true
            else f"instead of {'itself' if true == own else parent}"
        ),
        "spurious link": f"{cell} is linked to {found} instead of nothing",
        "missed division": (
            divides if all(divided) else f"The division of {cell} is missed"
        ),
        "false division": (
            divides
            if all(divided)
            else f"{cell or 'This false cell'} does not divide"
        ),
    }[error.kind]
    return text


def _find_false_tracks(
    quality: ReconstructionQuality,
    shown: Collection[int],
    node: int | None,
    times: tuple[int, int],
) -> set[int]:
    """Find the cells that are not real and linked to some cells.

    Parameters
    ----------
    quality : ReconstructionQuality
        The comparison.
    shown : collection of int
        The cells of the gold standard.
    node : int or None
        A node of the reconstruction whose track is also searched.
    times : tuple of (int, int)
        The first and last time points.

    Returns
    -------
    set of int
        The nodes of the reconstruction. If the gold standard is partial,
        only ``node``, because the others may be real.
    """
    auto, real = quality.reconstruction, set(quality.matching.values())
    if quality.partial:
        return {node} - real - {None}
    stack = [quality.matching[n] for n in shown if n in quality.matching]
    if node is not None:
        stack.append(node)
    tracks = set(stack) - real
    while stack:
        current = stack.pop()
        for other in (*auto.predecessor[current], *auto.successor[current]):
            if (
                other not in real
                and other not in tracks
                and times[0] <= auto.time[other] <= times[1]
            ):
                tracks.add(other)
                stack.append(other)
    return tracks


def origin_of(
    quality: ReconstructionQuality, node: int, known: Collection[int]
) -> int | None:
    """Give the cell that a node of the reconstruction comes from.

    Parameters
    ----------
    quality : ReconstructionQuality
        The comparison.
    node : int
        The node.
    known : collection of int
        The matched nodes of the reconstruction.

    Returns
    -------
    int or None
        Its parent in the reconstruction. If the gold standard is partial, its
        closest matched ancestor, because the others cannot be judged. None if
        there is none.
    """
    predecessor = quality.reconstruction.predecessor
    parent = next(iter(predecessor[node]), None)
    while quality.partial and parent is not None and parent not in known:
        parent = next(iter(predecessor[parent]), None)
    return parent


def _choose_tracks(
    quality: ReconstructionQuality,
    error: Error,
    times: tuple[int, int],
    n_neighbours: int,
) -> list[int]:
    """Choose the tracks to show around an error.

    Parameters
    ----------
    quality : ReconstructionQuality
        The comparison.
    error : Error
        The error.
    times : tuple of (int, int)
        The first and last time points.
    n_neighbours : int
        The number of tracks to show next to the one of the cell.

    Returns
    -------
    list of int
        The first node of each track during these time points, in the gold
        standard: the cell, what it is linked to in each tree, and its
        neighbours, the closest first.
    """
    gold, auto = quality.gold_standard, quality.reconstruction
    chosen = [error.cell, error.parent, error.reconstructed_parent]
    if error.cell is None:  # the real cell a false one leads to, if any
        cell_of = {node: cell for cell, node in quality.matching.items()}
        following, real = [error.node], []
        while following and not real:
            following = [
                d
                for node in following
                for d in auto.successor[node]
                if auto.time[d] <= times[1]
            ]
            real = [cell_of[node] for node in following if node in cell_of]
        chosen[0] = min(real, key=lambda n: (gold.time[n], n), default=None)
    others = gold.time_nodes.get(error.time, ())
    others = [n for n in others if n in gold.pos]
    if error.position is not None and others:
        away = scaled_positions(gold, others) - error.position
        order = np.argsort(np.linalg.norm(away, axis=1))
        chosen += [others[i] for i in order]
    starts = []
    for i, node in enumerate(chosen):
        if len(starts) >= n_neighbours + 1 and i >= 3:
            break
        if node is None or gold.time[node] < times[0]:
            continue
        while (
            mother := next(iter(gold.predecessor[node]), None)
        ) is not None and gold.time[mother] >= times[0]:
            node = mother
        if node not in starts:
            starts.append(node)
    return starts


def _draw_two_trees(
    ax: plt.Axes,
    quality: ReconstructionQuality,
    points: dict[int, tuple[float, float]],
    false_points: dict[int, tuple[float, float]],
    errors: Sequence[Error],
    time: int | None = None,
) -> None:
    """Draw the links of the two trees one over the other.

    Parameters
    ----------
    ax : plt.Axes
        Where to draw.
    quality : ReconstructionQuality
        The comparison.
    points : dict of {int: tuple of (float, float)}
        The place of the cells of the gold standard.
    false_points : dict of {int: tuple of (float, float)}
        The place of the cells that are only in the reconstruction.
    errors : sequence of Error
        All the errors.
    time : int, optional
        Only draw the cells of this time point, and the links that end there.
    """
    gold = quality.gold_standard
    cell_of = {node: cell for cell, node in quality.matching.items()}
    wrong = {
        e.node for e in errors if e.kind in ("wrong link", "spurious link")
    }

    def draw_link(start, end, **style):
        """Draw a line between two points, if they are both known."""
        if start is not None:
            ax.plot(*zip(start, end, strict=True), **style)

    for cell, point in points.items():
        if time not in (None, gold.time[cell]):
            continue
        parent = next(iter(gold.predecessor[cell]), None)
        style = {"lw": 7, "zorder": 1, "solid_capstyle": "round"}
        draw_link(points.get(parent), point, color=GOLD, **style)
        if (node := quality.matching.get(cell)) is not None:
            origin = origin_of(quality, node, cell_of)
            start = points.get(cell_of.get(origin), false_points.get(origin))
            color = BLUE if origin in false_points else INK
            color = ORANGE if node in wrong else color
            draw_link(start, point, color=color, lw=1.6, zorder=3)
    for node, point in false_points.items():
        if time in (None, quality.reconstruction.time[node]):
            origin = origin_of(quality, node, cell_of)
            start = points.get(cell_of.get(origin), false_points.get(origin))
            draw_link(start, point, color=BLUE, lw=1.6, zorder=3)
    shown = {n: p for n, p in points.items() if time in (None, gold.time[n])}
    if shown:
        ax.plot(
            *np.transpose(list(shown.values())),
            "o",
            ms=9,
            color="#b9b9b9",
            mec="white",
            zorder=2,
        )
    # The largest symbols are below
    for error in sorted(errors, key=lambda e: -SYMBOLS[e.kind].scale):
        point = shown.get(error.cell, false_points.get(error.node))
        if point is not None and time in (None, error.time):
            ax.plot(*point, **SYMBOLS[error.kind].style(9), zorder=5)


def _draw_neighbourhood(
    ax: plt.Axes,
    quality: ReconstructionQuality,
    place: Error,
    time: int,
    axes: tuple[int, int],
    named: Collection[int],
    errors: Sequence[Error],
) -> None:
    """Draw the cells around an error, in space.

    Parameters
    ----------
    ax : plt.Axes
        Where to draw.
    quality : ReconstructionQuality
        The comparison.
    place : Error
        The error, in the middle.
    time : int
        The time point of the cells. Their links from the previous one are
        drawn too.
    axes : tuple of (int, int)
        The horizontal and vertical axes, 0 for x, 1 for y and 2 for z.
    named : collection of int
        The cells to name, if there is enough room. The panel is large enough
        to show them, and at least the four closest cells.
    errors : sequence of Error
        All the errors.
    """
    gold, auto = quality.gold_standard, quality.reconstruction
    cell_of = {node: cell for cell, node in quality.matching.items()}
    axes = list(axes)

    def locate(lT, nodes):
        """Give the positions of some nodes and their distance to the error."""
        nodes = [n for n in nodes if n in lT.pos]
        if not nodes:
            return {}, {}
        positions = scaled_positions(lT, nodes)
        away = np.linalg.norm(positions - place.position, axis=1)
        return (
            dict(zip(nodes, positions[:, axes].tolist(), strict=True)),
            dict(zip(nodes, away.tolist(), strict=True)),
        )

    points, distance = locate(gold, gold.time_nodes.get(time, ()))
    named = [n for n in named if n in points]
    closest = sorted(distance.values())[:4]
    radius = 1.2 * max([0, *closest, *(distance[n] for n in named)]) or 1
    points = {n: p for n, p in points.items() if distance[n] <= radius}
    false_points = {}
    if not quality.partial:
        false_points, away = locate(
            auto, auto.time_nodes.get(time, set()) - cell_of.keys()
        )
        false_points = {
            n: p for n, p in false_points.items() if away[n] <= radius
        }
    # Where they come from, in each tree
    mothers = {m for n in points for m in gold.predecessor[n]}
    nodes = {quality.matching.get(n) for n in points} - {None}
    origins = {origin_of(quality, n, cell_of) for n in nodes | {*false_points}}
    origins -= {None}
    mothers |= {cell_of[m] for m in origins if m in cell_of}
    points |= locate(gold, mothers)[0]
    false_points |= locate(auto, origins - cell_of.keys())[0]
    _draw_two_trees(ax, quality, points, false_points, errors, time)
    middle = [place.position[i] for i in axes]
    ax.plot(*middle, **FOCUS)
    if place.kind and time != place.time:  # otherwise it is already there
        ax.plot(*middle, **SYMBOLS[place.kind].style(9), zorder=5)
    busy = []
    for node in sorted(named, key=distance.get):
        name, (left, height) = _shorten(cell_name(gold, node)), points[node]
        right = left + 0.05 * radius * len(name)
        if any(
            left < other_right
            and other_left < right
            and abs(height - other) < 0.08 * radius
            for other_left, other_right, other in busy
        ):
            continue
        busy.append((left, right, height))
        ax.annotate(
            name,
            points[node],
            (7, 7),
            textcoords="offset points",
            fontsize=8,
            color=SOFT,
            zorder=6,
        )
    ax.set_aspect("equal")
    ax.set(
        xlabel="xyz"[axes[0]],
        ylabel="xyz"[axes[1]],
        xlim=(middle[0] - radius, middle[0] + radius),
        ylim=(middle[1] - radius, middle[1] + radius),
        title=f"t = {time}",
    )
    _strip(ax, "top", "right")


def plot_close_up(
    quality: ReconstructionQuality,
    place: Error | int,
    duration: int = 5,
    n_neighbours: int = 3,
) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    """Look closely at one error, or at one cell.

    The two trees are drawn one over the other: the gold standard in thick
    grey lines and the reconstruction in thin black ones. A grey line without
    a black one is a link that was lost, and a coloured line is a link that is
    not real.

    - ``"lineage"``: the track of the cell, the one it is wrongly linked to,
      and the ones of its closest neighbours, during some time points.
    - ``"space"`` and, in 3D, ``"depth"``: the same cells and the ones around
      them, with the links from the previous time point.

    Parameters
    ----------
    quality : ReconstructionQuality
        The comparison.
    place : Error or int
        Where to look: an error of
        [`errors`][lineagetree.measure.quality.ReconstructionQuality.errors],
        or a node of the gold standard.
    duration : int, default=5
        The number of time points shown before and after.
    n_neighbours : int, default=3
        The number of tracks shown next to the one of the cell. What it is
        wrongly linked to comes first, then the closest cells.

    Returns
    -------
    plt.Figure
        The figure.
    dict of {str: plt.Axes}
        The panels. Those of space are missing if the cells have no position.

    Raises
    ------
    ValueError
        If the node is not in the gold standard.
    """
    gold, auto = quality.gold_standard, quality.reconstruction
    if not isinstance(place, Error):
        if place not in gold.nodes:
            raise ValueError(
                "`place` should be an error or a node of the gold standard."
            )
        position = None
        if place in gold.pos:
            position = tuple(gold.pos[place] * gold.spatial_resolution)
        place = Error(
            "", gold.time[place], position, place, None, None, None, 0
        )
    start, end = span(gold, [place])
    first = max(start, place.time - duration)
    last = min(end, place.time + duration)
    errors = quality.errors(times=(first, last))

    starts = _choose_tracks(quality, place, (first, last), n_neighbours)
    shown = {
        n
        for n in gold.get_subtree_nodes(starts, end_time=last)
        if gold.time[n] >= first
    }
    x = lay_out(gold, starts, shown)
    false = _find_false_tracks(quality, shown, place.node, (first, last))
    false_starts = [
        n for n in sorted(false) if not false.intersection(auto.predecessor[n])
    ]
    aside = max(x.values(), default=-1) + 1.5
    x_false = lay_out(auto, false_starts, false)

    fig = plt.figure(figsize=(14, 5.5), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1])
    axes = {"lineage": fig.add_subplot(grid[0])}

    # Lineages
    trees = axes["lineage"]
    points = {n: (x[n], gold.time[n]) for n in shown}
    false_points = {n: (aside + x_false[n], auto.time[n]) for n in false}
    trees.axhline(place.time, color=GRID, lw=1, zorder=0)
    _draw_two_trees(trees, quality, points, false_points, errors)
    for error in errors:  # the wrong links that come from another track
        parent = error.reconstructed_parent
        if (
            error.cell in points
            and error.kind in ("wrong link", "spurious link")
            and parent not in points
        ):
            end = np.array(points[error.cell])
            trees.annotate(
                _shorten(cell_name(gold, parent)),
                end,
                end - (0.3, 0.55),
                color=INK,
                fontsize=8,
                ha="right",
                va="center",
                arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 1.6},
            )
    names = {start: _shorten(cell_name(gold, start)) for start in starts}
    ends = {n for n in shown if not shown.intersection(gold.successor[n])}
    below = {n: _shorten(cell_name(gold, n)) for n in ends}
    below = {n: v for n, v in below.items() if v not in names.values()}
    for texts, shift, va, ha in (
        (names, -0.4, "bottom", "left"),
        (below, 0.4, "top", "right"),
    ):
        tilt = 30 * (max(map(len, texts.values()), default=0) > 5)
        for node, name in texts.items():
            trees.text(
                x[node],
                gold.time[node] + shift,
                name,
                ha=ha if tilt else "center",
                va=va,
                rotation=tilt,
                rotation_mode="anchor",
            )
    trees.set(ylabel="Time point", ylim=(last + 1.5, first - 1.5))
    trees.margins(x=0.12)
    trees.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    trees.tick_params(bottom=False, labelbottom=False)
    _strip(trees, "top", "right", "bottom")
    focus = points.get(place.cell, false_points.get(place.node))
    trees.plot(*focus, **FOCUS)

    # Space. The links of a division end at the time point of the daughters
    now, daughters = place.time, []
    if place.kind == "missed division":
        daughters = [gold.time[d] for d in gold.successor[place.cell]]
    elif place.kind == "false division":
        daughters = [auto.time[d] for d in auto.successor[place.node]]
    if daughters and min(daughters) <= last:
        now = min(daughters)
    if place.position is not None:
        for i, name in enumerate(
            ("space", "depth")[: len(place.position) - 1]
        ):
            axes[name] = fig.add_subplot(grid[i + 1])
            _draw_neighbourhood(
                axes[name], quality, place, now, (0, i + 1), shown, errors
            )

    # Legend
    present = {e.kind for e in errors if e.cell in points or e.node in false}
    kinds = [kind for kind in SYMBOLS if kind in present]
    fig.legend(
        handles=[
            Line2D([], [], color=GOLD, lw=7),
            Line2D([], [], color=INK, lw=1.6),
            *(Line2D([], [], **SYMBOLS[kind].style(7)) for kind in kinds),
        ],
        labels=["gold standard", "reconstruction", *kinds],
        loc="outside lower left",
        ncols=len(kinds) + 2,
        frameon=False,
    )
    if place.kind:
        text = f"t = {place.time}: {describe(quality, place)}"
        if place.affected > 1:
            text += f" ({place.affected} cells affected)"
        fig.suptitle(text, x=0.01, ha="left")
    return fig, axes
