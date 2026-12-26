import base64
import json
import re
from collections import Counter
from itertools import pairwise

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.colors import to_hex
from quality_toys import (
    TOY_ERRORS,
    toy_gold_standard,
    toy_reconstruction,
)
from test_quality import damage, random_tree

from lineagetree import LineageTree, ReconstructionQuality
from lineagetree.measure.quality_display import (
    SYMBOLS,
    anchor_of,
    by_name,
    cell_name,
    describe,
    lay_out,
    lineage_lines,
    wrong_past,
)
from lineagetree.measure.quality_errors import ERROR_KINDS, Error

GOLD = toy_gold_standard()
GOLD.labels.update(GOLD.cell_name)
KINDS = [kind for group in ERROR_KINDS.values() for kind in group]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def node_of(name, t):
    """Find a node of the toy gold standard."""
    return next(n for n in GOLD.time_nodes[t] if GOLD.cell_name[n] == name)


def add_false_cells(lT, rng, n_tracks=12):
    """Add short tracks that are not real, their ids starting from 1000."""
    predecessor = {n: tuple(lT.predecessor[n]) for n in lT.nodes}
    time, new = dict(lT.time), 1000
    for i in range(n_tracks):
        before = int(rng.choice(sorted(lT.nodes)))
        parent = (before,) if i % 3 else ()  # from a real cell or from none
        for t in range(time[before] + 1, time[before] + rng.integers(2, 5)):
            predecessor[new], time[new] = parent, t
            parent, new = (new,), new + 1
        after = sorted(lT.time_nodes.get(time[parent[0]] + 1, ()))
        if i % 2 and after:  # a real cell comes from the false one
            predecessor[int(rng.choice(after))] = parent
    return LineageTree(predecessor=predecessor, time=time)


def random_quality(seed, partial=False):
    """Compare a random dataset, in 3D, to a damaged copy.

    The ids of the matched cells are the same. The units and the positions of
    the two datasets are different.
    """
    rng = np.random.default_rng(seed)
    gold = random_tree(rng)
    # The ids are not in the order of time
    gold = LineageTree(
        successor={
            999 - n: [999 - d for d in gold.successor[n]] for n in gold.nodes
        },
        time={999 - n: t for n, t in gold.time.items()},
    )
    auto = add_false_cells(damage(gold, rng), rng)
    gold.pos = {n: np.array([n % 7, n % 11, n % 5]) for n in gold.nodes}
    auto.pos = {n: np.array([n % 5, n % 7, n % 3]) for n in auto.nodes}
    gold.spatial_resolution, auto.spatial_resolution = [2, 1, 1], [1, 3, 1]
    # Some nodes have a name, sometimes the same as others
    gold.labels.update({n: f"cell {n % 50}" for n in gold.nodes if n % 3 == 0})
    return ReconstructionQuality(gold, auto, matching="id", partial=partial)


def closest_matched(lT, node, matched):
    """Follow a tree back to a matched cell, one node after the other."""
    while lT.predecessor[node]:
        (node,) = lT.predecessor[node]
        if node in matched:
            return node
    return None


def n_symbols(ax, kind):
    """Count the symbols of a kind of error in a panel."""
    symbol = SYMBOLS[kind]
    color = symbol.color
    return sum(
        len(line.get_xdata())
        for line in ax.lines
        if line.get_marker() == symbol.marker
        and color
        == (
            line.get_markerfacecolor()
            if symbol.filled
            else line.get_markeredgecolor()
        )
    )


# ----------------------------------------------------------------- the list


def check_errors(quality):
    """Check that the errors are those of the measures, at the right place."""
    errors = quality.errors()
    count = Counter(e.kind for e in errors)
    detection, links = quality.detection, quality.links
    divisions = quality.divisions()
    assert [count[kind] for kind in KINDS] == [
        detection.missed,
        0 if quality.partial else detection.false,
        links.missing,
        links.wrong,
        links.spurious,
        divisions.missed,
        divisions.false,
    ]
    assert len(set(errors)) == len(errors)
    gold, auto = quality.gold_standard, quality.reconstruction
    cell_of = {node: cell for cell, node in quality.matching.items()}
    for e in errors:
        assert e.cell is not None or e.node is not None
        if e.cell is not None:
            assert e.time == gold.time[e.cell]
            assert e.node == quality.matching.get(e.cell)
            assert e.parent == closest_matched(gold, e.cell, quality.matching)
        else:
            assert e.time == auto.time[e.node]
            assert e.node not in cell_of
            assert e.parent is None
        found = None
        if e.node is not None:
            found = cell_of.get(closest_matched(auto, e.node, cell_of))
        assert e.reconstructed_parent == found
        if e.kind.endswith("link"):
            below = gold.get_subtree_nodes(e.cell)
            assert e.affected == sum(n in quality.matching for n in below)
        else:
            assert e.affected == 1
        lT, known = (gold, e.cell) if e.cell is not None else (auto, e.node)
        assert e.position == tuple(lT.pos[known] * lT.spatial_resolution)
    order = [(-e.affected, e.time, KINDS.index(e.kind)) for e in errors]
    assert order == sorted(order)


@pytest.mark.parametrize("error", TOY_ERRORS)
def test_errors_of_toys(error):
    check_errors(ReconstructionQuality(GOLD, toy_reconstruction(error)))


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("seed", range(10))
def test_errors_are_those_of_the_measures(seed, partial):
    quality = random_quality(seed, partial)
    for tolerance in (0, 2):
        quality.division_tolerance = tolerance
        check_errors(quality)


def test_error_of_a_swap():
    quality = ReconstructionQuality(GOLD, toy_reconstruction("early swap"))
    first, second = quality.errors()
    names = GOLD.cell_name
    assert first.kind == second.kind == "wrong link"
    assert (names[first.cell], names[first.parent]) == ("A", "A")
    assert names[first.reconstructed_parent] == "B"
    assert (first.affected, second.affected) == (25, 18)
    assert first.position == tuple(GOLD.pos[first.cell])


def test_errors_use_physical_units():
    gold, auto = toy_gold_standard(), toy_reconstruction("false cell")
    for lT in (gold, auto):
        lT.spatial_resolution = [2, 1, 1]
    (error,) = ReconstructionQuality(gold, auto).errors()
    assert error.position == (130, 0, 0)


def test_select_errors():
    quality = random_quality(3)
    gold, errors = quality.gold_standard, quality.errors()
    clone = max(gold.roots, key=lambda n: len(gold.get_subtree_nodes(n)))
    inside = set(gold.get_subtree_nodes(clone))
    assert quality.errors(clones=[clone]) == [
        e for e in errors if anchor_of(e) in inside
    ]
    assert quality.errors(times=(4, 8)) == [
        e for e in errors if 4 <= e.time <= 8
    ]
    assert quality.errors(region=[(1, 4), None]) == [
        e for e in errors if 1 <= e.position[0] <= 4
    ]
    assert quality.errors(region=[None, (2, 3), (0, 1)]) == [
        e
        for e in errors
        if 2 <= e.position[1] <= 3 and 0 <= e.position[2] <= 1
    ]
    links = [e for e in errors if e.kind in ERROR_KINDS["links"]]
    assert quality.errors("links") == links
    assert quality.errors(["wrong link", "cells"], times=(4, 8)) == [
        e
        for e in errors
        if e.kind in ("wrong link", *ERROR_KINDS["cells"]) and 4 <= e.time <= 8
    ]


def test_wrong_selections():
    quality = ReconstructionQuality(GOLD, toy_reconstruction("mixed"))
    with pytest.raises(ValueError, match="Unknown kinds"):
        quality.errors("swap")
    with pytest.raises(ValueError, match="nodes of the gold standard"):
        quality.errors(clones=[-5])
    with pytest.raises(ValueError, match="no cell"):
        quality.plot_errors(times=(50, 60))
    inner = GOLD.successor[node_of("A", 0)][0]
    with pytest.raises(ValueError, match="inside one another"):
        quality.plot_errors(clones=[node_of("A", 0), inner])
    unplaced = ReconstructionQuality(
        LineageTree(successor={0: [1]}),
        LineageTree(successor={0: [], 1: []}, time={0: 0, 1: 1}),
        matching="id",
    )
    with pytest.raises(ValueError, match="without positions"):
        unplaced.errors(region=[(0, 1)])


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_ancestry_of_each_cell(seed, partial):
    quality = random_quality(seed, partial)
    per_cell = quality.ancestry.per_cell
    trees = quality.common_trees
    starts = {
        n: quality.gold_standard.time[root]
        for root in quality.gold_standard.roots
        for n in quality.gold_standard.get_subtree_nodes(root)
    }
    n_right = n_judged = 0
    assert per_cell.keys() == quality.matching.keys()
    for cell, value in per_cell.items():
        pasts = []
        for lT in trees:
            past, node = {}, cell
            while lT.predecessor[node]:
                (node,) = lT.predecessor[node]
                past[lT.time[node]] = node
            pasts.append(past)
        true, found = pasts
        judged = {
            t
            for t in true.keys() | found.keys()
            if t in true or not partial or t >= starts[cell]
        }
        right = sum(true.get(t) == found.get(t) for t in judged)
        if judged:
            assert value == pytest.approx(right / len(judged))
        else:
            assert np.isnan(value)
        n_right += right
        n_judged += len(judged)
    assert quality.ancestry.score == pytest.approx(n_right / n_judged)


# ------------------------------------------------------------- the geometry


@pytest.mark.parametrize("seed", range(5))
def test_layout(seed):
    lT = random_tree(np.random.default_rng(seed))
    x = lay_out(lT, sorted(lT.roots), lT.nodes)
    assert x.keys() == lT.nodes
    leaves = [x[n] for n in lT.leaves]
    assert len(set(leaves)) == len(leaves)
    spans = []
    for root in lT.roots:
        columns = [x[n] for n in lT.get_subtree_nodes(root)]
        spans.append((min(columns), max(columns)))
    spans.sort()
    # Clones side by side
    assert all(a[1] < b[0] for a, b in pairwise(spans))
    for node in lT.nodes:
        if daughters := lT.successor[node]:
            assert x[node] == pytest.approx(np.mean([x[d] for d in daughters]))


def test_layout_of_some_time_points():
    lT = random_tree(np.random.default_rng(1), p_divide=0.2)
    shown = {n for n in lT.nodes if 5 <= lT.time[n] <= 8}
    x = lay_out(lT, sorted(lT.roots), shown)
    assert shown <= x.keys()
    last = [x[n] for n in lT.time_nodes[8]]
    assert len(set(last)) == len(last)
    # Only the cells that are drawn and their ancestors
    ancestors = set(shown)
    for node in sorted(shown, key=lT.time.get, reverse=True):
        while lT.predecessor[node]:
            (node,) = lT.predecessor[node]
            ancestors.add(node)
    assert x.keys() == ancestors


@pytest.mark.parametrize("seed", range(5))
def test_lines_cover_the_trees(seed):
    quality = random_quality(seed)
    gold, wrong = quality.gold_standard, wrong_past(quality)
    x = lay_out(gold, sorted(gold.roots), gold.nodes)
    lines, levels = lineage_lines(gold, gold.nodes, x, wrong)
    assert levels == sorted(levels)
    # An unmatched cell is as dark as its mother
    dark = {}
    for node in sorted(gold.nodes, key=gold.time.get):
        mother = next(iter(gold.predecessor[node]), None)
        dark[node] = wrong.get(node, dark.get(mother, 0))
    drawn, branches = Counter(), Counter()
    for (x0, t0, x1, t1), level in zip(lines, levels, strict=True):
        if x0 == x1:
            for t in range(int(t0) + 1, int(t1) + 1):
                drawn[x0, t] += 1
                node = next(n for n in gold.time_nodes[t] if x[n] == x0)
                assert level == pytest.approx(dark[node], abs=0.051)
        else:
            assert t0 == t1
            branches[x0, t0, x1] += 1
    links = {(x[b], gold.time[b]) for _, b in gold.edges}
    assert drawn == dict.fromkeys(links, 1)
    assert branches == Counter(
        (x[a], gold.time[a], x[b])
        for a, b in gold.edges
        if len(gold.successor[a]) > 1 and x[a] != x[b]
    )


def test_wrong_past():
    quality = ReconstructionQuality(GOLD, toy_reconstruction("early swap"))
    wrong = wrong_past(quality)
    for e in quality.errors():
        assert wrong[e.cell] == 1
    assert wrong[node_of("A", 1)] == 0
    assert not any(root in wrong for root in GOLD.roots)  # nothing to judge


def test_names():
    lT = LineageTree(
        successor={0: [1], 1: [2, 3], 2: [4], 3: [5]},
        labels={0: "AB", 4: "tip", 3: "b", 2: "c"},
    )
    names = [cell_name(lT, n) for n in range(6)]
    assert names == ["AB", "AB", "c", "b", "tip", "b"]
    assert by_name(lT, [2, 3, 4]) == [3, 2, 4]
    # Without names, a cell has the same one all along
    bare = LineageTree(successor={7: [8], 8: [9]})
    assert {cell_name(bare, n) for n in bare.nodes} == {"7"}


# -------------------------------------------------------------- the figures


def points_of(ax, kind=None, color=None):
    """List the points of a panel, for a kind of error or for a colour."""
    symbol = SYMBOLS.get(kind)
    lines = [
        line
        for line in ax.lines
        if (
            to_hex(line.get_color()) == color
            if symbol is None
            else line.get_marker() == symbol.marker
            and symbol.color
            == (
                line.get_markerfacecolor()
                if symbol.filled
                else line.get_markeredgecolor()
            )
        )
    ]
    return sorted(
        tuple(point)
        for line in lines
        for point in np.round(line.get_xydata(), 5).tolist()
    )


def bars_of(ax, side="width"):
    """List the bars of a panel: their place, their size, and whether they
    are really on top of one another.
    """
    along, across = ("x", "y") if side == "width" else ("y", "x")
    other = "height" if side == "width" else "width"
    bars = {}
    for bar in ax.patches:
        start = getattr(bar, f"get_{across}")()
        place = (start, start + getattr(bar, f"get_{other}")())
        # Each one starts where the previous one ends
        assert getattr(bar, f"get_{along}")() == pytest.approx(
            bars.get(place, 0)
        )
        size = getattr(bar, f"get_{side}")()
        bars[place] = bars.get(place, 0) + size
    return bars


def in_space(lT, nodes, axes):
    """List the positions of some nodes along two axes."""
    scale = lT.spatial_resolution
    return sorted(
        tuple(float((lT.pos[n] * scale)[i]) for i in axes) for n in nodes
    )


SELECTIONS = {
    "all": {},
    "some kinds": {"kinds": ["divisions", "false cell"]},
    "two clones and a period": {"clones": 2, "times": (3, 12)},
    "a part of space": {"region": [(0, 6), None], "kinds": "cells"},
}


@pytest.mark.parametrize("rate", [False, True])
@pytest.mark.parametrize("name", SELECTIONS)
def test_plot_errors(name, rate):
    quality, select = random_quality(4), dict(SELECTIONS[name])
    quality.division_tolerance = 0
    gold = quality.gold_standard
    clones = sorted(gold.roots, key=lambda n: -len(gold.get_subtree_nodes(n)))
    if "clones" in select:
        clones = select["clones"] = clones[: select["clones"]]
    errors = quality.errors(**select)
    figure, axes = quality.plot_errors(**select, rate=rate)
    assert list(axes) == ["lineage", "time", "clones", "space", "depth"]
    # Some errors are after the end of the gold standard
    around = {gold.t_b, gold.t_e, *(e.time for e in errors)}
    first, last = select.get("times", (min(around), max(around)))
    clone_of = {n: c for c in clones for n in gold.get_subtree_nodes(c)}
    shown = {n for n in clone_of if first <= gold.time[n] <= last}
    x = lay_out(gold, by_name(gold, clones), shown)

    # The symbols
    aside = max(x.values()) * 1.03 + 2
    for kind in KINDS:
        found = [e for e in errors if e.kind == kind]
        assert points_of(axes["lineage"], kind) == sorted(
            (round(x.get(anchor_of(e), aside), 5), e.time) for e in found
        )
        for panel, across in (("space", (0, 1)), ("depth", (0, 2))):
            assert points_of(axes[panel], kind) == sorted(
                tuple(e.position[i] for i in across) for e in found
            )
    texts = [text.get_text() for text in axes["lineage"].texts]
    alone = any(anchor_of(e) is None for e in errors)
    assert texts == ["coming from\nno cell shown"] * alone
    assert axes["lineage"].yaxis_inverted()
    exchanges = axes["lineage"].collections[1].get_segments()
    assert sorted(np.round(exchanges, 5).tolist()) == sorted(
        [
            [round(x[e.reconstructed_parent], 5), gold.time[found]],
            [round(x[e.cell], 5), e.time],
        ]
        for e in errors
        if e.kind in ("wrong link", "spurious link")
        and (found := e.reconstructed_parent) in x
    )

    # The cells behind
    at_these_times = {n for n in gold.nodes if first <= gold.time[n] <= last}
    for panel, across in (("space", (0, 1)), ("depth", (0, 2))):
        ax = axes[panel]
        assert points_of(ax, color="#bdbdbd") == in_space(gold, shown, across)
        others = in_space(gold, at_these_times - shown, across)
        assert points_of(ax, color="#e9e9e9") == others
        if "region" in select:
            assert ax.get_xlim() == (0, 6)

    # The bars
    cells = shown
    if "region" in select:
        cells = {n for n in shown if 0 <= 2 * gold.pos[n][0] <= 6}
    bars = bars_of(axes["time"])
    assert len(bars) == last - first + 1
    for (start, stop), found in bars.items():
        t = round((start + stop) / 2)
        n_errors = sum(e.time == t for e in errors)
        n_cells = sum(gold.time[n] == t for n in cells)
        unit = (100 / n_cells if n_cells else 0) if rate else 1
        assert found == pytest.approx(n_errors * unit)
    bars = bars_of(axes["clones"], "height")
    assert len(bars) == sum(clone in x for clone in clones)
    for (start, stop), found in bars.items():
        inside = {n for n in x if start < x[n] < stop}
        (clone,) = {clone_of[n] for n in inside}
        # The bar is as wide as the clone
        assert inside == {n for n in x if clone_of[n] == clone}
        n_errors = sum(clone_of.get(anchor_of(e)) == clone for e in errors)
        n_cells = sum(clone_of[n] == clone for n in cells)
        unit = (100 / n_cells if n_cells else 0) if rate else 1
        assert found == pytest.approx(n_errors * unit)
    label = "Errors per\n100 cells" if rate else "Errors"
    assert axes["time"].get_xlabel() == axes["clones"].get_ylabel() == label

    # The legend
    count = Counter(e.kind for e in errors)
    kinds = {
        "some kinds": [*ERROR_KINDS["divisions"], "false cell"],
        "a part of space": ERROR_KINDS["cells"],
    }.get(name, KINDS)
    legend = [text.get_text() for text in figure.legends[0].get_texts()]
    assert legend == [f"{k} ({count[k]})" for k in KINDS if k in kinds]


def test_symbols_do_not_hide_one_another():
    _, axes = random_quality(4).plot_errors()
    colors = {symbol.color: [] for symbol in SYMBOLS.values()}
    sizes = []
    for line in axes["lineage"].lines:
        inside, around = line.get_markerfacecolor(), line.get_markeredgecolor()
        if {inside, around} & colors.keys():
            size = line.get_markersize()
            sizes.append(size)
            assert around == "white" or inside == "none"
            color = around if inside == "none" else inside
            colors[color].append((len(line.get_xdata()), size))
    assert sizes == sorted(sizes, reverse=True)  # the smallest one is on top
    # The rarest kinds are larger
    links = sorted(colors[SYMBOLS["wrong link"].color])
    assert [size for _, size in links] == sorted(
        (size for _, size in links), reverse=True
    )
    assert links[0][1] > links[-1][1]


def test_several_errors_of_the_same_cell_are_visible():
    # The mother is missed, and so is her division
    gold = LineageTree(successor={0: [1], 1: [2, 3], 4: [5]})
    auto = LineageTree(
        successor={0: [], 2: [], 3: [], 4: [5]},
        time={0: 0, 2: 2, 3: 2, 4: 0, 5: 1},
    )
    quality = ReconstructionQuality(gold, auto, matching="id")
    errors = [e for e in quality.errors() if e.cell == 1]
    assert {e.kind for e in errors} == {"missed cell", "missed division"}
    for draw in (quality.plot_errors, lambda: quality.plot_close_up(1)):
        _, axes = draw()
        rings = [
            line
            for line in axes["lineage"].lines
            if line.get_markeredgecolor()
            in {SYMBOLS[e.kind].color for e in errors}
        ]
        sizes = [line.get_markersize() for line in rings]
        assert sizes[0] > 1.5 * sizes[1]  # the largest one is below
        assert {line.get_markerfacecolor() for line in rings} == {"none"}


def test_names_of_clones_do_not_overlap():
    lT = LineageTree(
        successor={n: [] for n in range(60)},
        time=dict.fromkeys(range(60), 0),
        labels={n: f"founder {n}" for n in range(60)},
    )
    quality = ReconstructionQuality(lT, lT, matching="id")
    figure, axes = quality.plot_errors()
    figure.canvas.draw()
    labels = axes["clones"].get_xticklabels()
    boxes = [label.get_window_extent() for label in labels]
    assert 5 < len(boxes) < 60
    assert all(a.x1 < b.x0 for a, b in pairwise(boxes))


def test_plot_errors_on_the_cell_they_come_from():
    quality = ReconstructionQuality(GOLD, toy_reconstruction("false cell"))
    _, axes = quality.plot_errors()
    (line,) = [x for x in axes["lineage"].lines if x.get_marker() == "o"]
    x = lay_out(GOLD, sorted(GOLD.roots), GOLD.nodes)
    assert line.get_xdata()[0] > max(x.values())  # linked to no cell
    quality = ReconstructionQuality(
        GOLD, toy_reconstruction("cell split in two")
    )
    first = min(quality.errors("false cell"), key=lambda e: e.time)
    assert GOLD.cell_name[first.reconstructed_parent] == "B1"
    _, axes = quality.plot_errors()
    assert n_symbols(axes["lineage"], "false cell") == 3
    (line,) = [
        line
        for line in axes["lineage"].lines
        if line.get_markerfacecolor() == SYMBOLS["false cell"].color
    ]
    assert set(line.get_xdata()) == {x[first.reconstructed_parent]}


def test_a_single_clone_is_split():
    successor = {n: [2 * n + 1, 2 * n + 2] for n in range(31)}
    whole = LineageTree(successor=successor)
    late = LineageTree(successor=successor | {6: [13], 14: [], 29: [], 30: []})
    # The first time point with 8 cells, or 7 are not enough
    for lT, cells in ((whole, range(7, 15)), (late, range(15, 29))):
        root = [n for n in lT.roots if lT.successor[n]]
        quality = ReconstructionQuality(lT, lT, matching="id")
        _, axes = quality.plot_errors(clones=root)
        ticks = axes["clones"].get_xticklabels()
        assert [label.get_text() for label in ticks] == [*map(str, cells)]


def test_errors_out_of_the_clones_are_counted():
    # A cell that divides late, after a branch that ends early
    lT = LineageTree(
        successor={0: [1], 1: [2, 3], 3: [4], 4: [5, 6], 5: [7], 6: [8]}
        | {7: [9, 10], 8: [11, 12]}
    )
    auto = LineageTree(
        successor={0: [], 1: [], 2: [], 3: [4], 4: [5, 6], 5: [7], 6: [8]}
        | {7: [9, 10], 8: [11, 12]},
        time=dict(lT.time),
    )
    quality = ReconstructionQuality(lT, auto, matching="id")
    # 3 missing links (cells 1, 2 and 3) and the missed division of 1
    assert [e.cell for e in quality.errors()] == [1, 3, 1, 2]
    _, axes = quality.plot_errors(rate=False)
    ticks = axes["clones"].get_xticklabels()
    names = [label.get_text() for label in ticks]
    assert names == ["2", "5", "6"]
    assert list(bars_of(axes["clones"], "height").values()) == [1, 0, 0]
    title = axes["clones"].get_title("right")
    assert title == "+ 3 errors out of these clones"
    # Not only clones that start at the end
    _, axes = quality.plot_errors(times=(0, 3))
    ticks = axes["clones"].get_xticklabels()
    assert [label.get_text() for label in ticks] == ["2", "3"]
    # Only among the cells that are shown
    for times, expected in (((0, 0), "0"), ((6, 6), "9 10 11 12")):
        _, axes = quality.plot_errors(times=times)
        ticks = axes["clones"].get_xticklabels()
        assert " ".join(tick.get_text() for tick in ticks) == expected
    # Whatever the last time point
    for last in range(6):
        _, axes = quality.plot_errors(times=(0, last), rate=False)
        inside = sum(bars_of(axes["clones"], "height").values())
        title = axes["clones"].get_title("right")
        outside = int(title.split()[1]) if title else 0
        assert inside + outside == len(quality.errors(times=(0, last)))


def test_no_rate_without_cells():
    late = edit(GOLD, time={n: t + 3 for n, t in GOLD.time.items()})
    quality = ReconstructionQuality(late, GOLD, matching={})
    _, axes = quality.plot_errors("false cell")
    rates = {round(np.mean(b)): v for b, v in bars_of(axes["time"]).items()}
    assert rates[0] == rates[2] == 0
    assert rates[3] > 0
    _, axes = quality.plot_errors("false cell", rate=False)
    numbers = {round(np.mean(b)): v for b, v in bars_of(axes["time"]).items()}
    assert numbers[0] == len(GOLD.time_nodes[0])


def test_unusual_selections():
    quality = random_quality(4)
    gold, errors = quality.gold_standard, quality.errors()
    kinds = ["missed cell", "wrong link"]
    figure, _ = quality.plot_errors(iter(kinds), clones=iter(gold.roots))
    legend = [text.get_text() for text in figure.legends[0].get_texts()]
    assert [text.rsplit(" ", 1)[0] for text in legend] == kinds
    assert quality.errors([]) == []
    quality.plot_errors([])
    period = np.array([4, 8])
    assert quality.errors(times=period) == quality.errors(times=(4, 8))
    quality.plot_errors(times=period)
    # A half of space
    half = [(4, np.inf)]
    assert quality.errors(region=half) == [
        e for e in errors if e.position[0] >= 4
    ]
    _, axes = quality.plot_errors(region=half)
    assert axes["space"].get_xlim()[0] == 4
    # Some cells without position
    fine = next(iter(gold.nodes - {e.cell for e in errors}))
    del gold.pos[fine], gold.pos[errors[0].cell]
    unplaced = quality.errors()[0]
    assert unplaced.position is None
    assert unplaced not in quality.errors(region=[(-99, 99)])
    quality.plot_errors(region=[(-99, 99)])
    quality.plot_close_up(unplaced)
    with pytest.raises(ValueError, match="node of the gold standard"):
        quality.plot_close_up(-4)


def test_one_time_point():
    quality = random_quality(4)
    figure, axes = quality.plot_errors(times=(7, 7))
    figure.canvas.draw()
    ax = axes["lineage"]
    assert ax.get_ylim() == (7.5, 6.5)
    assert [t for t in ax.get_yticks() if 6.5 <= t <= 7.5] == [7]


def test_flat_datasets_are_visible():
    flat = [
        edit(lT, pos={n: (p[0], p[1], 0) for n, p in lT.pos.items()})
        for lT in (GOLD, toy_reconstruction("mixed"))
    ]
    _, axes = ReconstructionQuality(*flat).plot_errors()
    width, height = np.ptp(
        [axes["depth"].axis()[:2], axes["depth"].axis()[2:]], 1
    )
    assert height > 0.15 * width


def edit(lT, **changes):
    """Copy a dataset with other times or positions."""
    return LineageTree(
        **{
            "successor": dict(lT.successor),
            "time": dict(lT.time),
            "pos": dict(lT.pos),
        }
        | changes
    )


def make_cases():
    """List the comparisons that are not usual."""
    auto = toy_reconstruction("mixed")
    matching = ReconstructionQuality(GOLD, auto).matching
    flat = [
        edit(lT, pos={n: (p[0], lT.time[n]) for n, p in lT.pos.items()})
        for lT in (GOLD, auto)
    ]
    bare = [edit(lT, pos=None) for lT in (GOLD, auto)]
    late = edit(auto, time={n: t + 4 for n, t in auto.time.items()})
    damaged = random_quality(5)
    damaged.reconstruction.pos = {}
    lonely = LineageTree(successor={0: [1]}, pos={0: (0, 0), 1: (0, 0)})
    return {
        "perfect": ReconstructionQuality(GOLD, toy_reconstruction("perfect")),
        "2D": ReconstructionQuality(*flat),
        "no position": ReconstructionQuality(*bare, matching=matching),
        "other time points": ReconstructionQuality(GOLD, late, matching={}),
        "one cell": ReconstructionQuality(
            lonely,
            LineageTree(successor={0: []}, pos={0: (9, 9)}),
            matching={},
        ),
        "partial": random_quality(6, partial=True),
        "positions in one dataset": damaged,
    }


@pytest.mark.parametrize("case", make_cases())
def test_unusual_cases(case, tmp_path, recwarn):
    quality = make_cases()[case]
    recwarn.clear()
    figure, axes = quality.plot_errors()
    figure.canvas.draw()
    assert ("space" in axes) == (case != "no position")
    assert ("depth" in axes) == (case not in ("no position", "2D", "one cell"))
    errors = quality.errors()
    # The first and the last error of each kind
    ends = {e.kind: e for e in errors[::-1]} | {
        (e.kind, "last"): e for e in errors
    }
    for error in set(ends.values()):
        figure, axes = quality.plot_close_up(error)
        figure.canvas.draw()
        assert n_symbols(axes["lineage"], error.kind) >= 1
        plt.close(figure)
    quality.plot_close_up(min(quality.gold_standard.nodes))
    data = read_page(quality.explore_errors(tmp_path / "errors.html"))
    assert len(data["error_cell"]) == len(errors)
    n_dimensions = {"2D": 2, "one cell": 2, "no position": 0}.get(case, 3)
    if case == "positions in one dataset":  # some false cells have none
        n_dimensions = 0
    assert data["n_dimensions"] == n_dimensions
    assert not recwarn.list


# ------------------------------------------------------------- the close-up


def drawn_links(ax, color):
    """List the links of a colour, as pairs of points."""
    return {
        tuple(map(tuple, np.round(line.get_xydata(), 6).tolist()))
        for line in ax.lines
        if len(line.get_xdata()) == 2
        and line.get_marker() == "None"
        and to_hex(line.get_color()) == color
    }


def test_close_up_of_a_swap():
    quality = ReconstructionQuality(GOLD, toy_reconstruction("late swap"))
    error = quality.errors()[0]
    figure, axes = quality.plot_close_up(error, duration=2, n_neighbours=1)
    names = GOLD.cell_name
    parent, found = names[error.parent], names[error.reconstructed_parent]
    assert figure.get_suptitle() == (
        f"t = {error.time}: {names[error.cell]} is linked to {found} instead "
        f"of itself ({error.affected} cells affected)"
    )
    assert names[error.cell] == parent
    # Two crossed links, on two tracks
    crossed = drawn_links(axes["lineage"], "#f47230")
    t = error.time
    assert crossed == {((0, t - 1), (2, t)), ((2, t - 1), (0, t))}
    true = drawn_links(axes["lineage"], "#d6d6d6")
    right = drawn_links(axes["lineage"], "#191919")
    assert {((0, t - 1), (0, t)), ((2, t - 1), (2, t))} == true - right
    assert right < true


def test_close_up_follows_the_links_over_a_gap():
    quality = ReconstructionQuality(
        GOLD, toy_reconstruction("missed cell, gap closed")
    )
    (error,) = quality.errors()
    figure, axes = quality.plot_close_up(error, n_neighbours=0)
    assert "is not detected" in figure.get_suptitle()
    right = drawn_links(axes["lineage"], "#191919")
    t = error.time
    assert any(a[1] == t - 1 and b[1] == t + 1 for a, b in right)


def test_close_up_of_false_cells():
    quality = ReconstructionQuality(
        GOLD, toy_reconstruction("cell split in two")
    )
    false = quality.errors("false cell")
    _, axes = quality.plot_close_up(false[0])
    assert n_symbols(axes["lineage"], "false cell") == len(false) == 3
    assert len(drawn_links(axes["lineage"], "#257de0")) == 3


def test_close_up_of_a_partial_gold_standard():
    # What is unknown is not drawn, and does not cut the links
    gold = LineageTree(
        successor={0: [1], 1: [2], 2: [3]},
        pos={n: (0, 0, 0) for n in range(4)},
    )
    auto = LineageTree(
        successor={0: [1], 1: [9], 9: [3]},
        pos={0: (0, 0, 0), 1: (0, 0, 0), 9: (50, 0, 0), 3: (0, 0, 0)},
    )
    quality = ReconstructionQuality(gold, auto, max_distance=1, partial=True)
    assert [e.kind for e in quality.errors()] == ["missed cell"]
    _, axes = quality.plot_close_up(quality.errors()[0])
    assert ((0, 1), (0, 3)) in drawn_links(axes["lineage"], "#191919")
    assert not drawn_links(axes["lineage"], "#257de0")


@pytest.mark.parametrize("tolerance", [0, 1])
def test_figures_use_the_tolerance(tolerance):
    quality = ReconstructionQuality(
        GOLD,
        toy_reconstruction("late division"),
        division_tolerance=tolerance,
    )
    mother = node_of("B", 5)
    for _, axes in (quality.plot_errors(), quality.plot_close_up(mother)):
        found = n_symbols(axes["lineage"], "missed division")
        assert found == (tolerance == 0)


SENTENCES = {
    "missed cell, broken track": {
        "A2 is not linked to its past (4 cells affected)",
        "A2 is not detected",
    },
    "false cell": {"This cell is not real"},
    "cell split in two": {
        "B1 does not divide",
        "This cell is not real, it comes from B1",
    },
    "early swap": {
        "A is linked to B instead of itself (25 cells affected)",
        "B is linked to A instead of itself (18 cells affected)",
    },
    "two tracks joined": {
        "D is linked to C instead of nothing (6 cells affected)"
    },
    "missed division": {
        "B2 is not linked to B (7 cells affected)",
        "The division of B is missed",
    },
    "early division": {
        "B2 is linked to B at a wrong time point (7 cells affected)",
        "This cell is not real, it comes from B",
    },
}


@pytest.mark.parametrize("name", SENTENCES)
def test_sentences(name):
    quality = ReconstructionQuality(GOLD, toy_reconstruction(name))
    found = set()
    for error in quality.errors():
        figure, _ = quality.plot_close_up(error)
        time, _, text = figure.get_suptitle().partition(": ")
        assert time == f"t = {error.time}"
        found.add(text)
        plt.close(figure)
    assert found == SENTENCES[name]


def test_sentence_of_a_division_with_the_wrong_daughters():
    gold = LineageTree(
        successor={0: [1], 1: [2, 3], 2: [], 3: [], 4: [5], 5: [6]},
        labels={1: "A"},
    )
    auto = LineageTree(
        successor={0: [1], 1: [2, 6], 2: [], 6: [], 4: [5], 5: [3]},
        labels={1: "A"},
    )
    quality = ReconstructionQuality(gold, auto, matching="id")
    errors = quality.errors("divisions")
    assert [e.kind for e in errors] == ["missed division", "false division"]
    for error in errors:
        figure, _ = quality.plot_close_up(error)
        assert figure.get_suptitle() == (
            "t = 1: A does not divide into the right daughters"
        )


def test_sentence_of_cells_with_the_same_name():
    gold = LineageTree(
        successor={0: [1], 1: [2], 3: [4], 4: [5]},
        labels=dict.fromkeys(range(6), "skin"),
    )
    auto = LineageTree(successor={0: [1], 1: [5], 3: [4], 4: [2]})
    quality = ReconstructionQuality(gold, auto, matching="id")
    for error in quality.errors():
        figure, _ = quality.plot_close_up(error)
        assert figure.get_suptitle() == (
            "t = 2: skin is linked to skin instead of itself"
        )


def test_other_sentences():
    gold = LineageTree(
        successor={0: [1], 1: [2], 2: [3], 5: []},
        time={0: 0, 1: 1, 2: 2, 3: 3, 5: 1},
        labels={0: "A", 5: "B"},
    )
    auto = LineageTree(
        successor={0: [3], 1: [2], 5: [], 4: [5, 6], 6: []},
        time={0: 0, 1: 1, 2: 2, 3: 3, 4: 0, 5: 1, 6: 1},
    )
    cells = {n: n for n in (0, 1, 2, 3, 5)}
    quality = ReconstructionQuality(gold, auto, matching=cells)
    found = {
        quality.plot_close_up(e)[0].get_suptitle() for e in quality.errors()
    }
    assert found == {
        "t = 3: A is linked to itself at a wrong time point",
        "t = 1: A is not linked to its past (3 cells affected)",
        "t = 0: This cell is not real",
        "t = 1: This cell is not real",
        "t = 0: This false cell does not divide",
    }


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_close_up_in_time(seed, partial):
    quality = random_quality(seed, partial)
    gold, auto = quality.gold_standard, quality.reconstruction
    cell_of = {node: cell for cell, node in quality.matching.items()}
    for error in quality.errors()[::5]:
        figure, axes = quality.plot_close_up(error, 2, n_neighbours=2)
        ax = axes["lineage"]
        first = max(min(gold.t_b, error.time), error.time - 2)
        last = min(max(gold.t_e, error.time), error.time + 2)

        # The tracks: what the error is about, then the closest cells
        def start_of(node, first=first):
            while (past := gold.predecessor[node]) and (
                gold.time[past[0]] >= first
            ):
                (node,) = past
            return node

        concerned = [error.cell, error.parent, error.reconstructed_parent]
        following = {error.node} if error.cell is None else set()
        while following and not following & cell_of.keys():
            following = {
                d
                for n in following
                for d in auto.successor[n]
                if auto.time[d] <= last
            }
        concerned += [cell_of[n] for n in following & cell_of.keys()]
        starts = {
            start_of(n)
            for n in concerned
            if n is not None and gold.time[n] >= first
        }
        others = list(gold.time_nodes.get(error.time, ()))
        away = {
            n: np.linalg.norm(gold.pos[n] * [2, 1, 1] - error.position)
            for n in others
        }
        chosen = {
            n
            for n in gold.get_subtree_nodes(starts, end_time=last)
            if gold.time[n] >= first
        }
        places = [
            tuple(point)
            for line in ax.lines
            if line.get_color() == "#b9b9b9"
            for point in line.get_xydata()
        ]
        assert len(set(places)) == len(places)
        shown = Counter(int(t) for _, t in places)
        assert all(first <= t <= last for t in shown)
        assert all(
            shown[t] >= sum(gold.time[n] == t for n in chosen) for t in shown
        )
        tracks = set(starts)
        for node in sorted(away, key=away.get):
            if len(tracks) >= 3:
                break
            tracks.add(start_of(node))
        # Cells at the same distance can be exchanged
        expected = Counter(
            gold.time[n]
            for n in gold.get_subtree_nodes(tracks, end_time=last)
            if gold.time[n] >= first
        )
        if len(set(away.values())) == len(away):
            assert shown == expected

        # The false cells linked to them, even through other false cells
        false = points_of(ax, "false cell")
        assert all(first <= t <= last for _, t in false)
        ends = [end for _, end in drawn_links(ax, "#257de0")]
        assert all(first <= t <= last for _, t in ends)
        if error.kind == "false cell":
            linked, todo = set(), [error.node]
            while todo:
                node = todo.pop()
                if (
                    node not in cell_of
                    and node not in linked
                    and first <= auto.time[node] <= last
                ):
                    linked.add(node)
                    todo += auto.predecessor[node] + auto.successor[node]
            assert len(false) >= len(linked)
        # The legend only has what is shown
        legend = [text.get_text() for text in figure.legends[0].get_texts()]
        assert legend[:2] == ["gold standard", "reconstruction"]
        assert legend[2:] == [k for k in KINDS if points_of(ax, k)]
        plt.close(figure)


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_close_up_in_space(seed, partial):
    quality = random_quality(seed, partial)
    gold, auto = quality.gold_standard, quality.reconstruction
    cell_of = {node: cell for cell, node in quality.matching.items()}
    errors = quality.errors()

    def place_of(node):
        """Give the position of a node of the reconstruction."""
        lT, node = (gold, cell_of[node]) if node in cell_of else (auto, node)
        return lT.pos[node] * lT.spatial_resolution

    def as_drawn(links, across):
        """Give what a panel should show, the links to the same place apart."""
        return {
            tuple(tuple(float(p[i]) for i in across) for p in link)
            for link in links
        }

    for error in errors[::5]:
        figure, axes = quality.plot_close_up(error)
        now = error.time + error.kind.endswith("division")
        now = min(now, max(gold.t_e, error.time))
        ax = axes["space"]
        assert ax.get_title() == f"t = {now}"
        start, stop = ax.get_xlim()
        assert (start + stop) / 2 == pytest.approx(error.position[0])
        radius = (stop - start) / 2

        def near(point, error=error, radius=radius):
            return np.linalg.norm(point - error.position) <= radius + 1e-9

        cells = {
            n
            for n in gold.time_nodes.get(now, ())
            if near(gold.pos[n] * gold.spatial_resolution)
        }
        false = set()
        if not partial:
            false = {
                n
                for n in auto.time_nodes.get(now, set()) - cell_of.keys()
                if near(place_of(n))
            }
        true_links = [
            (gold.pos[m] * [2, 1, 1], gold.pos[n] * [2, 1, 1])
            for n in cells
            for m in gold.predecessor[n]
        ]
        found_links = {"#191919": [], "#f47230": [], "#257de0": []}
        for node in {quality.matching.get(n) for n in cells} - {None} | false:
            if partial:
                parent = closest_matched(auto, node, cell_of)
            else:
                parent = next(iter(auto.predecessor[node]), None)
            if parent is None:
                continue
            # A link from a false cell is not real either
            color = "#191919" if parent in cell_of else "#257de0"
            if node in false:
                color = "#257de0"
            elif any(
                e.node == node and e.kind in ("wrong link", "spurious link")
                for e in errors
            ):
                color = "#f47230"
            found_links[color].append((place_of(parent), place_of(node)))
        for panel, across in (("space", (0, 1)), ("depth", (0, 2))):
            ax = axes[panel]
            assert points_of(ax, color="#b9b9b9") == in_space(
                gold, cells, across
            )
            assert drawn_links(ax, "#d6d6d6") == as_drawn(true_links, across)
            for color, links in found_links.items():
                assert drawn_links(ax, color) == as_drawn(links, across)
            for kind in KINDS:
                expected = {
                    tuple(e.position[i] for i in across)
                    for e in errors
                    if e.kind == kind
                    and e.time == now
                    and (e.cell in cells or e.node in false)
                }
                if kind == error.kind:
                    expected.add(tuple(error.position[i] for i in across))
                assert set(points_of(ax, kind)) == expected
        plt.close(figure)


def test_close_up_of_a_cell_detected_too_early():
    pos = dict.fromkeys(range(9), (0, 0))
    gold = LineageTree(
        successor={0: [1], 1: [2], 2: [3], 5: [6]},
        time={0: 0, 1: 1, 2: 2, 3: 3, 5: 2, 6: 3},
        labels={5: "B"},
        pos=pos,
    )
    auto = LineageTree(
        successor={0: [1], 1: [2], 2: [3], 7: [8], 8: [5], 5: [6]},
        time={0: 0, 1: 1, 2: 2, 3: 3, 7: 0, 8: 1, 5: 2, 6: 3},
        pos=pos,
    )
    quality = ReconstructionQuality(
        gold, auto, matching={n: n for n in gold.nodes}
    )
    errors = quality.errors()
    assert [(e.kind, e.node) for e in errors] == [
        ("false cell", 7),
        ("false cell", 8),
    ]
    for error in errors:
        _, axes = quality.plot_close_up(error, n_neighbours=0)
        ax = axes["lineage"]
        # The cell is shown, and the link to it is not real
        assert "B" in [text.get_text() for text in ax.texts]
        assert len(drawn_links(ax, "#257de0")) == 2
        assert len(drawn_links(ax, "#191919")) == 1
    # Except if it is too far
    _, axes = quality.plot_close_up(errors[0], duration=1, n_neighbours=0)
    assert "B" not in [text.get_text() for text in axes["lineage"].texts]


@pytest.mark.parametrize("kind", ERROR_KINDS["divisions"])
def test_close_up_of_a_division_with_spaced_time_points(kind):
    lT = LineageTree(
        successor={0: [1], 1: [2, 3], 2: [4], 3: [5]},
        time={0: 0, 1: 5, 2: 10, 3: 10, 4: 15, 5: 15},
        pos={n: (n, 0) for n in range(6)},
    )
    whole = edit(lT)
    cut = edit(lT, successor={0: [1], 1: [2], 2: [4], 3: [5]})
    trees = (whole, cut) if kind == "missed division" else (cut, whole)
    quality = ReconstructionQuality(*trees, matching="id")
    (error,) = quality.errors("divisions")
    assert error.kind == kind
    _, axes = quality.plot_close_up(error)
    assert axes["space"].get_title() == "t = 10"
    assert len(points_of(axes["space"], color="#b9b9b9")) == 2
    _, axes = quality.plot_close_up(error, duration=2)  # not until there
    assert axes["space"].get_title() == "t = 5"


def test_names_in_space_do_not_overlap():
    quality = random_quality(0)
    n_names = 0
    for error in quality.errors()[::15]:
        figure, axes = quality.plot_close_up(error)
        figure.canvas.draw()
        texts = [t for t in axes["space"].texts if t.get_text()]
        boxes = [text.get_window_extent() for text in texts]
        n_names += len(texts)
        for i, box in enumerate(boxes):
            assert not any(box.overlaps(other) for other in boxes[:i])
        plt.close(figure)
    assert n_names > 10


def test_close_up_shows_the_closest_cells():
    lT = LineageTree(
        successor={n: [] for n in range(20)},
        time=dict.fromkeys(range(20), 0),
        pos={n: (10 * n, 0) for n in range(20)},
        labels=dict.fromkeys(range(20), "a very long name of a tissue"),
    )
    quality = ReconstructionQuality(lT, lT, matching="id")
    _, axes = quality.plot_close_up(0, n_neighbours=0)
    assert len(points_of(axes["space"], color="#b9b9b9")) == 4
    names = {text.get_text() for text in axes["lineage"].texts}
    assert names == {"a very long nam…"}
    # Only the names that have enough room
    figure, axes = quality.plot_close_up(0, n_neighbours=3)
    figure.canvas.draw()
    boxes = [text.get_window_extent() for text in axes["space"].texts]
    assert 1 <= len(boxes) < 4
    assert all(a.x1 < b.x0 for a, b in pairwise(boxes))


def test_close_up_names_the_parent_that_is_far():
    quality = random_quality(0)
    n_named = 0
    for error in quality.errors("wrong link"):
        figure, axes = quality.plot_close_up(error, 1, n_neighbours=0)
        ax, gold = axes["lineage"], quality.gold_standard
        parents = [
            text.get_text()
            for text in ax.texts
            if getattr(text, "arrow_patch", None)
        ]
        crossed = drawn_links(ax, "#f47230")
        assert parents or crossed
        # Nothing before the first time point
        heights = [
            text.get_position()[1]
            for text in ax.texts
            if not getattr(text, "arrow_patch", None)
        ]
        assert min(heights) > error.time - 1.5
        if gold.time[error.reconstructed_parent] < error.time - 1:
            assert cell_name(gold, error.reconstructed_parent) in parents
            n_named += 1
        plt.close(figure)
    assert n_named


# ----------------------------------------------------------------- the page


def read_page(path):
    """Read the data of an interactive page."""
    text = path.read_text(encoding="utf-8")
    data = json.loads(
        re.search(
            r'<script type="application/json" id="data">(.*?)</script>',
            text,
            re.DOTALL,
        ).group(1)
    )
    types = {"x": "<f4", "positions": "<f4", "lines": "<f4", "levels": "<f4"}
    types |= {"gold_id": "<f8", "auto_id": "<f8"}
    not_packed = ("title",)
    return {
        key: (
            np.frombuffer(base64.b64decode(value), types.get(key, "<i4"))
            if isinstance(value, str) and key not in not_packed
            else value
        )
        for key, value in data.items()
    }


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_page_has_the_right_data(seed, partial, tmp_path):
    quality = random_quality(seed, partial)
    gold, auto = quality.gold_standard, quality.reconstruction
    data = read_page(quality.explore_errors(tmp_path / "errors.html"))
    n = data["n_cells"]
    gold_id, auto_id = data["gold_id"].tolist(), data["auto_id"].tolist()
    assert set(gold_id[:n]) == gold.nodes
    assert set(gold_id[n:]) <= {-1}
    assert np.all(np.diff(data["time"][:n]) >= 0)  # the parents come first

    def ids(items, table):
        return [None if i < 0 else table[i] for i in items]

    assert ids(data["gold_parent"][:n], gold_id) == [
        next(iter(gold.predecessor[i]), None) for i in gold_id[:n]
    ]
    known = set(auto_id) - {-1}
    for node, parent in zip(
        auto_id, ids(data["auto_parent"], auto_id), strict=True
    ):
        expected = None
        if node != -1:
            expected = next(iter(auto.predecessor[node]), None)
            while expected is not None and expected not in known:
                assert partial
                expected = next(iter(auto.predecessor[expected]), None)
        assert parent == expected
    assert data["sentences"] == [
        describe(quality, e) for e in quality.errors()
    ]
    errors = [
        Error(
            data["kinds"][kind]["name"],
            data["time"][item],
            tuple(data["positions"].reshape(-1, 3)[item].tolist()),
            None if gold_id[item] < 0 else gold_id[item],
            None if auto_id[item] < 0 else auto_id[item],
            *ids((parent, found), gold_id),
            affected,
        )
        for kind, item, parent, found, affected in zip(
            data["error_kind"],
            data["error_cell"],
            data["error_parent"],
            data["error_found"],
            data["error_affected"],
            strict=True,
        )
    ]
    assert errors == quality.errors()


@pytest.mark.parametrize("seed", range(4))
def test_page_places_the_cells(seed, tmp_path):
    quality = random_quality(seed)
    gold = quality.gold_standard
    data = read_page(quality.explore_errors(tmp_path / "errors.html"))
    errors = quality.errors()
    n, ids = data["n_cells"], data["gold_id"].astype(int).tolist()
    roots = by_name(gold, gold.roots)
    assert [ids[i] for i in data["roots"]] == roots
    assert [data["names"][i] for i in data["name"][:n]] == [
        cell_name(gold, i) for i in ids[:n]
    ]
    x = lay_out(gold, roots, gold.nodes)
    assert data["x"][:n] == pytest.approx([x[i] for i in ids[:n]])
    assert data["aside"] > max(x.values())
    anchors = {e.node: anchor_of(e) for e in errors if e.cell is None}
    assert data["x"][n:] == pytest.approx(
        [x.get(anchors[i], data["aside"]) for i in data["auto_id"][n:]]
    )
    around = [gold.t_b, gold.t_e, *(e.time for e in errors)]
    assert data["times"] == [min(around), max(around)]
    assert data["n_dimensions"] == 3


def test_page_uses_the_tolerance(tmp_path):
    quality = ReconstructionQuality(GOLD, toy_reconstruction("late division"))
    path = tmp_path / "errors.html"
    n_errors = []
    for tolerance in (0, 1):
        quality.division_tolerance = tolerance
        data = read_page(quality.explore_errors(path))
        assert len(data["error_kind"]) == len(quality.errors())
        n_errors.append(len(data["error_kind"]))
    assert n_errors[0] == n_errors[1] + 2


def test_page_opens_in_the_browser(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    monkeypatch.chdir(tmp_path)
    quality = ReconstructionQuality(GOLD, toy_reconstruction("mixed"))
    path = quality.explore_errors()
    assert path == tmp_path.resolve() / "errors.html"
    assert not opened
    quality.explore_errors("other.html", show=True)
    assert opened == [(tmp_path.resolve() / "other.html").as_uri()]


def test_page_is_a_single_safe_file(tmp_path):
    gold = toy_gold_standard()
    name = "</script><script>alert(1)</script>"
    gold.labels.update(dict.fromkeys(gold.nodes, name))
    quality = ReconstructionQuality(gold, toy_reconstruction("mixed"))
    path = quality.explore_errors(str(tmp_path / "errors.html"))
    assert path.is_absolute()
    text = path.read_text(encoding="utf-8")
    assert "alert" not in text.replace(
        "\\u003c/script>\\u003cscript>alert", ""
    )
    assert read_page(path)["names"] == [name]
    addresses = set(re.findall(r"https?://[^\s\"']+", text))
    assert addresses == {"http://www.w3.org/2000/svg"}  # not loaded
    assert not re.search(r"<(script|link|img)[^>]*(src|href)=", text)
