import warnings

import numpy as np
import pytest
from quality_toys import (
    TOY_ERRORS,
    toy_gold_standard,
    toy_reconstruction,
)
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from lineagetree import LineageTree, ReconstructionQuality
from lineagetree.measure.quality import (
    Ancestry,
    Detection,
    Divisions,
    Links,
    match_cells,
)
from lineagetree.tree_approximation import tree_style

GOLD = toy_gold_standard()

# Checked by hand on the drawing of the toy dataset:
# error: (cells missed, false cells), (links correct, missing, wrong,
# spurious), (divisions correct, missed, false), shifts of the divisions
EXPECTED = {
    "perfect": ((0, 0), (55, 0, 0, 0), (3, 0, 0), (0, 0, 0)),
    "missed cell, broken track": (
        (1, 0),
        (53, 1, 0, 0),
        (3, 0, 0),
        (0, 0, 0),
    ),
    "missed cell, gap closed": ((1, 0), (54, 0, 0, 0), (3, 0, 0), (0, 0, 0)),
    "false cell": ((0, 1), (55, 0, 0, 0), (3, 0, 0), (0, 0, 0)),
    "cell split in two": ((0, 3), (55, 0, 0, 0), (3, 0, 1), (0, 0, 0)),
    "track ends too early": ((4, 0), (51, 0, 0, 0), (3, 0, 0), (0, 0, 0)),
    "broken track": ((0, 0), (54, 1, 0, 0), (3, 0, 0), (0, 0, 0)),
    "early swap": ((0, 0), (53, 0, 2, 0), (3, 0, 0), (0, 0, 0)),
    "late swap": ((0, 0), (53, 0, 2, 0), (3, 0, 0), (0, 0, 0)),
    "swap and swap back": ((0, 0), (51, 0, 4, 0), (3, 0, 0), (0, 0, 0)),
    "two tracks joined": ((0, 0), (55, 0, 0, 1), (3, 0, 0), (0, 0, 0)),
    "missed division": ((0, 0), (54, 1, 0, 0), (2, 1, 0), (0, 0)),
    "false division": ((0, 0), (55, 0, 0, 1), (3, 0, 1), (0, 0, 0)),
    "late division": ((1, 0), (53, 0, 1, 0), (3, 0, 0), (0, 0, 1)),
    "daughters merged": (
        (4, 2),
        (51, 0, 0, 0),
        (3, 0, 0),
        (0, 0, 2),
    ),
    "early division": ((0, 1), (54, 0, 1, 0), (3, 0, 0), (0, 0, -1)),
    "wrong mother": ((0, 0), (54, 0, 1, 0), (2, 1, 1), (0, 0)),
    "sisters swapped": ((0, 0), (53, 0, 2, 0), (3, 0, 0), (0, 0, 0)),
    "no link": ((0, 0), (0, 55, 0, 0), (0, 3, 0), ()),
    "mixed": ((2, 1), (51, 0, 2, 0), (2, 1, 1), (0, 1)),
}


def random_tree(rng, n_roots=5, n_times=15, p_divide=0.1, p_end=0.03):
    """Simulate a dataset of cells that divide, leave and appear."""
    successor, time, current, n = {}, {}, [], 0
    for t in range(n_times):
        following = []
        for cell in current:
            draw = rng.random()
            n_next = 2 if draw < p_divide else 0 if draw > 1 - p_end else 1
            successor[cell] = list(range(n, n + n_next))
            following += successor[cell]
            n += n_next
        n_new = n_roots if t == 0 else int(rng.random() < 0.3)
        following += range(n, n + n_new)
        n += n_new
        time.update(dict.fromkeys(following, t))
        current = following
    successor.update({cell: [] for cell in current})
    return LineageTree(
        successor=successor,
        time=time,
        pos={c: rng.uniform(0, 30, 3) for c in time},
    )


def damage(gold, rng, rate=0.08):
    """Remove cells and rewire links of a tree at random, keeping the ids."""
    kept = {n for n in sorted(gold.nodes) if rng.random() > rate}
    predecessor = {}
    for n in sorted(kept):
        parent = gold.predecessor[n]
        draw = rng.random()
        before = gold.time_nodes.get(gold.time[n] - 1, set())
        candidates = sorted(kept & before)
        if draw < rate and candidates:
            parent = (int(rng.choice(candidates)),)
        elif draw < 2 * rate:
            parent = ()
        elif parent and parent[0] not in kept:  # sometimes close the gap
            parent = gold.predecessor[parent[0]] if draw < 0.6 else ()
        predecessor[n] = parent if kept.issuperset(parent) else ()
    return LineageTree(
        predecessor=predecessor, time={n: gold.time[n] for n in kept}
    )


def naive_ancestry(gold, auto, partial=False):
    """Compute the outcomes of the ancestors from their definition."""
    common = gold.nodes & auto.nodes
    n_lags = max(gold.time[n] for n in common) - min(
        gold.time[n] for n in common
    )
    counts = np.zeros((4, n_lags), dtype=int)
    for n in common:
        root = n
        while gold.predecessor[root]:
            root = gold.predecessor[root][0]
        for lag in range(1, n_lags + 1):
            t = gold.time[n] - lag
            true = gold.get_ancestor_at_t(n, t)
            found = auto.get_ancestor_at_t(n, t)
            true = true if true in common else None
            found = found if found in common else None
            if true is None and found is None:
                continue
            if true is None:
                if partial and t < gold.time[root]:
                    continue
                outcome = 3
            elif found is None:
                outcome = 1
            else:
                outcome = 0 if true == found else 2
            counts[outcome, lag - 1] += 1
    return counts


@pytest.mark.parametrize("error", TOY_ERRORS)
def test_toy_errors(error):
    quality = ReconstructionQuality(GOLD, toy_reconstruction(error))
    (missed, false), links, divisions, shifts = EXPECTED[error]
    assert quality.detection == Detection(59 - missed, missed, false)
    assert quality.links == Links(*links)
    assert quality.divisions() == Divisions(*divisions, shifts)
    values = quality.summary()
    del values["ancestry_horizon"]
    assert (min(values.values()) == 1) == (error == "perfect")


def test_perfect_and_empty_reconstructions():
    perfect = ReconstructionQuality(GOLD, toy_reconstruction("perfect"))
    assert perfect.ancestry.horizon() == 12
    quality = ReconstructionQuality(GOLD, toy_reconstruction("no link"))
    assert quality.links.accuracy == quality.ancestry.score == 0
    assert quality.ancestry.horizon() == 0
    nothing = ReconstructionQuality(GOLD, GOLD, matching={})
    assert nothing.detection.recall == 0
    assert np.isnan(nothing.links.accuracy)
    assert np.isnan(nothing.ancestry.score)
    assert nothing.ancestry.horizon() == 0
    assert np.isnan(nothing.shape().similarity)


def test_same_local_errors_different_global_impact():
    early, late = (
        ReconstructionQuality(GOLD, toy_reconstruction(e))
        for e in ("early swap", "late swap")
    )
    assert early.links == late.links
    assert early.ancestry.score < late.ancestry.score
    assert early.errors("links")[0].affected > late.errors("links")[0].affected


def test_horizon_does_not_go_beyond_the_lineages():
    """Tracks of 5 time points say nothing about longer durations."""
    gold = LineageTree(
        successor={n: [n + 1] for n in range(50) if n % 5 != 4},
        time={n: n for n in range(50)},
    )
    quality = ReconstructionQuality(gold, gold, matching="id")
    assert quality.ancestry.accuracy[:4].tolist() == [1, 1, 1, 1]
    assert quality.ancestry.horizon() == 4
    single = LineageTree(successor={0: [], 1: []}, time={0: 0, 1: 1})
    quality = ReconstructionQuality(single, single, matching="id")
    assert quality.ancestry.horizon() == 0


def test_horizon_stops_at_the_first_dip():
    """The accuracy is 1, 0.5, not defined, then 1 again."""
    none = np.zeros(4, dtype=int)
    correct, wrong = np.array([10, 5, 0, 8]), np.array([0, 5, 0, 0])
    ancestry = Ancestry(np.arange(1, 5), correct, none, wrong, none)
    assert ancestry.horizon() == 1
    assert ancestry.horizon(0.5) == 4


def test_horizon_when_links_skip_time_points():
    """One cell every 5 time points: nothing is judged before 5."""
    time = {n: 5 * n for n in range(10)}
    gold = LineageTree(successor={n: [n + 1] for n in range(9)}, time=time)
    auto = LineageTree(successor={n: [] for n in range(10)}, time=time)
    quality = ReconstructionQuality(gold, auto, matching="id")
    assert quality.ancestry.horizon() == 0
    broken = LineageTree(
        successor={n: [n + 1] if n % 3 != 2 else [] for n in range(9)}
        | {9: []},
        time=time,
    )
    quality = ReconstructionQuality(gold, broken, matching="id")
    assert quality.ancestry.accuracy[4] == pytest.approx(6 / 9)
    assert quality.ancestry.accuracy[9] == pytest.approx(3 / 8)
    assert quality.ancestry.horizon(0.5) == 5


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("seed", range(15))
def test_ancestry_matches_its_definition(seed, partial):
    rng = np.random.default_rng(seed)
    gold = random_tree(rng)
    auto = damage(gold, rng)
    quality = ReconstructionQuality(gold, auto, matching="id", partial=partial)
    found = quality.ancestry
    np.testing.assert_array_equal(
        [found.correct, found.missing, found.wrong, found.spurious],
        naive_ancestry(gold, auto, partial),
    )
    assert found.score == pytest.approx(
        np.nansum(found.accuracy * found.judged) / found.judged.sum()
    )


@pytest.mark.parametrize("seed", range(5))
def test_matching_is_optimal(seed):
    rng = np.random.default_rng(seed)
    gold = random_tree(rng, n_roots=20)
    auto = LineageTree(
        successor=dict(gold.successor),
        time=dict(gold.time),
        pos={n: p + rng.normal(0, 2, 3) for n, p in gold.pos.items()},
    )
    radius = 6
    matching = match_cells(gold, auto, radius)
    for t, nodes in gold.time_nodes.items():
        nodes = sorted(nodes)
        distance = cdist(*([lT.pos[n] for n in nodes] for lT in (gold, auto)))
        cost = np.minimum(distance - radius, 0)
        best = cost[linear_sum_assignment(cost)].sum()
        found = sum(
            np.linalg.norm(gold.pos[n] - auto.pos[matching[n]]) - radius
            for n in nodes
            if n in matching
        )
        assert found == pytest.approx(best), t


def test_matching_does_not_depend_on_the_unit():
    rng = np.random.default_rng(0)
    pos = rng.uniform(0, 1, (2, 30, 3))
    matchings = []
    for unit in (1, 1e-20, 1e20):
        gold, auto = (
            LineageTree(
                successor={n: [] for n in range(30)},
                pos=dict(enumerate(unit * x)),
            )
            for x in pos
        )
        matchings.append(match_cells(gold, auto, 0.3 * unit))
    assert 10 < len(matchings[0]) < 30
    assert matchings[0] == matchings[1] == matchings[2]


def test_default_max_distance_follows_the_density():
    """Cells are 10 apart, then 2 apart; there is only one at the end."""
    positions = {0: 0, 1: 10, 2: 0, 3: 2, 4: 0, 5: 50}  # 5 is far away
    lT = LineageTree(
        successor={0: [2], 1: [3], 2: [4], 5: []},
        time={0: 0, 1: 0, 2: 1, 3: 1, 5: 1, 4: 2},
        pos={n: (x, 0, 0) for n, x in positions.items()},
    )
    shifted = LineageTree(
        successor=dict(lT.successor),
        time=dict(lT.time),
        pos={n: (x + 0.9, 0, 0) for n, x in positions.items()},
    )
    quality = ReconstructionQuality(lT, shifted)
    assert quality.max_distance == {0: 5, 1: 1, 2: 1}
    assert quality.matching == {n: n for n in range(6)}
    # 0.9 is too far for 0.5, whatever the time point
    assert match_cells(lT, shifted, 0.5) == {}
    assert match_cells(lT, shifted, {0: 5, 1: 0.5, 2: 0.5}) == {0: 0, 1: 1}


def test_matching_uses_the_spatial_resolution():
    auto = toy_reconstruction("perfect")
    auto.pos = {n: p / 10 for n, p in auto.pos.items()}
    assert ReconstructionQuality(GOLD, auto).detection.recall < 1
    auto.spatial_resolution = np.full(3, 10)
    assert ReconstructionQuality(GOLD, auto).detection.recall == 1


def test_partial_gold_standard():
    """Only A2, from time point 5 to 9, is annotated."""
    annotated = {
        n
        for n in GOLD.nodes
        if GOLD.cell_name[n] == "A2" and 5 <= GOLD.time[n] <= 9
    }
    partial_gold = GOLD.get_subtree(annotated)
    perfect = ReconstructionQuality(
        partial_gold, toy_reconstruction("perfect"), 4, partial=True
    )
    assert perfect.links.accuracy == perfect.ancestry.score == 1
    assert np.isnan(perfect.detection.precision)
    assert np.isnan(perfect.shape().similarity)
    assert perfect.divisions() == Divisions(0, 0, 0)
    broken = ReconstructionQuality(
        partial_gold, toy_reconstruction("broken track"), 4, partial=True
    )
    assert broken.links.missing == 1


def test_partial_gold_standard_does_not_judge_the_unknown():
    """Two annotated fragments may belong to the same lineage or not."""
    fragments = {
        n
        for n in GOLD.nodes
        if (GOLD.cell_name[n] == "A" and GOLD.time[n] < 2)
        or (GOLD.cell_name[n] in ("A1", "A2") and GOLD.time[n] < 8)
    }
    gold = GOLD.get_subtree(fragments)
    auto = toy_reconstruction("perfect")
    with pytest.warns(UserWarning, match="time points"):
        complete = ReconstructionQuality(gold, auto, 4)
    partial = ReconstructionQuality(gold, auto, 4, partial=True)
    assert complete.links.spurious == 2
    assert partial.links.spurious == 0
    assert partial.ancestry.score == 1
    assert complete.divisions().false > 0
    assert partial.divisions().false == 0


def test_partial_gold_standard_judges_what_it_knows():
    """The mother of 1 is annotated but missed, and 2 takes her place."""
    gold = LineageTree(
        successor={0: [1], 1: [], 2: []}, time={0: 0, 1: 1, 2: 0}
    )
    auto = LineageTree(successor={2: [1], 1: []}, time={2: 0, 1: 1})
    quality = ReconstructionQuality(gold, auto, matching="id", partial=True)
    assert quality.links == Links(0, 0, 0, 1)
    assert quality.ancestry.spurious.tolist() == [1]
    # The daughters of the wrong division are annotated from the beginning
    quality = ReconstructionQuality(
        GOLD, toy_reconstruction("wrong mother"), 4, partial=True
    )
    assert quality.divisions() == Divisions(2, 1, 1, (0, 0))


def test_partial_gold_standard_and_divisions_of_other_cells():
    """A link to a cell that is not annotated does not create a division."""
    gold = LineageTree(
        successor={0: [1, 2], 1: [3], 2: [4], 3: [5], 4: [6], 5: [7], 6: [8]}
    )
    time = dict(gold.time)
    # 5 and 6 are exchanged; only 0, 1, 3, 5 and 7 are annotated
    auto = LineageTree(
        successor={0: [1, 2], 1: [3], 2: [4], 3: [6], 4: [5], 5: [7], 6: [8]},
        time=time,
    )
    quality = ReconstructionQuality(
        gold.get_subtree({0, 1, 3, 5, 7}), auto, matching="id", partial=True
    )
    assert quality.links.wrong == 1
    assert quality.divisions().false == 0
    # but a division between annotated cells is judged
    auto = LineageTree(
        successor={0: [1, 2], 1: [3], 2: [4], 3: [], 4: [5, 6], 5: [7]},
        time={n: t for n, t in time.items() if n != 8},
    )
    quality = ReconstructionQuality(gold, auto, matching="id", partial=True)
    assert quality.divisions().false == 1
    # unless the annotation of a daughter starts after the division
    quality = ReconstructionQuality(
        gold.get_subtree(gold.nodes - {4}), auto, matching="id", partial=True
    )
    assert quality.divisions().false == 0


def test_successive_divisions_without_a_cell_in_between():
    """They are recognised as one, whether the annotation is partial or not."""
    gold = LineageTree(successor={0: [1, 2], 1: [3, 4], 2: [5]})
    auto = LineageTree(
        successor={0: [9, 2], 9: [3, 4], 2: [5]},
        time={0: 0, 9: 1, 2: 1, 3: 2, 4: 2, 5: 2},
    )
    for partial in (False, True):
        quality = ReconstructionQuality(
            gold, auto, matching="id", partial=partial
        )
        assert quality.divisions() == Divisions(1, 1, 1, (0,))


@pytest.mark.parametrize(
    "error, shift",
    [("late division", 1), ("early division", 1), ("daughters merged", 2)],
)
def test_division_tolerance(error, shift):
    auto = toy_reconstruction(error)
    for tolerance in range(5):
        expected = (3, 0, 0) if tolerance >= shift else (2, 1, 1)
        quality = ReconstructionQuality(
            GOLD, auto, division_tolerance=tolerance
        )
        for divisions in (quality.divisions(), quality.divisions(tolerance)):
            assert expected == (
                divisions.correct,
                divisions.missed,
                divisions.false,
            )
        assert quality.summary()["division_f1"] == expected[0] / 3


def delayed_division(delay):
    """Make a tree that divides at t = 2 + delay, the ids being the same."""
    first, second = range(10), range(13, 20)
    successor = {n: [n + 1] for n in (*first[:-1], *second[:-1])}
    successor[2 + delay].append(second[delay])
    for n in second[:delay]:
        del successor[n]
    time = {n: n for n in first} | {n: n - 10 for n in second[delay:]}
    return LineageTree(successor=successor, time=time)


def test_divisions_are_accepted_up_to_three_time_points_by_default():
    gold = delayed_division(0)
    for delay in range(5):
        quality = ReconstructionQuality(
            gold, delayed_division(delay), matching="id"
        )
        assert quality.division_tolerance == 3
        shifts = (delay,) if delay <= 3 else ()
        assert quality.divisions().shifts == shifts
        assert len(quality.errors("divisions")) == (0 if delay <= 3 else 2)


def test_the_tolerance_can_be_changed_later():
    quality = ReconstructionQuality(GOLD, toy_reconstruction("late division"))
    assert quality.summary()["division_f1"] == 1
    assert quality.errors("divisions") == []
    quality.division_tolerance = 0
    assert quality.summary()["division_f1"] == 2 / 3
    assert len(quality.errors("divisions")) == 2
    # A value given to `divisions` is not kept
    assert quality.divisions(1).f1 == 1
    assert quality.division_tolerance == 0


@pytest.mark.parametrize("delay", [1, 2, 3])
def test_division_time_when_the_daughters_are_merged(delay):
    """The daughters are first detected as one cell, that matches nothing."""
    gold = LineageTree(
        successor={0: [1], 1: [10, 20]}
        | {n: [n + 1] for n in (*range(10, 15), *range(20, 25))}
    )
    merged = {30 + i: [31 + i] for i in range(delay)}
    merged[29 + delay] = [10 + delay, 20 + delay]
    auto = LineageTree(
        successor={0: [1], 1: [30]}
        | merged
        | {n: [n + 1] for i in (10, 20) for n in range(i + delay, i + 5)},
    )
    quality = ReconstructionQuality(gold, auto, matching="id")
    assert quality.links.accuracy == 1
    assert quality.divisions(delay).shifts == (delay,)
    assert quality.divisions(delay - 1).correct == 0
    back = ReconstructionQuality(auto, gold, matching="id")
    assert back.divisions(delay).shifts == (-delay,)


def test_division_time_when_a_gap_is_closed():
    """The mother is missed for the 3 time points before the division."""
    gold = LineageTree(
        successor={n: [n + 1] for n in range(5)} | {5: [6, 7], 6: [8], 7: [9]}
    )
    auto = LineageTree(
        successor={0: [1], 1: [2], 2: [6, 7], 6: [8], 7: [9]},
        time={n: t for n, t in gold.time.items() if n not in (3, 4, 5)},
    )
    quality = ReconstructionQuality(gold, auto, matching="id")
    assert quality.divisions(0).shifts == (0,)
    # The division takes place between 2 and 5 in auto, and at 6 in late
    late = LineageTree(
        successor={0: [1], 1: [2], 2: [10], 10: [8, 9]},
        time={0: 0, 1: 1, 2: 2, 10: 6, 8: 7, 9: 7},
    )
    quality = ReconstructionQuality(auto, late, matching="id")
    assert quality.divisions().shifts == (1,)
    quality = ReconstructionQuality(late, auto, matching="id")
    assert quality.divisions().shifts == (-1,)


def test_a_duplicate_of_the_mother_does_not_hide_the_division():
    """The mother is matched to a second detection, which has no link."""
    x = {0: 0, 1: 0, 2: -9, 3: 9, 4: -9, 5: 9}
    gold = LineageTree(
        successor={0: [1], 1: [2, 3], 2: [4], 3: [5]},
        pos={n: (x[n], 0, 0) for n in x},
    )
    auto = LineageTree(
        successor=dict(gold.successor) | {99: []},
        time=dict(gold.time) | {99: 1},
        pos=dict(gold.pos) | {1: (0.2, 0, 0), 99: (0.1, 0, 0)},
    )
    quality = ReconstructionQuality(gold, auto, 4)
    assert quality.matching[1] == 99
    assert quality.divisions(0).shifts == (0,)
    assert quality.divisions(0).f1 == 1
    quality = ReconstructionQuality(auto, gold, 4)
    assert quality.divisions(0).f1 == 1


@pytest.mark.parametrize(
    "gold, auto, expected",
    [
        pytest.param(
            {0: [1], 1: [2, 3], 2: [4], 3: [5], 10: [11], 11: [12]},
            {0: [1], 1: [12], 12: [4, 5], 10: [11], 2: [], 3: []},
            Divisions(0, 1, 1),
            id="the right daughters come from a neighbour, 12",
        ),
        pytest.param(
            {0: [1, 2], 1: [3], 2: [4]},
            {0: [1, 2], 1: [3, 4], 2: []},
            Divisions(1, 0, 1, (0,)),
            id="the daughters divide again, into the same two lineages",
        ),
        pytest.param(
            {0: [1, 2], 1: [3]},
            {0: [1, 3], 1: [], 2: []},
            Divisions(0, 1, 1),
            id="the two daughters, 1 and 3, are the same cell",
        ),
        pytest.param(
            {0: [1, 2], 1: [3], 3: [4, 5], 2: [6], 6: [7]},
            {0: [1], 1: [3, 5], 3: [4], 2: [6], 6: [7]},
            Divisions(1, 1, 0, (-1,)),
            id="division of 0 missed, the one of 3 one time point early",
        ),
    ],
)
def test_ambiguous_divisions(gold, auto, expected):
    gold = LineageTree(successor=gold)
    auto = LineageTree(successor=auto, time=dict(gold.time))
    found = ReconstructionQuality(gold, auto, matching="id").divisions()
    assert found == expected
    back = ReconstructionQuality(auto, gold, matching="id").divisions()
    assert back == Divisions(
        expected.correct,
        expected.false,
        expected.missed,
        tuple(-shift for shift in expected.shifts),
    )


def naive_divisions(quality, tolerance):
    """List the shifts of the correct divisions, from the definition."""
    trees = (quality.gold_standard, quality.reconstruction)
    common = quality.common_trees
    gold_time = common[0].time

    def lineage(lT, node):
        """Return a node and all its ancestors, the closest first."""
        nodes = [node]
        while lT.predecessor[nodes[-1]]:
            nodes.append(lT.predecessor[nodes[-1]][0])
        return nodes

    def times(tree, mother):
        """Return the time points at which the division may take place."""
        ids = quality.matching if tree else {n: n for n in quality.matching}
        paths = [
            lineage(trees[tree], ids[n])
            for n in common[tree].successor[mother]
        ]
        shared = set.intersection(*(set(path[1:]) for path in paths))
        start = max(trees[tree].time[n] for n in shared)
        end = min(
            trees[tree].time[n] for path in paths for n in set(path) - shared
        )
        return range(start, end)

    mothers = [
        [n for n, s in lT.successor.items() if len(s) > 1] for lT in common
    ]
    pairs = []
    for gold in mothers[0]:
        for auto in mothers[1]:
            shift = min(
                (t1 - t0 for t0 in times(0, gold) for t1 in times(1, auto)),
                key=abs,
            )
            same = False
            for tree, early, late in ((0, gold, auto), (1, auto, gold)):
                daughters = common[tree].successor[early]
                late_daughters = common[1 - tree].successor[late]
                origins = [
                    {d for d in daughters if d in lineage(common[tree], n)}
                    for n in late_daughters
                ]
                same |= (
                    early in lineage(common[1 - tree], late)
                    and not {
                        n
                        for n in lineage(common[tree], late)
                        if gold_time[n] <= gold_time[early]
                    }.difference(lineage(common[tree], early))
                    and len(set.union(*origins))
                    == len(daughters)
                    == len(late_daughters)
                )
            if same and abs(shift) <= tolerance:
                pairs.append((abs(shift), gold, auto, shift))
    # Each division is used at most once, the closest in time first
    used, shifts = set(), []
    for _, gold, auto, shift in sorted(pairs):
        if used.isdisjoint({("gold", gold), ("auto", auto)}):
            used |= {("gold", gold), ("auto", auto)}
            shifts.append(shift)
    return sorted(shifts)


@pytest.mark.parametrize("tolerance", [0, 1, 3, 6])
@pytest.mark.parametrize("seed", range(20))
def test_divisions_match_their_definition(seed, tolerance):
    rng = np.random.default_rng(seed)
    gold = random_tree(rng, p_divide=0.15)
    auto = damage(gold, rng, rate=0.15)
    quality = ReconstructionQuality(gold, auto, matching="id")
    found = quality.divisions(tolerance)
    assert sorted(found.shifts) == naive_divisions(quality, tolerance)
    for lT, errors in ((gold, found.missed), (auto, found.false)):
        n_divisions = sum(len(s) > 1 for s in lT.successor.values())
        assert found.correct + errors == n_divisions


@pytest.mark.parametrize("seed", range(5))
def test_exchanging_the_trees_exchanges_the_errors(seed):
    rng = np.random.default_rng(seed)
    gold = random_tree(rng)
    auto = damage(gold, rng)
    one = ReconstructionQuality(gold, auto, matching="id")
    other = ReconstructionQuality(auto, gold, matching="id")
    assert one.detection.recall == other.detection.precision
    assert one.links.wrong == other.links.wrong
    assert one.links.missing == other.links.spurious
    assert one.links.accuracy == other.links.accuracy
    np.testing.assert_array_equal(
        one.ancestry.missing, other.ancestry.spurious
    )
    assert one.ancestry.score == other.ancestry.score
    assert one.divisions().missed == other.divisions().false
    assert sorted(one.divisions().shifts) == sorted(
        -shift for shift in other.divisions().shifts
    )


@pytest.mark.parametrize("style", ["simple", "full", "mini"])
@pytest.mark.parametrize("seed", range(5))
def test_shape_uses_the_distance_of_the_library(seed, style):
    """Put the two common trees in one dataset to compare them with it."""
    rng = np.random.default_rng(seed)
    gold = random_tree(rng)
    quality = ReconstructionQuality(gold, damage(gold, rng), matching="id")
    shift = max(gold.nodes) + 1
    first, second = quality.common_trees
    both = LineageTree(
        successor=dict(first.successor)
        | {
            n + shift: tuple(m + shift for m in s)
            for n, s in second.successor.items()
        },
        time=dict(first.time) | {n + shift: t for n, t in second.time.items()},
    )
    shape = quality.shape(style)
    total, size = 0, 0
    for root in first.roots:
        distance, norms = both.unordered_tree_edit_distance(
            root, root + shift, style=style, norm=None, return_norms=True
        )
        assert shape.per_tree[root] == pytest.approx(1 - distance / sum(norms))
        total, size = total + distance, size + sum(norms)
    assert set(shape.per_tree) == first.roots
    assert shape.similarity == pytest.approx(1 - total / size)
    assert 0 <= shape.similarity <= 1


def test_shape_of_known_trees():
    """A chain of 20 cells divides into two chains of 20 cells."""
    successor = {n: [n + 1] for n in range(59)} | {19: [20, 40], 39: []}
    gold = LineageTree(successor=successor)
    auto = LineageTree(successor=successor | {19: [20]}, time=dict(gold.time))
    quality = ReconstructionQuality(gold, auto, matching="id")
    # A chain of 20 is paired with the one of 40, or 40 cells with 40 cells
    assert quality.shape().similarity == pytest.approx(2 * 20 / (60 + 40))
    assert quality.shape("full").similarity == pytest.approx(80 / 100)


def test_shape_ignores_detection_and_identity():
    for error in ("missed cell, gap closed", "cell split in two", "late swap"):
        quality = ReconstructionQuality(GOLD, toy_reconstruction(error))
        assert quality.shape().similarity == 1, error


def test_shape_with_a_style_that_uses_a_property():
    """Properties and positions follow the cells, whatever their ids."""

    class Expression(tree_style.simple.value):
        """Style that adds the difference of expression to each match."""

        def delta(self, x, y, corres1, corres2, times1, times2):
            """Add the difference between the first cells of the chains."""
            cost = super().delta(x, y, corres1, corres2, times1, times2)
            if x is None or y is None:
                return cost
            values = [lT.expression for lT in quality.common_trees]
            return cost + abs(values[0][corres1[x]] - values[1][corres2[y]])

    gold = LineageTree(
        successor={0: [1], 1: [2]},
        pos={n: (n, 0, 0) for n in range(3)},
        expression={0: 5, 1: 1, 2: 1},
    )
    auto = LineageTree(
        successor={10: [11], 11: [12]},
        pos={n: (n - 10, 0, 1) for n in range(10, 13)},
        expression={10: 3, 11: 1, 12: 1},
    )
    quality = ReconstructionQuality(gold, auto, 2)
    assert quality.shape().similarity == 1
    assert quality.shape(Expression).similarity == pytest.approx(1 - 2 / 6)
    np.testing.assert_array_equal(quality.common_trees[1].pos[2], (2, 0, 1))


def test_common_trees_without_all_the_positions():
    """The library can add cells without a position."""
    gold = LineageTree(
        successor={0: [1], 1: []}, pos={0: (0, 0, 0), 1: (1, 0, 0)}
    )
    gold.add_chain(1, 2, downstream=True)
    quality = ReconstructionQuality(gold, gold, matching="id")
    assert quality.common_trees[0].pos == {}
    assert quality.shape().similarity == 1


def test_common_trees():
    quality = ReconstructionQuality(GOLD, toy_reconstruction("mixed"))
    gold, auto = quality.common_trees
    assert gold.nodes == auto.nodes == set(quality.matching)
    assert gold.time == auto.time
    edges, found = set(gold.edges), set(auto.edges)
    assert len(edges & found) == quality.links.correct
    assert len(edges - found) == quality.links.missing + quality.links.wrong
    assert len(found - edges) == quality.links.spurious + quality.links.wrong


def test_wrong_inputs():
    some_positions = LineageTree(
        successor=dict(GOLD.successor), time=dict(GOLD.time)
    )
    for pos in ({}, {0: np.zeros(3)}):
        some_positions.pos = pos
        with pytest.raises(ValueError, match="positions"):
            ReconstructionQuality(GOLD, some_positions)
        with pytest.raises(ValueError, match="positions"):
            ReconstructionQuality(some_positions, GOLD)
    with pytest.raises(ValueError, match="partial"):
        ReconstructionQuality(GOLD, GOLD, partial=True)
    with pytest.raises(ValueError, match="one to one"):
        ReconstructionQuality(GOLD, GOLD, matching={0: 0, 1: 0})
    with pytest.raises(ValueError, match="same time"):
        ReconstructionQuality(GOLD, GOLD, matching={0: 1})
    with pytest.raises(ValueError, match='"id"'):
        ReconstructionQuality(GOLD, GOLD, matching="name")
    for distance in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="positive"):
            ReconstructionQuality(GOLD, GOLD, distance)
    with pytest.raises(ValueError, match="each time point"):
        ReconstructionQuality(GOLD, GOLD, {0: 5})
    alone = LineageTree(successor={0: []}, pos={0: (0, 0, 0)})
    with pytest.raises(ValueError, match="max_distance"):
        ReconstructionQuality(alone, alone)


def test_time_offset_is_reported():
    late = LineageTree(
        successor=dict(GOLD.successor),
        time={n: t + 1 for n, t in GOLD.time.items()},
        pos=GOLD.pos,
    )
    with pytest.warns(UserWarning, match="time points"):
        ReconstructionQuality(GOLD, late)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ReconstructionQuality(GOLD, late, 4, partial=True)


def test_prediction_when_links_skip_time_points():
    """The prediction depends on the number of links, not on their length."""
    curves = []
    for step in (1, 5):
        time = {n: step * n for n in range(60)}
        gold = LineageTree(
            successor={n: [n + 1] for n in range(59)}, time=time
        )
        auto = LineageTree(
            successor={n: [n + 1] if n % 7 else [] for n in range(59)},
            time=time,
        )
        quality = ReconstructionQuality(gold, auto, matching="id")
        curves.append(quality.plot_ancestry()[1].lines[1].get_ydata()[::step])
    np.testing.assert_allclose(*curves)


def test_plot_ancestry():
    quality = ReconstructionQuality(GOLD, toy_reconstruction("broken track"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, ax = quality.plot_ancestry(label="broken track")
    curve, prediction = (line.get_ydata() for line in ax.lines)
    assert curve[0] == prediction[0] == 1
    assert curve[1] == quality.ancestry.accuracy[0]
    assert prediction[3] == pytest.approx(quality.links.accuracy**3)
    assert quality.plot_ancestry(ax)[1] is ax
