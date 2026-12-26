"""Quality of a reconstructed lineage tree, compared to a gold standard.

The comparison has two steps:

1. the cells of the two trees are matched one to one, at each time point;
2. the unmatched cells are removed from both trees, and each remaining cell
   is linked to its closest remaining ancestor.

After step 2 the two trees have exactly the same cells and can only differ by
their links. Detection is measured on step 1 and linkage on step 2, so that a
missed cell is not counted a second time as missing links.

[`ReconstructionQuality`][lineagetree.measure.quality.ReconstructionQuality]
gives five measures, from the most local to the most global:

- ``detection``: are the cells found?
- ``links``: is the parent of a cell the right one?
- ``divisions``: are the divisions found, with the right mother and
  daughters?
- ``ancestry``: is the ancestor of a cell, any time before, the right one?
- ``shape``: do the trees have the same shape, whoever the cells are?

It also tells where the errors are, and what they are:

- ``errors`` lists them, with their kind and their place in time, in space and
  in the lineages;
- ``plot_errors`` maps them on the whole dataset, on some clones, during some
  time points or in a part of space;
- ``plot_close_up`` shows the two trees around one of them;
- ``explore_errors`` writes an interactive page to go through them.
"""

from __future__ import annotations

import warnings
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Sequence,
)
from dataclasses import dataclass, field
from functools import cached_property
from functools import partial as partial_function
from typing import Literal, NamedTuple

import numpy as np
from edist import uted
from matplotlib import pyplot as plt
from scipy.sparse import coo_matrix, eye, hstack
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import KDTree

from ..lineage_tree import LineageTree
from ..tree_approximation import TreeApproximationTemplate, tree_style
from .quality_display import plot_close_up, plot_errors
from .quality_errors import (
    Error,
    anchor_of,
    assign_clones,
    choose_kinds,
    is_inside,
    scaled_positions,
)
from .quality_explorer import explore_errors


def _ratio(part: float, total: float) -> float:
    """Divide two counts, or return NaN when there is nothing to count.

    Parameters
    ----------
    part : float
        The numerator.
    total : float
        The denominator.

    Returns
    -------
    float
        ``part / total``, or NaN if ``total`` is 0.
    """
    return float(part / total) if total else float("nan")


@dataclass(frozen=True)
class Detection:
    """Result of the matching of the cells.

    Attributes
    ----------
    matched : int
        Number of cells of the gold standard found in the reconstruction.
    missed : int
        Number of cells of the gold standard that were not found.
    false : int or float
        Number of reconstructed cells that match no cell of the gold
        standard. NaN when the gold standard is partial.
    """

    matched: int
    missed: int
    false: float

    @property
    def recall(self) -> float:
        """Fraction of the cells of the gold standard that were found."""
        return _ratio(self.matched, self.matched + self.missed)

    @property
    def precision(self) -> float:
        """Fraction of the reconstructed cells that are real."""
        return _ratio(self.matched, self.matched + self.false)

    @property
    def f1(self) -> float:
        """Harmonic mean of the precision and the recall."""
        return _ratio(
            2 * self.matched, 2 * self.matched + self.missed + self.false
        )


@dataclass(frozen=True)
class Links:
    """Agreement between the two trees on the parent of each matched cell.

    Each cell that has a parent in at least one of the trees is counted
    exactly once.

    Attributes
    ----------
    correct : int
        The parent is the same in both trees.
    missing : int
        The cell has a parent in the gold standard only.
    wrong : int
        The cell has a different parent in each tree.
    spurious : int
        The cell has a parent in the reconstruction only.
    """

    correct: int
    missing: int
    wrong: int
    spurious: int

    @property
    def accuracy(self) -> float:
        """Probability that the parent of a cell is the right one."""
        return _ratio(
            self.correct,
            self.correct + self.missing + self.wrong + self.spurious,
        )

    @property
    def recall(self) -> float:
        """Fraction of the links of the gold standard that were found."""
        return _ratio(self.correct, self.correct + self.missing + self.wrong)

    @property
    def precision(self) -> float:
        """Fraction of the reconstructed links that are real."""
        return _ratio(self.correct, self.correct + self.wrong + self.spurious)


@dataclass(frozen=True)
class Divisions:
    """Result of the matching of the divisions.

    Attributes
    ----------
    correct : int
        Number of divisions found with the right mother and daughters.
    missed : int
        Number of divisions of the gold standard that were not found.
    false : int
        Number of reconstructed divisions that are not real.
    shifts : tuple of int
        For each correct division, the number of time points between the
        real and the reconstructed division, positive when it is
        reconstructed too late. The same shift everywhere may reveal an
        offset between the two datasets.
    """

    correct: int
    missed: int
    false: int
    shifts: tuple[int, ...] = field(default=(), repr=False)

    @property
    def recall(self) -> float:
        """Fraction of the divisions of the gold standard that were found."""
        return _ratio(self.correct, self.correct + self.missed)

    @property
    def precision(self) -> float:
        """Fraction of the reconstructed divisions that are real."""
        return _ratio(self.correct, self.correct + self.false)

    @property
    def f1(self) -> float:
        """Harmonic mean of the precision and the recall."""
        return _ratio(
            2 * self.correct, 2 * self.correct + self.missed + self.false
        )


@dataclass(frozen=True)
class Ancestry:
    """Agreement between the two trees on the ancestors of the cells.

    Position ``i`` of each array is about the ancestors ``lags[i]`` time
    points before the cells. The four outcomes are those of
    [`Links`][lineagetree.measure.quality.Links], with "matched ancestor at
    that time point" in place of "parent".

    Attributes
    ----------
    lags : numpy.ndarray of int
        Number of time points between a cell and its ancestor.
    correct : numpy.ndarray of int
        Number of cells whose ancestor is the same in both trees.
    missing : numpy.ndarray of int
        Number of cells with an ancestor in the gold standard only.
    wrong : numpy.ndarray of int
        Number of cells with a different ancestor in each tree.
    spurious : numpy.ndarray of int
        Number of cells with an ancestor in the reconstruction only.
    per_cell : dict of {int: float}
        For each matched cell of the gold standard, the fraction of its
        ancestors that are right. It is where the consequences of the errors
        are. NaN if no ancestor is judged.
    """

    lags: np.ndarray
    correct: np.ndarray
    missing: np.ndarray
    wrong: np.ndarray
    spurious: np.ndarray
    per_cell: dict[int, float] = field(default_factory=dict, repr=False)

    @property
    def judged(self) -> np.ndarray:
        """Number of cells with an ancestor in at least one of the trees."""
        return self.correct + self.missing + self.wrong + self.spurious

    @property
    def accuracy(self) -> np.ndarray:
        """Probability that the ancestor of a cell is right, for each lag."""
        with np.errstate(invalid="ignore"):  # 0 / 0 is NaN
            return self.correct / self.judged

    @property
    def score(self) -> float:
        """Probability that an ancestor is right, over all cells and lags.

        This is the mean of ``accuracy`` weighted by ``judged``.
        """
        return _ratio(self.correct.sum(), self.judged.sum())

    def horizon(self, level: float = 0.9) -> int:
        """Return how far back the lineages can be trusted.

        Parameters
        ----------
        level : float, default=0.9
            The accuracy required.

        Returns
        -------
        int
            The largest lag, in time points, up to which ``accuracy`` never
            goes below ``level``, among the lags at which a cell is judged.
            0 if there is none.
        """
        horizon = 0
        for lag, accuracy in zip(self.lags, self.accuracy, strict=True):
            if accuracy < level:
                break
            if accuracy >= level:  # False for NaN
                horizon = int(lag)
        return horizon


@dataclass(frozen=True)
class Shape:
    """Similarity of the shapes of the trees, whoever the cells are.

    Attributes
    ----------
    similarity : float
        Similarity of the two datasets, between 0 and 1.
    per_tree : dict of {int: float}
        The same for each tree of the gold standard, given by its first
        matched cell.
    """

    similarity: float
    per_tree: dict[int, float] = field(default_factory=dict, repr=False)


def _default_max_distance(lT: LineageTree) -> dict[int, float]:
    """Return half the typical distance between neighbours, through time.

    Parameters
    ----------
    lT : LineageTree
        The tree.

    Returns
    -------
    dict of {int: float}
        For each time point, half the median distance between a cell and the
        closest one. Time points where it does not exist (a single cell) take
        the value of the closest time point.

    Raises
    ------
    ValueError
        If no time point has two cells at different positions, or if a cell
        has no position.
    """
    half = {}
    for t, nodes in lT.time_nodes.items():
        if len(nodes) > 1:
            positions = scaled_positions(lT, nodes)
            closest = KDTree(positions).query(positions, k=2)[0][:, 1]
            if (median := np.median(closest)) > 0:
                half[t] = float(median / 2)
    if not half:
        raise ValueError(
            "`max_distance` cannot be estimated without two cells at the "
            "same time point, please provide it."
        )
    return {
        t: half.get(t)
        or half[min(half, key=lambda other: (abs(other - t), other))]
        for t in lT.time_nodes
    }


def _match_points(
    points: np.ndarray, others: np.ndarray, radius: float
) -> np.ndarray:
    """Match two sets of points one to one.

    Parameters
    ----------
    points : numpy.ndarray of shape (n, n_dimensions)
        The first points.
    others : numpy.ndarray of shape (m, n_dimensions)
        The second points.
    radius : float
        The distance from which two points cannot be matched.

    Returns
    -------
    numpy.ndarray of int
        The index in ``others`` of the match of each point, -1 if none.
    """
    pairs = KDTree(points).sparse_distance_matrix(
        KDTree(others), radius, output_type="ndarray"
    )
    pairs = pairs[pairs["v"] < radius]
    i, j = pairs["i"], pairs["j"]
    # Two points that are only close to each other are always matched. It
    # leaves few points to the assignment, whose duration is quadratic.
    alone = (np.bincount(i)[i] == 1) & (np.bincount(j)[j] == 1)
    matches = np.full(len(points), -1)
    matches[i[alone]] = j[alone]
    if not alone.all():
        left, rows = np.unique(i[~alone], return_inverse=True)
        # Each point can also take a column of its own, at the cost of the
        # largest distance, which means that it is not matched. Distances are
        # divided by ``radius`` and increased by 1: it does not change the
        # best matching, but a sparse matrix cannot store 0.
        distances = coo_matrix(
            (1 + pairs["v"][~alone] / radius, (rows, j[~alone])),
            shape=(len(left), len(others)),
        )
        rows, columns = min_weight_full_bipartite_matching(
            hstack([distances, 2 * eye(len(left))], format="csr")
        )
        matches[left[rows]] = np.where(columns < len(others), columns, -1)
    return matches


def match_cells(
    gold_standard: LineageTree,
    reconstruction: LineageTree,
    max_distance: float | dict[int, float],
) -> dict[int, int]:
    """Match the cells of two trees one to one, from their positions.

    At each time point, the matching is the one that minimises the sum of
    ``distance - max_distance`` over the matched pairs. Two cells further
    apart than ``max_distance`` are thus never matched, and the matching
    makes the best compromise between many pairs and close pairs. It is the
    assignment of the GOSPA metric (Rahmathullah et al., 2017).

    Positions are multiplied by the ``spatial_resolution`` of each tree. The
    links are not used: when a cell is detected twice, the closest detection
    is matched even if the track goes through the other one, which then
    counts as errors of linkage. If many cells are detected twice, remove the
    detections without links first.

    Parameters
    ----------
    gold_standard : LineageTree
        The first tree.
    reconstruction : LineageTree
        The second tree.
    max_distance : float or dict of {int: float}
        Distance from which two cells cannot be the same one, for all the
        time points or for each of them.

    Returns
    -------
    dict of {int: int}
        Maps each matched node of ``gold_standard`` to its node of
        ``reconstruction``.

    Raises
    ------
    ValueError
        If ``max_distance`` is not a positive number at each time point of
        ``gold_standard``, or if a cell has no position.
    """
    if not isinstance(max_distance, dict):
        max_distance = dict.fromkeys(gold_standard.time_nodes, max_distance)
    if not all(
        0 < max_distance.get(t, 0) < np.inf for t in gold_standard.time_nodes
    ):
        raise ValueError(
            "`max_distance` should be a positive number at each time point."
        )
    matching = {}
    for t, gold_nodes in gold_standard.time_nodes.items():
        gold_nodes = sorted(gold_nodes)
        nodes = sorted(reconstruction.time_nodes.get(t, ()))
        if nodes:
            matches = _match_points(
                scaled_positions(gold_standard, gold_nodes),
                scaled_positions(reconstruction, nodes),
                max_distance[t],
            )
            matching.update(
                (gold_node, nodes[i])
                for gold_node, i in zip(gold_nodes, matches, strict=True)
                if i >= 0
            )
    return matching


def _closest_matched(lT: LineageTree, nodes: list[int]) -> dict[int, int]:
    """Find the closest matched cell of each node, going back in time.

    Parameters
    ----------
    lT : LineageTree
        The complete tree.
    nodes : list of int
        The node of each matched cell.

    Returns
    -------
    dict of {int: int}
        The index of the node if it is matched, otherwise the one of its
        closest matched ancestor, or -1 if it has none.
    """
    closest = {node: i for i, node in enumerate(nodes)}
    # The ancestors first
    for node in sorted(lT.nodes - closest.keys(), key=lT.time.get):
        parent = lT.predecessor[node]
        closest[node] = closest[parent[0]] if parent else -1
    return closest


def _last_common_mother(
    cells: Iterable[int],
    parent: Callable[[int], int],
    time: Callable[[int], int],
) -> tuple[int, set[int]]:
    """Find where the lineages of some cells meet, going back in time.

    Parameters
    ----------
    cells : iterable of int
        The cells.
    parent : callable
        Gives the parent of a cell.
    time : callable
        Gives the time point of a cell.

    Returns
    -------
    int
        The closest cell from which all the cells descend.
    set of int
        Its daughters that lead to the cells. There are fewer daughters than
        cells when some cells descend from the same one.
    """
    branches = set(cells)
    while len(mothers := {parent(cell) for cell in branches}) > 1:
        # The lineages meet before the latest mothers
        latest = max(map(time, mothers))
        branches = {
            parent(cell) if time(parent(cell)) == latest else cell
            for cell in branches
        }
    return mothers.pop(), branches


class _Division(NamedTuple):
    """A division, between matched cells.

    Attributes
    ----------
    daughters : list of int
        The daughters, as indices of matched cells.
    node : int
        The node that divides in the complete tree.
    first : int
        The first time point at which the division may take place.
    last : int
        The last one. It differs from ``first`` when links jump over some
        time points.
    """

    daughters: list[int]
    node: int
    first: int
    last: int


def _find_divisions(
    lT: LineageTree, nodes: list[int], parents: np.ndarray
) -> dict[int, _Division]:
    """List the divisions of a tree between its matched cells.

    Parameters
    ----------
    lT : LineageTree
        The complete tree.
    nodes : list of int
        The node of each matched cell.
    parents : numpy.ndarray of int
        The closest matched ancestor of each matched cell, -1 if none.

    Returns
    -------
    dict of {int: _Division}
        The division of each mother, given by her index.
    """
    # The last element, the one of -1, is 0
    n_daughters = np.bincount(parents[parents >= 0], minlength=len(parents))
    sisters = {}
    for cell in np.flatnonzero(n_daughters[parents] > 1).tolist():
        sisters.setdefault(int(parents[cell]), []).append(cell)
    divisions = {}
    for mother, daughters in sisters.items():
        node, following = _last_common_mother(
            [nodes[cell] for cell in daughters],
            lambda n: lT.predecessor[n][0],
            lT.time.get,
        )
        last = min(lT.time[n] for n in following) - 1
        divisions[mother] = _Division(daughters, node, lT.time[node], last)
    return divisions


def _same_divisions(
    early: dict[int, _Division],
    late: dict[int, _Division],
    early_parents: np.ndarray,
    late_parents: np.ndarray,
    time: np.ndarray,
) -> Iterator[tuple[int, int]]:
    """Find the divisions of a tree that are late versions of another tree's.

    Parameters
    ----------
    early : dict of {int: _Division}
        The divisions of the first tree.
    late : dict of {int: _Division}
        The divisions of the second tree.
    early_parents : numpy.ndarray of int
        The parent of each cell in the first tree.
    late_parents : numpy.ndarray of int
        The parent of each cell in the second tree.
    time : numpy.ndarray
        The time point of each cell.

    Yields
    ------
    int
        The mother of a division of the first tree.
    int
        The mother of the same division in the second tree.
    """
    for late_mother, division in late.items():
        mother, branches = _last_common_mother(
            division.daughters, early_parents.__getitem__, time.__getitem__
        )
        if mother not in early or not (
            len(branches)
            == len(division.daughters)
            == len(early[mother].daughters)
        ):
            continue
        # The later mother must descend from the earlier one in her own tree,
        # and from no other cell in the other tree
        origins = []
        for parents in (late_parents, early_parents):
            origin = late_mother
            while time[origin] > time[mother]:
                origin = parents[origin]
            origins.append(origin)
        if origins[0] == mother and origins[1] in (mother, -1):
            yield mother, late_mother


def _compare(
    true: np.ndarray, found: np.ndarray, known: np.ndarray
) -> dict[str, np.ndarray]:
    """Compare what the two trees say about the ancestors of some cells.

    Parameters
    ----------
    true : numpy.ndarray of int
        The ancestor of each cell in the gold standard, -1 if none.
    found : numpy.ndarray of int
        Its ancestor in the reconstruction, -1 if none.
    known : numpy.ndarray of bool
        Whether the gold standard knows if the cell has an ancestor.

    Returns
    -------
    dict of {str: numpy.ndarray of bool}
        For each of the four outcomes, the cells concerned.
    """
    has_true, has_found, same = true >= 0, found >= 0, true == found
    return {
        "correct": has_true & same,
        "missing": has_true & ~has_found,
        "wrong": has_true & has_found & ~same,
        "spurious": has_found & ~has_true & known,
    }


class ReconstructionQuality:
    """Compare a reconstructed lineage tree to a gold standard.

    The cells are matched first, then everything about the links is measured
    on the matched cells only: see the description of the
    [module][lineagetree.measure.quality]. Always read the measures of
    linkage together with ``detection.recall``, which says how many cells
    they are about.

    Parameters
    ----------
    gold_standard : LineageTree
        The tree considered as true.
    reconstruction : LineageTree
        The tree to evaluate. Its time points must be those of
        ``gold_standard``.
    max_distance : float or dict of {int: float}, optional
        Distance from which two cells cannot be the same one, in the unit of
        ``pos * spatial_resolution``, for all the time points or for each of
        them. Defaults, at each time point, to half the median distance
        between a cell of the gold standard and the closest one: give it if
        there are very few cells. Not used when ``matching`` is given.
    matching : dict of {int: int} or "id", optional
        The matching of the cells when it is known: a dictionary from the
        nodes of ``gold_standard`` to those of ``reconstruction``, or
        ``"id"`` when a cell has the same id in both trees. By default the
        cells are matched from their positions, see
        [`match_cells`][lineagetree.measure.quality.match_cells].
    partial : bool, default=False
        Whether cells are missing from the gold standard. If True, whatever
        the gold standard cannot judge is left out instead of being counted
        as an error: ``detection.false`` and ``shape`` are NaN, and a
        reconstructed link is judged only if the gold standard knows the
        ancestors of the cell at that time point.
    division_tolerance : int, default=3
        Largest number of time points between a real division and a
        reconstructed one for them to be the same: algorithms often separate
        two daughters a little late. It should stay well below the duration of
        the cell cycles. See
        [`divisions`][lineagetree.measure.quality.ReconstructionQuality.divisions].

    Attributes
    ----------
    gold_standard : LineageTree
        The tree considered as true.
    reconstruction : LineageTree
        The evaluated tree.
    max_distance : float, dict of {int: float} or None
        The distance used to match the cells, None if they were not matched
        from their positions.
    matching : dict of {int: int}
        Maps the matched nodes of the gold standard to those of the
        reconstruction.
    partial : bool
        Whether the gold standard is partial.
    division_tolerance : int
        The tolerance on the time of the divisions. It can be changed at any
        time: all the measures and the figures follow.

    Raises
    ------
    ValueError
        If the cells have to be matched from their positions but some have
        none, if ``max_distance`` is not given and cannot be estimated
        (always the case for a partial gold standard) or is not positive, or
        if ``matching`` is not one to one between nodes of the same time
        point.

    Warns
    -----
    UserWarning
        If the cells are matched from their positions and the two trees do
        not cover the same time points, unless the gold standard is partial.

    Examples
    --------
    The reconstruction misses the division of cell 1:

    >>> from lineagetree import LineageTree
    >>> gold = LineageTree(successor={0: [1], 1: [2, 3], 2: [4], 3: [5]})
    >>> auto = LineageTree(
    ...     successor={0: [1], 1: [2], 2: [4], 3: [5]},
    ...     time=dict(gold.time),
    ... )
    >>> quality = ReconstructionQuality(gold, auto, matching="id")
    >>> quality.links.missing, quality.links.accuracy
    (1, 0.8)
    >>> quality.divisions().recall
    0.0
    >>> quality.ancestry.accuracy.tolist()
    [0.8, 0.5, 0.5]
    """

    def __init__(
        self,
        gold_standard: LineageTree,
        reconstruction: LineageTree,
        max_distance: float | dict[int, float] | None = None,
        matching: dict[int, int] | Literal["id"] | None = None,
        partial: bool = False,
        division_tolerance: int = 3,
    ):
        """Match the cells of the two trees; see the class for details."""
        self.gold_standard = gold_standard
        self.reconstruction = reconstruction
        self.partial = partial
        self.division_tolerance = division_tolerance
        self.max_distance = None
        if matching is None:
            if max_distance is None:
                if partial:
                    raise ValueError(
                        "`max_distance` cannot be estimated from a partial "
                        "gold standard, please provide it."
                    )
                max_distance = _default_max_distance(gold_standard)
            times = [
                (lT.t_b, lT.t_e) for lT in (gold_standard, reconstruction)
            ]
            if times[0] != times[1] and not partial:
                warnings.warn(
                    "The gold standard and the reconstruction do not cover "
                    f"the same time points: {times[0]} and {times[1]}. Is "
                    "there an offset between them?",
                    stacklevel=2,
                )
            self.max_distance = max_distance
            matching = match_cells(gold_standard, reconstruction, max_distance)
        elif isinstance(matching, str):
            if matching != "id":
                raise ValueError('`matching` should be a dictionary or "id".')
            matching = {
                n: n for n in gold_standard.nodes & reconstruction.nodes
            }
        self._check_matching(matching)
        self.matching = {
            n: matching[n]
            for n in sorted(matching, key=gold_standard.time.get)
        }
        self._build_common_trees()

    def _check_matching(self, matching: dict[int, int]) -> None:
        """Check that a matching is one to one within each time point.

        Parameters
        ----------
        matching : dict of {int: int}
            The matching.

        Raises
        ------
        ValueError
            If it is not.
        """
        if len(set(matching.values())) != len(matching):
            raise ValueError("`matching` should be one to one.")
        gold_time = self.gold_standard.time
        auto_time = self.reconstruction.time
        for gold_node, node in matching.items():
            time = gold_time.get(gold_node)
            if time is None or time != auto_time.get(node):
                raise ValueError(
                    "`matching` should only match nodes of the same time "
                    f"point, which is not the case of {(gold_node, node)}."
                )

    def _build_common_trees(self) -> None:
        """Reduce the two trees to their matched cells.

        The matched cells are numbered from 0, in the order of
        ``self.matching``: a parent always comes before its daughters. The two
        trees are stored as arrays of parents, where -1 stands for "no
        parent". Arrays have one more element at the end, which is thus the
        one of -1: it is its own parent and comes before all times.
        """
        gold = self.gold_standard
        self._nodes = (list(self.matching), list(self.matching.values()))
        time = gold.time
        self._time = np.array([time[n] for n in self.matching] + [-np.inf])
        self._parents = []
        for lT, nodes in zip(
            (gold, self.reconstruction), self._nodes, strict=True
        ):
            closest = _closest_matched(lT, nodes)
            parents = (lT.predecessor[node] for node in nodes)
            self._parents.append(
                np.array([closest[p[0]] if p else -1 for p in parents] + [-1])
            )
        # Time from which the ancestors of each cell are known
        self._known_from = np.full(len(self.matching), -np.inf)
        if self.partial:
            start = {
                node: time[root]
                for root in gold.roots
                for node in gold.get_subtree_nodes(root)
            }
            self._known_from = np.array([start[n] for n in self.matching])

    def _compare_links(self) -> dict[str, np.ndarray]:
        """Compare the parents of the matched cells in the two trees.

        Returns
        -------
        dict of {str: numpy.ndarray of bool}
            For each of the four outcomes, the cells concerned.
        """
        true, found = (parents[:-1] for parents in self._parents)
        return _compare(true, found, self._time[found] >= self._known_from)

    @cached_property
    def detection(self) -> Detection:
        """The cells found, missed and falsely detected."""
        matched = len(self.matching)
        return Detection(
            matched,
            len(self.gold_standard.nodes) - matched,
            (
                float("nan")
                if self.partial
                else len(self.reconstruction.nodes) - matched
            ),
        )

    @cached_property
    def links(self) -> Links:
        """The agreement on the parent of each matched cell.

        The parent is the closest matched ancestor: a link that goes over a
        missed cell is correct if both its ends are.
        """
        outcomes = self._compare_links()
        return Links(**{k: int(v.sum()) for k, v in outcomes.items()})

    @cached_property
    def ancestry(self) -> Ancestry:
        """The agreement on the ancestors of the matched cells, at any lag.

        For each cell and each number of time points, the two trees are
        followed back from the cell, and the ancestors that they reach are
        compared.
        """
        time, known_from = self._time, self._known_from
        gold_parents, parents = self._parents
        # Last ancestor of each cell that is not after its target time
        target = time[:-1]
        true = found = np.arange(len(target))
        n_lags = int(np.ptp(target)) if len(target) else 0
        counts = {"correct": [], "missing": [], "wrong": [], "spurious": []}
        cells = true
        right, judged = np.zeros((2, len(cells)), dtype=int)
        for _ in range(n_lags):
            true = np.where(time[true] == target, gold_parents[true], true)
            found = np.where(time[found] == target, parents[found], found)
            target = target - 1
            outcomes = _compare(
                np.where(time[true] == target, true, -1),
                np.where(time[found] == target, found, -1),
                target >= known_from,
            )
            for name, concerned in outcomes.items():
                counts[name].append(np.count_nonzero(concerned))
                judged[cells] += concerned
            right[cells] += outcomes["correct"]
            # Forget the cells without any ancestor left, when it is worth it
            alive = (true >= 0) | (found >= 0)
            if np.count_nonzero(alive) < 0.9 * len(alive):
                true, found = true[alive], found[alive]
                target, known_from = target[alive], known_from[alive]
                cells = cells[alive]
        with np.errstate(invalid="ignore"):  # 0 / 0 is NaN
            per_cell = (right / judged).tolist()
        return Ancestry(
            np.arange(1, n_lags + 1),
            **{k: np.array(v, dtype=int) for k, v in counts.items()},
            per_cell=dict(zip(self._nodes[0], per_cell, strict=True)),
        )

    def divisions(self, tolerance: int | None = None) -> Divisions:
        """Compare the divisions of the two trees.

        A reconstructed division is correct when it is at most ``tolerance``
        time points away from a real one, with the same mother and the same
        daughters. When the two are not simultaneous, this means that the
        mother of the later one descends from the mother of the earlier one,
        without descending from another cell in the other tree, and that its
        daughters descend from the different daughters of the earlier one.
        Each division is used at most once, the closest in time first.

        Mothers and daughters are compared on the matched cells, but the
        time of a division is read on the complete trees. When a link jumps
        over some time points, the division may take place at any of them:
        it is only shifted if none of them is possible in the other tree.

        A division can only be recognised if a cell before it and cells of at
        least two of its branches are matched. Otherwise it is missed, and
        false if it is reconstructed. Successive divisions without any
        matched cell in between are recognised as one, and the others are
        missed and false.

        With a partial gold standard, a reconstructed division is judged only
        if all its daughters are annotated, together with their past. False
        divisions towards cells that are not real are then ignored, which
        makes the precision optimistic.

        Parameters
        ----------
        tolerance : int, optional
            Largest accepted difference, in time points. By default,
            ``division_tolerance``; give it to compare several values.

        Returns
        -------
        Divisions
            The divisions found, missed and falsely reconstructed.
        """
        if tolerance is None:
            tolerance = self.division_tolerance
        shifts, missed, false = self._compare_divisions(tolerance)
        return Divisions(len(shifts), len(missed), len(false), tuple(shifts))

    def _compare_divisions(
        self, tolerance: int
    ) -> tuple[list[int], list[int], list[int]]:
        """Find which divisions are the same in the two trees.

        Parameters
        ----------
        tolerance : int
            Largest accepted difference, in time points.

        Returns
        -------
        list of int
            The shift of each correct division.
        list of int
            The nodes of the gold standard whose division is missed.
        list of int
            The nodes of the reconstruction whose division is false.
        """
        gold, auto = trees = (self.gold_standard, self.reconstruction)
        gold_divisions, divisions = (
            _find_divisions(lT, nodes, parents)
            for lT, nodes, parents in zip(
                trees, self._nodes, self._parents, strict=True
            )
        )
        late = _same_divisions(
            gold_divisions, divisions, *self._parents, self._time
        )
        early = _same_divisions(
            divisions, gold_divisions, *self._parents[::-1], self._time
        )
        candidates = []
        for gold_mother, mother in {*late, *(pair[::-1] for pair in early)}:
            real, rebuilt = gold_divisions[gold_mother], divisions[mother]
            # The possible shift that is the closest to 0
            shift = max(
                rebuilt.first - real.last, min(rebuilt.last - real.first, 0)
            )
            if abs(shift) <= tolerance:
                candidates.append((abs(shift), gold_mother, mother, shift))
        found, right, shifts = set(), set(), []
        for _, gold_mother, mother, shift in sorted(candidates):
            gold_node = gold_divisions[gold_mother].node
            node = divisions[mother].node
            if gold_node not in found and node not in right:
                found.add(gold_node)
                right.add(node)
                shifts.append(shift)

        # Time from which the past of each reconstructed cell is known. With
        # a partial gold standard, it never is for the unmatched ones
        known_from, unknown = {}, -np.inf
        if self.partial:
            known_from = dict(
                zip(self._nodes[1], self._known_from, strict=True)
            )
            unknown = np.inf
        missed = [
            node
            for node, daughters in gold.successor.items()
            if len(daughters) > 1 and node not in found
        ]
        false = [
            node
            for node, daughters in auto.successor.items()
            if len(daughters) > 1
            and node not in right
            and all(
                known_from.get(n, unknown) <= auto.time[node]
                for n in daughters
            )
        ]
        return shifts, missed, false

    @cached_property
    def common_trees(self) -> tuple[LineageTree, LineageTree]:
        """The gold standard and the reconstruction, reduced to their matches.

        The two trees have the same cells, with the ids of the gold standard,
        and only differ by their links. Each keeps its own positions, unless
        some are missing, and the custom properties given at its creation.
        Any method of [`LineageTree`][lineagetree.LineageTree] can be used on
        them.
        """
        cells = self._nodes[0]
        gold_time = self.gold_standard.time
        common = []
        for lT, nodes, parents in zip(
            (self.gold_standard, self.reconstruction),
            self._nodes,
            self._parents,
            strict=True,
        ):
            properties = {
                name: {
                    cell: values[node]
                    for cell, node in zip(cells, nodes, strict=True)
                    if node in values
                }
                for name in ("pos", *lT._custom_property_list)
                if isinstance(values := getattr(lT, name, None), dict)
            }
            if len(properties["pos"]) < len(cells):
                del properties["pos"]
            links = zip(cells, parents[:-1].tolist(), strict=True)
            common.append(
                LineageTree(
                    predecessor={
                        cell: (cells[parent],) if parent >= 0 else ()
                        for cell, parent in links
                    },
                    time={n: gold_time[n] for n in cells},
                    **properties,
                )
            )
            common[-1].spatial_resolution = lT.spatial_resolution
        return tuple(common)

    def shape(
        self,
        style: (
            Literal["simple", "normalized_simple", "full", "mini"]
            | type[TreeApproximationTemplate]
        ) = "simple",
    ) -> Shape:
        """Compare the shapes of the trees, whoever the cells are.

        Each tree of the gold standard is compared to the reconstructed tree
        that starts from the same cell, with the unordered tree edit distance
        (see
        [`unordered_tree_edit_distance`][lineagetree.LineageTree.unordered_tree_edit_distance]),
        on the matched cells only. The similarity is
        ``1 - distance / (size + reconstructed size)``.

        With the default style, each chain (the life of a cell between two
        divisions) of a tree is paired with at most one chain of the other,
        and the similarity is the fraction of the time points that paired
        chains have in common. A division that is missed or false changes
        whole chains, and thus counts for more than the cells it moves. Use
        ``"full"`` to compare the trees cell by cell, up to a few thousand
        cells per tree.

        Two warnings. Branches that are not detected are removed from the
        gold standard too, so this should be read together with
        ``detection.recall`` and ``divisions().recall``. And the similarity
        can be high although the links are wrong, up to 1 if cells that never
        divide are exchanged: only differences between reconstructions are
        meaningful.

        The duration grows with the square of the number of divisions per
        tree: about ten seconds for a thousand of them.

        Parameters
        ----------
        style : {"simple", "normalized_simple", "full", "mini"} or TreeApproximationTemplate subclass, default="simple"
            The tree approximation used for the comparison; see
            [`tree_style`][lineagetree.tree_approximation.tree_style].

        Returns
        -------
        Shape
            The similarity of the datasets and of each tree. NaN when the
            gold standard is partial.
        """
        if self.partial:
            return Shape(float("nan"))
        if isinstance(style, str):
            style = tree_style[style].value
        distances, sizes = {}, {}
        for root in sorted(self.common_trees[0].roots):
            gold, auto = (
                style(lT=lT, root=root, downsample=1)
                for lT in self.common_trees
            )
            delta = partial_function(
                gold.delta,
                corres1=gold.edist[2],
                corres2=auto.edist[2],
                times1=gold.tree[1],
                times2=auto.tree[1],
            )
            distances[root] = uted.uted(
                *gold.edist[:2], *auto.edist[:2], delta
            )
            sizes[root] = gold.get_norm(root) + auto.get_norm(root)
        return Shape(
            1 - _ratio(sum(distances.values()), sum(sizes.values())),
            {root: float(1 - distances[root] / sizes[root]) for root in sizes},
        )

    def errors(
        self,
        kinds: str | Iterable[str] | None = None,
        clones: Iterable[int] | None = None,
        times: tuple[int, int] | None = None,
        region: Sequence[tuple[float, float] | None] | None = None,
    ) -> list[Error]:
        """List the errors, with their type and where they are.

        There is one error of a kind for each unit of the corresponding
        measure: as many ``"missed cell"`` as ``detection.missed``, as many
        ``"wrong link"`` as ``links.wrong``, and so on. One mistake of the
        tracking can thus appear several times, for example as a missed
        division and as the missing link of a daughter.

        Parameters
        ----------
        kinds : str or iterable of str, optional
            The kinds of errors: ``"cells"``, ``"links"``, ``"divisions"`` or
            any kind of [`Error`][lineagetree.measure.quality_errors.Error]. All by
            default.
        clones : iterable of int, optional
            Only the errors in these clones. A clone is a cell of the gold
            standard with all its descendants, given by the node it starts
            from. What is only in the reconstruction belongs to the clone it
            comes from, if any.
        times : tuple of (int, int), optional
            Only the errors between these two time points, included.
        region : sequence of tuple of (float, float), optional
            Only the errors in this part of space: the lowest and highest
            coordinates along each axis, in the unit of
            ``pos * spatial_resolution``. An axis can be None if it is not
            limited, and the last ones can be left out. Errors without a
            position are not listed.

        Returns
        -------
        list of Error
            The errors, from the one that affects the most cells to the one
            that affects the fewest, then in the order of time.

        Raises
        ------
        ValueError
            If a kind of error does not exist, if a clone does not start in
            the gold standard, or if ``region`` is given although the gold
            standard has no positions.
        """
        kinds = choose_kinds(kinds)
        errors = [e for e in self._list_errors() if e.kind in kinds]
        if clones is not None:
            clone_of = assign_clones(self.gold_standard, clones)
            errors = [e for e in errors if anchor_of(e) in clone_of]
        if times is not None:
            errors = [e for e in errors if times[0] <= e.time <= times[1]]
        if region is not None:
            if not self.gold_standard.pos:
                raise ValueError("`region` cannot be used without positions.")
            errors = [e for e in errors if is_inside(e.position, region)]
        order = {kind: i for i, kind in enumerate(kinds)}
        return sorted(
            errors, key=lambda e: (-e.affected, e.time, order[e.kind])
        )

    def _list_errors(self) -> Iterator[Error]:
        """List all the errors.

        Yields
        ------
        Error
            The errors, one kind after the other.
        """
        trees = (self.gold_standard, self.reconstruction)
        closest = [
            _closest_matched(lT, nodes)
            for lT, nodes in zip(trees, self._nodes, strict=True)
        ]
        # The last element is for -1, the index of the missing parents
        names = [*self._nodes[0], None]
        cell_of = dict(zip(*self._nodes[::-1], strict=True))

        def locate(kind, cell, node, affected=1):
            """Make an error from the cell in each tree, None if unknown."""
            lT, known = (
                (trees[0], cell) if cell is not None else (trees[1], node)
            )
            parents = [None, None]
            for i, own in enumerate((cell, node)):
                if own is not None and (parent := trees[i].predecessor[own]):
                    parents[i] = names[closest[i][parent[0]]]
            position = lT.pos.get(known)
            if position is not None:
                position = tuple((position * lT.spatial_resolution).tolist())
            return Error(
                kind,
                lT.time[known],
                position,
                cell,
                node,
                *parents,
                affected,
            )

        gold, auto = trees
        for cell in sorted(gold.nodes - self.matching.keys()):
            yield locate("missed cell", cell, None)
        if not self.partial:
            for node in sorted(auto.nodes - cell_of.keys()):
                yield locate("false cell", None, node)
        mothers = self._parents[0].tolist()
        affected = [1] * len(mothers)
        for cell in reversed(range(len(self.matching))):  # daughters first
            affected[mothers[cell]] += affected[cell]
        outcomes = self._compare_links()
        for kind in ("missing", "wrong", "spurious"):
            for i in np.flatnonzero(outcomes[kind]).tolist():
                nodes = (nodes[i] for nodes in self._nodes)
                yield locate(f"{kind} link", *nodes, affected[i])
        _, missed, false = self._compare_divisions(self.division_tolerance)
        for cell in missed:
            yield locate("missed division", cell, self.matching.get(cell))
        for node in false:
            yield locate("false division", cell_of.get(node), node)

    plot_errors = plot_errors
    plot_close_up = plot_close_up
    explore_errors = explore_errors

    def summary(self) -> dict[str, float]:
        """Gather the main values.

        Returns
        -------
        dict of {str: float}
            The value of each measure, computed with the default parameters.
            All are fractions between 0 and 1 (higher is better), except
            ``"ancestry_horizon"``, in time points.
        """
        return {
            "detection_recall": self.detection.recall,
            "detection_precision": self.detection.precision,
            "link_accuracy": self.links.accuracy,
            "division_f1": self.divisions().f1,
            "ancestry_score": self.ancestry.score,
            "ancestry_horizon": self.ancestry.horizon(),
            "shape_similarity": self.shape().similarity,
        }

    def plot_ancestry(
        self, ax: plt.Axes | None = None, **kwargs
    ) -> tuple[plt.Figure, plt.Axes]:
        """Plot the accuracy of the ancestors against the lag.

        The dashed line is what the accuracy of the links predicts if errors
        are independent, ``links.accuracy ** n``, where ``n`` is the average
        number of links in ``lag`` time points. It supposes that all the
        links of the gold standard last about as long. A curve above it means
        that the errors are concentrated in a few lineages, that they cancel
        one another, or that they exchange related cells: far enough in the
        past, two exchanged cells have the same ancestor. A curve below it
        means that the errors are at places from which many cells descend,
        such as divisions.

        Parameters
        ----------
        ax : plt.Axes, optional
            Where to plot. If None, a new figure is created.
        **kwargs
            Passed to ``plt.Axes.plot`` for the main curve, for example
            ``label`` or ``color``.

        Returns
        -------
        plt.Figure
            The figure.
        plt.Axes
            The axes.
        """
        if ax is None:
            _, ax = plt.subplots()
        lags = np.r_[0, self.ancestry.lags]
        (line,) = ax.plot(lags, np.r_[1, self.ancestry.accuracy], **kwargs)
        parents = self._parents[0]
        linked = parents >= 0
        durations = self._time[linked] - self._time[parents[linked]]
        n_links = lags / durations.mean() if linked.any() else lags
        ax.plot(
            lags,
            self.links.accuracy**n_links,
            "--",
            color=line.get_color(),
            lw=1,
        )
        ax.set(
            xlabel="Time points before the cell",
            ylabel="Probability that the ancestor is right",
            ylim=(0, 1.02),
        )
        return ax.get_figure(), ax
