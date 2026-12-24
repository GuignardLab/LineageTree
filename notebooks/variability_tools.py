"""Helpers of the notebook ``phallusia_celegans_variability.ipynb``.

The notebook measures the variability of development between embryos of the
ascidian *Phallusia mammillata* and of the nematode *Caenorhabditis elegans*
with the same code. Both species have an invariant lineage, so that every
cell has a name and can be found again in every embryo. This module holds
what the two analyses share:

- ``Dataset``: the embryos of one species, one table of named cells per
  embryo, their relations (mothers and sisters, read from the trees and not
  from the syntax of the names), and one clock per embryo;
- loaders for the two species;
- measures that only need names, times and lineage trees: the pace of the
  embryos, the precision of cell cycles and division times, the order of
  the divisions, the asynchrony of sisters, the inheritance of timing, and
  the unordered tree edit distance between lineages;
- the precision that the time points alone allow, and the effect of the
  number of embryos;
- the figures that put the two species side by side.

The clock and the tables of pairwise differences are those of
``ascidian_tools``.
"""

import lzma
import re
import shutil
from pathlib import Path

import ascidian_tools as at
import numpy as np
import pandas as pd
from lineagetree import LineageTreeManager

DATA_DIR = Path(__file__).resolve().parent / "data"
CELEGANS_FILE = "celegans_bao_wild_types.lTM"
CELEGANS_INTERVAL = 1.25
"""Minutes between two time points of the C. elegans movies (75 seconds, the
protocol of the Bao lab; the files do not store it)."""

SULSTON = re.compile(
    r"^(P[0-4]|AB[aplr]*|EMS|MS[ap]*|E[aplr]*|C[ap]*|D[ap]*|Z[23])$"
)
SPECIES_COLORS = {"Phallusia": "#2a78d6", "C. elegans": "#eb6834"}
STAGE_BINS = [4, 16, 32, 64, 128, 256, 512]
"""Edges of the stages, in numbers of cells, used to compare the species."""

# --------------------------------------------------------------------------
# One species
# --------------------------------------------------------------------------


def cell_table(lT, valid, until=None):
    """One row per named cell of an embryo, for any species.

    A cell is a chain of the tree: the nodes between two divisions. Cells
    whose name is not valid, changes along the chain or is used twice are
    left out.

    Parameters
    ----------
    lT : LineageTree
        An embryo whose labels are the names of its cells.
    valid : callable
        Tells whether a label is the name of a cell.
    until : int, optional
        Last time point to use; later ones are ignored, as if the movie
        stopped there.

    Returns
    -------
    pandas.DataFrame
        Indexed by cell name, with the columns ``first`` and ``last`` (the
        first and last nodes of the cell), ``start`` and ``end`` (their
        time points), ``birth`` (NaN if the mother is not in the movie),
        ``division`` (NaN if the cell does not divide in the movie),
        ``frames`` (number of time points of the cell) and ``mother`` (the
        name of the mother, empty if it is not in the movie).
    """
    stop = lT.t_e if until is None else until
    rows, twice = {}, set()
    for chain in lT.all_chains:
        names = {lT.labels.get(n, "") for n in chain}
        if len(names) != 1:
            continue
        name = names.pop()
        first, last = chain[0], chain[-1]
        if not valid(name) or lT.time[first] > stop:
            continue
        if name in rows:
            twice.add(name)
            continue
        before = lT.predecessor.get(first)
        divides = len(lT.successor[last]) == 2 and lT.time[last] <= stop
        rows[name] = {
            "first": first,
            "last": last,
            "start": lT.time[first],
            "end": min(lT.time[last], stop),
            "birth": lT.time[first] if before else np.nan,
            "division": lT.time[last] if divides else np.nan,
            "frames": len(chain),
            "mother": lT.labels.get(before[0], "") if before else "",
        }
    for name in twice:
        rows.pop(name)
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "name"
    return table.sort_values("start")


def tracked_until(lT):
    """Last time point at which all the lineages of an embryo are tracked.

    In the C. elegans movies, all the cells are followed until the embryo
    has its largest number of cells; after that, lineages are dropped in
    batches, which would be mistaken for cells that do not divide.

    Parameters
    ----------
    lT : LineageTree
        An embryo.

    Returns
    -------
    int
        The last time point with the largest number of cells.
    """
    counts = pd.Series({t: len(nodes) for t, nodes in lT.time_nodes.items()})
    return int(counts[counts == counts.max()].index.max())


class Dataset:
    """The embryos of one species, ready to be compared.

    Parameters
    ----------
    species : str
        The name of the species, used in tables and figures.
    manager : LineageTreeManager
        The embryos; the labels of their nodes are the cell names.
    embryos : list of str
        The embryos to use.
    valid : callable
        Tells whether a label is the name of a cell.
    reference : str
        The embryo whose time points are the common clock.
    interval : float
        Minutes between two time points of the reference.
    start_minutes : float, default=0.0
        Minutes post fertilization of time point 0 of the reference.
    group : callable, optional
        Maps a cell name to a group of cells (a tissue or a founder
        lineage).
    until : dict of {str: int}, optional
        Last time point to use in each embryo.
    margin : float, default=20.0
        Minutes between an event and the ends of a movie for the event to
        count in that embryo (see ``ascidian_tools.TimeAlignment``).

    Attributes
    ----------
    tables : dict of {str: pandas.DataFrame}
        The cells of each embryo (see ``cell_table``).
    alignment : ascidian_tools.TimeAlignment
        One linear clock per embryo, fitted on the births of the cells.
    counts : dict of {str: pandas.Series}
        Number of cells at each time point of each embryo.
    curve : pandas.Series
        Median number of cells of the aligned embryos, by minutes.
    mothers : pandas.Series
        The mother of each cell, from the trees.
    groups : pandas.Series
        The group of each cell.
    births, divisions : pandas.DataFrame
        Times of the births and divisions of each cell (rows) in each embryo
        (columns), in minutes of the common clock.
    cycles : pandas.DataFrame
        Cycle length of each cell in each embryo, in minutes of the common
        clock.
    """

    def __init__(
        self,
        species,
        manager,
        embryos,
        valid,
        reference,
        interval,
        start_minutes=0.0,
        group=None,
        until=None,
        margin=20.0,
    ):
        """Build the tables and the clock; see the class docstring."""
        self.species = species
        self.manager = manager
        self.embryos = list(embryos)
        self.valid = valid
        self.until = until or {e: manager[e].t_e for e in embryos}
        self.tables = {
            e: cell_table(manager[e], valid, self.until[e]) for e in embryos
        }
        self.alignment = at.TimeAlignment(
            self.tables, reference=reference, margin=margin / interval
        )
        self.alignment.start_minutes = start_minutes
        self.alignment.interval = interval
        at.set_time_resolutions(manager, self.alignment, self.embryos)
        self.counts = {}
        for e in embryos:
            lT = manager[e]
            counts = pd.Series(
                {t: len(nodes) for t, nodes in lT.time_nodes.items()}
            ).sort_index()
            self.counts[e] = counts[counts.index <= self.until[e]]
        curve = at.count_curve(self.counts, self.alignment, self.embryos)
        curve.index = start_minutes + interval * curve.index
        self.curve = curve
        mothers = pd.DataFrame({e: t.mother for e, t in self.tables.items()})
        mothers = mothers.replace("", np.nan).mode(axis=1)[0]
        self.mothers = mothers.dropna()
        names = sorted(
            set().union(*[set(t.index) for t in self.tables.values()])
        )
        self.groups = pd.Series(
            {n: group(n) if group else "all" for n in names}
        )
        self.births = at.event_minutes(self.alignment, "birth")
        self.divisions = at.event_minutes(self.alignment, "division")
        self.cycles = at.cycle_lengths(self.alignment)

    def cells_at(self, minutes):
        """Number of cells of the median embryo at given times.

        Parameters
        ----------
        minutes : float or array-like
            Times, in minutes of the common clock.

        Returns
        -------
        numpy.ndarray
            The numbers of cells, NaN outside the movies.
        """
        return np.interp(
            np.asarray(minutes, dtype=float),
            self.curve.index.values,
            self.curve.values,
            left=np.nan,
            right=np.nan,
        )

    def time_of(self, cells):
        """First time at which the median embryo has a number of cells.

        Parameters
        ----------
        cells : int
            The number of cells.

        Returns
        -------
        float
            Minutes of the common clock, NaN if the stage is not reached.
        """
        reached = self.curve[self.curve >= cells]
        return float(reached.index[0]) if len(reached) else np.nan

    def sisters(self):
        """Pairs of sister cells.

        Returns
        -------
        list of tuple of (str, str, str)
            For each mother with exactly two named daughters: the mother
            and its daughters, in the order of their names.
        """
        pairs = []
        for mother_name, group in self.mothers.groupby(self.mothers):
            if len(group) == 2:
                pairs.append((mother_name, *sorted(group.index)))
        return pairs


def celegans_founder(name):
    """Founder lineage of a C. elegans cell.

    Parameters
    ----------
    name : str
        A name of the nomenclature of Sulston.

    Returns
    -------
    str
        ``"AB"``, ``"MS"``, ``"E"``, ``"C"``, ``"D"``, ``"P4"`` (with its
        daughters Z2 and Z3), or ``"early"`` for the cells before the
        founders (P0 to P3 and EMS).
    """
    if name in ("P4", "Z2", "Z3"):
        return "P4"
    if name in ("P0", "P1", "P2", "P3", "EMS"):
        return "early"
    for prefix in ("AB", "MS", "E", "C", "D"):
        if name.startswith(prefix):
            return prefix
    return "early"


def celegans_day(embryo):
    """Day on which a C. elegans embryo of the Bao lab was imaged.

    Parameters
    ----------
    embryo : str
        The name of the embryo, e.g.
        ``"info_ZD_RW10348_WT_20110126_2_s1_emb2_edited"``.

    Returns
    -------
    str
        The eight digits of the date in the name.
    """
    return re.search(r"_(\d{8})_", embryo).group(1)


def load_celegans(folder=DATA_DIR, file=CELEGANS_FILE):
    """Load the wild-type C. elegans embryos lineaged by the Bao lab.

    Thirty embryos of three reporter strains (ten each), followed from the
    first cleavages to about 350 cells (Du et al., Dev. Cell 34, 592, 2015).
    Each embryo is used until all its lineages stop being tracked (see
    ``tracked_until``). The files hold the lineage and a reporter, not the
    positions of the cells.

    Parameters
    ----------
    folder : pathlib.Path, optional
        The folder of the file.
    file : str, default=CELEGANS_FILE
        The ``LineageTreeManager`` file; ``file + ".xz"`` is decompressed
        if only the compressed file is there.

    Returns
    -------
    Dataset
        The embryos, with the founder lineages as groups of cells.

    Raises
    ------
    FileNotFoundError
        If neither the file nor its compressed version is in the folder.
    """
    path = Path(folder) / file
    packed = path.with_name(path.name + ".xz")
    if not path.exists():
        if not packed.exists():
            raise FileNotFoundError(f"{path} is missing")
        with lzma.open(packed) as source, open(path, "wb") as target:
            shutil.copyfileobj(source, target)
    manager = LineageTreeManager.load(str(path))
    embryos = list(manager.lineagetrees)
    return Dataset(
        "C. elegans",
        manager,
        embryos,
        lambda name: bool(SULSTON.match(str(name))),
        embryos[0],
        CELEGANS_INTERVAL,
        group=celegans_founder,
        until={e: tracked_until(manager[e]) for e in embryos},
    )


def load_phallusia():
    """Load the seven curated Phallusia mammillata embryos.

    The v2 releases of the ASTEC embryos of Guignard et al. (Science 369,
    eaar5663, 2020), named with the atlas of Biasuz et al. (bioRxiv, 2025),
    read with ``ascidian_tools.load_embryos``.

    Returns
    -------
    Dataset
        The embryos, with the tissues as groups of cells.
    """
    files = {n: f for n, f in at.EMBRYOS.items() if n.endswith("-v2")}
    manager = at.load_embryos(embryos=files)
    embryos = list(files)
    reference = manager[at.REFERENCE]
    tissues = at.tissue_of({e: at.cell_table(manager[e]) for e in embryos})
    tissues = tissues.replace({"mixed": "multipotent"})
    return Dataset(
        "Phallusia",
        manager,
        embryos,
        lambda name: at.parse_name(str(name)) is not None,
        at.REFERENCE,
        float(next(iter(reference.embryo_time_interval.values()))),
        float(next(iter(reference.embryo_time_post_fertilization.values()))),
        group=lambda name: tissues.get(name, "unknown"),
    )


# --------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------


def pace_table(dataset):
    """Pace of each embryo and fit of its clock.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.

    Returns
    -------
    pandas.DataFrame
        One row per embryo, with ``stretch`` (duration of its development
        relative to the fastest embryo), ``births`` (number of births
        compared) and ``deviation`` (median absolute deviation of its
        births from the other embryos, in minutes of the common clock).
    """
    summary = dataset.alignment.summary()
    duration = 1 / summary.slope
    return pd.DataFrame(
        {
            "stretch": duration / duration.min(),
            "births": summary.births,
            "deviation": summary["median |deviation| (min)"],
        }
    )


def cycle_precision(dataset, min_embryos=4):
    """Reproducibility of the cycle length of each cell.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    min_embryos : int, default=4
        Cells with a complete cycle in fewer embryos are left out.

    Returns
    -------
    pandas.DataFrame
        One row per cell, with its median ``cycle`` (minutes), the
        coefficient of variation over the embryos (``cv``), the number of
        ``embryos``, its ``group`` and the number of ``cells`` of the
        embryo in the middle of its life.
    """
    cycles = dataset.cycles
    kept = cycles[cycles.notna().sum(axis=1) >= min_embryos]
    middle = (
        dataset.births.reindex(kept.index).median(axis=1)
        + dataset.divisions.reindex(kept.index).median(axis=1)
    ) / 2
    return pd.DataFrame(
        {
            "cycle": kept.median(axis=1),
            "cv": kept.std(axis=1) / kept.mean(axis=1),
            "embryos": kept.notna().sum(axis=1),
            "group": dataset.groups.reindex(kept.index),
            "cells": dataset.cells_at(middle),
        }
    )


def identity_share(values):
    """Share of the variance of a measure explained by the identity of cells.

    Parameters
    ----------
    values : pandas.DataFrame
        A measure, one row per cell and one column per embryo.

    Returns
    -------
    float
        One minus the mean variance within cells over the total variance.
    """
    stacked = values.stack()
    return float(1 - stacked.groupby(level=0).var().mean() / stacked.var())


def division_precision(dataset, min_embryos=4):
    """Reproducibility of the time of each division.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    min_embryos : int, default=4
        Divisions seen in fewer embryos are left out.

    Returns
    -------
    pandas.DataFrame
        One row per dividing cell, with the standard deviation of its
        division time over the embryos (``sd``, minutes of the common
        clock), its median ``cycle`` (NaN when its birth is not filmed),
        ``relative`` (``sd`` over ``cycle``), the number of ``embryos``,
        its ``group``, the consensus time of the division (``minutes``) and
        the number of ``cells`` of the embryo at that time.
    """
    deviations = dataset.alignment.deviations("division")
    kept = deviations[deviations.notna().sum(axis=1) >= min_embryos]
    minutes = dataset.divisions.reindex(kept.index).median(axis=1)
    cycle = dataset.cycles.reindex(kept.index).median(axis=1)
    sd = kept.std(axis=1)
    return pd.DataFrame(
        {
            "sd": sd,
            "cycle": cycle,
            "relative": sd / cycle,
            "embryos": kept.notna().sum(axis=1),
            "group": dataset.groups.reindex(kept.index),
            "minutes": minutes,
            "cells": dataset.cells_at(minutes),
        }
    )


def timing_pairs(dataset):
    """Differences of timing of the same cell between two embryos.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.

    Returns
    -------
    pandas.DataFrame
        One row per cell and pair of embryos, with the columns ``measure``
        (``"division time"`` or ``"cycle length"``), ``name``, ``embryo``,
        ``other``, ``difference`` (minutes of the common clock), ``cycle``
        (median cycle of the cell), ``relative`` (``difference`` over
        ``cycle``) and ``cells`` (number of cells of the embryo at the
        median time of the division).
    """
    tables = []
    for measure, values in (
        ("division time", dataset.divisions),
        ("cycle length", dataset.cycles),
    ):
        table = at.pair_differences(values, sides=False)
        tables.append(table.assign(measure=measure))
    table = pd.concat(tables, ignore_index=True).drop(columns="comparison")
    cycle = dataset.cycles.median(axis=1)
    minutes = dataset.divisions.median(axis=1)
    table["cycle"] = table.name.map(cycle)
    table["relative"] = table.difference / table.cycle
    table["cells"] = dataset.cells_at(table.name.map(minutes))
    return table


def timing_floor(dataset, pairs, draws=20, seed=0):
    """Differences of timing that the time points alone would produce.

    Events are timed to one time point. Two embryos with exactly the same
    timing would still differ by up to one time point of each.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    pairs : pandas.DataFrame
        The comparisons (see ``timing_pairs``).
    draws : int, default=20
        Simulated differences per comparison.
    seed : int, default=0
        Seed of the random generator.

    Returns
    -------
    pandas.DataFrame
        For each measure, the median simulated difference in minutes
        (``floor``) and relative to the cycle of the cell
        (``relative floor``).
    """
    rng = np.random.default_rng(seed)
    step = dataset.alignment.frame_minutes
    rows = {}
    for measure, table in pairs.groupby("measure"):
        a = table.embryo.map(step).to_numpy()
        b = table.other.map(step).to_numpy()
        noise = np.zeros((draws, len(table)))
        for _ in range(1 if measure == "division time" else 2):
            noise += a * rng.uniform(-0.5, 0.5, noise.shape)
            noise -= b * rng.uniform(-0.5, 0.5, noise.shape)
        noise = np.abs(noise)
        rows[measure] = {
            "floor": float(np.median(noise)),
            "relative floor": float(
                np.nanmedian(noise / table.cycle.to_numpy())
            ),
        }
    return pd.DataFrame(rows).T


def by_stage(table, value, bins=STAGE_BINS, min_rows=10):
    """Median of a measure by stage of development.

    Parameters
    ----------
    table : pandas.DataFrame
        Rows with the column ``cells`` (number of cells of the embryo) and
        the measure.
    value : str
        The column of the measure.
    bins : sequence of int, default=STAGE_BINS
        Edges of the stages, in numbers of cells.
    min_rows : int, default=10
        Stages with fewer rows are left out.

    Returns
    -------
    pandas.DataFrame
        One row per stage (``"64-128"``...), with the ``median`` and the
        number of rows (``n``).
    """
    labels = [
        f"{a}{at._DASH}{b}" for a, b in zip(bins[:-1], bins[1:], strict=True)
    ]
    stage = pd.cut(table.cells, list(bins), labels=labels, right=False)
    out = table.groupby(stage, observed=True)[value].agg(["median", "size"])
    out.columns = ["median", "n"]
    return out[out.n >= min_rows]


def stage_composition(dataset, sizes):
    """Fraction of the cells shared by the embryos at a given cell number.

    At the N-cell stage of each embryo (its first time point with the
    number of cells closest to N), the names of its cells are compared
    with those of the other embryos at their N-cell stage.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    sizes : iterable of int
        The numbers of cells.

    Returns
    -------
    pandas.DataFrame
        Indexed by number of cells, with the number of ``embryos`` that go
        through the stage and the mean fraction of the cells of an embryo
        whose name is found in all the others (``shared``).
    """
    rows = {}
    for size in sizes:
        sets = []
        for e in dataset.embryos:
            counts = dataset.counts[e]
            if counts.min() > size or counts.max() < size:
                continue
            t = int((counts - size).abs().idxmin())
            lT = dataset.manager[e]
            sets.append({lT.labels.get(n, "") for n in lT.time_nodes[t]})
        if len(sets) < 2:
            continue
        common = set.intersection(*sets)
        rows[size] = {
            "embryos": len(sets),
            "shared": float(np.mean([len(common) / len(s) for s in sets])),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def sister_asynchrony(dataset, min_count=6):
    """Delay between the divisions of two sisters, pair by pair.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    min_count : int, default=6
        Pairs seen dividing in fewer embryos are left out.

    Returns
    -------
    pandas.DataFrame
        One row per mother, with the ``mean`` and the standard deviation
        (``sd``) over the embryos of the division time of its second
        daughter minus that of the first (minutes of the common clock), the
        number of embryos (``count``), the mean ``cycle`` of the two
        daughters, and ``programmed``: whether one sister divides first by
        more than two standard deviations and more than a tenth of a cycle.
    float
        Share of the variance of the delays explained by the identity of
        the pair.
    """
    divisions = dataset.divisions
    cycle = dataset.cycles.median(axis=1)
    delays = {}
    for mother_name, first, second in dataset.sisters():
        if first in divisions.index and second in divisions.index:
            delay = (divisions.loc[second] - divisions.loc[first]).dropna()
            if len(delay) >= min_count:
                delays[mother_name] = delay
    delays = pd.DataFrame(delays).T
    table = pd.DataFrame(
        {
            "mean": delays.mean(axis=1),
            "sd": delays.std(axis=1),
            "count": delays.notna().sum(axis=1),
            "cycle": [
                pd.Series([cycle.get(a, np.nan), cycle.get(b, np.nan)]).mean()
                for m, a, b in dataset.sisters()
                if m in delays.index
            ],
        }
    )
    table["programmed"] = (table["mean"].abs() > 2 * table.sd) & (
        table["mean"].abs() > 0.1 * table.cycle
    )
    return table, identity_share(delays)


def kin_deviations(dataset, relation):
    """Deviations of the cycles of related cells of the same embryo.

    The deviation of a cell in an embryo is its cycle length minus its
    median over the embryos.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    relation : {"mother", "sister"}
        The second cell of each pair: the mother of the first, or its
        sister (each pair once).

    Returns
    -------
    pandas.DataFrame
        One row per pair and embryo, with the columns ``name``,
        ``relative``, ``embryo``, ``first`` and ``second`` (the deviations
        of the two cells, in minutes).
    """
    cycles = dataset.cycles
    deviations = cycles.sub(cycles.median(axis=1), axis=0)
    if relation == "mother":
        pairs = list(dataset.mothers.items())
    else:
        pairs = [(a, b) for _, a, b in dataset.sisters()]
    rows = []
    for name, other in pairs:
        if name not in deviations.index or other not in deviations.index:
            continue
        both = pd.concat(
            [deviations.loc[name], deviations.loc[other]],
            axis=1,
            keys=["first", "second"],
        ).dropna()
        rows.append(both.assign(name=name, relative=other))
    table = pd.concat(rows).rename_axis("embryo").reset_index()
    return table[["name", "relative", "embryo", "first", "second"]]


def kin_correlations(dataset, min_pairs=30):
    """Correlations of the cycle deviations of related cells.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    min_pairs : int, default=30
        Embryos with fewer pairs of a relation are left out of its
        correlations by embryo.

    Returns
    -------
    pandas.DataFrame
        One row per relation and embryo, with the ``correlation`` and the
        number of ``pairs``; the row of embryo ``"all"`` pools the embryos.
    """
    rows = []
    for relation in ("mother", "sister"):
        table = kin_deviations(dataset, relation)
        r = np.corrcoef(table["first"], table["second"])[0, 1]
        rows.append((relation, "all", r, len(table)))
        for e, group in table.groupby("embryo"):
            if len(group) >= min_pairs:
                r = np.corrcoef(group["first"], group["second"])[0, 1]
                rows.append((relation, e, r, len(group)))
    return pd.DataFrame(
        rows, columns=["relation", "embryo", "correlation", "pairs"]
    )


# --------------------------------------------------------------------------
# Lineage trees
# --------------------------------------------------------------------------


def _roots(dataset, embryo, t):
    """Named cells of an embryo at a time point, with unique names.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    embryo : str
        The embryo.
    t : int
        A time point.

    Returns
    -------
    dict of {str: int}
        Maps each valid name used once to its node.
    """
    lT = dataset.manager[embryo]
    out, twice = {}, set()
    for node in lT.time_nodes.get(t, ()):
        name = lT.labels.get(node, "")
        if not dataset.valid(name):
            continue
        if name in out:
            twice.add(name)
        out[name] = node
    for name in twice:
        out.pop(name)
    return out


def lineage_window(dataset, start_cells, end_cells):
    """Embryos and time points of a window given in numbers of cells.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    start_cells, end_cells : int
        The window goes from the time the median embryo has
        ``start_cells`` cells to the time it has ``end_cells``.

    Returns
    -------
    dict of {str: tuple of (int, int)}
        For each embryo whose movie covers the window, its first and last
        time points.
    tuple of (float, float)
        The window, in minutes of the common clock.
    """
    alignment = dataset.alignment
    minutes = (dataset.time_of(start_cells), dataset.time_of(end_cells))
    reference = [
        (m - alignment.start_minutes) / alignment.interval for m in minutes
    ]
    frames = {}
    for e in dataset.embryos:
        t0 = at.frame_at(alignment, e, reference[0])
        t1 = at.frame_at(alignment, e, reference[1])
        if t0 is not None and t1 is not None and t1 <= dataset.until[e]:
            frames[e] = (t0, t1)
    return frames, minutes


def lineage_distances(dataset, frames, pairs=None, aligned=True, others=False):
    """Tree edit distances between the lineages of two embryos.

    The lineage of each cell alive at the start of a window is followed
    until its end and compared with the unordered tree edit distance
    (``LineageTreeManager.cross_lineage_edit_distance``), normalised by the
    larger of the two trees.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    frames : dict of {str: tuple of (int, int)}
        First and last time points of the window in each embryo (see
        ``lineage_window``).
    pairs : list of tuple of (str, str), optional
        The pairs of embryos compared; all of them by default.
    aligned : bool, default=True
        Use the clock of each embryo. If False, every time point counts the
        same in every embryo and each lineage is followed for as many time
        points as in the reference, as if the embryos had the same pace.
    others : bool, default=False
        Also compare each lineage with every different lineage of the
        other embryo, as a baseline.

    Returns
    -------
    pandas.DataFrame
        One row per comparison, with the columns ``name`` and ``second``
        (the two cells; equal unless ``others``), ``embryo``, ``other`` and
        ``distance``.
    """
    manager, alignment = dataset.manager, dataset.alignment
    embryos = list(frames)
    ends = {e: frames[e][1] for e in embryos}
    if not aligned:
        first, last = frames[alignment.reference]
        ends = {e: frames[e][0] + (last - first) for e in embryos}
        for e in embryos:
            manager[e].time_resolution = alignment.interval * at.SCALE
    roots = {e: _roots(dataset, e, frames[e][0]) for e in embryos}
    rows = []
    for e, f in pairs or at._pairs(embryos):
        common = sorted(set(roots[e]) & set(roots[f]))
        for name in common:
            for second in common if others else [name]:
                distance = manager.cross_lineage_edit_distance(
                    roots[e][name],
                    e,
                    roots[f][second],
                    f,
                    ends[e],
                    ends[f],
                    style="simple",
                )
                rows.append((name, second, e, f, distance))
        manager.clear_comparisons()
    if not aligned:
        at.set_time_resolutions(manager, alignment, embryos)
    return pd.DataFrame(
        rows, columns=["name", "second", "embryo", "other", "distance"]
    )


# --------------------------------------------------------------------------
# Numbers of embryos
# --------------------------------------------------------------------------


def subsampled_medians(table, value, embryos, size, draws=200, seed=0):
    """Median of pairwise differences in random subsets of the embryos.

    Parameters
    ----------
    table : pandas.DataFrame
        Comparisons, with the columns ``embryo``, ``other`` and the
        measure.
    value : str
        The column of the measure.
    embryos : list of str
        All the embryos.
    size : int
        Number of embryos of each subset.
    draws : int, default=200
        Number of subsets.
    seed : int, default=0
        Seed of the random generator.

    Returns
    -------
    numpy.ndarray
        The median of the measure over the comparisons within each subset.
    """
    rng = np.random.default_rng(seed)
    code = {e: i for i, e in enumerate(embryos)}
    first = table.embryo.map(code).to_numpy()
    second = table.other.map(code).to_numpy()
    values = table[value].to_numpy()
    out = []
    for _ in range(draws):
        kept = np.zeros(len(embryos), dtype=bool)
        kept[rng.choice(len(embryos), size, replace=False)] = True
        out.append(np.nanmedian(values[kept[first] & kept[second]]))
    return np.array(out)


def tree_floor(dataset, frames, pairs, draws=5, seed=0):
    """Tree distance that the time points alone would produce.

    Each lineage of the first embryo of a pair is compared with itself,
    after shifting each of its divisions by the rounding of the time points
    of the two embryos (uniform within one time point of each). The
    topology does not change, so the distance is the sum of the changes of
    the lengths of the cells over the size of the tree.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    frames : dict of {str: tuple of (int, int)}
        First and last time points of the window in each embryo.
    pairs : list of tuple of (str, str)
        Pairs of embryos.
    draws : int, default=5
        Simulations per lineage and pair.
    seed : int, default=0
        Seed of the random generator.

    Returns
    -------
    float
        The median simulated distance.
    """
    rng = np.random.default_rng(seed)
    step = dataset.alignment.frame_minutes
    out = []
    for e, f in pairs:
        lT = dataset.manager[e]
        for root in _roots(dataset, e, frames[e][0]).values():
            cells = at._cell_tree(lT, root, frames[e][1])
            total = sum(t1 - t0 + 1 for t0, t1, _ in cells.values()) * step(e)
            for _ in range(draws):
                shift = {
                    name: step(e) * rng.uniform(-0.5, 0.5)
                    - step(f) * rng.uniform(-0.5, 0.5)
                    for name, (_, _, children) in cells.items()
                    if children
                }
                change = 0.0
                for name, (_, _, children) in cells.items():
                    own = shift.get(name, 0.0)
                    change += abs(own) if name == lT.labels.get(root) else 0
                    for child in children:
                        change += abs(shift.get(child, 0.0) - own)
                out.append(change / total)
    return float(np.median(out))


# --------------------------------------------------------------------------
# The whole analysis of one species
# --------------------------------------------------------------------------


def analyse(dataset, window=(76, 200), baseline_pairs=10, seed=0):
    """Run every measure on one species.

    Parameters
    ----------
    dataset : Dataset
        The embryos of one species.
    window : tuple of (int, int), default=(76, 200)
        The numbers of cells between which the lineages are compared.
    baseline_pairs : int, default=10
        Number of pairs of embryos used for the distances between
        different lineages and for the floor of the tree distance.
    seed : int, default=0
        Seed of the choice of these pairs.

    Returns
    -------
    dict
        ``dataset``, and the results of ``pace_table`` (``pace``),
        ``cycle_precision`` (``cycles``), ``division_precision``
        (``divisions``), ``timing_pairs`` (``pairs``), ``timing_floor``
        (``floor``), ``stage_composition`` (``composition``),
        ``sister_asynchrony`` (``sisters`` and ``sister share``),
        ``kin_correlations`` (``kin``), ``lineage_window`` (``frames``,
        ``window``) and ``lineage_distances``: ``trees`` (same lineage,
        with the clocks), ``trees unaligned`` (without) and ``baseline``
        (all the lineages of a few pairs of embryos against each other),
        with ``tree floor`` (see ``tree_floor``).
    """
    out = {"dataset": dataset}
    out["pace"] = pace_table(dataset)
    out["cycles"] = cycle_precision(dataset)
    out["divisions"] = division_precision(dataset)
    out["pairs"] = timing_pairs(dataset)
    out["floor"] = timing_floor(dataset, out["pairs"])
    largest = int(dataset.curve.max())
    out["composition"] = stage_composition(dataset, range(4, largest, 2))
    out["sisters"], out["sister share"] = sister_asynchrony(dataset)
    out["kin"] = kin_correlations(dataset)
    frames, minutes = lineage_window(dataset, *window)
    out["frames"], out["window"] = frames, minutes
    out["trees"] = lineage_distances(dataset, frames)
    out["trees unaligned"] = lineage_distances(dataset, frames, aligned=False)
    rng = np.random.default_rng(seed)
    pairs = at._pairs(list(frames))
    chosen = rng.choice(len(pairs), min(baseline_pairs, len(pairs)), False)
    pairs = [pairs[i] for i in sorted(chosen)]
    out["baseline"] = lineage_distances(dataset, frames, pairs, others=True)
    out["tree floor"] = tree_floor(dataset, frames, pairs)
    return out


def headline(analysis, stage=(64, 256)):
    """The main numbers of the analysis of one species.

    Parameters
    ----------
    analysis : dict
        The result of ``analyse``.
    stage : tuple of (int, int), default=(64, 256)
        The timing measures are restricted to the cells that live, or the
        divisions that happen, between these numbers of cells, a window
        that both species cover.

    Returns
    -------
    pandas.Series
        The numbers, by name; lengths of time are in minutes of the common
        clock of the species, and relative values are fractions of the
        cycle of each cell.
    """
    dataset = analysis["dataset"]
    pace, pairs = analysis["pace"], analysis["pairs"]
    inside = pairs[pairs.cells.between(stage[0], stage[1], inclusive="left")]
    medians = inside.groupby("measure")[["difference", "relative"]].median()
    floor = timing_floor(dataset, inside)
    cycles = analysis["cycles"]
    cycles = cycles[cycles.cells.between(*stage, inclusive="left")]
    divisions = analysis["divisions"]
    divisions = divisions[divisions.cells.between(*stage, inclusive="left")]
    sisters, kin = analysis["sisters"], analysis["kin"]
    pooled = kin[kin.embryo == "all"].set_index("relation").correlation
    trees, baseline = analysis["trees"], analysis["baseline"]
    return pd.Series(
        {
            "embryos": len(dataset.embryos),
            "minutes per time point": dataset.alignment.interval,
            "cells, from": float(dataset.curve.min()),
            "cells, to": float(dataset.curve.max()),
            "slowest / fastest embryo": pace.stretch.max(),
            "pace, CV": pace.stretch.std() / pace.stretch.mean(),
            "birth off the clock (min)": pace.deviation.median(),
            "cycle length (min)": cycles.cycle.median(),
            "cycle CV": cycles.cv.median(),
            "cycle, two embryos (relative)": medians.relative["cycle length"],
            "cycle, floor (relative)": floor["relative floor"]["cycle length"],
            "cycle variance from the cell": identity_share(
                dataset.cycles.loc[cycles.index]
            ),
            "division SD (min)": divisions.sd.median(),
            "division SD (relative)": divisions.relative.median(),
            "division, two embryos (relative)": medians.relative[
                "division time"
            ],
            "division, floor (relative)": floor["relative floor"][
                "division time"
            ],
            "sister pairs": len(sisters),
            "sisters programmed apart": sisters.programmed.mean(),
            "sister delay SD (relative)": (sisters.sd / sisters.cycle)[
                ~sisters.programmed
            ].median(),
            "sister delay variance from the pair": analysis["sister share"],
            "r, mother and daughter": pooled["mother"],
            "r, sisters": pooled["sister"],
            "tree distance, same lineage": trees.distance.median(),
            "tree distance, without clocks": analysis[
                "trees unaligned"
            ].distance.median(),
            "tree distance, floor": analysis["tree floor"],
            "tree distance, other lineages": baseline[
                baseline.name != baseline.second
            ].distance.median(),
        }
    )


def phallusia_geometry(dataset, minutes=(260, 320, 380)):
    """Variability of the geometry of the Phallusia embryos.

    The C. elegans files used here hold no positions, volumes or contacts,
    so these measures have no counterpart in the other species.

    Parameters
    ----------
    dataset : Dataset
        The Phallusia embryos (see ``load_phallusia``).
    minutes : tuple of float, default=(260, 320, 380)
        Times of the positions and contacts, in minutes post fertilization.

    Returns
    -------
    pandas.DataFrame
        One row per measure (and time), with the median difference of the
        same cell between two embryos and between the two sides of one
        embryo: relative difference of volume, distance after registration
        (in typical cell radii) and share of the surface in contact with
        different cells.
    """
    manager, alignment = dataset.manager, dataset.alignment
    embryos = dataset.embryos
    volumes = pd.DataFrame(
        {e: at.cell_table(manager[e]).volume for e in embryos}
    )
    table = at.pair_differences(volumes, relative=True)
    rows = {"volume": table.groupby("comparison").difference.median()}
    for m in minutes:
        tau = (m - alignment.start_minutes) / alignment.interval
        positions = at.position_deviations(manager, alignment, tau, embryos)
        rows[f"position, {m} min"] = positions.groupby(
            "comparison"
        ).distance.median()
        contacts = at.neighbourhood_comparisons(
            at.neighbourhoods_at(manager, alignment, tau, embryos)
        )
        contacts = contacts[contacts.comparison != "sisters"]
        rows[f"contacts, {m} min"] = contacts.groupby(
            "comparison"
        ).distance.median()
    return pd.DataFrame(rows).T[["between embryos", "left/right"]]


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def _panels(count, title, width=11.0, height=4.2):
    """Create a figure with a heading and a row of panels.

    Parameters
    ----------
    count : int
        Number of panels.
    title : str
        The heading of the figure.
    width, height : float, default=11.0, 4.2
        Size of the figure, in inches.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    numpy.ndarray of matplotlib.axes.Axes
        Its panels.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, count, figsize=(width, height), layout="constrained", squeeze=False
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    return fig, axes.ravel()


def plot_pace(analyses):
    """Figure: the pace of the embryos of each species.

    Parameters
    ----------
    analyses : dict of {str: dict}
        The result of ``analyse`` for each species.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt

    with plt.rc_context(at._recap_style()):
        fig, axes = _panels(
            2, "Pace of the embryos, and what one clock per embryo leaves"
        )
        rng = np.random.default_rng(0)
        for row, (species, analysis) in enumerate(analyses.items()):
            pace = analysis["pace"]
            color = SPECIES_COLORS[species]
            for ax, column in zip(axes, ("stretch", "deviation"), strict=True):
                ax.plot(
                    pace[column],
                    row + rng.uniform(-0.15, 0.15, len(pace)),
                    "o",
                    ms=7,
                    color=color,
                    alpha=0.7,
                    mec="white",
                )
        for ax, label in zip(
            axes,
            (
                "duration of development, relative to the fastest embryo",
                "median deviation of the births from the other embryos (min)",
            ),
            strict=True,
        ):
            ax.set_yticks(range(len(analyses)), list(analyses))
            ax.set_ylim(len(analyses) - 0.5, -0.5)
            ax.set_xlabel(label)
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
        axes[1].set_xlim(0, None)
    return fig


def plot_cycles(analyses):
    """Figure: the reproducibility of the cycle of each cell.

    Parameters
    ----------
    analyses : dict of {str: dict}
        The result of ``analyse`` for each species.

    Returns
    -------
    matplotlib.figure.Figure
        The figure; the dashed lines are the coefficient of variation that
        the time points alone would give.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.rc_context(at._recap_style()):
        fig, axes = _panels(
            2, "Cell cycles: each dot is a cell, across the embryos"
        )
        x = np.linspace(12, 90, 100)
        for ax, (species, analysis) in zip(
            axes, analyses.items(), strict=True
        ):
            cycles = analysis["cycles"]
            color = SPECIES_COLORS[species]
            ax.plot(
                cycles.cycle,
                cycles.cv,
                "o",
                ms=4,
                color=color,
                alpha=0.5,
                mew=0,
            )
            step = analysis["dataset"].alignment.interval
            ax.plot(x, step / np.sqrt(6) / x, color=at._INK["muted"], ls="--")
            ax.axhline(cycles.cv.median(), color=color, lw=1.5)
            ax.set_title(
                f"{species}: {len(cycles)} cells, median"
                f" {cycles.cv.median():.1%}",
                loc="left",
                fontsize=11,
            )
            ax.set(
                xlabel="median cell cycle (min)",
                ylim=(0, 0.16),
                xlim=(10, 90),
            )
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, 0))
        axes[0].set_ylabel("coefficient of variation")
    return fig


def plot_stages(analyses):
    """Figure: the precision of timing by stage of development.

    Parameters
    ----------
    analyses : dict of {str: dict}
        The result of ``analyse`` for each species.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    panels = (
        ("cycles", "cv", "cell cycle: coefficient of variation"),
        (
            "divisions",
            "relative",
            "division time: SD, as a share of the cycle",
        ),
    )
    labels = [
        f"{a}{at._DASH}{b}"
        for a, b in zip(STAGE_BINS[:-1], STAGE_BINS[1:], strict=True)
    ]
    with plt.rc_context(at._recap_style()):
        fig, axes = _panels(2, "Timing precision at the same numbers of cells")
        for ax, (key, column, label) in zip(axes, panels, strict=True):
            for species, analysis in analyses.items():
                stages = by_stage(analysis[key], column)
                ax.plot(
                    [labels.index(s) for s in stages.index],
                    stages["median"],
                    "o-",
                    ms=7,
                    color=SPECIES_COLORS[species],
                    label=species,
                )
            ax.set_xticks(range(len(labels)), labels)
            ax.set(xlabel="cells in the embryo", ylim=(0, None))
            ax.set_title(label, loc="left", fontsize=11)
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, 0))
        axes[0].legend(frameon=False)
    return fig


def plot_composition(analyses):
    """Figure: whether an N-cell stage is made of the same cells.

    Parameters
    ----------
    analyses : dict of {str: dict}
        The result of ``analyse`` for each species.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.rc_context(at._recap_style()):
        fig, axes = _panels(
            1, "Is the N-cell stage made of the same cells in every embryo?"
        )
        ax = axes[0]
        for species, analysis in analyses.items():
            table = analysis["composition"]
            most = table.embryos.max()
            table = table[table.embryos >= 0.8 * most]
            ax.plot(
                table.index,
                table.shared,
                color=SPECIES_COLORS[species],
                label=species,
            )
        ax.set(
            xlabel="cells in the embryo",
            ylabel="cells found in all the embryos",
            ylim=(0, 1.05),
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, 0))
        ax.legend(frameon=False)
    return fig


def plot_sisters(analyses):
    """Figure: the delay between the divisions of sisters.

    Parameters
    ----------
    analyses : dict of {str: dict}
        The result of ``analyse`` for each species.

    Returns
    -------
    matplotlib.figure.Figure
        The figure: one bar per pair of sisters (mean and standard
        deviation over the embryos, as shares of their cycle), the pairs
        with a programmed delay in colour.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.rc_context(at._recap_style()):
        fig, axes = _panels(2, "Sisters: who divides first, and how reliably")
        for ax, (species, analysis) in zip(
            axes, analyses.items(), strict=True
        ):
            table = analysis["sisters"]
            table = table.assign(
                delay=table["mean"].abs() / table.cycle,
                spread=table.sd / table.cycle,
            ).sort_values("delay")
            x = np.arange(len(table))
            colors = np.where(
                table.programmed, SPECIES_COLORS[species], at._INK["axis"]
            )
            ax.vlines(
                x,
                table.delay - table.spread,
                table.delay + table.spread,
                colors=colors,
                lw=1,
            )
            ax.scatter(x, table.delay, c=colors, s=10, zorder=3)
            ax.set_title(
                f"{species}: {int(table.programmed.sum())} of {len(table)}"
                " pairs with a programmed delay",
                loc="left",
                fontsize=11,
            )
            ax.set(xticks=[], xlabel="pairs of sisters", ylim=(-0.1, 0.8))
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, 0))
        axes[0].set_ylabel("delay, as a share of the cell cycle")
    return fig


def plot_kin(analyses):
    """Figure: whether timing deviations are inherited or shared.

    Parameters
    ----------
    analyses : dict of {str: dict}
        The result of ``analyse`` for each species.

    Returns
    -------
    matplotlib.figure.Figure
        The figure: for each relation, one dot per embryo and a bar for the
        embryos pooled.
    """
    import matplotlib.pyplot as plt

    names = {"mother": "mother and daughter", "sister": "two sisters"}
    with plt.rc_context(at._recap_style()):
        fig, axes = _panels(
            1,
            "Do related cells of an embryo have long or short cycles"
            " together?",
            width=8,
        )
        ax = axes[0]
        rng = np.random.default_rng(0)
        ticks = []
        for i, relation in enumerate(names):
            for j, (species, analysis) in enumerate(analyses.items()):
                kin = analysis["kin"]
                kin = kin[kin.relation == relation]
                x = i + (j - 0.5) * 0.36
                each = kin[kin.embryo != "all"].correlation
                ax.plot(
                    x + rng.uniform(-0.08, 0.08, len(each)),
                    each,
                    "o",
                    ms=6,
                    color=SPECIES_COLORS[species],
                    alpha=0.6,
                    mec="white",
                    label=species if i == 0 else None,
                )
                pooled = kin[kin.embryo == "all"].correlation.iloc[0]
                ax.plot(
                    [x - 0.13, x + 0.13],
                    [pooled, pooled],
                    color=at._INK["primary"],
                    lw=2,
                )
            ticks.append(names[relation])
        ax.axhline(0, color=at._INK["axis"])
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set(ylabel="correlation of the cycle deviations", ylim=(-0.7, 1))
        ax.legend(frameon=False)
    return fig


def plot_trees(analyses):
    """Figure: the tree edit distance between lineages.

    Parameters
    ----------
    analyses : dict of {str: dict}
        The result of ``analyse`` for each species.

    Returns
    -------
    matplotlib.figure.Figure
        The figure: the distances between the same lineage in two embryos,
        and the medians of the other comparisons on one scale.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    rows = (
        ("floor of the time points", "tree distance, floor"),
        ("same lineage", "tree distance, same lineage"),
        ("same lineage, without the clocks", "tree distance, without clocks"),
        ("two different lineages", "tree distance, other lineages"),
    )
    with plt.rc_context(at._recap_style()):
        fig, axes = _panels(2, "Tree edit distance between lineages")
        bins = np.linspace(0, 0.5, 51)
        for species, analysis in analyses.items():
            color = SPECIES_COLORS[species]
            axes[0].hist(
                analysis["trees"].distance,
                bins=bins,
                density=True,
                histtype="stepfilled",
                color=color,
                alpha=0.35,
                label=species,
            )
            numbers = headline(analysis)
            axes[1].plot(
                [numbers[key] for _, key in rows],
                range(len(rows)),
                "o",
                ms=10,
                color=color,
                mec="white",
            )
        axes[0].set(xlabel="tree distance, same lineage in two embryos")
        axes[0].set_yticks([])
        axes[0].xaxis.set_major_formatter(PercentFormatter(1.0, 0))
        axes[0].legend(frameon=False)
        axes[1].set_yticks(range(len(rows)), [label for label, _ in rows])
        axes[1].set_ylim(len(rows) - 0.5, -0.5)
        axes[1].set(xscale="log", xlabel="median tree distance")
        axes[1].set_xticks([0.01, 0.03, 0.1, 0.3], ["1%", "3%", "10%", "30%"])
        axes[1].grid(True, axis="x")
        axes[1].grid(False, axis="y")
    return fig


def plot_headline(numbers):
    """Figure: the two species on the measures that can be compared.

    Parameters
    ----------
    numbers : pandas.DataFrame
        The result of ``headline`` for each species (columns).

    Returns
    -------
    matplotlib.figure.Figure
        The figure: one row per measure, a dot per species and a tick for
        the floor of the time points where there is one.
    """
    import matplotlib.pyplot as plt

    rows = (
        ("pace of the embryo (CV)", "pace, CV", None),
        (
            "cycle length, two embryos",
            "cycle, two embryos (relative)",
            "cycle, floor (relative)",
        ),
        (
            "division time, two embryos",
            "division, two embryos (relative)",
            "division, floor (relative)",
        ),
        ("delay between sisters (SD)", "sister delay SD (relative)", None),
        (
            "lineage tree distance",
            "tree distance, same lineage",
            "tree distance, floor",
        ),
    )
    with plt.rc_context(at._recap_style()):
        fig, axes = _panels(
            1, "The two species, measure by measure", width=9, height=3.8
        )
        ax = axes[0]
        for y, (_, key, floor) in enumerate(rows):
            values = numbers.loc[key]
            ax.plot(
                [values.min(), values.max()],
                [y, y],
                color=at._INK["axis"],
                lw=2,
                zorder=1,
            )
            for species, value in values.items():
                ax.plot(
                    value,
                    y,
                    "o",
                    ms=11,
                    color=SPECIES_COLORS[species],
                    mec="white",
                    label=species if y == 0 else None,
                )
                if floor:
                    ax.plot(
                        numbers.at[floor, species],
                        y,
                        "|",
                        ms=14,
                        mew=2,
                        color=SPECIES_COLORS[species],
                    )
        ax.set_yticks(range(len(rows)), [label for label, _, _ in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(0, None)
        ax.set_xlabel(
            "variability (share of a cell cycle, or of the tree);"
            " vertical ticks: floor of the time points"
        )
        ax.xaxis.set_major_formatter(
            plt.matplotlib.ticker.PercentFormatter(1.0, 0)
        )
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.12))
    return fig
