"""Toy lineages to test the measures of reconstruction quality.

``toy_gold_standard`` builds a small dataset, and ``toy_reconstruction`` a copy
of it with one kind of error, among the ones of ``TOY_ERRORS``.

The gold standard has 59 cells over 13 time points (0 to 12)::

    A (0-3) ── A1 (4-7) ── A11 (8-12)
            │           └─ A12 (8-12)
            └─ A2 (4-12)
    B (0-5) ── B1 (6-12)
            └─ B2 (6-12)
    C (0-5)                 leaves the field of view
    D (7-12)                enters it, where C was
"""

from __future__ import annotations

from collections.abc import Collection

from lineagetree import LineageTree

# name: (mother, first time point, last time point, position)
_CELLS = {
    "A": (None, 0, 3, 12.5),
    "A1": ("A", 4, 7, 5),
    "A2": ("A", 4, 12, 20),
    "A11": ("A1", 8, 12, 0),
    "A12": ("A1", 8, 12, 10),
    "B": (None, 0, 5, 35),
    "B1": ("B", 6, 12, 30),
    "B2": ("B", 6, 12, 40),
    "C": (None, 0, 5, 50),
    "D": (None, 7, 12, 50),
}

# The cells at each time point, given by their name and the time point
_POSITIONS = {
    (name, t): x
    for name, (_, start, end, x) in _CELLS.items()
    for t in range(start, end + 1)
}
_LINKS = {
    ((name if t > start else mother, t - 1), (name, t))
    for name, (mother, start, end, _) in _CELLS.items()
    for t in range(start, end + 1)
    if t > start or mother
}

# Each error is a set of edits of the gold standard, applied in this order:
# cells removed (with their links), cells added next to a real one, links
# removed, links added.
TOY_ERRORS = {
    "perfect": {},
    # Detection
    "missed cell, broken track": {"remove": [("A2", 8)]},
    "missed cell, gap closed": {
        "remove": [("A2", 8)],
        "link": [(("A2", 7), ("A2", 9))],
    },
    "false cell": {"add": {("X", 6): 65}},
    "cell split in two": {
        "add": {("X", 8): 33, ("X", 9): 33, ("X", 10): 33},
        "link": [
            (("B1", 7), ("X", 8)),
            (("X", 8), ("X", 9)),
            (("X", 9), ("X", 10)),
        ],
    },
    "track ends too early": {"remove": [("B1", t) for t in range(9, 13)]},
    # Links
    "broken track": {"unlink": [(("A2", 7), ("A2", 8))]},
    "early swap": {
        "unlink": [(("A", 1), ("A", 2)), (("B", 1), ("B", 2))],
        "link": [(("A", 1), ("B", 2)), (("B", 1), ("A", 2))],
    },
    "late swap": {
        "unlink": [(("A2", 10), ("A2", 11)), (("B1", 10), ("B1", 11))],
        "link": [(("A2", 10), ("B1", 11)), (("B1", 10), ("A2", 11))],
    },
    "swap and swap back": {
        "unlink": [
            (("A", 0), ("A", 1)),
            (("B", 0), ("B", 1)),
            (("A", 1), ("A", 2)),
            (("B", 1), ("B", 2)),
        ],
        "link": [
            (("A", 0), ("B", 1)),
            (("B", 0), ("A", 1)),
            (("A", 1), ("B", 2)),
            (("B", 1), ("A", 2)),
        ],
    },
    "two tracks joined": {"link": [(("C", 5), ("D", 7))]},
    # Divisions
    "missed division": {"unlink": [(("B", 5), ("B2", 6))]},
    "false division": {"link": [(("B2", 6), ("D", 7))]},
    "late division": {
        "remove": [("B2", 6)],
        "link": [(("B1", 6), ("B2", 7))],
    },
    "daughters merged": {
        "remove": [("B1", 6), ("B2", 6), ("B1", 7), ("B2", 7)],
        "add": {("X", 6): 35, ("X", 7): 35},
        "link": [
            (("B", 5), ("X", 6)),
            (("X", 6), ("X", 7)),
            (("X", 7), ("B1", 8)),
            (("X", 7), ("B2", 8)),
        ],
    },
    "early division": {
        "add": {("X", 5): 43},
        "unlink": [(("B", 5), ("B2", 6))],
        "link": [(("B", 4), ("X", 5)), (("X", 5), ("B2", 6))],
    },
    "wrong mother": {
        "unlink": [(("A1", 7), ("A12", 8))],
        "link": [(("A2", 7), ("A12", 8))],
    },
    "sisters swapped": {
        "unlink": [(("A11", 9), ("A11", 10)), (("A12", 9), ("A12", 10))],
        "link": [(("A11", 9), ("A12", 10)), (("A12", 9), ("A11", 10))],
    },
    # Everything
    "no link": {"unlink": _LINKS},
    "mixed": {
        "remove": [("A2", 8), ("B2", 6)],
        "add": {("X", 10): 65},
        "unlink": [(("A1", 7), ("A12", 8))],
        "link": [
            (("A2", 7), ("A2", 9)),
            (("B1", 6), ("B2", 7)),
            (("A2", 7), ("A12", 8)),
        ],
    },
}


def _toy(
    first_id: int,
    remove: Collection = (),
    add: dict | None = None,
    unlink: Collection = (),
    link: Collection = (),
) -> LineageTree:
    """Build the toy dataset, with edits.

    Parameters
    ----------
    first_id : int
        Id of the first node.
    remove : collection of tuple of (str, int), optional
        The cells to remove, with their links.
    add : dict of {tuple of (str, int): float}, optional
        The cells to add, without links, and their positions.
    unlink : collection of tuple, optional
        The links to remove, as pairs of cells.
    link : collection of tuple, optional
        The links to add, as pairs of cells.

    Returns
    -------
    LineageTree
        The dataset. The name of each cell is in ``cell_name``.
    """
    position = dict(_POSITIONS)
    for cell in remove:
        del position[cell]
    position.update(add or {})
    links = _LINKS.difference(unlink).union(link)
    ids = {cell: i for i, cell in enumerate(position, start=first_id)}
    successor = {i: [] for i in ids.values()}
    for mother, daughter in sorted(links):
        if mother in ids and daughter in ids:
            successor[ids[mother]].append(ids[daughter])
    return LineageTree(
        successor=successor,
        time={i: t for (_, t), i in ids.items()},
        pos={i: (position[cell], 0, 0) for cell, i in ids.items()},
        cell_name={i: name for (name, _), i in ids.items()},
    )


def toy_gold_standard() -> LineageTree:
    """Build the toy gold standard.

    Returns
    -------
    LineageTree
        The dataset. The name of the cell each node belongs to is in
        ``cell_name``.
    """
    return _toy(0)


def toy_reconstruction(error: str) -> LineageTree:
    """Build a copy of the toy gold standard with one kind of error.

    The ids are not those of the gold standard: the cells have to be matched
    from their positions, as with a real reconstruction.

    Parameters
    ----------
    error : str
        The error, one of the keys of ``TOY_ERRORS``.

    Returns
    -------
    LineageTree
        The dataset. The name of the cell each node belongs to is in
        ``cell_name``, ``"X"`` for the cells that are not real.
    """
    return _toy(1000, **TOY_ERRORS[error])
