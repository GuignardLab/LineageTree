"""Interactive page to go through the errors of a reconstruction."""

from __future__ import annotations

import json
import webbrowser
from base64 import b64encode
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .quality_display import (
    SYMBOLS,
    by_name,
    cell_name,
    describe,
    lay_out,
    lineage_lines,
    origin_of,
    span,
    wrong_past,
)
from .quality_errors import anchor_of, scaled_positions

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .quality import ReconstructionQuality


def _pack(values: Iterable, dtype: str) -> str:
    """Write numbers in a compact way.

    Parameters
    ----------
    values : iterable of float
        The numbers.
    dtype : str
        Their type, for NumPy.

    Returns
    -------
    str
        The bytes, in base 64.
    """
    return b64encode(np.asarray(values, dtype=dtype).tobytes()).decode()


def _gather(quality: ReconstructionQuality) -> dict:
    """Gather what the page needs.

    The cells of the gold standard, then the ones that are only in the
    reconstruction, are numbered from 0, and refer to one another by these
    numbers; -1 stands for none.

    Parameters
    ----------
    quality : ReconstructionQuality
        The comparison.

    Returns
    -------
    dict
        The data, ready to be written as JSON.
    """
    gold, auto = quality.gold_standard, quality.reconstruction
    errors = quality.errors()
    cells = sorted(gold.nodes, key=lambda n: (gold.time[n], n))
    anchors = {e.node: anchor_of(e) for e in errors if e.cell is None}
    false = sorted(anchors, key=lambda n: (auto.time[n], n))
    number = {cell: i for i, cell in enumerate(cells)}
    # The same for the nodes of the reconstruction
    number_of = {node: i for i, node in enumerate(false, start=len(cells))}
    number_of |= {n: number[cell] for cell, n in quality.matching.items()}
    node_of = {i: node for node, i in number_of.items()}

    def numbers(ids, table):
        """Replace ids by numbers, and unknown ones by -1."""
        return [table.get(i, -1) for i in ids]

    roots = by_name(gold, gold.roots)
    x = lay_out(gold, roots, gold.nodes)
    aside = max(x.values(), default=0) * 1.03 + 2
    lines, levels = lineage_lines(gold, gold.nodes, x, wrong_past(quality))

    names, name_of = {}, {}  # a name can be shared
    for chain in gold.all_chains:
        first = cell_name(gold, chain[0])
        for node in chain:
            name = cell_name(gold, node) if node in gold.labels else first
            name_of[node] = names.setdefault(name, len(names))

    nodes = [node_of.get(i, -1) for i in range(len(cells) + len(false))]
    matched = set(quality.matching.values())
    origins = [
        origin_of(quality, n, matched) if n in number_of else None
        for n in nodes
    ]
    if located := gold.pos.keys() >= gold.nodes and auto.pos.keys() >= {
        *false
    }:
        positions = [scaled_positions(gold, cells)]
        if false:
            positions.append(scaled_positions(auto, false))
        positions = np.concatenate(positions)[:, :3]
        located = positions.shape[1]
        missing = 3 - positions.shape[1]
        positions = np.pad(positions, ((0, 0), (0, missing)))
    else:
        positions = []
    return {
        "title": " / ".join(filter(None, (gold.name, auto.name))),
        "n_cells": len(cells),
        "n_dimensions": int(located),
        "times": span(gold, errors),
        "aside": aside,
        "names": list(names),
        "sentences": [describe(quality, e) for e in errors],
        "kinds": [
            {"name": kind, **symbol._asdict()}
            for kind, symbol in SYMBOLS.items()
        ],
        "roots": numbers(roots, number),
        "time": _pack(
            [gold.time[n] for n in cells] + [auto.time[n] for n in false],
            "<i4",
        ),
        "x": _pack(
            [x[n] for n in cells] + [x.get(anchors[n], aside) for n in false],
            "<f4",
        ),
        "positions": _pack(positions, "<f4"),
        "name": _pack([name_of[n] for n in cells] + [-1] * len(false), "<i4"),
        "gold_id": _pack(cells + [-1] * len(false), "<f8"),
        "auto_id": _pack(nodes, "<f8"),
        "gold_parent": _pack(
            numbers(
                (next(iter(gold.predecessor[n]), None) for n in cells), number
            )
            + [-1] * len(false),
            "<i4",
        ),
        "auto_parent": _pack(numbers(origins, number_of), "<i4"),
        "lines": _pack(lines, "<f4"),
        "levels": _pack(levels, "<f4"),
        "error_kind": _pack(
            [list(SYMBOLS).index(e.kind) for e in errors], "<i4"
        ),
        "error_cell": _pack(
            [
                number_of[e.node] if e.cell is None else number[e.cell]
                for e in errors
            ],
            "<i4",
        ),
        "error_parent": _pack(
            numbers([e.parent for e in errors], number), "<i4"
        ),
        "error_found": _pack(
            numbers([e.reconstructed_parent for e in errors], number), "<i4"
        ),
        "error_affected": _pack([e.affected for e in errors], "<i4"),
    }


def explore_errors(
    quality: ReconstructionQuality,
    path: str | Path = "errors.html",
    show: bool = False,
) -> Path:
    """Write an interactive page to go through the errors.

    The page has the panels of
    [`plot_errors`][lineagetree.measure.quality_display.plot_errors], in which
    one can zoom, and the one of
    [`plot_close_up`][lineagetree.measure.quality_display.plot_close_up] for
    the error that is selected. What a panel is zoomed on decides what is
    shown in the others: zoom on a clone, on some time points or on a part of
    space to only see their errors, and list them.

    It is a single file that contains the data and works without a connection,
    in any browser. It can thus be sent to somebody else.

    Parameters
    ----------
    quality : ReconstructionQuality
        The comparison.
    path : str or pathlib.Path, default="errors.html"
        The file to write. It is replaced if it exists.
    show : bool, default=False
        Whether to open the page in the browser.

    Returns
    -------
    pathlib.Path
        The absolute path of the file.
    """
    page = files(__package__).joinpath("quality_explorer.html")
    data = json.dumps(_gather(quality))
    # A name cannot close the script it is in
    data = data.replace("<", "\\u003c")
    path = Path(path).resolve()
    path.write_text(
        page.read_text(encoding="utf-8").replace("{{DATA}}", data),
        encoding="utf-8",
    )
    if show:
        webbrowser.open(path.as_uri())
    return path
