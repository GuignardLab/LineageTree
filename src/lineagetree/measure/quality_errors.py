"""Errors of a reconstruction: what they are, and how to select some.

An error has a kind and a place in time, in space and in the lineages. They
are listed by
[`ReconstructionQuality.errors`][lineagetree.measure.quality.ReconstructionQuality.errors]
and displayed by the functions of
[`quality_display`][lineagetree.measure.quality_display].
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from ..lineage_tree import LineageTree

ERROR_KINDS = {
    "cells": ("missed cell", "false cell"),
    "links": ("missing link", "wrong link", "spurious link"),
    "divisions": ("missed division", "false division"),
}
"""The kinds of errors, by measure."""


class Error(NamedTuple):
    """An error of the reconstruction, and where it is.

    Attributes
    ----------
    kind : str
        What is wrong. The names are those of
        [`Detection`][lineagetree.measure.quality.Detection],
        [`Links`][lineagetree.measure.quality.Links] and
        [`Divisions`][lineagetree.measure.quality.Divisions]:

        - ``"missed cell"`` and ``"false cell"``,
        - ``"missing link"``, ``"wrong link"`` and ``"spurious link"``,
          between a cell and its parent,
        - ``"missed division"`` and ``"false division"``.
    time : int
        The time point of the cell.
    position : tuple of float or None
        The position of the cell, multiplied by ``spatial_resolution``. None
        if it is not known.
    cell : int or None
        The cell, as a node of the gold standard: the later one for a link,
        the mother for a division. None if it is not in the gold standard.
    node : int or None
        The same cell, as a node of the reconstruction. None if it is not in
        the reconstruction.
    parent : int or None
        Its closest matched ancestor in the gold standard.
    reconstructed_parent : int or None
        Its closest matched ancestor in the reconstruction, as a node of the
        gold standard too.
    affected : int
        For a link, the number of cells whose lineage goes through it: the
        cell and its matched descendants in the gold standard. 1 for the
        others, whose consequences on the lineages are those of their links.
    """

    kind: str
    time: int
    position: tuple[float, ...] | None
    cell: int | None
    node: int | None
    parent: int | None
    reconstructed_parent: int | None
    affected: int


def anchor_of(error: Error) -> int | None:
    """Give the cell of the gold standard an error is attached to.

    Parameters
    ----------
    error : Error
        The error.

    Returns
    -------
    int or None
        The cell itself. If it is only in the reconstruction, its closest
        ancestor that is real, None if there is none.
    """
    return error.reconstructed_parent if error.cell is None else error.cell


def scaled_positions(lT: LineageTree, nodes: Collection[int]) -> np.ndarray:
    """Return the positions of nodes, in physical units.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    nodes : collection of int
        The nodes.

    Returns
    -------
    numpy.ndarray of shape (len(nodes), n_dimensions)
        Their positions multiplied by ``lT.spatial_resolution``.

    Raises
    ------
    ValueError
        If a node has no position.
    """
    if not lT.pos.keys() >= set(nodes):
        raise ValueError(
            "Both trees need positions to match their cells. "
            "Otherwise please provide `matching`."
        )
    return np.array([lT.pos[n] for n in nodes]) * lT.spatial_resolution


def assign_clones(lT: LineageTree, clones: Iterable[int]) -> dict[int, int]:
    """Give the clone of each cell.

    Parameters
    ----------
    lT : LineageTree
        The tree.
    clones : iterable of int
        The nodes the clones start from.

    Returns
    -------
    dict of {int: int}
        The clone of each cell that is in one, given by its first node.

    Raises
    ------
    ValueError
        If a clone does not start from a node of the tree.
    """
    clones = set(clones)
    if not clones <= lT.nodes:
        raise ValueError("`clones` should be nodes of the gold standard.")
    return {n: start for start in clones for n in lT.get_subtree_nodes(start)}


def is_inside(
    position: Sequence[float] | None,
    region: Sequence[tuple[float, float] | None],
) -> bool:
    """Tell whether a position is in a part of space.

    Parameters
    ----------
    position : sequence of float or None
        The position, None if it is not known.
    region : sequence of tuple of (float, float) or None
        The limits along each axis.

    Returns
    -------
    bool
        Whether it is inside, limits included. An unknown position is not.
    """
    return position is not None and all(
        limits is None or limits[0] <= x <= limits[1]
        for x, limits in zip(position, region, strict=False)
    )


def choose_kinds(kinds: str | Iterable[str] | None) -> list[str]:
    """List the kinds of errors that are asked for.

    Parameters
    ----------
    kinds : str or iterable of str, optional
        Kinds of errors, or keys of ``ERROR_KINDS``. All by default.

    Returns
    -------
    list of str
        The kinds, in the order of ``ERROR_KINDS``.

    Raises
    ------
    ValueError
        If one does not exist.
    """
    if kinds is None:
        kinds = ERROR_KINDS
    asked = [kinds] if isinstance(kinds, str) else list(kinds)
    known = [kind for group in ERROR_KINDS.values() for kind in group]
    if unknown := set(asked).difference(ERROR_KINDS, known):
        raise ValueError(
            f"Unknown kinds of errors: {sorted(unknown)}. "
            f"Choose from {[*ERROR_KINDS, *known]}."
        )
    chosen = {k for name in asked for k in ERROR_KINDS.get(name, (name,))}
    return [kind for kind in known if kind in chosen]
