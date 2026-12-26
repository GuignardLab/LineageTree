"""LineageTree: representation and analysis of cell lineage trees.

This package exposes three classes:

- [`LineageTree`][lineagetree.LineageTree] holds one dataset (a forest of
  lineage trees) and provides navigation, plotting and comparison methods;
- [`LineageTreeManager`][lineagetree.LineageTreeManager] holds several
  ``LineageTree`` objects to compare lineages across datasets;
- [`ReconstructionQuality`][lineagetree.ReconstructionQuality] compares a
  reconstructed ``LineageTree`` to a gold standard.

It also exposes one ``read_from_*`` loader per supported file format, and
``LOADERS``, which lists the loaders by file extension.
"""

__version__ = "3.3.1"
from .lineage_tree import LineageTree
from ._io._loaders import (
    read_from_ASTEC,
    read_from_binary,
    read_from_bmf,
    read_from_csv,
    read_from_mamut_xml,
    read_from_mastodon,
    read_from_mastodon_csv,
    read_from_tgmm_xml,
    read_from_txt_for_celegans,
    read_from_txt_for_celegans_BAO,
    read_from_txt_for_celegans_CAO,
    read_from_swc,
    LOADERS,
)
from .lineage_tree_manager import LineageTreeManager
from .measure.quality import ReconstructionQuality

__all__ = (
    "LineageTree",
    "LineageTreeManager",
    "ReconstructionQuality",
    "read_from_tgmm_xml",
    "read_from_txt_for_celegans_BAO",
    "read_from_ASTEC",
    "read_from_binary",
    "read_from_bmf",
    "read_from_csv",
    "read_from_mamut_xml",
    "read_from_mastodon_csv",
    "read_from_mastodon",
    "read_from_txt_for_celegans",
    "read_from_txt_for_celegans_CAO",
    "read_from_swc",
    "LOADERS",
)
