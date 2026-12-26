# Quality of a reconstruction

Automatic tracking makes mistakes. When a curated version of the same dataset
exists, the *gold standard*,
[`ReconstructionQuality`][lineagetree.ReconstructionQuality] measures how far
the reconstruction is from it, and shows where the errors are and what they
are.

``` {.python notest}
from lineagetree import LineageTree, ReconstructionQuality

gold = LineageTree.load("curated.lT")
auto = LineageTree.load("automatic.lT")  # or one of the read_from_* loaders

quality = ReconstructionQuality(gold, auto)
quality.summary()         # the main scores
quality.plot_errors()     # where the errors are
quality.explore_errors()  # an interactive page to go through them
```

The two datasets must have the same time points and the same coordinates,
their `spatial_resolution` included. The ids of the cells can differ. If all
the divisions have the same shift in `quality.divisions().shifts`, there may be
an offset in time between the two.

The notebook
[`reconstruction_quality.ipynb`](https://github.com/GuignardLab/LineageTree/blob/v3.x/notebooks/reconstruction_quality.ipynb)
goes through everything below on a *C. elegans* embryo.

## How the trees are compared

1. The cells of the two trees are matched one to one, at each time point, from
   their positions.
2. The cells without a match are removed from both trees, and each remaining
   cell is linked to its closest remaining ancestor.

The two trees then have exactly the same cells, and can only differ by their
links. The detection is measured on step 1 and everything else on step 2, so
that a missed cell is not counted a second time as missing links.

## The five measures

They go from the most local to the most global. All the scores are between 0
and 1, and 1 is perfect.

| Measure | Question | Main score |
|---|---|---|
| `detection` | Are the cells found, and are they real? | `recall`: fraction of the real cells that are found. `precision`: fraction of the reconstructed cells that are real. |
| `links` | Is the parent of a cell the right one? | `accuracy`: fraction of the cells whose parent is the same in the two trees, among the ones that have a parent in at least one of them. |
| `divisions()`{: style="white-space: nowrap"} | Are the divisions found, with the right mother and daughters? | `f1`: harmonic mean of the fraction of the real divisions that are found and of the fraction of the reconstructed divisions that are real. |
| `ancestry` | Is the ancestor of a cell, any time before, the right one? | `score`: fraction of the ancestors that are the same in the two trees, over all the cells and all the durations. |
| `shape()` | Do the trees have the same shape, whoever the cells are? | `similarity`: `1 - distance / size`, with the [tree edit distance](uted.md) between the two trees and their total size. |

`ancestry` is the measure to look at first. A lineage is a long series of
links, and a single wrong one gives a cell and all its descendants the past of
another cell. Two reconstructions with 99% of right links can thus be very
different: one keeps most of the lineages, the other loses them.

`ancestry.horizon()` tells how many time points back the lineages can be
trusted, and `plot_ancestry()` draws the accuracy against that duration.

Always read the scores together with `detection.recall`: a lineage that is not
detected at all does not lower the ancestry.

## An example

Two cells, and the first one divides. In the reconstruction, one of the
daughters is linked to the other cell.

``` python
from lineagetree import LineageTree, ReconstructionQuality

places = [0, 0, -3, 3, -3, 3, 20, 20, 20, 20]
gold = LineageTree(
    successor={0: [1], 1: [2, 3], 2: [4], 3: [5], 6: [7], 7: [8], 8: [9]},
    time={0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 0, 7: 1, 8: 2, 9: 3},
    pos={n: [x, 0, 0] for n, x in enumerate(places)},
)
auto = LineageTree(
    successor={0: [1], 1: [2], 2: [4], 3: [5], 6: [7], 7: [8, 3], 8: [9]},
    time=dict(gold.time),
    pos=dict(gold.pos),
)

quality = ReconstructionQuality(gold, auto)
assert quality.detection.recall == 1
assert quality.links.wrong == 1

# The missed division, the false one, and the wrong link between them
kinds = {error.kind for error in quality.errors()}
assert kinds == {"wrong link", "missed division", "false division"}

# Cell 3 has the ancestors of the other cell
error = quality.errors("links")[0]
assert (error.cell, error.parent, error.reconstructed_parent) == (3, 1, 7)
```

## Parameters

- **`max_distance`**: two cells further apart are never matched. By default,
  half the typical distance between neighbours at each time point. The scores
  should not change much when it is halved or doubled.
- **`division_tolerance`**: a division is right when it is at most this number
  of time points away from the real one, 3 by default, because algorithms
  often separate two daughters a little late. It should stay well below the
  duration of the cell cycles. To see the effect of another value, call
  `divisions(tolerance=...)`; the `shifts` of the result tell how late each
  division is.
- **`matching`**: how the cells correspond, if it is known. Use `"id"` when the
  ids are the same in the two trees, for example if the gold standard is a
  corrected copy of the reconstruction.
- **`partial`**: set it to `True` when only some cells are annotated in the
  gold standard. Whatever it cannot judge is then left out instead of being
  counted as an error. `max_distance` has to be given.

## Where the errors are

`errors()` lists them, starting with the one that affects the most cells. Each
one has a kind, a time point, a position, and its cell in the two trees.

| Kind | What happened | Symbol |
|---|---|---|
| `"missed cell"` | A real cell was not detected. | hollow blue circle |
| `"false cell"` | A detected cell does not exist. | blue disc |
| `"missing link"` | A cell has lost its parent. | hollow orange circle |
| `"wrong link"` | A cell has the parent of another one. | orange cross |
| `"spurious link"` | A cell has a parent although it should not. | orange disc |
| `"missed division"` | A real division was not found. | hollow green circle |
| `"false division"` | A reconstructed division does not exist. | green disc |

`plot_errors()` shows them all in the lineage, in time, by clone and in space.
A branch is darker where a larger part of its past is wrong.

![The errors of a reconstruction in the lineage, in time, by clone and in space](./images/quality_errors.png)

`errors()` and `plot_errors()` can be limited to some `kinds`, `clones`,
`times`, or to a `region` of space:

``` {.python notest}
quality.plot_errors("links", clones=[cell], times=(50, 100))
```

`plot_close_up()` draws the two trees over each other around one error: the gold
standard in thick grey lines, the reconstruction in thin black ones.

``` {.python notest}
quality.plot_close_up(quality.errors()[0])
```

![The two trees around an error, in the lineage and in space](./images/quality_close_up.png)

`explore_errors()` writes the same panels in a web page in which one can zoom,
rotate the dataset and go from one error to the next. It is a single file that
works without a connection.

## Which score to use

| To | Look at |
|---|---|
| choose a method, or tune it | `ancestry.score`, at similar `detection.recall` |
| know how far back a lineage can be trusted | `ancestry.horizon()` and `plot_ancestry()` |
| study divisions and cell cycles | `divisions()` with its `shifts`, and `shape()` |
| correct a tracking by hand | `errors()` from the first one, or `explore_errors()` |

## API reference

- [`ReconstructionQuality`][lineagetree.ReconstructionQuality]
- [`summary`][lineagetree.measure.quality.ReconstructionQuality.summary]
- [`divisions`][lineagetree.measure.quality.ReconstructionQuality.divisions]
- [`ancestry`][lineagetree.measure.quality.ReconstructionQuality.ancestry]
- [`shape`][lineagetree.measure.quality.ReconstructionQuality.shape]
- [`plot_ancestry`][lineagetree.measure.quality.ReconstructionQuality.plot_ancestry]
- [`errors`][lineagetree.measure.quality.ReconstructionQuality.errors]
- [`plot_errors`][lineagetree.measure.quality.ReconstructionQuality.plot_errors]
- [`plot_close_up`][lineagetree.measure.quality.ReconstructionQuality.plot_close_up]
- [`explore_errors`][lineagetree.measure.quality.ReconstructionQuality.explore_errors]
