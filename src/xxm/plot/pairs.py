"""Pairwise views of one multi-dimensional trajectory.

`pairs_axes` lays out one panel per pair of variables (the lower triangle of a
pair grid); `plot_hd` draws a `(T, D)` trajectory in all of them.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from xxm.plot.core import hide_ticks, plot_line_by_label_2d
from xxm.plot.lines import plot_chunked_line


def pairs_axes(
    names: Sequence[str],
    *,
    ticks: bool = False,
    **subplot_kwargs,
) -> tuple[Figure, np.ndarray]:
    """A lower-triangle grid with one panel per pair of `names`; return (fig, axs).

    For `D = len(names)`, `axs` has shape `(D - 1, D - 1)`: panel `axs[i, j]`
    with `j <= i` shows `names[j]` (x) against `names[i + 1]` (y), the others
    are hidden. Columns share x and rows share y. Axis labels are on the outer
    edges only (bottom row, first column), top and right spines are hidden,
    and without `ticks` no panel has ticks. `subplot_kwargs` go to
    `plt.subplots` (defaults `figsize=(8, 8)`, `constrained_layout=True`).
    """
    size = len(names) - 1
    if size < 1:
        raise ValueError(f'expected at least two names, got {len(names)}')

    fig, axs = plt.subplots(
        size,
        size,
        sharex='col',
        sharey='row',
        squeeze=False,
        **(dict[str, Any](figsize=(8, 8), constrained_layout=True) | subplot_kwargs),
    )
    for i in range(size):
        for j in range(size):
            ax = axs[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            ax.spines[['top', 'right']].set_visible(False)
            if not ticks:
                hide_ticks(ax)
            if i == size - 1:
                ax.set_xlabel(names[j])
            if j == 0:
                ax.set_ylabel(names[i + 1])
    return fig, axs


def plot_hd(
    points,
    names: Sequence[str],
    labels=None,
    *,
    label_colors=None,
    ticks: bool = False,
    subplot_kwargs=None,
    **line_kwargs,
) -> tuple[Figure, np.ndarray]:
    """Draw a (T, D) trajectory in every panel of `pairs_axes(names)`; return (fig, axs).

    Without `labels`, the line is black with a low alpha, so that where the
    trajectory overlaps itself the alpha stacks (`lines.plot_chunked_line`).
    With (T,) `labels`, it is colored by label (`core.plot_line_by_label_2d`,
    with `label_colors`). Either way it is drawn in time order. `line_kwargs`
    override the line defaults (e.g. `alpha`, `linewidth`); `ticks` and
    `subplot_kwargs` go to `pairs_axes`.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != len(names):
        raise ValueError(
            f'expected points with shape (T, {len(names)}), got {points.shape}'
        )

    fig, axs = pairs_axes(names, ticks=ticks, **(subplot_kwargs or {}))
    for i in range(len(names) - 1):
        for j in range(i + 1):
            xy = points[:, [j, i + 1]]
            if labels is None:
                plot_chunked_line(
                    axs[i, j],
                    xy,
                    **(
                        dict[str, Any](color='k', alpha=2**-4, linewidth=0.5)
                        | line_kwargs
                    ),
                )
            else:
                plot_line_by_label_2d(
                    axs[i, j],
                    xy,
                    labels,
                    label_colors=label_colors,
                    **(dict[str, Any](alpha=0.5, linewidth=0.5) | line_kwargs),
                )
    return fig, axs
