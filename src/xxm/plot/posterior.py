"""Gridded posterior plots for temporal Gaussian marginals.

Shared by the notebooks. The posterior density is white to magenta, the
posterior mean is a magenta line and the truth a black one.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from xxm.core.dists.gaussian import TemporalGaussian
from xxm.plot import core as plot
from xxm.plot import gridded

POSTERIOR_DENSITY_CMAP = LinearSegmentedColormap.from_list(
    'posterior_density',
    ['white', plot.INFERRED_COLOR],
)


def _grid_edges(
    posterior: TemporalGaussian,
    variable: int,
    *,
    cells_per_std: float,
    truth: jax.Array | None = None,
    interval: float = 4.0,
    max_cells: int = 400,
) -> jax.Array:
    """Grid edges covering one variable's posterior bulk and its (T,) truth.

    Cells are sized from the median posterior standard deviation, so the
    resolution follows the uncertainty rather than the range of the values.
    """
    mean = np.asarray(posterior.mean.get(squeeze=False))[:, variable]
    std = np.sqrt(np.asarray(posterior.variance.get(squeeze=False))[:, variable])

    bounds = [mean - interval * std, mean + interval * std]
    if truth is not None:
        bounds.append(np.asarray(truth))

    # the arrays may differ in length, e.g. an upsampled posterior and its truth
    low = min(float(np.min(values)) for values in bounds)
    high = max(float(np.max(values)) for values in bounds)
    width = np.median(std) / cells_per_std
    num_cells = int(np.clip(np.ceil((high - low) / width), 1, max_cells))
    return jnp.linspace(low, high, num_cells + 1)


def plot_density_over_time(
    ax,
    posterior: TemporalGaussian,
    variable: int,
    *,
    truth: jax.Array | None = None,
    cells_per_std: float = 6.0,
    substeps: int = 4,
):
    """Plot one variable's gridded posterior density over time.

    `posterior` is unbatched; `truth` has shape (T,). The density is drawn on
    `substeps` interpolated steps per step (`TemporalGaussian.upsample`), so
    that it moves smoothly between steps, like the mean.
    """
    fine = posterior.upsample(substeps)
    edges = _grid_edges(
        fine,
        variable,
        cells_per_std=cells_per_std,
        truth=truth,
    )
    grid = gridded.TemporalGriddedDistribution.from_gaussian(
        fine,
        (edges,),
        variables=(variable,),
    )
    num_steps = int(fine.lengths.values)
    mesh = gridded.plot_temporal_gridded_1d_smooth(
        ax,
        grid,
        time_edges=(np.arange(num_steps + 1) - 0.5) / substeps,
        cmap=POSTERIOR_DENSITY_CMAP,
        rasterized=True,
    )

    if truth is not None:
        ax.plot(truth, color=plot.TRUE_COLOR, linewidth=0.5, label='true')

    ax.plot(
        posterior.mean.get(squeeze=False)[:, variable],
        color=plot.INFERRED_COLOR,
        linewidth=0.75,
        label='posterior mean',
    )

    return mesh


def plot_posterior_over_time(
    posterior: TemporalGaussian,
    truth: jax.Array | None = None,
    *,
    symbol: str = 'x',
    titles: list[str] | None = None,
    cells_per_std: float = 5.0,
    substeps: int = 2,
    figsize=None,
):
    """Plot gridded posterior densities over time, one row per variable.

    `posterior` has batch () or (K,), giving one column per batch entry.
    `truth` has the matching shape (T, D) or (K, T, D). Rows are labelled
    with `symbol` and the variable index.
    """
    if posterior.batch_shape:
        posteriors = [posterior.item(k) for k in range(posterior.batch_shape[0])]
    else:
        posteriors = [posterior]
    columns = len(posteriors)

    truths = None
    if truth is not None:
        truths = jnp.reshape(truth, (columns, *jnp.shape(truth)[-2:]))
    rows = posterior.variable_dim

    _, axs = plt.subplots(
        nrows=rows,
        ncols=columns,
        figsize=figsize or (plot.DOUBLE_COLUMN, plot.SINGLE_COLUMN / 4 * rows),
        sharex='all',
        squeeze=False,
    )

    for (d, k), ax in np.ndenumerate(axs):
        mesh = plot_density_over_time(
            ax,
            posteriors[k],
            d,
            truth=None if truths is None else truths[k, :, d],
            cells_per_std=cells_per_std,
            substeps=substeps,
        )
        ax.figure.colorbar(mesh, ax=ax, label='density')
        ax.set(ylabel=rf'${symbol}_{d + 1}$')

    if titles is not None:
        for title, ax in zip(titles, axs[0], strict=True):
            ax.set(title=title)

    axs[0, 0].legend(fontsize='small', loc='upper left')
    for ax in axs[-1]:
        ax.set(xlabel='time')

    for ax in axs.ravel():
        plot.hide_ticks(ax, axis='y')

    plot.set_spines_grid(axs)

    return axs


def plot_occupancy_density(
    ax,
    posterior: TemporalGaussian,
    *,
    truth: jax.Array | None = None,
    cells_per_std: float = 5,
    substeps: int = 2,
    **kwargs,
):
    """Draw the time-averaged posterior density of the first two variables.

    `posterior` is unbatched; `truth` has shape (T, 2) and only widens the
    grid to cover it. The average includes `substeps` interpolated steps per
    step (`TemporalGaussian.upsample`), which joins the per-step blobs.
    """
    fine = posterior.upsample(substeps)
    edges = tuple(
        _grid_edges(
            fine,
            d,
            cells_per_std=cells_per_std,
            truth=None if truth is None else truth[:, d],
        )
        for d in range(2)
    )
    grid = gridded.GriddedDistribution.from_gaussian_occupancy(
        fine,
        edges,
        variables=(0, 1),
    )
    kwargs = {'cmap': POSTERIOR_DENSITY_CMAP, 'rasterized': True} | kwargs
    return gridded.plot_gridded_2d_smooth(ax, grid, **kwargs)


def plot_occupancy(
    posterior: TemporalGaussian,
    truth: jax.Array | None = None,
    *,
    symbol: str = 'x',
    cells_per_std: float = 5,
    substeps: int = 2,
    ax=None,
    figsize=(
        plot.SINGLE_COLUMN * 0.5,
        plot.SINGLE_COLUMN * 0.5,
    ),
):
    """Plot the time-averaged density with posterior mean and truth.

    `posterior` is unbatched; `truth` has shape (T, 2). A new figure is
    created unless `ax` is given.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    plot_occupancy_density(
        ax,
        posterior,
        truth=truth,
        cells_per_std=cells_per_std,
        substeps=substeps,
    )

    if truth is not None:
        ax.plot(
            truth[:, 0],
            truth[:, 1],
            color=plot.TRUE_COLOR,
            linewidth=0.5,
            alpha=0.5,
            label='true',
        )

    mean = posterior.mean.get(squeeze=False)
    ax.plot(
        mean[:, 0],
        mean[:, 1],
        color=plot.INFERRED_COLOR,
        linewidth=0.75,
        label='posterior mean',
    )
    ax.set(xlabel=rf'${symbol}_1$', ylabel=rf'${symbol}_2$')
    plot.square_axes(ax)

    plot.hide_ticks(ax)

    return ax
