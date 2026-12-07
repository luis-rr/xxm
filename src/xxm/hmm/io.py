"""Canonical HMM parameter schema, also shared by AR-HMM facades."""

from typing import TypedDict

import jax

from xxm.core.dists.io import (
    ControlledLinearGaussianParams,
    ControlledLinearPoissonParams,
    GaussianParams,
    PoissonParams,
)


class HMMParams(TypedDict):
    initial_probs: jax.Array
    transition_probs: jax.Array
    transition_input_coefficients: jax.Array
    transition_input_selector: jax.Array
    emissions: tuple[
        GaussianParams
        | PoissonParams
        | ControlledLinearGaussianParams
        | ControlledLinearPoissonParams,
        ...,
    ]
