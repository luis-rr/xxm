import jax
import jax.numpy as jnp
import numpy as np

from xxm.core.data import Dataset, DatasetCollection
from xxm.core.dists.gaussian import DiagonalLinearGaussian
from xxm.lds import GaussianLDS
from xxm.lds.init import pca_latents

OBSERVATIONS = jnp.array(
    [
        [0.0, 1.0, 0.5],
        [1.0, 0.0, -0.5],
        [2.0, 1.0, 1.0],
        [3.0, -1.0, 0.0],
    ]
)


def test_gaussian_via_pca_returns_model_with_requested_latent_dimension():
    data = DatasetCollection.from_datasets((Dataset.from_array(OBSERVATIONS),))
    model = GaussianLDS.via_pca(jax.random.key(0), data, latent_dim=2).get().core

    assert model.initial.dist.mean.shape == (2,)
    assert model.dynamics.dist.linear.affine.coefficients.shape == (2, 2)
    assert model.emissions.get().dist.affine.coefficients.shape == (3, 2)
    emissions = model.emissions.get().dist
    assert isinstance(emissions, DiagonalLinearGaussian)
    assert emissions.variances.shape == (3,)


def test_selected_dynamics_channels_match_data_with_only_those_channels():
    key_y, key_u = jax.random.split(jax.random.key(0))
    observations = jax.random.normal(key_y, (40, 3))
    inputs = jax.random.normal(key_u, (40, 3))
    channels = (2, 0)

    def fit(data, **kwargs):
        model = GaussianLDS.via_pca(jax.random.key(1), data, latent_dim=2, **kwargs)
        return model.get().fit(data, num_iters=3, progress=False)

    selected = fit(
        DatasetCollection.from_array(observations, inputs=inputs),
        dynamics_channels=channels,
    )
    reduced = fit(
        DatasetCollection.from_array(observations, inputs=inputs[:, list(channels)])
    )

    np.testing.assert_allclose(
        selected.inferred.model.input_coefficients,
        reduced.inferred.model.input_coefficients,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        selected.objective_trace, reduced.objective_trace, rtol=1e-5
    )


def test_pca_latents_are_jittable():
    # Dataset validation and masked row selection belong to host initialization.
    # The complete-data PCA numerical kernel remains compilable.
    latents = jax.jit(pca_latents, static_argnames='latent_dim')(
        OBSERVATIONS, latent_dim=2
    )

    assert latents.shape == (4, 2)
    np.testing.assert_allclose(
        latents, pca_latents(OBSERVATIONS, latent_dim=2), atol=1e-6
    )
