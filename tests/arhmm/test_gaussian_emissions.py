import jax
import jax.numpy as jnp
import numpy as np

from xxm.arhmm.data import ARDataset, lagged_observations
from xxm.arhmm.emissions import AREmissions
from xxm.core.data import Sequences
from xxm.core.dists.covariate import CovariateLinear
from xxm.core.dists.discrete import DiscreteChainMarginals
from xxm.core.dists.gaussian import FullLinearGaussian
from xxm.core.lengths import Lengths

ATOL = 1e-6
FIT_ATOL = 2e-5


def _flatten_lagged_coefficients(coefficients: jax.Array) -> jax.Array:
    """Reshape per-lag matrices (K, L, N_out, N_in) into (K, N_out, L * N_in).

    The predictor concatenates lag blocks from lag 1 to lag L, so the
    coefficient columns must be reordered to match.
    """
    num_states, num_lags, num_dims_out, num_dims_in = coefficients.shape

    return jnp.moveaxis(coefficients, 1, 2).reshape(
        num_states,
        num_dims_out,
        num_lags * num_dims_in,
    )


def _make_emissions(
    coefficients: jax.Array,  # (K, N_out, L, N_in)
    biases: jax.Array,  # (K, N_out)
    covariances: jax.Array,  # (K, N_out, N_out)
) -> AREmissions[FullLinearGaussian]:
    num_states, observation_dim = biases.shape
    linear = FullLinearGaussian.from_components(coefficients, biases, covariances)

    return AREmissions(
        dist=CovariateLinear(linear, jnp.zeros((num_states, observation_dim, 0))),
        input_selector=jnp.zeros((0, 0)),
    )


def _no_inputs(states: Sequences) -> Sequences:
    """Zero-width inputs on the timeline of `states`."""
    return Sequences.from_padded(
        jnp.zeros((*states.values.shape, 0)),
        states.lengths,
    )


def _conditional(emissions, observations):
    data = ARDataset.from_array(observations, emissions.num_lags)

    return emissions.conditional(data.predictors, data.inputs.values)


def _log_likelihoods(emissions, observations):
    data = ARDataset.from_array(observations, emissions.num_lags)

    return emissions.log_likelihoods(
        data.weighted_observations(),
        data.inputs.values,
    )


def test_ar_gaussian_properties():
    emissions = _make_emissions(
        coefficients=jnp.zeros((3, 4, 2, 4)),
        biases=jnp.zeros((3, 4)),
        covariances=jnp.tile(
            jnp.eye(4),
            (3, 1, 1),
        ),
    )

    assert emissions.num_states == 3
    assert emissions.num_lags == 2
    assert emissions.observation_dim == 4
    assert emissions.dist.linear.input_shape == (2, 4)


def test_ar_gaussian_lagged_observations():
    emissions = _make_emissions(
        coefficients=jnp.zeros((1, 1, 2, 1)),
        biases=jnp.zeros((1, 1)),
        covariances=jnp.ones((1, 1, 1)),
    )

    observations = jnp.array(
        [
            [0.0],
            [1.0],
            [2.0],
            [3.0],
        ]
    )

    history = lagged_observations(
        observations,
        num_lags=emissions.num_lags,
    )

    expected = jnp.array(
        [
            [[1.0], [0.0]],
            [[2.0], [1.0]],
        ]
    )

    np.testing.assert_allclose(
        history,
        expected,
        atol=ATOL,
    )


def test_ar_gaussian_conditional_means_known_solution():
    emissions = _make_emissions(
        coefficients=jnp.array(
            [
                [
                    [
                        [1.0, 0.0],
                        [0.5, 0.0],
                    ],
                    [
                        [0.0, 2.0],
                        [0.0, -1.0],
                    ],
                ]
            ]
        ),
        biases=jnp.array([[1.0, -1.0]]),
        covariances=jnp.array([jnp.eye(2)]),
    )

    observations = jnp.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
        ]
    )

    means = _conditional(emissions, observations).mean

    expected = jnp.array(
        [
            [[4.5, 5.0]],
            [[7.5, 7.0]],
        ]
    )

    np.testing.assert_allclose(
        means,
        expected,
        atol=ATOL,
    )


def test_ar_gaussian_log_likelihoods_known_solution():
    emissions = _make_emissions(
        coefficients=jnp.array([[[[1.0]]]]),
        biases=jnp.array([[0.0]]),
        covariances=jnp.array([[[4.0]]]),
    )

    observations = jnp.array(
        [
            [1.0],
            [2.0],
            [4.0],
        ]
    )

    log_likelihoods = _log_likelihoods(emissions, observations)

    # y1 | y0 ~ N(1, 4), residual = 1
    # y2 | y1 ~ N(2, 4), residual = 2
    constant = jnp.log(2 * jnp.pi) + jnp.log(4.0)

    expected = jnp.array(
        [
            [-0.5 * (constant + 1.0**2 / 4.0)],
            [-0.5 * (constant + 2.0**2 / 4.0)],
        ]
    )

    np.testing.assert_allclose(
        log_likelihoods,
        expected,
        atol=ATOL,
    )


def test_ar_gaussian_log_likelihoods_shortest_valid_sequence():
    emissions = _make_emissions(
        coefficients=jnp.array(
            [
                [
                    [
                        [0.5],
                        [0.25],
                    ]
                ]
            ]
        ),
        biases=jnp.array([[0.0]]),
        covariances=jnp.array([[[1.0]]]),
    )

    observations = jnp.array(
        [
            [1.0],
            [2.0],
            [3.0],
        ]
    )

    log_likelihoods = _log_likelihoods(emissions, observations)

    # history = (y1, y0) = (2, 1)
    # mean = 0.5 * 2 + 0.25 * 1 = 1.25
    # residual = 3 - 1.25 = 1.75
    expected = -0.5 * (jnp.log(2 * jnp.pi) + 1.75**2)

    assert log_likelihoods.shape == (1, 1)

    np.testing.assert_allclose(
        log_likelihoods[0, 0],
        expected,
        atol=ATOL,
    )


def test_ar_gaussian_fit_recovers_known_ar2_parameters():
    coefficient_1 = 0.5
    coefficient_2 = 0.3
    bias = -0.4

    values = [-1.0, 0.5]

    for _ in range(30):
        values.append(coefficient_1 * values[-1] + coefficient_2 * values[-2] + bias)

    observations = jnp.asarray(values)[:, None]

    emissions = _make_emissions(
        coefficients=jnp.zeros((1, 1, 2, 1)),
        biases=jnp.zeros((1, 1)),
        covariances=jnp.ones((1, 1, 1)),
    )

    num_steps = observations.shape[0] - emissions.num_lags

    posterior = DiscreteChainMarginals(
        lengths=Lengths(jnp.asarray(num_steps)),
        state_probs=jnp.ones((num_steps, 1)),
        pair_probs=jnp.ones(
            (
                num_steps - 1,
                1,
                1,
            )
        ),
    )

    data = ARDataset.from_array(observations, emissions.num_lags)
    fitted = emissions.fit_params(
        posterior,
        data.weighted_observations(),
        data.inputs.values,
    )

    expected_coefficients = jnp.array(
        [
            [
                [
                    [coefficient_1],
                    [coefficient_2],
                ]
            ]
        ]
    )

    np.testing.assert_allclose(
        fitted.dist.linear.affine.coefficients,
        expected_coefficients,
        atol=FIT_ATOL,
    )

    np.testing.assert_allclose(
        fitted.dist.linear.affine.bias,
        [[bias]],
        atol=FIT_ATOL,
    )

    np.testing.assert_allclose(
        fitted.dist.linear.covariance,
        0.0,
        atol=FIT_ATOL,
    )


def test_ar_gaussian_permute():
    emissions = _make_emissions(
        coefficients=jnp.arange(3.0).reshape(3, 1, 1, 1),
        biases=jnp.array([[10.0], [20.0], [30.0]]),
        covariances=jnp.array([[[1.0]], [[2.0]], [[3.0]]]),
    )

    permutation = jnp.array([2, 0, 1])

    permuted = emissions.permute_states(permutation)

    np.testing.assert_array_equal(
        permuted.dist.linear.affine.coefficients,
        emissions.dist.linear.affine.coefficients[permutation],
    )
    np.testing.assert_array_equal(
        permuted.dist.linear.affine.bias,
        emissions.dist.linear.affine.bias[permutation],
    )
    np.testing.assert_array_equal(
        permuted.dist.linear.covariance,
        emissions.dist.linear.covariance[permutation],
    )


def test_ar_gaussian_sample_follows_ar_recurrence():
    emissions = _make_emissions(
        coefficients=jnp.array([[[[0.5]]]]),
        biases=jnp.array([[1.0]]),
        covariances=jnp.array([[[0.25]]]),
    )

    states = Sequences.from_array(jnp.zeros(4, dtype=int))
    key = jax.random.key(0)

    observations = emissions.sample(key, states, _no_inputs(states))
    np.testing.assert_array_equal(observations.lengths.values, states.lengths.values)

    # Reconstruct the expected samples explicitly from the same
    # innovations and the AR recurrence, starting from zero history.
    expected = []

    history = jnp.array([0.0])
    scan_key = key

    for _ in range(states.max_steps):
        scan_key, observation_key = jax.random.split(scan_key)

        mean = 0.5 * history + 1.0

        observation = jax.random.multivariate_normal(
            observation_key,
            mean=mean,
            cov=jnp.array([[0.25]]),
        )

        expected.append(observation)
        history = observation

    expected = jnp.stack(expected)

    np.testing.assert_allclose(
        observations.values,
        expected,
        atol=ATOL,
    )


def test_ar_gaussian_methods_are_jittable():
    emissions = _make_emissions(
        coefficients=jnp.array(
            [
                [
                    [
                        [0.5],
                        [0.2],
                    ]
                ]
            ]
        ),
        biases=jnp.array([[0.1]]),
        covariances=jnp.array([[[0.5]]]),
    )

    observations = jnp.array(
        [
            [0.0],
            [1.0],
            [0.5],
            [-0.5],
            [0.25],
        ]
    )

    num_steps = observations.shape[0] - emissions.num_lags

    posterior = DiscreteChainMarginals(
        lengths=Lengths(jnp.asarray(num_steps)),
        state_probs=jnp.ones((num_steps, 1)),
        pair_probs=jnp.ones(
            (
                num_steps - 1,
                1,
                1,
            )
        ),
    )

    states = Sequences.from_array(jnp.zeros(5, dtype=int))
    key = jax.random.key(0)
    data = ARDataset.from_array(observations, emissions.num_lags)

    conditional_means_jit = jax.jit(
        lambda emissions, data: (
            emissions.conditional(
                data.predictors,
                data.inputs.values,
            ).mean
        )
    )

    log_likelihoods_jit = jax.jit(
        lambda emissions, data: emissions.log_likelihoods(
            data.weighted_observations(),
            data.inputs.values,
        )
    )

    fit_params_jit = jax.jit(
        lambda emissions, data, posterior: emissions.fit_params(
            posterior,
            data.weighted_observations(),
            data.inputs.values,
        )
    )

    sample_jit = jax.jit(
        lambda emissions, key, states: emissions.sample(
            key,
            states,
            _no_inputs(states),
        )
    )

    np.testing.assert_allclose(
        conditional_means_jit(
            emissions,
            data,
        ),
        emissions.conditional(data.predictors, data.inputs.values).mean,
        atol=ATOL,
    )

    np.testing.assert_allclose(
        log_likelihoods_jit(
            emissions,
            data,
        ),
        emissions.log_likelihoods(data.weighted_observations(), data.inputs.values),
        atol=ATOL,
    )

    fitted_jit = fit_params_jit(
        emissions,
        data,
        posterior,
    )

    fitted = emissions.fit_params(
        posterior,
        data.weighted_observations(),
        data.inputs.values,
    )

    for actual, expected in zip(
        jax.tree_util.tree_leaves(fitted_jit),
        jax.tree_util.tree_leaves(fitted),
        strict=True,
    ):
        np.testing.assert_allclose(
            actual,
            expected,
            atol=ATOL,
        )

    np.testing.assert_allclose(
        sample_jit(
            emissions,
            key,
            states,
        ).values,
        emissions.sample(
            key,
            states,
            _no_inputs(states),
        ).values,
        atol=ATOL,
    )


def test_ar_gaussian_sample_uses_zero_history():
    emissions = _make_emissions(
        coefficients=jnp.array(
            [
                [
                    [
                        [0.5],
                        [0.2],
                    ]
                ]
            ]
        ),
        biases=jnp.array([[0.1]]),
        covariances=jnp.array([[[0.5]]]),
    )

    states = Sequences.from_array(jnp.zeros(5, dtype=int))
    key = jax.random.key(0)

    initial_history = jnp.zeros(
        (
            emissions.num_lags,
            emissions.observation_dim,
        )
    )

    autonomous = emissions.sample(
        key,
        states,
        _no_inputs(states),
    )

    continuation = emissions.sample_continuation(
        key,
        states,
        initial_history,
        _no_inputs(states),
    )

    np.testing.assert_allclose(
        autonomous.values,
        continuation.values,
        atol=ATOL,
    )
    np.testing.assert_array_equal(autonomous.lengths.values, states.lengths.values)
    np.testing.assert_array_equal(continuation.lengths.values, states.lengths.values)
