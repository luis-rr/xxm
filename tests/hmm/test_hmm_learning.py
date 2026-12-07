import jax
import jax.numpy as jnp
import numpy as np

from tests.core.component_batch_helpers import _stationary_transitions
from xxm.core.data import Dataset, DatasetCollection, Sequences, WeightedObservations
from xxm.core.dists.discrete import Categorical, DiscreteChainMarginals
from xxm.core.dists.gaussian import FullGaussian
from xxm.core.dists.poisson import Poisson
from xxm.core.emissions.collection import DiscreteEmissionsCollection
from xxm.core.emissions.discrete import GaussianEmissions, PoissonEmissions
from xxm.core.latents.discrete import CategoricalInitial
from xxm.core.lengths import Lengths
from xxm.hmm import GaussianHMM, HMMParams
from xxm.hmm.core import Model
from xxm.hmm.inference import infer_exact
from xxm.hmm.learning import em_step

jax.config.update('jax_enable_x64', True)

RTOL = 1e-7
ATOL = 1e-6


def test_categorical_fitting_uses_posterior_lengths_for_starts_and_transitions():
    posterior = DiscreteChainMarginals(
        state_probs=jnp.array(
            [
                [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
                [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
                [[0.5, 0.5], [0.5, 0.5], [0.0, 1.0]],
            ]
        ),
        pair_probs=jnp.array(
            [
                [[[0.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 1.0]]],
                [[[0.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]],
                [[[0.1, 0.4], [0.4, 0.1]], [[0.0, 0.5], [0.0, 0.5]]],
            ]
        ),
        lengths=Lengths(jnp.array([0, 1, 2])),
    )
    initial = CategoricalInitial(Categorical(jnp.array([0.5, 0.5])))
    transitions = _stationary_transitions(jnp.full((2, 2), 0.5))
    fitted_initial = jax.jit(lambda p: initial.fit_params(p, pseudocount=0))(posterior)
    inputs = Sequences.from_padded(
        jnp.empty((*posterior.batch_shape, posterior.max_steps, 0)),
        posterior.lengths,
    )
    fitted_transitions = jax.jit(
        lambda p: transitions.fit_params(p, inputs, pseudocount=0)
    )(posterior)
    np.testing.assert_allclose(fitted_initial.dist.probs, [0.75, 0.25], atol=ATOL)
    np.testing.assert_allclose(
        fitted_transitions.dist.probs, [[0.2, 0.8], [0.8, 0.2]], atol=ATOL
    )


def make_posterior(
    state_marginals: jnp.ndarray,
    pair_marginals: jnp.ndarray,
) -> tuple[DiscreteChainMarginals, jax.Array]:
    _T, _K = state_marginals.shape

    return (
        DiscreteChainMarginals(
            lengths=Lengths(jnp.asarray(_T)),
            # forward_probs=jnp.zeros((T, K)),
            # backward_probs=jnp.zeros((T, K)),
            # log_scaling_factors=jnp.zeros(T),
            state_probs=state_marginals,
            pair_probs=pair_marginals,
        ),
        jnp.log(jnp.sum(state_marginals[0])),
    )


def test_m_step_initial_probs():
    posterior, _log_normalizer = make_posterior(
        state_marginals=jnp.array(
            [
                [0.8, 0.2],
                [0.5, 0.5],
                [0.1, 0.9],
            ]
        ),
        pair_marginals=jnp.zeros((2, 2, 2)),
    )

    initial = CategoricalInitial(Categorical(probs=jnp.array([0.5, 0.5])))

    result = initial.fit_params(posterior=posterior)

    np.testing.assert_allclose(result.dist.probs, [0.8, 0.2])


def test_m_step_transition_probs():
    state_marginals = jnp.array(
        [
            [0.8, 0.2],
            [0.5, 0.5],
            [0.3, 0.7],
        ]
    )

    pair_marginals = jnp.array(
        [
            [
                [0.6, 0.2],
                [0.1, 0.1],
            ],
            [
                [0.3, 0.2],
                [0.1, 0.4],
            ],
        ]
    )

    posterior, _log_normalizer = make_posterior(
        state_marginals,
        pair_marginals,
    )

    transitions = _stationary_transitions(jnp.array([[0.5, 0.5], [0.5, 0.5]]))

    inputs = Sequences.from_padded(
        jnp.empty((*posterior.batch_shape, posterior.max_steps, 0)), posterior.lengths
    )
    result = transitions.fit_params(posterior, inputs)

    expected = np.array(
        [
            [(0.6 + 0.3) / (0.8 + 0.5), (0.2 + 0.2) / (0.8 + 0.5)],
            [(0.1 + 0.1) / (0.2 + 0.5), (0.1 + 0.4) / (0.2 + 0.5)],
        ]
    )

    np.testing.assert_allclose(result.dist.probs, expected)
    np.testing.assert_allclose(result.dist.probs.sum(axis=1), 1.0)


def test_poisson_log_likelihoods():
    emissions = PoissonEmissions(
        dist=Poisson(
            log_rates=jnp.log(
                jnp.array(
                    [
                        [1.0],
                        [2.0],
                    ]
                )
            )
        )
    )

    observations = jnp.array(
        [
            [0.0],
            [1.0],
            [2.0],
        ]
    )

    result = emissions.log_likelihoods(WeightedObservations.from_array(observations))

    # log P(x | lambda) = x log(lambda) - lambda - log(x!)
    expected = np.array(
        [
            [-1.0, -2.0],
            [-1.0, np.log(2.0) - 2.0],
            [-1.0 - np.log(2.0), 2 * np.log(2.0) - 2.0 - np.log(2.0)],
        ]
    )

    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_poisson_m_step():
    observations = jnp.array(
        [
            [1.0],
            [3.0],
            [5.0],
        ]
    )

    posterior, _log_normalizer = make_posterior(
        state_marginals=jnp.array(
            [
                [1.0, 0.0],
                [0.5, 0.5],
                [0.0, 1.0],
            ]
        ),
        pair_marginals=jnp.zeros((2, 2, 2)),
    )

    emissions = PoissonEmissions(
        dist=Poisson(log_rates=jnp.zeros((2, 1))),
    )

    result = emissions.fit_params(
        posterior,
        WeightedObservations.from_array(observations),
    )

    expected = np.array(
        [
            [(1.0 + 0.5 * 3.0) / 1.5],
            [(0.5 * 3.0 + 5.0) / 1.5],
        ]
    )

    np.testing.assert_allclose(result.dist.rates, expected)


def test_gaussian_log_likelihoods():
    emissions = GaussianEmissions(
        dist=FullGaussian.from_moments(
            jnp.array(
                [
                    [0.0],
                    [2.0],
                ]
            ),
            jnp.array(
                [
                    [[1.0]],
                    [[1.0]],
                ]
            ),
        )
    )

    observations = jnp.array(
        [
            [0.0],
            [1.0],
        ]
    )

    result = emissions.log_likelihoods(WeightedObservations.from_array(observations))

    c = -0.5 * np.log(2 * np.pi)

    expected = np.array(
        [
            [c, c - 2.0],
            [c - 0.5, c - 0.5],
        ]
    )

    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_gaussian_m_step():
    observations = jnp.array(
        [
            [0.0],
            [2.0],
            [4.0],
        ]
    )

    posterior, _log_normalizer = make_posterior(
        state_marginals=jnp.array(
            [
                [1.0, 0.0],
                [0.5, 0.5],
                [0.0, 1.0],
            ]
        ),
        pair_marginals=jnp.zeros((2, 2, 2)),
    )

    emissions = GaussianEmissions(
        dist=FullGaussian.from_moments(jnp.zeros((2, 1)), jnp.ones((2, 1, 1))),
    )

    result = emissions.fit_params(
        posterior,
        WeightedObservations.from_array(observations),
    )

    expected_means = np.array(
        [
            [(0.0 + 0.5 * 2.0) / 1.5],
            [(0.5 * 2.0 + 4.0) / 1.5],
        ]
    )

    np.testing.assert_allclose(
        result.dist.mean,
        expected_means,
        atol=1e-6,
    )

    # Compute expected weighted variances independently.
    gamma = np.asarray(posterior.state_probs)
    x = np.asarray(observations[:, 0])

    expected_variances = []
    for k in range(2):
        mean = expected_means[k, 0]
        variance = np.sum(gamma[:, k] * (x - mean) ** 2) / gamma[:, k].sum()
        expected_variances.append([[variance]])

    np.testing.assert_allclose(
        result.dist.covariance,
        expected_variances,
        atol=1e-6,
    )


def test_em_step_is_jit_compatible():
    model = Model(
        initial=CategoricalInitial(Categorical(probs=jnp.array([0.5, 0.5]))),
        transitions=_stationary_transitions(
            jnp.array(
                [
                    [0.8, 0.2],
                    [0.2, 0.8],
                ]
            )
        ),
        emissions=DiscreteEmissionsCollection(
            (
                PoissonEmissions(
                    dist=Poisson(
                        log_rates=jnp.log(
                            jnp.array(
                                [
                                    [1.0],
                                    [5.0],
                                ]
                            )
                        )
                    ),
                ),
            ),
        ),
    )

    observations = jnp.array(
        [
            [0.0],
            [1.0],
            [4.0],
            [5.0],
        ]
    )

    data = DatasetCollection.from_datasets((Dataset.from_array(observations),))
    inferred = infer_exact(model, data)
    eager = em_step(inferred, data)
    jitted = jax.jit(em_step)(inferred, data)

    np.testing.assert_allclose(
        jitted.model.initial.dist.probs,
        eager.model.initial.dist.probs,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        jitted.model.transitions.dist.probs,
        eager.model.transitions.dist.probs,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        jitted.model.emissions.get().dist.rates,
        eager.model.emissions.get().dist.rates,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        jitted.objective,
        eager.objective,
        atol=1e-6,
    )


def test_input_driven_transitions_recover_input_effect():
    num_steps = 2000
    key_inputs, key_sample, key_init = jax.random.split(jax.random.key(0), 3)
    inputs = jax.random.normal(key_inputs, (num_steps, 1))
    # Inputs push towards state 0 and away from state 1; only w_0 - w_1 = 4 is
    # identifiable, since adding the same vector to every w_j changes nothing.
    weights = jnp.array([[2.0], [-2.0]])
    truth = GaussianHMM.from_params(
        HMMParams(
            initial_probs=jnp.array([0.5, 0.5]),
            transition_probs=jnp.array([[0.9, 0.1], [0.1, 0.9]]),
            transition_input_coefficients=jnp.broadcast_to(weights, (2, 2, 1)),
            transition_input_selector=jnp.eye(1),
            emissions=(
                {
                    'mean': jnp.array([[0.0], [5.0]]),
                    'covariance': jnp.full((2, 1, 1), 0.25),
                },
            ),
        )
    )
    observations = truth.sample(key_sample, num_steps, inputs=inputs).observations
    data = DatasetCollection.from_array(observations.get(squeeze=False), inputs=inputs)

    model = GaussianHMM.via_kmeans(
        key_init, data, num_states=2, transition_channels='all'
    ).get()
    fitted = model.fit(data, num_iters=20, progress=False).inferred.model

    order = jnp.argsort(fitted.states().mean[:, 0])
    estimated = fitted.core.transitions.dist.input_coefficients[0, order, 0]
    np.testing.assert_allclose(estimated[0] - estimated[1], 4.0, atol=0.5)
