r"""Autoregressive emission models for state-conditional variables with history dependence.

For observation time $t=L,\ldots,T-1$ and state $z_{t-L}=k$, the predictor is

$$\eta_t^{(k)} = b_k + \sum_{\ell=1}^L A_{k,\ell} y_{t-\ell} + V_k G u_t,$$

with known inputs $u_t$ read through a fixed selector $G$.

Gaussian emissions: $y_t \sim \mathcal{N}(\eta_t^{(k)}, R_k)$.

Poisson emissions: $y_t \sim \operatorname{Poisson}(\exp(\eta_t^{(k)}))$.

Inference and fitting condition on the first $L$ observations, so only the
remaining $T-L$ observations have associated latent states. Sampling starts
from zero history unless an explicit continuation history is supplied.
The compact posterior index $s=t-L$ means `state_probs[s]` describes the
state generating `observations[L+s]`.
"""

import typing

import jax
import jax.numpy as jnp

from xxm.core import batch
from xxm.core.data import Sequences
from xxm.core.dists.covariate import CovariateLinear
from xxm.core.dists.discrete import DiscreteMarginals
from xxm.core.dists.gaussian import (
    DiagonalGaussian,
    DiagonalLinearGaussian,
    FullGaussian,
    FullLinearGaussian,
    Gaussian,
    LinearGaussian,
)
from xxm.core.dists.poisson import LinearPoisson, Poisson
from xxm.core.emissions.collection import EmissionsCollection
from xxm.core.latents.controlled import Controlled
from xxm.core.optim import gaussian as gaussian_fit
from xxm.core.optim import poisson as poisson_fit
from xxm.core.optim.batch import filter_valid_batches
from xxm.core.optim.gaussian import gaussian_fit_for_dist
from xxm.core.potentials.discrete import DiscretePotential

from .data import ARWeightedObservations

ConditionalDistT = typing.TypeVar(
    'ConditionalDistT',
    bound=LinearGaussian | LinearPoisson,
)


def _fit_ar_model(
    dist: ConditionalDistT,
    inputs: jax.Array,
    outputs: jax.Array,
    weights: jax.Array,
    ridge: float | None,
    covariance_floor,
) -> ConditionalDistT:

    # A bound TypeVar is not narrowed by isinstance; each branch keeps the type.
    if isinstance(dist, LinearGaussian):
        if ridge is None:
            ridge = gaussian_fit.DEFAULT_RIDGE

        fitted = gaussian_fit_for_dist(dist).linear_from_samples_weighted(
            inputs=inputs,
            outputs=outputs,
            weights=weights,
            ridge=ridge,
            covariance_floor=covariance_floor,
        )
        return typing.cast(ConditionalDistT, fitted)

    if ridge is None:
        ridge = poisson_fit.DEFAULT_RIDGE

    fitted = poisson_fit.linear_from_samples_weighted(
        inputs=inputs,
        outputs=outputs,
        weights=weights,
        initial_affine=dist.affine,
        ridge=ridge,
    )
    return typing.cast(ConditionalDistT, fitted)


def covariate_from_joint(
    joint: ConditionalDistT,
    selected_dim: int,
) -> CovariateLinear[ConditionalDistT]:
    """Split a fit on `[flattened lags, selected inputs]`, restoring lags `(L, D_y)`."""
    observation_dim = joint.output_dim
    num_lags = (joint.input_size - selected_dim) // observation_dim

    fitted = CovariateLinear.from_joint(joint, selected_dim)

    return fitted._replace(
        linear=fitted.linear.reshape_input((num_lags, observation_dim))
    )


class AREmissions(
    Controlled[CovariateLinear[ConditionalDistT]],
    typing.Generic[ConditionalDistT],
):
    r"""
    State-dependent autoregressive emissions with structured lagged inputs.

    `dist` is batched `(*B, K)`. Its linear part maps lagged predictors of
    shape $(L,D_y)$ to outputs of shape $(D_y,)$; its covariate coefficients
    $V_k$ act on the selected inputs $G u_t$ at the target time. Predictors are
    ordered from most recent to oldest, ``(y[t-1], ..., y[t-L])``, so the lag
    coefficients have shape $(*B,K,D_y,L,D_y)$.

    Likelihood and fitting methods receive prepared autoregressive rows and
    inputs on the same compact timeline. Posterior index $r$ corresponds to
    `data.targets[r]`, or raw observation `observations[L+r]`, after the fixed
    conditioning history.

    Autonomous sampling uses an all-zero history. Conditional continuation
    sampling accepts an explicit chronological history, ordered from oldest
    to most recent.
    """

    __slots__ = ()

    @property
    def batch_shape(self) -> tuple[int, ...]:
        assert self.dist.batch_shape
        return self.dist.batch_shape[:-1]

    @property
    def num_states(self) -> int:
        """Number of discrete states $K$."""
        assert self.dist.batch_shape
        return self.dist.batch_shape[-1]

    @property
    def observation_dim(self) -> int:
        """Observation dimension $D_y$."""
        return self.dist.output_dim

    @property
    def num_lags(self) -> int:
        """Number of autoregressive lags $L$."""
        input_shape = self.dist.linear.input_shape

        if len(input_shape) != 2:
            raise ValueError(
                'autoregressive emissions require model input shape (L, N); '
                f'got {input_shape}'
            )

        num_lags, input_dim = input_shape

        if input_dim != self.observation_dim:
            raise ValueError(
                'autoregressive input variable dimension must match output '
                f'dimension; got input shape {input_shape} '
                f'and output dimension {self.observation_dim}'
            )

        return num_lags

    @typing.overload
    def conditional(
        self: 'AREmissions[FullLinearGaussian]',
        predictors: jax.Array,
        inputs: jax.Array,
    ) -> FullGaussian: ...

    @typing.overload
    def conditional(
        self: 'AREmissions[DiagonalLinearGaussian]',
        predictors: jax.Array,
        inputs: jax.Array,
    ) -> DiagonalGaussian: ...

    @typing.overload
    def conditional(
        self: 'AREmissions[LinearGaussian]',
        predictors: jax.Array,
        inputs: jax.Array,
    ) -> Gaussian: ...

    @typing.overload
    def conditional(
        self: 'AREmissions[LinearPoisson]',
        predictors: jax.Array,
        inputs: jax.Array,
    ) -> Poisson: ...

    @typing.overload
    def conditional(
        self: 'AREmissions[ConditionalDistT]',
        predictors: jax.Array,
        inputs: jax.Array,
    ) -> Gaussian | Poisson: ...

    def conditional(
        self,
        predictors: jax.Array,  # (*B, T-L, L, D_y)
        inputs: jax.Array,  # (*B, T-L, D_u)
    ) -> Gaussian | Poisson:
        """Conditional distribution for each modeled time point and state."""
        values = self._state_predictors(predictors, inputs)  # (*B, K, T-L, P)
        conditional = self.dist.joint().conditional(values)

        return conditional.move_axis(len(self.batch_shape), -1)  # (*B, T-L, K)

    def conditional_mean(
        self,
        predictors: jax.Array,  # (*B, T-L, L, D_y)
        inputs: jax.Array,  # (*B, T-L, D_u)
    ) -> jax.Array:  # (*B, T-L, K, D_y)
        """Conditional mean for each modeled time point and state.

        Unlike `conditional(...).mean`, this never builds per-step covariances.
        """
        values = self._state_predictors(predictors, inputs)  # (*B, K, T-L, P)
        means = self.dist.joint().conditional_mean(values)

        return jnp.moveaxis(means, len(self.batch_shape), -2)

    def log_likelihoods(
        self,
        data: ARWeightedObservations,
        inputs: jax.Array,  # (*B, T-L, D_u)
    ) -> jax.Array:
        """Evaluate complete-window AR likelihoods for every state."""
        observations = data.observations
        state_axis = len(self.batch_shape)

        predictors = self._state_predictors(data.safe_predictors(), inputs)
        values = batch.broadcast_array(
            observations.safe_values(),
            (self.num_states,),
            axis=state_axis,
        )  # (*B, K, T-L, D_y)

        log_probs = self.dist.joint().log_prob(predictors, values)  # (*B, K, T-L)

        return observations.safe_aligned(jnp.moveaxis(log_probs, state_axis, -1))

    def compute_potential(
        self,
        data: ARWeightedObservations,
        inputs: jax.Array,  # (*B, T-L, D_u)
    ) -> DiscretePotential:
        """Construct neutral factors where an AR row is not observable."""
        return DiscretePotential(
            log_values=self.log_likelihoods(data, inputs),
        )

    def fit_params(
        self,
        posterior: DiscreteMarginals,
        data: ARWeightedObservations,
        inputs: jax.Array,  # (*B, *R, T-L, D_u)
        ridge: float | None = None,
        covariance_floor=gaussian_fit.DEFAULT_COV_FLOOR,
    ) -> typing.Self:
        """Fit AR emissions on lagged predictors and selected inputs.

        Preserves the receiver model batch; further batch axes are pooled.
        """
        replicate_shape = batch.split_prefix(
            data.batch_shape,
            self.batch_shape,
            name='AR observation batch shape',
        )

        batch.require_same_shape(
            data.batch_shape,
            posterior.batch_shape,
        )

        if data.max_steps != posterior.max_steps:
            raise ValueError(
                'posterior and AR observations must have the same number of steps'
            )

        observations = data.observations
        predictors = self._joint_predictors(data.safe_predictors(), inputs)
        targets = observations.safe_values()
        weights = posterior.state_probs * observations.weights[..., None]

        sample_shape = (
            *replicate_shape,
            data.max_steps,
        )

        if 0 in sample_shape:
            return self

        predictors, targets, weights = batch.pool_samples(
            (
                predictors,
                targets,
                weights,
            ),
            self.batch_shape,
            sample_shape,
        )

        # (*B, S, K) -> (*B, K, S)
        weights = jnp.moveaxis(
            weights,
            -1,
            -2,
        )

        def fit_one(
            predictors_i,
            targets_i,
            weights_i,
            current_i,
        ):
            joint = _fit_ar_model(
                dist=current_i.joint(),
                inputs=predictors_i,
                outputs=targets_i,
                weights=weights_i,
                ridge=ridge,
                covariance_floor=covariance_floor,
            )

            return filter_valid_batches(
                covariate_from_joint(joint, self.selected_dim),
                current_i,
                weights_i,
                min_expected_count=1.0,
            )

        fitted = batch.vmap_batch(
            fit_one,
            predictors,
            targets,
            weights,
            self.dist,
            batch_shape=self.batch_shape,
        )

        return self._replace(
            dist=fitted,
        )

    def permute_states(
        self,
        permutation: jax.Array,
    ) -> typing.Self:
        """Relabel state-specific autoregressive emission parameters."""
        return self._replace(
            dist=self.dist.permute(permutation, axis=-1),
        )

    def sample_continuation(
        self,
        key: jax.Array,
        states: Sequences,
        initial_history: jax.Array,
        inputs: Sequences,
    ) -> Sequences:
        """
        Sample a continuation conditional on an explicit observation history.

        `initial_history` has shape $(*B,L,D_y)$ and is chronological, from
        oldest to most recent. `inputs` share the timeline of `states`. Only
        newly generated observations are returned.
        """
        batch.require_same_shape(self.batch_shape, states.batch_shape)

        if states.event_shape != ():
            raise ValueError('states must have scalar events')

        expected_history_shape = self.batch_shape + (
            self.num_lags,
            self.observation_dim,
        )

        if initial_history.shape != expected_history_shape:
            raise ValueError(
                'initial_history must have shape '
                f'{expected_history_shape}; '
                f'got {initial_history.shape}'
            )

        # Conditional predictors are ordered most recent to oldest.
        history = initial_history[..., ::-1, :]

        def step(carry, args):
            history, key = carry
            state, step_inputs = args

            key, key_observation = jax.random.split(key)

            selected = batch.take_along_last_batch(
                self.dist,
                self.dist.batch_shape,
                state,
            )
            predictors = self._joint_predictors(history, step_inputs)
            observation = selected.joint().sample(key_observation, predictors)

            history = jnp.concatenate(
                [
                    observation[..., None, :],
                    history[..., :-1, :],
                ],
                axis=-2,
            )

            return (history, key), observation

        _, observations = jax.lax.scan(
            step,
            (history, key),
            (
                states.time_major(),
                inputs.time_major(),
            ),
        )

        return Sequences.from_padded(jnp.moveaxis(observations, 0, -2), states.lengths)

    def sample(
        self,
        key: jax.Array,
        states: Sequences,
        inputs: Sequences,
    ) -> Sequences:
        """
        Sample observations autonomously from a zero prehistory.

        The zero history is a deterministic simulation boundary condition, not
        an assumption about the stationary distribution of the AR process.
        """
        initial_history = jnp.zeros(
            self.batch_shape
            + (
                self.num_lags,
                self.observation_dim,
            ),
            dtype=self.dist.dtype,
        )

        return self.sample_continuation(
            key,
            states,
            initial_history,
            inputs,
        )

    def _joint_predictors(
        self,
        predictors: jax.Array,  # (*B, *Q, L, D_y)
        inputs: jax.Array,  # (*B, *Q, D_u)
    ) -> jax.Array:  # (*B, *Q, L D_y + D_s)
        """Flattened lags followed by the selected inputs."""
        lags = predictors.reshape(*predictors.shape[:-2], -1)

        return jnp.concatenate([lags, self.selected_inputs(inputs)], axis=-1)

    def _state_predictors(
        self,
        predictors: jax.Array,  # (*B, T-L, L, D_y)
        inputs: jax.Array,  # (*B, T-L, D_u)
    ) -> jax.Array:  # (*B, K, T-L, L D_y + D_s)
        """Joint predictors replicated over states."""
        return batch.broadcast_array(
            self._joint_predictors(predictors, inputs),
            (self.num_states,),
            axis=len(self.batch_shape),
        )


ARWOCollection = tuple[ARWeightedObservations, ...]


class AREmissionsCollection(
    EmissionsCollection[
        AREmissions[ConditionalDistT],
        ARWeightedObservations,
        DiscreteMarginals,
    ],
    typing.Generic[ConditionalDistT],
):
    """Session-specific autoregressive emissions."""

    def fit_params(
        self,
        posterior: DiscreteMarginals,
        observations: ARWOCollection,
        inputs: Sequences,
    ) -> typing.Self:
        session_inputs = self._session_inputs(observations, inputs)

        return self._fit_params(
            posterior,
            observations,
            lambda emission, q, obs, i: emission.fit_params(q, obs, session_inputs[i]),
        )

    def compute_potential(
        self,
        observations: ARWOCollection,
        inputs: Sequences,
    ) -> DiscretePotential:
        session_inputs = self._session_inputs(observations, inputs)

        return self._compute_potential(
            observations,
            lambda emission, obs, i: emission.compute_potential(
                obs,
                session_inputs[i],
            ),
        )

    def log_likelihoods(
        self,
        observations: ARWOCollection,
        inputs: Sequences,
    ) -> jax.Array:
        session_inputs = self._session_inputs(observations, inputs)

        values = self._dispatch(
            observations,
            lambda emission, obs, i: emission.log_likelihoods(obs, session_inputs[i]),
        )

        return jnp.concatenate(
            values,
            axis=len(self.batch_shape),
        )

    def permute_states(
        self,
        permutation: jax.Array,
    ) -> typing.Self:
        return self.map(lambda emission: emission.permute_states(permutation))
