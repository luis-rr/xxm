"""
Switching Linear Dynamical System: discrete and continuous latent states.
"""

import typing

import jax

from xxm.core import batch
from xxm.core.affine import Affine
from xxm.core.data import DatasetCollection, Sequences
from xxm.core.dists.discrete import DiscreteChainMarginals
from xxm.core.dists.gaussian import GaussianChainMarginals
from xxm.core.emissions.collection import ContinuousEmissionsCollection
from xxm.core.emissions.continuous import EmissionsT
from xxm.core.latents.discrete import CategoricalInitial, CategoricalTransitions
from xxm.core.latents.gaussian import StateConditionedGaussian
from xxm.core.latents.switching import GaussianLinearSwitchingDynamics
from xxm.core.lengths import Lengths


class Sample(typing.NamedTuple):
    states: Sequences
    latents: Sequences
    observations: Sequences


class Posterior(batch.Batched):
    r"""
    Structured mean-field posterior over discrete states $z$ and continuous latents $x$.

    The approximation factorizes as $q(z,x)=q(z)q(x)$; each factor retains
    its temporal chain structure. `discrete` and `continuous` store its marginals.
    """

    discrete: DiscreteChainMarginals  # T discrete states
    continuous: GaussianChainMarginals  # T continuous latents

    @property
    def lengths(self) -> Lengths:
        return self.continuous.lengths

    @property
    def max_steps(self) -> int:
        return self.continuous.max_steps

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.discrete.batch_shape

    def permute_states(self, permutation: jax.Array) -> typing.Self:
        r"""Relabel discrete states $z$ by permutation."""
        return self._replace(
            discrete=self.discrete.permute_states(permutation),
        )

    def align(self, alignment: Affine) -> typing.Self:
        r"""Transform continuous latents $x$ by an affine map."""
        return self._replace(
            continuous=self.continuous.affine(alignment),
        )

    def entropy(self) -> jax.Array:
        r"""Entropy $\mathbb{H}[q(z)] + \mathbb{H}[q(x)]$ per chain, shape `batch_shape`."""
        return self.discrete.entropy() + self.continuous.entropy()


class Model(batch.Batched, typing.Generic[EmissionsT]):
    r"""Switching linear dynamical system.

    Each continuous latent has an aligned discrete state. ``z[0]`` selects the
    state-dependent initial distribution of ``x[0]``. For ``t > 0``, ``z[t]``
    selects the dynamics that generate ``x[t]`` from ``x[t-1]``.

    Inputs at time t affect the transition into x[t]. Parameters are shared
    across independent sequences, including the learned boundary distributions.
    """

    state_initial: CategoricalInitial
    transitions: CategoricalTransitions
    latent_initial: StateConditionedGaussian
    dynamics: GaussianLinearSwitchingDynamics
    emissions: ContinuousEmissionsCollection[EmissionsT]

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.state_initial.batch_shape

    @property
    def num_states(self) -> int:
        """Number of discrete states $K$."""
        return self.dynamics.num_states

    def fit_params(
        self,
        posterior: Posterior,
        data: DatasetCollection,
    ) -> typing.Self:
        """Fit pooled latent parameters and session-specific emissions."""

        return self.__class__(
            state_initial=self.state_initial.fit_params(
                posterior.discrete,
            ),
            transitions=self.transitions.fit_params(
                posterior.discrete,
                data.pool_inputs(),
            ),
            latent_initial=self.latent_initial.fit_params(
                posterior.discrete,
                posterior.continuous,
            ),
            dynamics=self.dynamics.fit_params(
                posterior.discrete,
                posterior.continuous,
                inputs=data.pool_inputs(),
            ),
            emissions=self.emissions.fit_params(
                posterior.continuous,
                observations=data.weighted_observations(),
            ),
        )

    def sample(
        self,
        key: jax.Array,
        *,
        inputs: Sequences,
        session: int | None = None,
    ) -> Sample:
        """Sample aligned switching states, latents, and observations."""

        model, inputs = batch.cartesian_broadcast(self, inputs)

        (
            key_state_initial,
            key_states,
            key_latent_initial,
            key_latents,
            key_observations,
        ) = jax.random.split(key, 5)

        initial_state = model.state_initial.sample(key_state_initial)

        states = model.transitions.sample(key_states, initial_state, inputs)

        initial_latent = model.latent_initial.sample(
            key_latent_initial, states.values[..., 0]
        )

        latents = model.dynamics.sample(
            key_latents,
            initial_latent,
            states,
            inputs=inputs,
        )

        observations = model.emissions.get(session).sample(key_observations, latents)

        return Sample(
            states=states,
            latents=latents,
            observations=observations,
        )

    def permute_states(self, permutation: jax.Array) -> typing.Self:
        """
        Relabel all discrete-state-dependent parameters by permutation.
        """
        return self._replace(
            state_initial=self.state_initial.permute_states(permutation),
            transitions=self.transitions.permute_states(permutation),
            latent_initial=self.latent_initial.permute_states(permutation),
            dynamics=self.dynamics.permute_states(permutation),
        )

    def align(
        self,
        alignment: Affine,
    ) -> typing.Self:
        """Express continuous latent parameters in aligned coordinates."""
        latent_dim = self.dynamics.latent_dim

        batch.require_same_shape(
            alignment.batch_shape,
            self.batch_shape,
        )

        if alignment.input_shape != (latent_dim,) or alignment.output_dim != latent_dim:
            raise ValueError(
                'SLDS latent alignment requires an affine map '
                f'({latent_dim},) -> ({latent_dim},), '
                f'got {alignment.input_shape} -> '
                f'({alignment.output_dim},)'
            )

        return self._replace(
            latent_initial=self.latent_initial.align(alignment),
            dynamics=self.dynamics.align(alignment),
            emissions=self.emissions.compose_input(alignment),
        )
