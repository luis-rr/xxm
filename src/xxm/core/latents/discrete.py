"""Discrete model components: initial distribution and transition probabilities."""

import typing

import jax
import jax.numpy as jnp

from xxm.core import batch
from xxm.core.data import Sequences
from xxm.core.dists.discrete import (
    Categorical,
    ControlledCategorical,
    DiscreteMarginals,
)
from xxm.core.optim import categorical as categorical_fit
from xxm.core.optim.batch import filter_valid_batches
from xxm.core.optim.newton import DEFAULT_OPTIM_PARAMS, OptimParams
from xxm.core.potentials.discrete import DiscreteChainPotentials


class CategoricalInitial(typing.NamedTuple):
    r"""Initial distribution $p(z_0)$ for discrete latent state."""

    dist: Categorical  # structural batch *B

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.dist.batch_shape

    def select(self, index: batch.SelT) -> typing.Self:
        return batch.select(self, index)

    def broadcast(self, shape, axis: int = 0) -> typing.Self:
        return batch.broadcast(self, shape, axis=axis)

    def squeeze(self, axis=None) -> typing.Self:
        return batch.squeeze(self, axis=axis)

    def permute(self, permutation, axis: int = 0) -> typing.Self:
        return batch.permute(self, permutation, axis=axis)

    def move_axis(self, source: int, destination: int) -> typing.Self:
        return batch.move_axis(self, source, destination)

    @property
    def num_states(self) -> int:
        """Number of discrete states $K$."""
        return self.dist.num_categories

    def sample(self, key: jax.Array) -> jax.Array:
        """Sample initial discrete state."""
        return self.dist.sample(key)

    def permute_states(self, permutation: jax.Array) -> 'CategoricalInitial':
        """Relabel states by permutation."""
        return self._replace(
            dist=self.dist.permute_categories(permutation),
        )

    def fit_params(
        self,
        posterior: DiscreteMarginals,
        pseudocount=categorical_fit.DEFAULT_PSEUDOCOUNT,
    ) -> typing.Self:
        r"""Fit initial distribution from posterior marginals $\gamma_0(k)$."""

        if posterior.num_states != self.num_states:
            raise ValueError('posterior and initial distribution must share states')

        replicate_shape = batch.split_prefix(
            posterior.batch_shape, self.batch_shape, name='posterior batch shape'
        )

        starts = batch.pool_samples(
            jnp.where(
                posterior.lengths.values[..., None] > 0,
                posterior.state_probs[..., 0, :],
                0,
            ),
            self.batch_shape,
            replicate_shape,
        )
        counts = jnp.sum(starts, axis=-2)
        fitted = categorical_fit.from_counts(counts, pseudocount=pseudocount)

        return self._replace(dist=filter_valid_batches(fitted, self.dist, counts))

    def compute_potential(self) -> jax.Array:
        """Initial-state probabilities as a discrete potential."""
        return self.dist.probs


class CategoricalTransitions(typing.NamedTuple):
    r"""Transition probabilities for discrete latent states.

    $$p(z_t=j \mid z_{t-1}=i, u_t)
    = \operatorname{softmax}_j\big(\log P_{ij} + w_{ij} \cdot G u_t\big).$$

    `dist` holds one categorical row per previous state $i$: baseline
    probabilities $P_{i\cdot}$, reached when the selected inputs are zero, and
    input coefficients $w_{i\cdot}$. The fixed selector $G$ (`input_selector`)
    maps raw inputs $u_t$ to the selected inputs $G u_t$. A selector with zero
    rows gives stationary transitions. Inputs at time $t$ drive the transition
    into $z_t$.
    """

    dist: ControlledCategorical  # batch (*B, K); K is the previous state axis
    # The selector stays on the component so that it consumes raw inputs: data
    # stays model-agnostic and every entry point works on `Dataset.inputs`.
    # Selecting costs O(T D_u D_s) per use, negligible next to inference.
    input_selector: jax.Array  # (*B, D_s, D_u)

    @classmethod
    def from_components(
        cls,
        *,
        probs: jax.Array,  # (*B, K, K)
        input_coefficients: jax.Array,  # (*B, K, K, D_s)
        input_selector: jax.Array,  # (*B, D_s, D_u)
    ) -> typing.Self:
        """Construct transitions from probabilities and selected-input coefficients."""
        return cls(
            dist=ControlledCategorical(
                Categorical(jnp.asarray(probs)), jnp.asarray(input_coefficients)
            ),
            input_selector=jnp.asarray(input_selector),
        )

    @property
    def batch_shape(self) -> tuple[int, ...]:
        assert self.dist.batch_shape
        return self.dist.batch_shape[:-1]

    def select(self, index: batch.SelT) -> typing.Self:
        return batch.select(self, index)

    def broadcast(self, shape, axis: int = 0) -> typing.Self:
        return batch.broadcast(self, shape, axis=axis)

    def squeeze(self, axis=None) -> typing.Self:
        return batch.squeeze(self, axis=axis)

    def permute(self, permutation, axis: int = 0) -> typing.Self:
        return batch.permute(self, permutation, axis=axis)

    def move_axis(self, source: int, destination: int) -> typing.Self:
        return batch.move_axis(self, source, destination)

    @property
    def num_states(self) -> int:
        """Number of discrete states $K$."""
        assert self.dist.batch_shape
        assert self.dist.batch_shape[-1] == self.dist.num_categories
        return self.dist.num_categories

    @property
    def input_dim(self) -> int:
        """Dimension $D_u$ of the raw known inputs."""
        return self.input_selector.shape[-1]

    @property
    def selected_dim(self) -> int:
        """Dimension $D_s$ of the selected inputs $G u$."""
        return self.input_selector.shape[-2]

    def selected_inputs(self, inputs: jax.Array) -> jax.Array:
        """Map raw inputs `(*B, *Q, D_u)` to selected inputs `(*B, *Q, D_s)`."""
        return batch.multiply_matvec(self.input_selector, inputs, self.batch_shape)

    def transition_probs(self, inputs: jax.Array) -> jax.Array:
        """Transition matrices `(*B, *Q, K, K)` for raw inputs `(*B, *Q, D_u)`."""
        return self._next_state_rows(inputs).probs

    def conditional(self, previous: jax.Array, inputs: jax.Array) -> Categorical:
        r"""Next-state distribution $p(z_t \mid z_{t-1}, u_t)$.

        `previous` has shape `(*B, *Q)` and `inputs` `(*B, *Q, D_u)`; query axes
        become batch axes of the result.
        """
        rows = self._next_state_rows(inputs)

        return batch.take_along_last_batch(rows, rows.batch_shape, previous)

    def _next_state_rows(self, inputs: jax.Array) -> Categorical:
        """Next-state distributions, batch `(*B, *Q, K)` with previous states last."""
        state_inputs = batch.broadcast_array(
            self.selected_inputs(inputs),
            (self.num_states,),
            axis=len(self.batch_shape),
        )
        rows = self.dist.conditional(state_inputs)  # batch (*B, K, *Q)

        return rows.move_axis(len(self.batch_shape), -1)

    def sample_next(
        self,
        key: jax.Array,
        previous: jax.Array,
        inputs: jax.Array,
    ) -> jax.Array:
        """Sample next state conditional on previous state and inputs."""
        return self.conditional(previous, inputs).sample(key)

    def sample(
        self,
        key: jax.Array,
        initial_state: jax.Array,
        inputs: Sequences,
    ) -> Sequences:
        """Sample one dense state trajectory; boundary input zero is unused."""
        if inputs.max_steps < 1:
            raise ValueError('inputs must have at least one time step')
        batch.require_same_shape(self.batch_shape, inputs.batch_shape)

        if initial_state.shape != self.batch_shape:
            raise ValueError(
                f'initial_state must have shape {self.batch_shape}; '
                f'got {initial_state.shape}'
            )

        def step(carry, step_inputs):
            state, key = carry

            key, sample_key = jax.random.split(key)
            state = self.sample_next(sample_key, state, step_inputs)

            return (state, key), state

        _, subsequent_states = jax.lax.scan(
            step,
            (initial_state, key),
            inputs.select_time(start=1).time_major(),
        )

        subsequent_states = jnp.moveaxis(
            subsequent_states,
            0,
            -1,
        )

        values = jnp.concatenate(
            [
                initial_state[..., None],
                subsequent_states,
            ],
            axis=-1,
        )
        return Sequences.from_padded(values, inputs.lengths)

    def permute_states(self, permutation: jax.Array) -> 'CategoricalTransitions':
        """Relabel states by permutation."""
        return self._replace(
            dist=self.dist.permute(permutation, axis=-1).permute_categories(permutation)
        )

    def fit_params(
        self,
        posterior: DiscreteMarginals,
        inputs: Sequences,
        pseudocount=categorical_fit.DEFAULT_PSEUDOCOUNT,
        ridge=categorical_fit.DEFAULT_RIDGE,
        optim_params: OptimParams = DEFAULT_OPTIM_PARAMS,
    ) -> typing.Self:
        r"""Fit transitions from posterior pair marginals $\xi_t(i,j)$.

        Without selected inputs, transition probabilities have the closed-form
        pseudocount estimate. With selected inputs, baseline logits and one
        coefficient row $w_j$ per next state, shared by all previous states,
        are fitted by Newton search with a relative `ridge`. Previous states
        without expected departures keep their current row.
        """
        # TODO: consider untying w_ij across previous states i (origin-destination
        # form), so inputs can act on specific i -> j transitions. The representation
        # already stores one row per previous state.

        if posterior.num_states != self.num_states:
            raise ValueError('posterior and transitions must share states')

        pairs = posterior.pair_probs
        expected_shape = (*posterior.batch_shape, posterior.max_steps - 1)

        if pairs.shape != (*expected_shape, self.num_states, self.num_states):
            raise ValueError('posterior pair probabilities must match time and states')

        transition_lengths = posterior.lengths.transitions()
        pairs = transition_lengths.clear(pairs)

        replicate_shape = batch.split_prefix(
            posterior.batch_shape,
            self.batch_shape,
            name='posterior batch shape',
        )
        sample_shape = (*replicate_shape, posterior.max_steps - 1)

        if self.selected_dim == 0:
            return self._fit_stationary(
                pairs,
                sample_shape,
                pseudocount=pseudocount,
            )

        else:
            # Selected inputs on the transition timeline, cleared beyond each sequence.
            transition_inputs = inputs.broadcast(self.batch_shape, axis=0).select_time(
                start=1
            )
            values = transition_lengths.clear(
                self.selected_inputs(transition_inputs.values)
            )

            return self._fit_input_driven(
                pairs,
                values,
                sample_shape,
                ridge=ridge,
                optim_params=optim_params,
            )

    def _fit_stationary(
        self,
        pairs: jax.Array,  # (*B, *R, T-1, K, K)
        sample_shape: tuple[int, ...],
        *,
        pseudocount: float,
    ) -> typing.Self:
        """Closed-form fit from pooled transition counts."""
        samples = batch.pool_samples(pairs, self.batch_shape, sample_shape)
        expected_transitions = samples.sum(axis=-3)  # (*B, K, K)

        fitted = categorical_fit.from_counts(
            expected_transitions,
            pseudocount=pseudocount,
        )
        fitted = filter_valid_batches(
            fitted,
            self.dist.dist,
            expected_transitions,
        )

        return self._replace(dist=self.dist._replace(dist=fitted))

    def _fit_input_driven(
        self,
        pairs: jax.Array,  # (*B, *R, T-1, K, K)
        values: jax.Array,  # (*B, *R, T-1, D_s)
        sample_shape: tuple[int, ...],
        *,
        ridge: float,
        optim_params: OptimParams,
    ) -> typing.Self:
        """Newton fit of baseline logits and shared input coefficients."""
        pairs, values = batch.pool_samples(
            (pairs, values),
            self.batch_shape,
            sample_shape,
        )
        expected_transitions = pairs.sum(axis=-3)  # (*B, K, K)

        # Warm start: current baseline logits and the mean row of input coefficients.
        probs = self.dist.probs
        logits = jnp.log(jnp.maximum(probs, jnp.finfo(probs.dtype).tiny))
        shared = jnp.mean(self.dist.input_coefficients, axis=-3)  # (*B, K, D_s)

        def fit_one(pairs_i, values_i, logits_i, shared_i):
            return categorical_fit.transitions_from_pairs(
                pairs_i,
                values_i,
                logits=logits_i,
                input_coefficients=shared_i,
                ridge=ridge,
                optim_params=optim_params,
            )

        logits, shared = batch.vmap_batch(
            fit_one,
            pairs,
            values,
            logits,
            shared,
            batch_shape=self.batch_shape,
        )

        # Write the shared coefficients into every previous-state row.
        fitted = ControlledCategorical(
            Categorical(jax.nn.softmax(logits, axis=-1)),
            jnp.broadcast_to(
                shared[..., None, :, :],
                self.dist.input_coefficients.shape,
            ),
        )
        fitted = filter_valid_batches(
            fitted,
            self.dist,
            expected_transitions,
        )

        return self._replace(dist=fitted)

    def compute_pair_potentials(self, inputs: Sequences) -> jax.Array:
        """Construct transition factors `(*B, *R, T-1, K, K)` from known inputs."""
        batch.split_prefix(
            inputs.batch_shape,
            self.batch_shape,
            name='inputs batch shape',
        )
        return self.transition_probs(inputs.select_time(start=1).values)


def compute_chain_potentials(
    initial: CategoricalInitial,
    transitions: CategoricalTransitions,
    inputs: Sequences,
) -> DiscreteChainPotentials:
    """Construct categorical initial and input-driven transition factors."""

    initial, inputs = batch.cartesian_broadcast(initial, inputs)

    return DiscreteChainPotentials(
        initial=initial.compute_potential(),
        pairs=transitions.compute_pair_potentials(inputs),
        lengths=inputs.lengths,
    )


# TODO: Consider a lightweight component combining `CategoricalInitial` and
# `CategoricalTransitions`, which this tuple return hints at, together with a
# continuous counterpart (initial state plus dynamics). Neither exists today;
# both would change model fields, inference, learning and parameter schemas.
def categorical_from_params(
    initial_probs: jax.Array,  # (K,)
    transition_probs: jax.Array,  # (K, K)
    *,
    transition_input_coefficients: jax.Array,  # (K, K, D_s)
    transition_input_selector: jax.Array,  # (D_s, D_u)
) -> tuple[CategoricalInitial, CategoricalTransitions]:
    """Construct the initial and transition components from stored parameters."""
    return (
        CategoricalInitial(dist=Categorical(probs=initial_probs)),
        CategoricalTransitions.from_components(
            probs=transition_probs,
            input_coefficients=transition_input_coefficients,
            input_selector=transition_input_selector,
        ),
    )
