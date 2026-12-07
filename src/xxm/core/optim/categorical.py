"""Categorical fitting utilities."""

import typing

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from xxm.core.dists.discrete import Categorical
from xxm.core.optim.newton import NewtonSearch, OptimParams

DEFAULT_PSEUDOCOUNT = 1e-8


def from_counts(
    counts: jax.Array,
    *,
    pseudocount: float,
) -> Categorical:
    """
    Fit a categorical distribution from counts with additive stabilization.

    `pseudocount` is added to every category before normalization. Positive
    pseudocounts keep fitted probabilities away from the boundary of the
    probability simplex, preventing accidental zero-locking.
    """
    dtype = jnp.result_type(
        counts,
        jnp.float32,
    )

    counts = counts.astype(dtype)

    return _from_counts(
        counts
        + jnp.asarray(
            pseudocount,
            dtype=dtype,
        )
    )


def _from_counts(
    counts: jax.Array,  # (..., K)
) -> Categorical:
    """Construct from category counts, handling zero-count cases with uniform."""
    total = counts.sum(axis=-1, keepdims=True)
    valid = total > 0

    # Handle zero counts with the uniform distribution.
    valid_total = jnp.where(valid, total, counts.shape[-1])
    valid_counts = jnp.where(valid, counts, 1)

    probs = valid_counts / valid_total

    return Categorical(probs=probs)


DEFAULT_RIDGE = 1e-6  # relative to the number of transitions


class _TransitionParams(typing.NamedTuple):
    """Transition logits $L$ and input coefficients $W$, shared by previous states."""

    logits: jax.Array  # (K, K)
    input_coefficients: jax.Array  # (K, D)

    def astype(self, dtype: jax.typing.DTypeLike) -> typing.Self:
        """Convert to a different data type."""
        return type(self)(
            self.logits.astype(dtype),
            self.input_coefficients.astype(dtype),
        )

    def take_step(self, direction: typing.Self, step_size: jax.Array) -> typing.Self:
        return type(self)(
            self.logits + step_size * direction.logits,
            self.input_coefficients + step_size * direction.input_coefficients,
        )

    def relative_change_from(self, other: typing.Self) -> jax.Array:
        distance = jnp.sqrt(
            jnp.sum((self.logits - other.logits) ** 2)
            + jnp.sum((self.input_coefficients - other.input_coefficients) ** 2)
        )
        scale = jnp.sqrt(
            jnp.sum(other.logits**2) + jnp.sum(other.input_coefficients**2)
        )

        return distance / (1.0 + scale)

    def where(self, mask: jax.Array, other: typing.Self) -> typing.Self:
        return type(self)(
            jnp.where(mask, self.logits, other.logits),
            jnp.where(mask, self.input_coefficients, other.input_coefficients),
        )


class _TransitionModel(typing.NamedTuple):
    r"""Penalized expected log-likelihood of input-driven transitions.

    Samples $s$ pool sequences and time steps, with pair probabilities
    $\xi_s(i,j)$ (`pairs`) and selected inputs $v_s$ (`inputs`). Transition
    probabilities are $p_{sij} = \operatorname{softmax}_j(L_{ij} + w_j \cdot v_s)$
    and the objective is

    $$\sum_s \sum_{ij} \xi_s(i,j) \log p_{sij}
    - \tfrac{1}{2}\lambda\big(\lVert L\rVert^2 + \lVert W\rVert^2\big).$$

    Its curvature (negative Hessian) is built from the departure-weighted
    covariances $C_{si} = n_{si}\big(\operatorname{diag}(p_{si}) - p_{si} p_{si}^\top\big)$,
    with $n_{si} = \sum_j \xi_s(i,j)$ departures from state $i$ in sample $s$.
    """

    pairs: jax.Array  # (S, K, K)
    inputs: jax.Array  # (S, D)
    ridge: jax.Array  # scalar lambda, already scaled by the number of transitions

    def log_probs(self, params: _TransitionParams) -> jax.Array:  # (S, K, K)
        r"""Log transition probabilities $\log p_{sij}$."""
        offsets = self.inputs @ params.input_coefficients.T  # (S, K): w_j . v_s

        return jax.nn.log_softmax(
            params.logits[None] + offsets[:, None, :],
            axis=-1,
        )

    def objective(self, params: _TransitionParams) -> jax.Array:
        """Penalized expected log transition probability."""
        log_likelihood = jnp.sum(self.pairs * self.log_probs(params))
        penalty = (
            0.5
            * self.ridge
            * (jnp.sum(params.logits**2) + jnp.sum(params.input_coefficients**2))
        )

        return log_likelihood - penalty

    def gradient(
        self,
        params: _TransitionParams,
        probs: jax.Array,  # (S, K, K)
    ) -> _TransitionParams:
        r"""Gradient of the objective.

        With residuals $r_{sij} = \xi_s(i,j) - n_{si} p_{sij}$:
        $\partial/\partial L_{ij} = \sum_s r_{sij} - \lambda L_{ij}$ and
        $\partial/\partial w_j = \sum_{s,i} r_{sij} v_s - \lambda w_j$.
        """
        residuals = self.pairs - self._departures()[..., None] * probs

        return _TransitionParams(
            jnp.sum(residuals, axis=0) - self.ridge * params.logits,
            jnp.einsum('sij,sa->ja', residuals, self.inputs)
            - self.ridge * params.input_coefficients,
        )

    def curvature(self, probs: jax.Array) -> jax.Array:  # (K² + K D, K² + K D)
        """Negative Hessian of the expected log-likelihood, without the ridge.

        Rows and columns follow the flattened `(L, W)` parameters.
        """
        weighted = self._departures()[..., None] * probs  # (S, K, K): n_si p_sij

        logits = self._logits_curvature(weighted, probs)
        cross = self._cross_curvature(weighted, probs)
        inputs = self._inputs_curvature(weighted, probs)

        return jnp.block(
            [
                [logits, cross],
                [cross.T, inputs],
            ]
        )

    def newton_direction(self, params: _TransitionParams) -> _TransitionParams:
        """Newton ascent direction: curvature, including the ridge, solved against the gradient."""
        probs = jnp.exp(self.log_probs(params))

        gradient, unravel = ravel_pytree(self.gradient(params, probs))
        curvature = self.curvature(probs) + self.ridge * jnp.eye(
            gradient.size,
            dtype=gradient.dtype,
        )

        return unravel(jnp.linalg.solve(curvature, gradient))

    def _departures(self) -> jax.Array:  # (S, K)
        r"""Expected departures $n_{si}$ from each state."""
        return jnp.sum(self.pairs, axis=-1)

    def _logits_curvature(
        self,
        weighted: jax.Array,  # (S, K, K)
        probs: jax.Array,  # (S, K, K)
    ) -> jax.Array:  # (K², K²)
        r"""$L$–$L$ block: $\delta_{il} \sum_s C_{si}[j, k]$; rows of $L$ do not interact."""
        num_states = probs.shape[-1]
        eye = jnp.eye(num_states, dtype=probs.dtype)

        row_blocks = jnp.einsum('ij,jk->ijk', jnp.sum(weighted, axis=0), eye)
        row_blocks = row_blocks - jnp.einsum('sij,sik->ijk', weighted, probs)

        blocks = jnp.einsum('ijk,il->ijlk', row_blocks, eye)

        return blocks.reshape(num_states**2, num_states**2)

    def _cross_curvature(
        self,
        weighted: jax.Array,  # (S, K, K)
        probs: jax.Array,  # (S, K, K)
    ) -> jax.Array:  # (K², K D)
        r"""$L$–$W$ block: $\partial^2 / \partial L_{ij} \partial w_{ka} = \sum_s C_{si}[j, k]\, v_{sa}$."""
        num_states = probs.shape[-1]
        input_dim = self.inputs.shape[-1]
        eye = jnp.eye(num_states, dtype=probs.dtype)

        weighted_inputs = jnp.einsum('sij,sa->sija', weighted, self.inputs)

        diagonal = jnp.einsum('ija,jk->ijka', jnp.sum(weighted_inputs, axis=0), eye)
        outer = jnp.einsum('sija,sik->ijka', weighted_inputs, probs)

        return (diagonal - outer).reshape(num_states**2, num_states * input_dim)

    def _inputs_curvature(
        self,
        weighted: jax.Array,  # (S, K, K)
        probs: jax.Array,  # (S, K, K)
    ) -> jax.Array:  # (K D, K D)
        r"""$W$–$W$ block: $\partial^2 / \partial w_{ja} \partial w_{kb} = \sum_{s,i} C_{si}[j, k]\, v_{sa} v_{sb}$."""
        num_states = probs.shape[-1]
        input_dim = self.inputs.shape[-1]
        eye = jnp.eye(num_states, dtype=probs.dtype)

        incoming = jnp.sum(weighted, axis=1)  # (S, K): sum over previous states
        pair_outer = jnp.einsum('sij,sik->sjk', weighted, probs)

        diagonal = jnp.einsum(
            'jab,jk->jakb',
            jnp.einsum('sj,sa,sb->jab', incoming, self.inputs, self.inputs),
            eye,
        )
        outer = jnp.einsum('sjk,sa,sb->jakb', pair_outer, self.inputs, self.inputs)

        size = num_states * input_dim

        return (diagonal - outer).reshape(size, size)


def transitions_from_pairs(
    pairs: jax.Array,  # (S, K, K)
    inputs: jax.Array,  # (S, D)
    *,
    logits: jax.Array,  # (K, K)
    input_coefficients: jax.Array,  # (K, D)
    ridge: float,
    optim_params: OptimParams,
) -> tuple[jax.Array, jax.Array]:  # (K, K), (K, D)
    r"""Fit input-driven transitions by damped Newton search.

    Maximizes the objective of `_TransitionModel` for pair marginals $\xi_s$
    (`pairs`) and selected inputs $v_s$, with ridge $\lambda$ = `ridge` times
    the number of transitions. The ridge removes the directions that leave
    every probability unchanged (a constant added to a row of $L$, or the same
    vector added to every $w_j$). `logits` and `input_coefficients` warm-start
    the search; the problem is concave.
    """
    dtype = jnp.result_type(pairs, inputs, jnp.float32)
    num_transitions = jnp.maximum(jnp.sum(pairs), 1.0)

    model = _TransitionModel(
        pairs=pairs.astype(dtype),
        inputs=inputs.astype(dtype),
        ridge=jnp.asarray(ridge * num_transitions, dtype=dtype),
    )
    warm_start = _TransitionParams(logits, input_coefficients)

    search = NewtonSearch[_TransitionParams](
        model=model,
        optim_params=optim_params,
    )
    final = search.optimize(warm_start.astype(dtype))

    # Return in the warm start's dtype, so model parameters keep theirs.
    fitted = final.params.astype(jnp.result_type(logits, input_coefficients))

    return fitted.logits, fitted.input_coefficients
