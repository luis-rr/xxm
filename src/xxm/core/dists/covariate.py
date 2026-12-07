"""Distributions whose linear predictor includes known covariates."""

import typing

import jax
import jax.numpy as jnp

from xxm.core import batch
from xxm.core.affine import Affine
from xxm.core.dists.discrete import Categorical
from xxm.core.dists.gaussian import DiagonalLinearGaussian, FullLinearGaussian
from xxm.core.dists.poisson import LinearPoisson

LinearT = typing.TypeVar(
    'LinearT',
    bound=FullLinearGaussian | DiagonalLinearGaussian | LinearPoisson,
)


class CovariateLinear(typing.NamedTuple, typing.Generic[LinearT]):
    r"""Linear conditional distribution with covariates.

    The linear predictor of `linear`, $Wu + b$, gains a term $Dw$ in known
    covariates $w$: for a Gaussian, $v \mid u, w \sim \mathcal{N}(Wu + Dw + b, \Sigma)$;
    for a Poisson, the log rates are $Wu + Dw + b$. `input_coefficients` holds
    $D$; zero-width $D$ means no covariates. Leading dimensions are batch
    dimensions, shared across all attributes.
    """

    linear: LinearT
    input_coefficients: jax.Array  # (..., O, I_w)

    @classmethod
    def from_joint(cls, joint: LinearT, input_dim: int) -> 'CovariateLinear[LinearT]':
        """Split a conditional on the vector `[u, w]` whose last `input_dim` entries are `w`."""
        affine, input_coefficients = joint.affine.split_input(input_dim)

        return cls(joint._replace(affine=affine), input_coefficients)

    def joint(self) -> LinearT:
        """Conditional on the vector `[u, w]`, with `u` flattened; inverse of `from_joint`.

        Evaluating it on joint values avoids per-query copies of the coefficients.
        """
        affine = self.linear.affine
        coefficients = jnp.concatenate(
            [
                affine.coefficients_flat,
                self.input_coefficients,
            ],
            axis=-1,
        )

        return self.linear._replace(affine=affine._replace(coefficients=coefficients))

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """Batch shape."""
        return self.linear.batch_shape

    @property
    def input_dim(self) -> int:
        """Dimension of the covariates $w$."""
        return self.input_coefficients.shape[-1]

    @property
    def output_dim(self) -> int:
        """Output dimension."""
        return self.linear.output_dim

    @property
    def dtype(self) -> jnp.dtype:
        """Data type."""
        return jnp.result_type(self.linear.dtype, self.input_coefficients.dtype)

    @property
    def bias(self) -> jax.Array:  # (..., O)
        """Bias $b$."""
        return self.linear.affine.bias

    def select(self, index: batch.SelT) -> typing.Self:
        """Index only batch dimensions, retaining this object type."""
        return batch.select(self, index)

    def broadcast(self, shape, axis: int = 0) -> typing.Self:
        """Insert replicated batch dimensions at `axis`."""
        return batch.broadcast(self, shape, axis=axis)

    def squeeze(self, axis=None) -> typing.Self:
        """Remove singleton batch dimensions."""
        return batch.squeeze(self, axis=axis)

    def permute(self, permutation, axis: int = 0) -> typing.Self:
        """Reorder entries along a batch axis."""
        return batch.permute(self, permutation, axis=axis)

    def move_axis(self, source: int, destination: int) -> typing.Self:
        """Move one batch axis to another position."""
        return batch.move_axis(self, source, destination)

    def conditional(
        self,
        inputs: jax.Array,  # (*B, *Q, I_w)
    ) -> LinearT:  # (*B, *Q)
        """Condition on covariates, leaving $u$ free.

        Query axes of `inputs` become batch axes of the returned conditional.
        """
        query_shape = batch.split_prefix(
            inputs.shape[:-1],
            self.batch_shape,
            name='input batch shape',
        )
        linear = self.linear.broadcast(
            query_shape,
            axis=len(self.batch_shape),
        )

        offset = batch.multiply_matvec(
            self.input_coefficients,
            inputs,
            self.batch_shape,
        )

        return linear._replace(affine=linear.affine.shift_output(offset))

    def compose_input(self, affine: Affine) -> typing.Self:
        """Precompose $u$ with $u=W'u'+b'$; covariates are unchanged."""
        return self._replace(linear=self.linear.compose_input(affine))

    def compose_output(
        self: 'CovariateLinear[FullLinearGaussian]',
        affine: Affine,
    ) -> 'CovariateLinear[FullLinearGaussian]':
        """Postcompose the output with $z=W'v+b'$."""
        return CovariateLinear(
            self.linear.compose_output(affine),
            affine.coefficients_flat @ self.input_coefficients,
        )


class CovariateCategorical(typing.NamedTuple):
    r"""Categorical distribution with covariates.

    $$p(z=k \mid w) = \operatorname{softmax}_k(\log \pi_k + d_k \cdot w).$$

    `dist` holds the baseline probabilities $\pi$, reached at $w = 0$, and
    `input_coefficients` holds one row $d_k$ per category. Zero-width
    coefficients mean no known inputs. Leading dimensions are batch dimensions,
    shared across all attributes.
    """

    dist: Categorical
    input_coefficients: jax.Array  # (..., K, I_w)

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """Batch shape."""
        return self.dist.batch_shape

    @property
    def num_categories(self) -> int:
        """Number of categories."""
        return self.dist.num_categories

    @property
    def input_dim(self) -> int:
        """Dimension of the known inputs $w$."""
        return self.input_coefficients.shape[-1]

    @property
    def probs(self) -> jax.Array:  # (..., K)
        r"""Baseline probabilities $\pi$."""
        return self.dist.probs

    @property
    def dtype(self) -> jnp.dtype:
        """Data type."""
        return jnp.result_type(self.dist.probs, self.input_coefficients)

    def select(self, index: batch.SelT) -> typing.Self:
        """Index only batch dimensions, retaining this object type."""
        return batch.select(self, index)

    def broadcast(self, shape, axis: int = 0) -> typing.Self:
        """Insert replicated batch dimensions at `axis`."""
        return batch.broadcast(self, shape, axis=axis)

    def squeeze(self, axis=None) -> typing.Self:
        """Remove singleton batch dimensions."""
        return batch.squeeze(self, axis=axis)

    def permute(self, permutation, axis: int = 0) -> typing.Self:
        """Reorder entries along a batch axis."""
        return batch.permute(self, permutation, axis=axis)

    def move_axis(self, source: int, destination: int) -> typing.Self:
        """Move one batch axis to another position."""
        return batch.move_axis(self, source, destination)

    def permute_categories(self, permutation: jax.Array) -> typing.Self:
        """Relabel categories by permutation."""
        return type(self)(
            self.dist.permute_categories(permutation),
            self.input_coefficients[..., permutation, :],
        )

    def conditional(
        self,
        inputs: jax.Array,  # (*B, *Q, I_w)
    ) -> Categorical:  # (*B, *Q)
        """Condition on known inputs.

        Query axes of `inputs` become batch axes of the returned distribution.
        """
        probs = batch.align_array(self.dist.probs, self.batch_shape, inputs.shape[:-1])
        offsets = batch.multiply_matvec(
            self.input_coefficients,
            inputs,
            self.batch_shape,
        )

        return Categorical(jax.nn.softmax(jnp.log(probs) + offsets, axis=-1))
