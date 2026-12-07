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

    The linear predictor of `linear`, $Wx + b$, gains a term $Du$ for known
    covariates $u$: for a Gaussian,
    $y \mid x, u \sim \mathcal{N}(Wx + Du + b, \Sigma)$; for a Poisson, the
    log rates are $Wx + Du + b$. `coefficients` holds $D$; zero-width $D$
    means no covariates. Leading dimensions are batch
    dimensions, shared across all attributes.
    """

    linear: LinearT
    coefficients: jax.Array  # (..., O, I_u)

    @classmethod
    def from_joint(
        cls, joint: LinearT, covariate_dim: int
    ) -> 'CovariateLinear[LinearT]':
        """Split a conditional on `[x, u]`, with covariates in the trailing entries."""
        affine, coefficients = joint.affine.split_input(covariate_dim)

        return cls(joint._replace(affine=affine), coefficients)

    def joint(self) -> LinearT:
        """Conditional on the joint vector `[x, u]`; inverse of `from_joint`.

        Evaluating it on joint values avoids per-query copies of the coefficients.
        """
        affine = self.linear.affine
        coefficients = jnp.concatenate(
            [
                affine.coefficients_flat,
                self.coefficients,
            ],
            axis=-1,
        )

        return self.linear._replace(affine=affine._replace(coefficients=coefficients))

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """Batch shape."""
        return self.linear.batch_shape

    @property
    def covariate_dim(self) -> int:
        """Dimension of the covariates $u$."""
        return self.coefficients.shape[-1]

    @property
    def output_dim(self) -> int:
        """Output dimension."""
        return self.linear.output_dim

    @property
    def dtype(self) -> jnp.dtype:
        """Data type."""
        return jnp.result_type(self.linear.dtype, self.coefficients.dtype)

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
        covariates: jax.Array,  # (*B, *Q, I_u)
    ) -> LinearT:  # (*B, *Q)
        """Condition on covariates, leaving the conditioning variable free.

        Query axes of `covariates` become batch axes of the returned conditional.
        """
        query_shape = batch.split_prefix(
            covariates.shape[:-1],
            self.batch_shape,
            name='covariate batch shape',
        )
        linear = self.linear.broadcast(
            query_shape,
            axis=len(self.batch_shape),
        )

        offset = batch.multiply_matvec(
            self.coefficients,
            covariates,
            self.batch_shape,
        )

        return linear._replace(affine=linear.affine.shift_output(offset))

    def compose_input(self, affine: Affine) -> typing.Self:
        """Precompose the conditioning variable; covariates are unchanged."""
        return self._replace(linear=self.linear.compose_input(affine))

    def compose_output(
        self: 'CovariateLinear[FullLinearGaussian]',
        affine: Affine,
    ) -> 'CovariateLinear[FullLinearGaussian]':
        """Postcompose the output with $z=W'v+b'$."""
        return CovariateLinear(
            self.linear.compose_output(affine),
            affine.coefficients_flat @ self.coefficients,
        )


class CovariateCategorical(typing.NamedTuple):
    r"""Categorical distribution with covariates.

    $$p(z=k \mid u) = \operatorname{softmax}_k(\log \pi_k + d_k \cdot u).$$

    `dist` holds the baseline probabilities $\pi$, reached at $u = 0$, and
    `coefficients` holds one row $d_k$ per category. Zero-width coefficients
    mean no covariates. Leading dimensions are batch dimensions,
    shared across all attributes.
    """

    dist: Categorical
    coefficients: jax.Array  # (..., K, I_u)

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """Batch shape."""
        return self.dist.batch_shape

    @property
    def num_categories(self) -> int:
        """Number of categories."""
        return self.dist.num_categories

    @property
    def covariate_dim(self) -> int:
        """Dimension of the covariates $u$."""
        return self.coefficients.shape[-1]

    @property
    def probs(self) -> jax.Array:  # (..., K)
        r"""Baseline probabilities $\pi$."""
        return self.dist.probs

    @property
    def dtype(self) -> jnp.dtype:
        """Data type."""
        return jnp.result_type(self.dist.probs, self.coefficients)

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
            self.coefficients[..., permutation, :],
        )

    def conditional(
        self,
        covariates: jax.Array,  # (*B, *Q, I_u)
    ) -> Categorical:  # (*B, *Q)
        """Condition on covariates.

        Query axes of `covariates` become batch axes of the returned distribution.
        """
        probs = batch.align_array(
            self.dist.probs,
            self.batch_shape,
            covariates.shape[:-1],
        )
        offsets = batch.multiply_matvec(
            self.coefficients,
            covariates,
            self.batch_shape,
        )

        return Categorical(jax.nn.softmax(jnp.log(probs) + offsets, axis=-1))
