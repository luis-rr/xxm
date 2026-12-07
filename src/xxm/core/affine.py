"""Affine maps with vector outputs and possibly tensor-shaped inputs."""

import math
import typing

import jax
import jax.numpy as jnp

from xxm.core import batch


class Affine(typing.NamedTuple):
    r"""Linear-affine map.

    $$f(u) = Wu + b.$$

    `coefficients` stores $W$ and `bias` stores $b$. Inputs may be tensor-shaped,
    resolved as a tensor contraction and matrix-vector multiplication.
    Leading dimensions are batch dimensions, shared across all attributes.
    """

    coefficients: jax.Array  # (..., O, I1, I2, ...)
    bias: jax.Array  # (..., O)

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """Batch shape shared by coefficients and bias."""
        if self.bias.ndim < 1:
            raise ValueError('bias must have shape (..., O)')

        if self.coefficients.ndim <= self.bias.ndim:
            raise ValueError(
                'coefficients must have shape (..., O, I1, I2, ...) '
                'with at least one input dimension.'
                f' Got {self.coefficients.shape} and {self.bias.shape}'
            )

        if self.coefficients.shape[: self.bias.ndim] != self.bias.shape:
            raise ValueError(
                'coefficients and bias must have shapes '
                '(..., O, I1, I2, ...) and (..., O) '
                f'with matching batch and output dimensions. Got {self.coefficients.shape} and {self.bias.shape}'
            )

        return self.bias.shape[:-1]

    def move_axis(self, source: int, destination: int) -> typing.Self:
        """Move one batch axis to another position."""
        return batch.move_axis(self, source, destination)

    @property
    def input_shape(self) -> tuple[int, ...]:  # (I1, I2, ...)
        """Shape of input to the affine map."""
        _ = self.batch_shape
        return self.coefficients.shape[self.bias.ndim :]

    @property
    def input_ndim(self) -> int:
        """Number of input dimensions."""
        return len(self.input_shape)

    @property
    def input_size(self) -> int:
        """Total size of input, product of input_shape."""
        return math.prod(self.input_shape)

    def squeeze_input(self) -> typing.Self:
        """Remove singleton dimensions from input shape."""
        input_shape = tuple(size for size in self.input_shape if size != 1)

        if not input_shape:
            input_shape = (1,)

        return self.reshape_input(input_shape)

    @property
    def output_dim(self) -> int:
        """Output dimension."""
        return self.bias.shape[-1]

    @property
    def dtype(self) -> jnp.dtype:
        """Data type of the affine map."""
        return jnp.result_type(self.coefficients, self.bias)

    @property
    def coefficients_flat(self) -> jax.Array:
        """Coefficients with all input dimensions flattened to a single axis."""
        return self.coefficients.reshape(
            self.batch_shape + (self.output_dim, self.input_size)
        )

    def flatten_input(self, values: jax.Array) -> jax.Array:
        """Flatten input dimensions of values from structured to single axis."""
        if values.shape[-self.input_ndim :] != self.input_shape:
            raise ValueError(
                f'expected trailing input shape {self.input_shape}, got {values.shape}'
            )

        return values.reshape(values.shape[: -self.input_ndim] + (self.input_size,))

    def unflatten_input(self, values: jax.Array) -> jax.Array:
        """Restore flattened input dimension to this affine's input shape."""
        if values.shape[-1] != self.input_size:
            raise ValueError(
                f'expected trailing input size {self.input_size}, '
                f'got {values.shape[-1]}'
            )

        return values.reshape(values.shape[:-1] + self.input_shape)

    def reshape_input(self, input_shape: tuple[int, ...]) -> typing.Self:
        """Return affine map with input shape reshaped, preserving input size."""
        if not input_shape:
            raise ValueError('input_shape must contain at least one dimension')

        if math.prod(input_shape) != self.input_size:
            raise ValueError(
                f'input shape {input_shape} has size {math.prod(input_shape)}, '
                f'expected {self.input_size}'
            )

        return self._replace(
            coefficients=self.coefficients.reshape(
                self.batch_shape
                + (
                    self.output_dim,
                    *input_shape,
                )
            )
        )

    def split_input(self, size: int) -> tuple[typing.Self, jax.Array]:
        """Split off the last `size` flattened inputs.

        Returns the map on the leading inputs, which keeps the bias, and the
        coefficients `(*B, O, size)` of the trailing inputs.
        """
        coefficients = self.coefficients_flat
        split = self.input_size - size
        return (
            self._replace(coefficients=coefficients[..., :split]),
            coefficients[..., split:],
        )

    def norm(self) -> jax.Array:
        """Frobenius norm of coefficients and bias for each output dimension."""
        return jnp.sqrt(jnp.sum(self.coefficients_flat**2, axis=-1) + self.bias**2)

    def shift_output(self, offset: jax.Array) -> typing.Self:
        r"""Add `offset`, aligned with the bias, to the output: $g(u) = f(u) + \text{offset}$."""
        return self._replace(bias=self.bias + offset)

    def shift_input(self, center: jax.Array) -> typing.Self:
        r"""
        Translate the input origin so the shifted map $g$ satisfies
        $g(u-\text{center}) = f(u)$.

        `center` is global with `input_shape` or fully batch-aligned with
        `(*batch_shape, *input_shape)`.
        """
        if center.shape not in (self.input_shape, self.batch_shape + self.input_shape):
            raise ValueError(
                f'center must have shape {self.input_shape} or '
                f'{self.batch_shape + self.input_shape}, got {center.shape}'
            )

        shift = jnp.einsum(
            '...oi,...i->...o',
            self.coefficients_flat,
            self.flatten_input(center),
        )

        return self.shift_output(shift)

    def apply(self, values: jax.Array) -> jax.Array:
        """Evaluate inputs shaped `(*batch_shape, *query_shape, *input_shape)`."""
        values = self.flatten_input(values)
        bias = batch.align_array(self.bias, self.batch_shape, values.shape[:-1])
        return (
            batch.multiply_matvec(self.coefficients_flat, values, self.batch_shape)
            + bias
        )

    def astype(self, dtype: jax.typing.DTypeLike) -> typing.Self:
        """Convert to a different data type."""
        return self._replace(
            coefficients=self.coefficients.astype(dtype),
            bias=self.bias.astype(dtype),
        )

    def select(self, index: batch.SelT) -> typing.Self:
        """Index only batch dimensions, retaining this object type."""
        return batch.select(self, index)

    def compose(
        self,
        inner: typing.Self,
    ) -> typing.Self:
        r"""Compose affine maps, returning $f_\text{outer} \circ f_\text{inner}$."""
        if self.input_shape != (inner.output_dim,):
            raise ValueError(
                'affine composition requires the outer input shape '
                f'{self.input_shape} to match the inner output dimension '
                f'({inner.output_dim},)'
            )

        batch.require_same_shape(self.batch_shape, inner.batch_shape)

        coefficients = jnp.einsum(
            '...oi,...ij->...oj',
            self.coefficients_flat,
            inner.coefficients_flat,
        )

        bias = (
            jnp.einsum(
                '...oi,...i->...o',
                self.coefficients_flat,
                inner.bias,
            )
            + self.bias
        )

        batch_shape = self.batch_shape

        return self.__class__(
            coefficients=coefficients.reshape(
                batch_shape
                + (
                    self.output_dim,
                    *inner.input_shape,
                )
            ),
            bias=bias,
        )

    def inverse(self) -> typing.Self:
        """Compute the inverse of this square vector-to-vector affine map."""
        if self.input_shape != (self.output_dim,):
            raise ValueError(
                'affine inversion requires a square vector-to-vector map, '
                f'got {self.input_shape} -> ({self.output_dim},)'
            )

        coefficients = jnp.linalg.inv(
            self.coefficients_flat,
        )

        bias = -jnp.einsum(
            '...oi,...i->...o',
            coefficients,
            self.bias,
        )

        return self.__class__(
            coefficients=coefficients,
            bias=bias,
        )

    def pseudoinverse(self) -> typing.Self:
        """Compute the Moore-Penrose pseudoinverse affine map (vector inputs only)."""
        if self.input_ndim != 1:
            raise ValueError(
                'affine pseudoinverse requires vector-shaped input; '
                f'got {self.input_shape}'
            )

        coefficients = jnp.linalg.pinv(self.coefficients)

        bias = -jnp.einsum(
            '...io,...o->...i',
            coefficients,
            self.bias,
        )

        return self.__class__(
            coefficients=coefficients,
            bias=bias,
        )

    def broadcast(self, shape, axis: int = 0) -> typing.Self:
        """Insert replicated batch dimensions at `axis`."""
        return batch.broadcast(self, shape, axis=axis)

    def squeeze(self, axis=None) -> typing.Self:
        """Remove singleton batch dimensions."""
        return batch.squeeze(self, axis=axis)

    def permute(self, permutation, axis: int = 0) -> typing.Self:
        """Reorder entries along a batch axis."""
        return batch.permute(self, permutation, axis=axis)

    @classmethod
    def build_reorientation(
        cls,
        signs: jax.Array,
        dtype: jax.typing.DTypeLike,
    ) -> typing.Self:
        signs = jnp.asarray(signs, dtype=dtype)
        variable_dim = signs.shape[-1]

        coefficients = jnp.eye(variable_dim, dtype=dtype) * signs[..., None, :]

        return cls(
            coefficients=coefficients,
            bias=jnp.zeros_like(signs),
        )

    @classmethod
    def build_permutation(
        cls,
        permutation: jax.Array,
        dtype: jax.typing.DTypeLike,
    ) -> typing.Self:
        permutation = jnp.asarray(permutation)
        variable_dim = permutation.shape[-1]

        return cls(
            coefficients=jax.nn.one_hot(
                permutation,
                variable_dim,
                dtype=dtype,
            ),
            bias=jnp.zeros(permutation.shape, dtype=dtype),
        )

    @classmethod
    def build_shift(
        cls,
        offset: jax.Array,
        dtype: jax.typing.DTypeLike,
    ) -> typing.Self:
        offset = jnp.asarray(offset, dtype=dtype)
        variable_dim = offset.shape[-1]

        coefficients = jnp.broadcast_to(
            jnp.eye(variable_dim, dtype=dtype),
            offset.shape[:-1] + (variable_dim, variable_dim),
        )

        return cls(
            coefficients=coefficients,
            bias=-offset,
        )
