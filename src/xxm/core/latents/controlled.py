"""Model components driven by known inputs through a fixed selector."""

import typing

import jax

from xxm.core import batch

DistT = typing.TypeVar('DistT', bound=batch.Batchable)


class Controlled(typing.NamedTuple, typing.Generic[DistT]):
    r"""Component whose distribution reads known inputs through a fixed selector.

    The selector $G$ (`input_selector`) maps raw inputs $u$ to the selected
    inputs $G u$, which `dist` takes as covariates. Only the covariate
    coefficients in `dist` are learned. A selector with zero rows ignores
    inputs. Components whose `dist` carries a state axis override
    `batch_shape` to drop it.
    """

    dist: DistT
    # The selector stays on the component so that it consumes raw inputs: data
    # stays model-agnostic and every entry point works on `Dataset.inputs`.
    # Selecting costs O(T D_u D_s) per use, negligible next to inference.
    input_selector: jax.Array  # (*B, D_s, D_u)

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
