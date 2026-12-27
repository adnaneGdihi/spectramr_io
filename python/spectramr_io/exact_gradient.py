"""Matrix products whose gradient is as exact as the product: a training calls ``backward`` outside of any
``dispatch.exact_products``, so with TF32 allowed a guard around the forward product alone is not enough."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

from spectramr_io.dispatch import exact_products

__all__ = ["exactly"]


def exactly(product: Callable[..., Any], *tensors: Any) -> Any:
    """``product(*tensors)`` under ``exact_products``, and its gradient too. ``product`` takes every tensor
    that may need one as an argument. The products of a second derivative run as the caller has them."""
    import torch

    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return _function().apply(product, *tensors)
    with exact_products(tensors[0]):
        return product(*tensors)


@cache
def _function() -> Any:
    import torch

    class Exactly(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, product: Callable[..., Any], *tensors: Any) -> Any:
            ctx.product = product
            ctx.save_for_backward(*tensors)
            with exact_products(tensors[0]):
                return product(*tensors)

        @staticmethod
        def backward(ctx: Any, above: Any) -> tuple[Any, ...]:
            again, tensors = torch.is_grad_enabled(), ctx.saved_tensors
            wanted = [t for t in tensors if t.requires_grad]
            with torch.enable_grad(), exact_products(above):
                out = ctx.product(*tensors)
                found = iter(torch.autograd.grad(out, wanted, above, create_graph=again))
            return None, *(next(found) if t.requires_grad else None for t in tensors)

    return Exactly
