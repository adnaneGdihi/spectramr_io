"""One call's tensors in the core's layout: contiguous complex64 data over ``(items, frames)`` and
a full-plane float32 mask, each leading dim shared (1) or the data's."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import resolved

_log = logging.getLogger(__name__)


@dataclass
class Call:
    """The tensors of a solve and their shapes as ``_native`` reads them."""

    lead: tuple[int, ...]
    image: tuple[int, ...]
    #: The result's shape: ``image``, or kspace's for a method that returns coil data.
    output: tuple[int, ...]
    kspace: Any
    mask: Any = None
    weights: Any = None
    #: maps, x_init and x_ref, those given.
    others: dict[str, Any] = field(default_factory=dict)
    shapes: dict[str, Any] = field(default_factory=dict)
    #: The mask on the host, ``(planes, H, W)``, once ``quality`` has read it.
    host_mask: Any = None

    @classmethod
    def of(
        cls,
        meta: dict[str, Any],
        kspace: Any,
        mask: Any,
        maps: Any,
        weights: Any,
        x_init: Any,
        x_ref: Any,
        *,
        map_sets: bool,
    ) -> Call:
        """Shapes and checks the tensors; a tensor of the wrong dtype or shape raises."""
        import torch

        name = meta["name"]
        _complex(name, "kspace", kspace)
        if kspace.dim() < 3:
            raise ValueError(f"{name}: kspace must be (..., C, H, W), got {tuple(kspace.shape)}")
        lead, (c, h, w) = tuple(kspace.shape[:-3]), kspace.shape[-3:]
        # A coupled method solves its last leading dim (time, contrast) as one problem.
        frames = lead[-1] if meta["extra_axis"] == "coupled" and lead else 1
        dims = (math.prod(lead) // max(frames, 1), frames)
        sets, others, leads = 1, {}, {"maps": None, "mask": (1, 1)}
        if maps is not None:
            _complex(name, "maps", maps)
            sets = maps.shape[-4] if map_sets and maps.dim() > 3 else 1
            tail = (sets, c, h, w) if map_sets else (c, h, w)
            others["maps"], leads["maps"] = _shared(name, "maps", maps, lead, tail, dims)
        elif map_sets:
            raise ValueError(f"{name}: map_sets=True needs maps (..., S, C, H, W), got maps=None")
        image = (*lead, sets, h, w) if map_sets else (*lead, h, w)
        output = {"image": image}.get(meta["output_domain"], tuple(kspace.shape))
        call = cls(lead, image, output, resolved(kspace.contiguous()))
        for k, t in (("x_init", x_init), ("x_ref", x_ref)):
            if t is not None:
                _complex(name, k, t)
                if tuple(t.shape) != image:
                    raise ValueError(f"{name}: {k} must be {image}, got {tuple(t.shape)}")
                others[k] = resolved(t.contiguous())
        inputs = [k for k in ("x_init", "x_ref") if k in others]
        if weights is not None and mask is None:
            raise ValueError(f"{name}: weights weigh measured samples; give the mask as well")
        if mask is not None:
            planes = {"mask": mask} if weights is None else {"mask": mask, "weights": weights}
            for k, t in planes.items():
                if not isinstance(t, torch.Tensor) or t.is_complex():
                    raise TypeError(f"{name}: {k} must be a real or bool tensor")
                planes[k] = _plane(name, k, t, kspace)
            inputs += list(planes)
            full = torch.broadcast_tensors(*planes.values())
            for k, t in zip(planes, full, strict=True):
                t, leads["mask"] = _shared(name, k, t, lead, (h, w), dims)
                setattr(call, k, t.to(torch.float32).contiguous())
        call.others = others
        call.shapes = {"dims": [*dims, sets, c, h, w], "inputs": inputs, **leads}
        return call

    @property
    def items(self) -> tuple[int, ...]:
        """The leading dims that are separate problems."""
        return self.lead[:-1] if self.shapes["dims"][1] > 1 else self.lead

    def root(self) -> Any:
        """The mask times the square root of the weights: what multiplies the residual."""
        return self.mask if self.weights is None else self.mask * self.weights.sqrt()


def _complex(name: str, what: str, t: Any) -> None:
    import torch

    if not isinstance(t, torch.Tensor) or t.dtype != torch.complex64:
        got = t.dtype if isinstance(t, torch.Tensor) else type(t).__name__
        raise TypeError(f"{name}: {what} must be a complex64 tensor, got {got}")


def _plane(name: str, what: str, t: Any, kspace: Any) -> Any:
    """``t`` as ``(..., H, W)``: a coil dim of 1 is dropped, a line mask spread over its plane."""
    if t.dim() == kspace.dim():
        if t.shape[-3] != 1:
            raise ValueError(f"{name}: {what} is shared by the coils, got {tuple(t.shape)}")
        t = t.squeeze(-3)
    if t.dim() < 1 or t.dim() > kspace.dim() - 1:
        raise ValueError(f"{name}: {what} must broadcast to (..., H, W), got {tuple(t.shape)}")
    try:
        return t.expand(*t.shape[:-2], *kspace.shape[-2:])
    except RuntimeError:
        raise ValueError(
            f"{name}: {what} {tuple(t.shape)} does not broadcast to the plane "
            f"{tuple(kspace.shape[-2:])}"
        ) from None


def _shared(
    name: str,
    what: str,
    t: Any,
    lead: tuple[int, ...],
    tail: tuple[int, ...],
    dims: tuple[int, int],
) -> tuple[Any, tuple[int, int]]:
    """``t`` contiguous over ``(items, frames, *tail)`` and its ``(items, frames)``: a dim that is
    the same for all stays 1, so shared maps are held once."""
    at = t.dim() - len(tail)
    if at < 0 or tuple(t.shape[at:]) != tail or at > len(lead):
        raise ValueError(f"{name}: {what} must be (..., {tail}), got {tuple(t.shape)}")
    t = t.reshape(*(1,) * (len(lead) - at), *t.shape)
    own = t.shape[: len(lead)]
    if any(a not in (1, b) for a, b in zip(own, lead, strict=True)):
        raise ValueError(
            f"{name}: the leading dims of {what}, {tuple(own)}, must each be 1 or kspace's {lead}"
        )
    split = len(lead) - 1 if dims[1] > 1 else len(lead)
    parts = [math.prod(own[:split]), math.prod(own[split:])]
    # A partly shared group is spread; a wholly shared one is kept as 1.
    shape = [*(own[:split] if parts[0] == 1 else lead[:split]), *own[split:], *tail]
    out = resolved(t.expand(shape).contiguous())
    return out, (1 if parts[0] == 1 else dims[0], parts[1])


def quality(
    name: str, call: Call, params: dict[str, Any], strict: bool
) -> dict[str, dict[str, Any]]:
    """The measured quality requirements of ``name``, each logged when it is not met. The core
    refuses a mask that is not 0 and 1 here, so this runs for every method that has one."""
    if call.mask is None:
        return {}
    plane = call.mask.shape[-2:]
    mask, weights = (
        None if t is None else t.reshape(-1, *plane).cpu().numpy()
        for t in (call.mask, call.weights)
    )
    call.host_mask = mask
    out = {}
    found = _native.solver_quality(name, call.shapes, mask, weights, params, strict)
    for what, value, side, limit, ok in found:
        out[what] = {"value": value, "limit": (side, limit), "ok": ok}
        if not ok:
            _log.warning(
                "%s: %s measures %.3f and should be %s %.3f: expect a poor image",
                name,
                what,
                value,
                side,
                limit,
            )
    return out
