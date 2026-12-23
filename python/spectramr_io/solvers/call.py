"""One call's tensors in the core's layout: contiguous complex64 data over ``(items, frames)`` and
a full-plane float32 mask, each leading dim shared (1) or the data's."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import resolved

_log = logging.getLogger(__name__)


@dataclass
class Call:
    """The tensors of a solve and their shapes as ``_native`` reads them."""

    #: The leading dims that are separate problems.
    lead: tuple[int, ...]
    image: tuple[int, ...]
    #: k-space, or ``A^H y`` when ``adjoint``.
    data: Any
    mask: Any = None
    weights: Any = None
    #: maps, x_init and x_ref, those given.
    others: dict[str, Any] = field(default_factory=dict)
    #: The method's own arrays (``solver_meta(name)["arrays"]``).
    arrays: dict[str, Any] = field(default_factory=dict)
    map_sets: bool = False
    adjoint: bool = False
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
        arrays: Mapping[str, Any] | None = None,
        adjoint: Any = None,
        *,
        map_sets: bool,
        image_shape: tuple[int, int] | None = None,
    ) -> Call:
        """Shapes and checks the tensors; a tensor of the wrong dtype or shape raises."""
        import torch

        name = meta["name"]
        if (kspace is None) == (adjoint is None):
            raise ValueError(f"{name}: give either kspace or adjoint=, the image A^H y")
        if adjoint is not None:
            return cls._of_adjoint(
                meta, adjoint, mask, maps, weights, x_init, x_ref, arrays, map_sets
            )
        _complex(name, "kspace", kspace)
        if meta["input_domain"] == "image":  # a series of images (..., H, W): one coil
            kspace = kspace.unsqueeze(-3) if kspace.dim() > 1 else kspace
        # Data off the grid is (..., C, M); the image's (H, W) then comes from the maps or
        # image_shape.
        off = meta["trajectory"] == "non_cartesian"
        tail = 2 if off else 3
        if kspace.dim() < tail:
            want = "(..., C, M)" if off else "(..., C, H, W)"
            raise ValueError(f"{name}: kspace must be {want}, got {tuple(kspace.shape)}")
        lead = tuple(kspace.shape[:-tail])
        if off:
            c, m = kspace.shape[-2:]
            h, w = _image_shape(name, maps, x_init, x_ref, image_shape)
            if mask is not None:
                raise ValueError(f"{name}: samples off the grid take weights=, not mask=")
        else:
            c, h, w = kspace.shape[-3:]
            if image_shape is not None:
                raise ValueError(f"{name}: image_shape is for samples off the grid")
        # The last leading dims are the axes the method solves together.
        coupled = len(meta["coupled"])
        if len(lead) < coupled:
            raise ValueError(
                f"{name}: solves {meta['coupled']} together, the last leading dims of its data; "
                f"got the leading dims {lead}"
            )
        split = len(lead) - coupled
        dims = (math.prod(lead[:split]), math.prod(lead[split:]))
        sets, others, leads = 1, {}, {"maps": None, "mask": (1, 1)}
        if maps is not None:
            _complex(name, "maps", maps)
            sets = maps.shape[-4] if map_sets and maps.dim() > 3 else 1
            per = (sets, c, h, w) if map_sets else (c, h, w)
            others["maps"], leads["maps"] = _shared(name, "maps", maps, lead, per, split)
        elif map_sets:
            raise ValueError(f"{name}: map_sets=True needs maps (..., S, C, H, W), got maps=None")
        image = (*lead, sets, h, w) if map_sets else (*lead, h, w)
        call = cls(lead[:split], image, resolved(kspace.contiguous()), map_sets=map_sets)
        for k, t in (("x_init", x_init), ("x_ref", x_ref)):
            if t is not None:
                _complex(name, k, t)
                if tuple(t.shape) != image:
                    raise ValueError(f"{name}: {k} must be {image}, got {tuple(t.shape)}")
                others[k] = resolved(t.contiguous())
        inputs = [k for k in ("x_init", "x_ref") if k in others]
        if off and weights is not None:
            _real(name, "weights", weights)
            t, leads["mask"] = _shared(name, "weights", weights, lead, (m,), split)
            call.weights = t.to(torch.float32).contiguous()
            inputs.append("weights")
        elif weights is not None and mask is None:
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
                t, leads["mask"] = _shared(name, k, t, lead, (h, w), split)
                setattr(call, k, t.to(torch.float32).contiguous())
        call.others = others
        dims_of = {}
        for k, t in (arrays or {}).items():
            call.arrays[k], dims_of[k] = _own(meta, k, t, call.lead)
        call.shapes = {
            "dims": [*dims, sets, c, h, w],
            "inputs": inputs,
            "axes": list(lead[split:]),
            "arrays": list(dims_of.items()),
            **leads,
        }
        return call

    @classmethod
    def _of_adjoint(
        cls,
        meta: dict[str, Any],
        b: Any,
        mask: Any,
        maps: Any,
        weights: Any,
        x_init: Any,
        x_ref: Any,
        arrays: Mapping[str, Any] | None,
        map_sets: bool,
    ) -> Call:
        """The call of k-space with the coils of the maps, then its data replaced by ``b``."""
        name, plane = meta["name"], 3 if map_sets else 2
        _complex(name, "adjoint", b)
        if b.dim() < plane or meta["input_domain"] != "kspace":
            raise ValueError(
                f"{name}: adjoint must be the image {'(..., S, H, W)' if map_sets else '(..., H, W)'}"
                f" of a method that reconstructs k-space, got {tuple(b.shape)}"
            )
        coils = 1 if maps is None else maps.shape[-3]
        traj = (arrays or {}).get("trajectory")
        off = meta["trajectory"] == "non_cartesian" and traj is not None
        tail = (traj.shape[-1],) if off else b.shape[-2:]
        like = b.new_empty(()).expand(*b.shape[:-plane], coils, *tail)
        shape = b.shape[-2:] if off else None
        call = cls.of(
            meta,
            like,
            mask,
            maps,
            weights,
            x_init,
            x_ref,
            arrays,
            map_sets=map_sets,
            image_shape=shape,
        )
        if tuple(b.shape) != call.image:
            raise ValueError(f"{name}: adjoint must be {call.image}, got {tuple(b.shape)}")
        call.data, call.adjoint = resolved(b.contiguous()), True
        call.shapes["inputs"].append("adjoint")
        return call

    def outputs(self, name: str, params: dict[str, Any]) -> dict[str, tuple[tuple[int, ...], bool]]:
        """The shape of each output and whether it is delivered as float32. The combined image has
        a map-set dim only when the call gave its maps with one."""
        out = {}
        for what, real, dims in _native.solver_outputs(name, self.shapes, params):
            shape = (*self.lead, *dims)
            out[what] = (self.image if what == "image" and not self.map_sets else shape, real)
        return out

    def root(self) -> Any:
        """The mask times the square root of the weights: what multiplies the residual. Ones for a
        method that takes no mask."""
        if self.mask is None:
            if self.weights is not None:  # samples off the grid
                return self.weights.sqrt()
            samples = self.arrays.get("trajectory")
            plane = self.data.shape[-2:] if samples is None else (samples.shape[-1],)
            return self.data.real.new_ones((1, 1, *plane))
        return self.mask if self.weights is None else self.mask * self.weights.sqrt()


def _real(name: str, what: str, t: Any) -> None:
    import torch

    if not isinstance(t, torch.Tensor) or t.is_complex():
        raise TypeError(f"{name}: {what} must be a real or bool tensor")


def _image_shape(
    name: str, maps: Any, x_init: Any, x_ref: Any, given: tuple[int, int] | None
) -> tuple[int, int]:
    """``(H, W)`` of a call whose data does not carry it."""
    seen = {tuple(t.shape[-2:]) for t in (maps, x_init, x_ref) if t is not None}
    if given is not None:
        seen.add(tuple(given))
    if len(seen) != 1:
        raise ValueError(
            f"{name}: give one image shape (H, W), by the maps, x_init, x_ref or image_shape=; "
            f"got {sorted(seen)}"
        )
    return seen.pop()


def _complex(name: str, what: str, t: Any) -> None:
    import torch

    if not isinstance(t, torch.Tensor) or t.dtype != torch.complex64:
        got = t.dtype if isinstance(t, torch.Tensor) else type(t).__name__
        raise TypeError(f"{name}: {what} must be a complex64 tensor, got {got}")


def _own(meta: dict[str, Any], what: str, t: Any, lead: tuple[int, ...]) -> tuple[Any, list[int]]:
    """One of the method's own arrays, contiguous and finite, in its declared dtype, and its dims, a
    per-item one behind its items; the core refuses a name the method does not read and a wrong
    rank."""
    import torch

    spec = meta["arrays"].get(what, {})
    want = spec.get("dtype")
    if not isinstance(t, torch.Tensor) or (want and str(t.dtype) != f"torch.{want}"):
        got = t.dtype if isinstance(t, torch.Tensor) else type(t).__name__
        raise TypeError(f"{meta['name']}: {what} must be a {want or 'known'} tensor, got {got}")
    if not torch.isfinite(t).all():
        raise ValueError(f"{meta['name']}: {what} holds a NaN or an infinity")
    if not spec.get("per_item"):
        return resolved(t.contiguous()), list(t.shape)
    tail = tuple(t.shape[max(t.dim() - spec["rank"], 0) :])
    t, (items, _) = _shared(meta["name"], what, t, lead, tail, len(lead))
    return t, [items, *tail]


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
    split: int,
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
    # A partly shared group of dims is spread; a wholly shared one is kept as 1.
    groups = [(own[:split], lead[:split]), (own[split:], lead[split:])]
    shape = [n for a, b in groups for n in (a if math.prod(a) == 1 else b)]
    out = resolved(t.expand(*shape, *tail).contiguous())
    return out, (math.prod(shape[:split]), math.prod(shape[split:]))


#: Points kept along each line of a line mask for the checks that read the maps.
READOUT = 64


def _some(maps: Any, lines: int | None) -> Any:
    """``maps`` at about ``READOUT`` points along the lines counted on dim ``lines``, so a check
    costs little on a large batch and moves little off a CUDA device."""
    if lines is None:
        return maps[..., :1, :1].contiguous()  # no line mask: nothing reads the values
    along = -3 - lines
    step = -(-maps.shape[along] // READOUT)
    return (maps[..., ::step, :] if along == -2 else maps[..., ::step]).contiguous()


def quality(
    name: str, call: Call, params: dict[str, Any], strict: bool, reads_maps: bool
) -> dict[str, dict[str, Any]]:
    """The measured quality requirements of ``name``, each logged when it is not met; ``value`` and
    ``ok`` are None where one says nothing about the call (a g-factor without lines). The core
    refuses a mask that is not 0 and 1 here, so this runs for every method that has one."""
    off = _off_grid_quality(name, call, strict) if "trajectory" in call.arrays else {}
    mask, plane = call.mask, None if call.mask is None else call.mask.shape[-2:]
    if mask is None:
        if call.weights is None:
            return off
        # The core holds weights against the row as planes (1, M) of a mask of ones.
        plane = (1, call.weights.shape[-1])
        mask = call.weights.new_ones(call.weights.shape)
    mask, weights = (
        None if t is None else t.reshape(-1, *plane).cpu().numpy() for t in (mask, call.weights)
    )
    call.host_mask = mask
    maps = call.others.get("maps") if reads_maps else None
    if maps is not None:
        maps = _some(maps, _native.solver_mask_lines(mask)).cpu().numpy()
    out: dict[str, dict[str, Any]] = dict(off)
    found = _native.solver_quality(name, call.shapes, mask, weights, maps, params, strict)
    for what, value, side, limit, ok in found:
        if math.isnan(value):
            out[what] = {"value": None, "limit": (side, limit), "ok": None}
            continue
        out[what] = {"value": value, "limit": (side, limit), "ok": ok}
        if not ok:
            _warn(name, what, value, side, limit)
    return out


def _off_grid_quality(name: str, call: Call, strict: bool) -> dict[str, dict[str, Any]]:
    """Two requirements of samples off the grid, the worst item of each, in one device read:
    coils x samples with weight per pixel, and the largest |k_i|, at most 0.5 when a trajectory
    was given in cycles per voxel."""
    import torch

    k = call.arrays["trajectory"]
    coils, (h, w) = call.shapes["dims"][3], call.image[-2:]
    if call.weights is None:
        count = k.new_full((1,), k.shape[-1])
    else:
        count = (call.weights > 0).sum(-1).flatten().to(k.dtype)
    found = torch.stack([count.min(), k.abs().amax((-2, -1)).min()]).tolist()
    out: dict[str, dict[str, Any]] = {}
    for what, value, side, limit, ok in (
        ("samples_per_pixel", coils * found[0] / (h * w), ">=", 1.0, coils * found[0] >= h * w),
        ("extent_radians", found[1], ">", 0.5, found[1] > 0.5),
    ):
        out[what] = {"value": value, "limit": (side, limit), "ok": ok}
        if ok:
            continue
        if strict:
            raise ValueError(f"{name}: {what} measures {value:.3f} and should be {side} {limit}")
        _warn(name, what, value, side, limit)
    return out


def _warn(name: str, what: str, value: float, side: str, limit: float) -> None:
    text = "%s: %s measures %.3f and should be %s %.3f: expect a poor image"
    _log.warning(text, name, what, value, side, limit)


def resolved_windows(resolved: dict[str, Any], call: Call) -> dict[str, Any]:
    """``resolved`` with a kernel window left at None filled from the mask; a list where the planes
    of the mask take different windows."""
    names = ("window_h", "window_w")
    if all(resolved.get(k, 0) is not None for k in names):
        return resolved
    found = _native.kspace_window(call.host_mask, *(resolved[k] for k in names))
    each = [sorted({w[a] for w in found}) for a in (0, 1)]
    return resolved | {k: v[0] if len(v) == 1 else v for k, v in zip(names, each, strict=True)}


def measured_by_the_solve(
    name: str, measured: dict[str, dict[str, Any]], info: dict[str, Any], strict: bool
) -> None:
    """Fill the requirements that only the solve can measure, which report themselves under their
    own name among its per-item values; warns or raises as ``quality`` does."""
    for what, entry in measured.items():
        if entry["value"] is not None or what not in info:
            continue
        side, limit = entry["limit"]
        found = [v for v in info[what].reshape(-1).tolist() if not math.isnan(v)]
        if not found:
            continue
        value = max(found) if side == "<=" else min(found)
        ok = value <= limit if side == "<=" else value >= limit
        entry.update(value=value, ok=ok)
        if ok:
            continue
        if strict:
            need = f"{what} {side} {limit}"
            raise ValueError(f"{name} needs {need}, the inputs measure {value:.4f}")
        _warn(name, what, value, side, limit)
