"""Steps of a device chain that compute in torch.

Most stages have a CUDA kernel behind a plan. A transform with ``apply_device_batch(batch, source)``
is a torch step instead: ``gpu_chain.walk`` runs it between them, on the items its own gate and the
``OneOf`` and gates around it let through, each drawn as the host draws it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

__all__ = ["has_batch_step", "is_batch_step", "run_with_batch_steps"]


def is_batch_step(member: Any) -> bool:
    """Whether ``member`` has a torch form of its own: a subclass that overrides ``apply_transform``
    alone does something else on the host, so what it inherits is not its form."""
    for cls in type(member).__mro__:
        if "apply_device_batch" in vars(cls):
            return True
        if "apply_transform" in vars(cls):
            return False
    return False


def _parts(member: Any) -> Iterable[Any]:
    """The members of a stock tree; a subclass may run them its own way, so it is none."""
    own = vars(type(member))
    if "_plane_compose" in own:
        return member.transforms
    return member.transforms_dict if "_plane_one_of" in own else ()


def has_batch_step(member: Any) -> bool:
    """Whether ``member`` is a torch step or a stock tree that holds one."""
    return is_batch_step(member) or any(map(has_batch_step, _parts(member)))


def _all_torch(member: Any) -> bool:
    """Whether every step of ``member`` is a torch step."""
    tree = {"_plane_compose", "_plane_one_of"} & {*vars(type(member))}
    return is_batch_step(member) or (bool(tree) and all(map(_all_torch, _parts(member))))


def refuse_keep(member: Any) -> None:
    """Refuse a ``keep`` on a torch step or on a tree that holds one."""
    if not has_batch_step(member):
        return
    if member.keep is not None:
        raise NotImplementedError(
            f"{member.name}: `keep` has no device form for a step that computes in torch; run the "
            "chain on the CPU"
        )
    for one in _parts(member):
        refuse_keep(one)


def untouched(batch: Mapping[str, Any], start: Mapping[str, Any]) -> dict[str, Any]:
    """The images still over the buffer they began with. The host chain gives every name a stage
    wrote a buffer of its own, where a device stage writes two names of one image once."""
    from spectramr_io.batch_rows import buffer_of

    return {
        k: v
        for k, v in batch.items()
        if isinstance(v, Mapping) and "data" in v and k in start
        and buffer_of(v["data"]) == buffer_of(start[k]["data"])
    }  # fmt: skip


def run_with_batch_steps(
    chain: Any,
    batch: Mapping[str, Any],
    *,
    key: Any,
    on_stage: Callable[[str, dict[str, Any]], None] | None = None,
    source: Mapping[str, Any] | None = None,
) -> Any:
    """``run_chain`` of a chain that holds torch steps, which may also run on a CPU batch when it
    holds nothing else. ``source`` is a host batch whose buffers tell which names are one image for
    the whole chain and whose other entries a step may read without waiting for the device; without
    it the names are read before the first torch step, as on the host."""
    from spectramr_io.gpu_chain import require_cuda, walk

    if not _all_torch(chain):
        require_cuda(batch)
    return walk(chain, batch, key=key, on_stage=on_stage, source=source)
