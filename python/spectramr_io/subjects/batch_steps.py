"""Steps of a device chain that compute in torch.

Most stages have a CUDA kernel behind a plan (``gpu_chain.run_chain``). A transform with
``apply_device_batch(batch, source)`` is a torch step instead: the plan runs the members around it,
and each item's draw counter is carried over the gap, so later stages draw what they draw on the
host.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

from spectramr_io.subjects.compose import Compose

__all__ = ["has_batch_step", "run_with_batch_steps"]


def _is_batch_step(member: Any) -> bool:
    return hasattr(type(member), "apply_device_batch")


def _parts(member: Any) -> Iterable[Any]:
    """The members of a stock tree; a subclass may run them its own way, so it is none."""
    own = vars(type(member))
    if "_plane_compose" in own:
        return member.transforms
    return member.transforms_dict if "_plane_one_of" in own else ()


def has_batch_step(member: Any) -> bool:
    """Whether ``member`` is a torch step or a stock tree that holds one."""
    return _is_batch_step(member) or any(map(has_batch_step, _parts(member)))


def _members(member: Any) -> Iterator[Any]:
    """The steps of ``member`` in order, with the trees that hold a torch step opened."""
    if not has_batch_step(member):
        yield member
        return
    drawn = "_plane_one_of" in vars(type(member)) or member.probability < 1
    if drawn or member.keep is not None:
        raise NotImplementedError(
            f"{member.name}: a OneOf, a probability below 1 and `keep` have no device form for a "
            "step on whole volumes; run the chain on the CPU, or the step on its own"
        )
    if _is_batch_step(member):
        yield member
        return
    for one in _parts(member):
        yield from _members(one)


def _untouched(batch: Mapping[str, Any], start: Mapping[str, Any]) -> dict[str, Any]:
    """The images still over the buffer they began with. The host chain gives every name a stage
    wrote a buffer of its own, where a device stage writes two names of one image once."""
    from spectramr_io.gpu_chain import _buffer

    return {
        k: v
        for k, v in batch.items()
        if isinstance(v, Mapping) and "data" in v and k in start
        and _buffer(v["data"]) == _buffer(start[k]["data"])
    }  # fmt: skip


def run_with_batch_steps(
    chain: Any,
    batch: Mapping[str, Any],
    *,
    key: Any,
    on_stage: Callable[[str, dict[str, Any]], None] | None = None,
    source: Mapping[str, Any] | None = None,
) -> Any:
    """``run_chain`` of a chain that holds torch steps. ``source`` is a batch whose buffers tell which
    names are one image for the whole chain; without it they are read before the first torch step,
    as on the host."""
    from spectramr_io.gpu_chain import ChainBatch, PlaneKey, run_chain

    counters = list(key.counters or [0] * len(key.samples))
    start = batch
    held: list[Any] = []

    def flush(now: Mapping[str, Any]) -> Mapping[str, Any]:
        nonlocal counters
        if not held:
            return now
        at = PlaneKey(key.root, key.pass_index, key.samples, counters)
        done = run_chain(Compose(held), now, key=at, on_stage=on_stage)
        counters = done.draws
        held.clear()
        return done

    for member in _members(chain):
        if not _is_batch_step(member):
            held.append(member)
            continue
        batch = flush(batch)
        source = _untouched(batch, start) if source is None else source
        batch = member.apply_device_batch(batch, source)
        if on_stage is not None:
            on_stage(member.name, batch)
    out = ChainBatch(flush(batch))
    out.draws = counters
    return out
