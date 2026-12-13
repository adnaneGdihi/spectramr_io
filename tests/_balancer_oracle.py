# ruff: noqa
"""The Python balancers of spectraMR (data/builders/{balancer_base,site_balancer,domain_labelled_balancer,
federated_balancer}.py, spectraMR 9bbc34ec77) as an executable oracle: docstrings stripped by `ast`, code unchanged.

The multi-domain loader is tested against this copy so the parity survives the owners' deletion;
test_multi_domain.py also runs it against the live owners where `spectramr` is importable.
"""

from __future__ import annotations

import torch
from collections.abc import Callable, Iterator, Mapping
from typing import Any


# --- balancer_base.py
from collections.abc import Iterator
from typing import Any
from torch.utils.data import DataLoader


class Balancer:
    def __init__(self, loaders: dict[str, DataLoader]):
        if len(loaders) < 2:
            raise ValueError(f"Balancer needs at least 2 loaders; got {len(loaders)}.")
        self.loaders = loaders
        self.names = list(loaders.keys())

    def __iter__(self) -> Iterator[Any]:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


def _weights_are_uniform(weights: dict[str, float] | None) -> bool:
    if not weights:
        return True
    values = list(weights.values())
    return all((abs(v - values[0]) < 1e-09 for v in values))


# --- domain_labelled_balancer.py
from collections.abc import Iterator, Mapping
from typing import Any
import torch
from torch.utils.data import DataLoader

DOMAIN_LABEL_SOURCE = 1.0
DOMAIN_LABEL_TARGET = 0.0


def _leading_size(batch: Any) -> int | None:
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0]) if batch.dim() > 0 else None
    if isinstance(batch, Mapping):
        for value in batch.values():
            size = _leading_size(value)
            if size is not None:
                return size
    return None


def _concat_batches(batches: list[Any], path: str) -> Any:
    first = batches[0]
    if isinstance(first, Mapping):
        keys = set(first)
        for other in batches[1:]:
            if not isinstance(other, Mapping) or set(other) != keys:
                other_keys = sorted(other) if isinstance(other, Mapping) else type(other).__name__
                raise ValueError(
                    f"DomainLabelledBalancer: domain batches disagree at '{path or '<root>'}': {sorted(keys)} vs {other_keys}. Every domain must emit the same keys."
                )
        return {
            k: _concat_batches([b[k] for b in batches], f"{path}.{k}".lstrip(".")) for k in first
        }
    if isinstance(first, torch.Tensor):
        return torch.cat(batches, dim=0)
    if isinstance(first, (list, tuple)):
        return [item for b in batches for item in b]
    raise TypeError(
        f"DomainLabelledBalancer: cannot concatenate '{path}' of type {type(first).__name__}; expected a tensor, list or mapping."
    )


class DomainLabelledBalancer(Balancer):
    def __init__(self, loaders: dict[str, DataLoader], weights: dict[str, float] | None = None):
        super().__init__(loaders)
        if len(self.names) != 2:
            raise ValueError(
                f"DomainLabelledBalancer stamps a binary domain label and needs exactly 2 domains; got {len(self.names)} ({self.names})."
            )
        if not _weights_are_uniform(weights):
            raise NotImplementedError(
                f"DomainLabelledBalancer received non-uniform domain weights ({weights}); it draws one batch per domain per step and cannot oversample. Use uniform weights or 'round_robin' balancing."
            )

    def __iter__(self) -> Iterator[dict[str, Any]]:
        source, target = self.names
        target_iter = iter(self.loaders[target])
        for source_batch in self.loaders[source]:
            try:
                target_batch = next(target_iter)
            except StopIteration:
                target_iter = iter(self.loaders[target])
                target_batch = next(target_iter)
            yield self._merge(source_batch, target_batch)

    @staticmethod
    def _merge(source_batch: Any, target_batch: Any) -> dict[str, Any]:
        if not isinstance(source_batch, Mapping) or not isinstance(target_batch, Mapping):
            raise TypeError("DomainLabelledBalancer needs dict batches from both loaders.")
        if "domain_label" in source_batch or "domain_label" in target_batch:
            raise ValueError("DomainLabelledBalancer: a loader already emits 'domain_label'.")
        sizes = (_leading_size(source_batch), _leading_size(target_batch))
        if None in sizes:
            raise ValueError("DomainLabelledBalancer: a domain batch carries no batched tensor.")
        merged = _concat_batches([source_batch, target_batch], "")
        merged["domain_label"] = torch.cat(
            (
                torch.full((sizes[0],), DOMAIN_LABEL_SOURCE),
                torch.full((sizes[1],), DOMAIN_LABEL_TARGET),
            )
        )
        return merged

    def __len__(self) -> int:
        return len(self.loaders[self.names[0]])


# --- federated_balancer.py
from collections.abc import Callable, Iterator, Mapping
from typing import Any
from torch.utils.data import DataLoader


class FederatedBlocksBalancer(Balancer):
    per_domain_validation = True

    def __init__(self, loaders: dict[str, DataLoader], local_epochs: int) -> None:
        super().__init__(loaders)
        if int(local_epochs) < 1:
            raise ValueError(f"local_epochs must be >= 1, got {local_epochs}")
        for name, loader in loaders.items():
            if len(loader) < 1:
                raise ValueError(f"client {name!r} has an empty train loader")
        self.local_epochs = int(local_epochs)

    def block_length(self, name: str) -> int:
        return self.local_epochs * len(self.loaders[name])

    def client_sizes(self) -> dict[str, int]:
        return {name: len(loader.dataset) for name, loader in self.loaders.items()}

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for name in self.names:
            remaining = self.block_length(name)
            for _ in range(self.local_epochs):
                for batch in self.loaders[name]:
                    if not isinstance(batch, Mapping):
                        raise TypeError(
                            f"client {name!r} yields {type(batch).__name__}; federated_blocks tags collated dict batches"
                        )
                    remaining -= 1
                    yield {**batch, "federated_client": name, "federated_block_end": remaining == 0}

    def __len__(self) -> int:
        return sum((self.block_length(name) for name in self.names))


class ChainedDomainLoader:
    def __init__(self, loaders: dict[str, DataLoader]) -> None:
        if not loaders:
            raise ValueError("ChainedDomainLoader needs at least one site loader")
        self.loaders = loaders
        self.on_site: Callable[[str], None] | None = None

    def __iter__(self) -> Iterator[Any]:
        if self.on_site is None:
            raise RuntimeError(
                "per-site validation loader iterated with no on_site consumer; the strategy must swap each site's model in (FederatedRoundController.use_site)"
            )
        for name, loader in self.loaders.items():
            self.on_site(name)
            yield from loader

    def __len__(self) -> int:
        return sum((len(loader) for loader in self.loaders.values()))


def federated_blocks(
    loaders: dict[str, DataLoader], weights: Any, local_epochs: int | None
) -> FederatedBlocksBalancer:
    if not _weights_are_uniform(weights):
        raise ValueError(
            f"federated_blocks weighs clients by sample count (FedAvg n_k); per-domain weights {weights} are not read here"
        )
    if local_epochs is None:
        raise ValueError("balancing 'federated_blocks' needs training.federated_config")
    return FederatedBlocksBalancer(loaders, local_epochs)


# --- site_balancer.py
from collections.abc import Callable, Iterator
from typing import Any
from torch.utils.data import DataLoader


class RoundRobinBalancer(Balancer):
    def __init__(self, loaders: dict[str, DataLoader], weights: dict[str, float] | None = None):
        super().__init__(loaders)
        self.weights = weights or dict.fromkeys(self.names, 1.0)
        self._schedule = self._build_schedule()

    def _build_schedule(self) -> list[str]:
        counts = {name: max(1, round(self.weights.get(name, 1.0))) for name in self.names}
        schedule: list[str] = []
        remaining = dict(counts)
        while any(remaining.values()):
            for name in self.names:
                if remaining[name] > 0:
                    schedule.append(name)
                    remaining[name] -= 1
        return schedule

    def __iter__(self) -> Iterator[dict[str, Any]]:
        iterators = {name: iter(loader) for name, loader in self.loaders.items()}
        max_len = max((len(loader) for loader in self.loaders.values()))
        for _ in range(max_len):
            for domain in self._schedule:
                try:
                    batch = next(iterators[domain])
                except StopIteration:
                    iterators[domain] = iter(self.loaders[domain])
                    batch = next(iterators[domain])
                yield {"domain": domain, "batch": batch}

    def __len__(self) -> int:
        max_len = max((len(loader) for loader in self.loaders.values()))
        return max_len * len(self._schedule)


class StratifiedBalancer(Balancer):
    def __init__(self, loaders: dict[str, DataLoader], weights: dict[str, float] | None = None):
        super().__init__(loaders)
        self.weights = weights or dict.fromkeys(self.names, 1.0)
        if not _weights_are_uniform(self.weights):
            raise NotImplementedError(
                f"StratifiedBalancer received non-uniform domain weights ({self.weights}), but its per-step composite ({{name: batch}}) yields one batch per domain per step and cannot differentially oversample. Use uniform weights here, or select 'round_robin' balancing (which honours per-domain weights)."
            )

    def __iter__(self) -> Iterator[dict[str, Any]]:
        iterators = {name: iter(loader) for name, loader in self.loaders.items()}
        min_len = min((len(loader) for loader in self.loaders.values()))
        for _ in range(min_len):
            composite: dict[str, Any] = {}
            for name in self.names:
                composite[name] = next(iterators[name])
            yield composite

    def __len__(self) -> int:
        return min((len(loader) for loader in self.loaders.values()))


class ConcatBalancer(StratifiedBalancer):
    pass


_BALANCERS: dict[str, Callable[[dict[str, DataLoader], dict[str, float] | None], Balancer]] = {
    "round_robin": RoundRobinBalancer,
    "stratified": StratifiedBalancer,
    "concat": ConcatBalancer,
    "domain_labelled": DomainLabelledBalancer,
}


def _federated_blocks(loaders, weights, local_epochs):
    return federated_blocks(loaders, weights, local_epochs)


_ROUND_BALANCERS = {"federated_blocks": _federated_blocks}


def build_balancer(
    loaders: dict[str, DataLoader],
    strategy: str = "round_robin",
    weights: dict[str, float] | None = None,
    local_epochs: int | None = None,
) -> Balancer:
    if strategy in _ROUND_BALANCERS:
        return _ROUND_BALANCERS[strategy](loaders, weights, local_epochs)
    if local_epochs is not None:
        raise ValueError(f"local_epochs={local_epochs}: only 'federated_blocks' reads it")
    factory = _BALANCERS.get(strategy)
    if factory is None:
        raise ValueError(
            f"Unknown balancing strategy: {strategy}. Must be one of: {', '.join([*_BALANCERS, *_ROUND_BALANCERS])}."
        )
    return factory(loaders, weights)
