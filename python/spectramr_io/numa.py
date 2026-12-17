"""Which CPUs and NUMA node a CUDA device hangs off, for placing a loader pass near it.

``gpu_numa_node(device) -> int | None``
    The NUMA node of the device's PCI slot (sysfs ``numa_node``); None where the kernel reports
    no affinity (-1, a one-node machine) or sysfs does not list the device.
``gpu_local_cpus(device, allowed_only=True) -> list[int]``
    The CPUs of that node (sysfs ``local_cpulist``), by default only those this process may run
    on (the job's cgroup). Pass the result as ``plane_item_pass(..., cpus=...)`` so the worker
    threads, the samples they decode and the pinned slab they fill sit on the GPU's node. An
    empty list means the allocation holds none of that node's CPUs: binding elsewhere is the
    caller's decision, never made here.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["gpu_local_cpus", "gpu_numa_node"]

_PCI = Path("/sys/bus/pci/devices")


def _pci_dir(device) -> Path:
    import torch

    from spectramr_io import dispatch

    dev = dispatch.normalise(torch.device(device))
    if dev.type != "cuda":
        raise ValueError(f"{dev} is not a CUDA device")
    p = torch.cuda.get_device_properties(dev.index)
    path = _PCI / f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
    if not path.is_dir():
        raise FileNotFoundError(f"{path}: the PCI entry of {dev} is not in sysfs")
    return path


def parse_cpulist(text: str) -> list[int]:
    """``"0-13,28-41"`` -> the CPUs it names."""
    out: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def gpu_numa_node(device) -> int | None:
    node = int((_pci_dir(device) / "numa_node").read_text())
    return None if node < 0 else node


def gpu_local_cpus(device, allowed_only: bool = True) -> list[int]:
    cpus = parse_cpulist((_pci_dir(device) / "local_cpulist").read_text())
    if allowed_only:
        ok = os.sched_getaffinity(0)
        cpus = [c for c in cpus if c in ok]
    return cpus
