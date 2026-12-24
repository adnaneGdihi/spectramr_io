"""What a solve returns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr_io import _native

#: The statuses by their code in ``info["status"]``.
STATUS = tuple(_native.solver_statuses())


@dataclass(frozen=True)
class SolveResult:
    """``outputs``, every array the method returns by name (``solver_meta(name)["outputs"]``), and
    ``info``.

    ``info`` holds ``method``, ``backend``, ``parameters`` (every one, resolved), ``quality``
    (``{name: {"value", "limit", "ok"}}``), ``objective_constant`` (``"omitted"`` from an adjoint: the
    objective then lacks ``||y||^2 / 2``) and one float64 tensor of the leading shape per
    reported number: ``status``, ``iterations``, ``residual`` (the method's own optimality residual),
    ``data_residual`` (``||A x - y|| / ||y||``), ``objective``, ``data_scale``, ``lambda_absolute`` (and
    ``lambda_sparse`` of ``l_plus_s`` and ``kt_slr``, ``lambda_motion`` of ``xd_grasp``; ``tail_energy``,
    ``full_eigh_steps`` and ``subspace_steps`` of the structured low-rank methods;
    ``mirror_centre_row`` and ``mirror_centre_column`` of ``loraks`` and ``ac_loraks``),
    ``lipschitz``, ``lipschitz_source`` (0 closed bound, 1 power iteration, 2 given) and ``step``;
    NaN where the method has none. ``valid_share``
    is the share of voxels a fit marks valid. The status ``no_signal`` marks an item with all-zero data or
    maps, whose outputs are zero. On CUDA these stay on the device: reading one waits for the
    solve.
    """

    outputs: dict[str, Any]
    info: dict[str, Any]

    @property
    def image(self) -> Any:
        """``outputs["image"]``; raises for a method that returns other arrays."""
        if "image" not in self.outputs:
            raise ValueError(f"{self.info['method']} returns {list(self.outputs)}, not an image")
        return self.outputs["image"]

    def status(self) -> list[str]:
        """Each item's status by name, in row-major order; waits for the device on CUDA."""
        return [STATUS[int(v)] for v in self.info["status"].flatten().tolist()]
