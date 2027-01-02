"""``SimulateULFFromQMaps`` (Rust ``transforms::project::qmap_ulf``)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from spectramr_io.subjects.transform import NativeStage, Transform

__all__ = ["SimulateULFFromQMaps"]


class SimulateULFFromQMaps(NativeStage, Transform):
    """Render ``output_image`` at ``b0_target`` from maps of proton density, T1 and T2 (ms) measured at
    ``b0_source``, and with ``render_target`` ``target_image`` at ``b0_source``.

    T1 and T2 follow power laws of the field (exponents ``beta`` and ``gamma_t2``), the signal is
    a spoiled steady state at ``tr`` and ``te``; thermal noise, interference tones, gradient
    nonlinearity and concomitant fields can each be switched, for both images alike. SIMULATED. The noise follows from
    ``run_seed`` and the subject's file and slice.
    """

    _plane_stage = "SimulateULFFromQMaps"

    #: Flip angle, rad.
    _alpha = math.pi / 2
    #: SD of the thermal noise at 1 T; it grows as ``B0^(-7/4)``.
    _thermal_scale = 1e-5
    #: Hz, and the amplitude of each tone.
    _emi_frequencies = (60.0, 120.0, 180.0)
    _emi_amplitudes = (5e-3, 2e-3, 1e-3)
    #: No through-plane gradient and no slice offset: the concomitant phase is 0.
    _maxwell_is_zero = True

    def __init__(
        self,
        b0_source: float,
        b0_target: float = 0.064,
        rho_map: str = "pd",
        t1_map: str = "t1",
        t2_map: str = "t2",
        output_image: str = "input",
        render_target: bool = True,
        target_image: str = "target",
        beta: float = 0.35,
        gamma_t2: float = 0.05,
        tr: float = 500.0,
        te: float = 14.0,
        enable_noise: bool = True,
        enable_emi: bool = True,
        enable_gnl: bool = False,
        enable_maxwell: bool = False,
        run_seed: int | None = None,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        copy: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(include=include, exclude=exclude, copy=copy, **kwargs)
        for name, value in (("b0_source", b0_source), ("b0_target", b0_target)):
            if value <= 0:
                raise ValueError(f"{name} must be > 0 Tesla; got {value!r}")
        self.b0_source, self.b0_target = float(b0_source), float(b0_target)
        self.rho_map, self.t1_map, self.t2_map = rho_map, t1_map, t2_map
        self.output_image = output_image
        self.render_target, self.target_image = bool(render_target), target_image
        self.beta, self.gamma_t2 = float(beta), float(gamma_t2)
        self.tr, self.te = float(tr), float(te)
        self.enable_noise, self.enable_emi = bool(enable_noise), bool(enable_emi)
        self.enable_gnl, self.enable_maxwell = bool(enable_gnl), bool(enable_maxwell)
        self.run_seed = run_seed

    def _plane_options(self) -> dict[str, object]:
        names = (
            "b0_source", "b0_target", "rho_map", "t1_map", "t2_map", "output_image",
            "render_target", "target_image", "beta", "gamma_t2", "tr", "te", "enable_noise",
            "enable_emi", "enable_gnl", "enable_maxwell", "run_seed",
        )  # fmt: skip
        return {
            **{name: getattr(self, name) for name in names},
            "alpha": self._alpha,
            "thermal_scale": self._thermal_scale,
            "emi_frequencies": list(self._emi_frequencies),
            "emi_amplitudes": list(self._emi_amplitudes),
            "maxwell_is_zero": self._maxwell_is_zero,
        }
