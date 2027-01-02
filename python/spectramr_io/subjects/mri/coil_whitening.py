"""``CoilWhitening``: every coil image mixed by the ZCA whitener ``Sigma^{-1/2}`` of the noise.

The maps are renormalised to unit coil-RSS, ``noise_covariance`` becomes the identity, and
``coil_unwhitener`` holds ``Sigma^{1/2}``, which maps whitened data back to raw units.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr_io.coil_whitener import _Basis
from spectramr_io.subjects.mri.keys import NON_COIL_KEYS, UNWHITENER_KEY
from spectramr_io.subjects.transform import NativeStage, Transform


class CoilWhitening(NativeStage, Transform):
    """Whitens with ``covariance`` or, without one, with each subject's ``noise_covariance``.

    ``covariance`` is a Hermitian positive-definite ``[C, C]`` array or tensor in raw units; the
    record names it ``source="committed"``, and the subject's own ``source="scan"``.
    """

    _plane_stage = "CoilWhitening"
    _non_coil_keys = NON_COIL_KEYS

    def __init__(self, covariance: Any = None) -> None:
        super().__init__()
        self.source = "scan" if covariance is None else "committed"
        self._committed_cov = None
        self._committed_record: dict[str, str] = {}
        if covariance is not None:
            given = torch.as_tensor(covariance).detach().cpu()
            basis = _Basis(given)
            self._committed_record = {
                "coils": str(basis.coils),
                "condition": f"{basis.condition:.4g}",
            }
            wide = given.to(torch.complex128)
            # The stage holds a matrix given in float64 to float64's Hermitian tolerance.
            self._committed_cov = 0.5 * (wide + wide.conj().T)

    def _plane_options(self) -> dict[str, object]:
        cov = self._committed_cov
        return {
            "source": self.source,
            "committed_cov": None if cov is None else torch.view_as_real(cov).reshape(-1).numpy(),
            "non_coil": tuple(self._non_coil_keys),
        }

    def applied_record(self) -> dict[str, str]:
        """The declaration; what each subject got is its own ``coil_whitening_record``."""
        return {
            "factor": "zca",
            "source": self.source,
            "whitens": "every coil key outside NON_COIL_KEYS; maps renormalised to unit RSS",
            "noise_covariance": "identity after",
            "publishes": UNWHITENER_KEY,
            **self._committed_record,
        }
