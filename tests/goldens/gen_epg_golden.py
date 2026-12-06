"""Write ``epg_golden.tsv``: ``epg.simulate_full_epg_fse`` echoes for ``kernels/epg.rs``.

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_epg_golden.py``.
Each row is one voxel, run as the owner's ``(1, 1, 1, 1)`` maps (as ``transmit_sar.echo_amplitudes``
calls it): ``rho t1 t2 b1`` (float32 bits), ``excitation refocusing esp`` (float64 ``repr``),
``etl num_states``, then the ``etl`` echoes' real parts as float32 bits; the imaginary parts are
checked to be zero here.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.epg import simulate_full_epg_fse

OUT = Path(__file__).parent / "epg_golden.tsv"


def bits(v: float) -> str:
    return f"{np.float32(v).view(np.uint32):08x}"


def cases():
    # The SAR op's grid: unit rho and b1, 90 degrees, refocusing 180 - 120 theta.
    for theta, (etl, esp), (t1, t2) in itertools.product(
        np.linspace(0.0, 1.0, 11),
        [(16, 10.0), (2, 7.5), (1, 10.0), (32, 4.0), (5, 12.5)],
        [(1000.0, 80.0), (400.0, 30.0), (2500.0, 250.0), (800.0, 800.0)],
    ):
        yield 1.0, t1, t2, 1.0, 90.0, 180.0 - 120.0 * float(theta), etl, esp, None
    # Off the SAR grid: rho, b1, excitation, fewer states than the train.
    yield 0.7, 900.0, 60.0, 0.85, 90.0, 150.0, 12, 9.0, None
    yield 2.5, 1500.0, 110.0, 1.2, 70.0, 120.0, 8, 11.0, None
    yield 1.0, 1000.0, 80.0, 1.0, 90.0, 60.0, 16, 10.0, 4
    yield 1.0, 1000.0, 80.0, 1.0, 90.0, 100.0, 6, 10.0, 1
    yield 1.0, 1e-3, 1e-3, 1.0, 90.0, 120.0, 4, 10.0, None


def main() -> None:
    rows = []
    for rho, t1, t2, b1, ex, ref, etl, esp, states in cases():
        one = torch.ones(1, 1, 1, 1)
        sig, *_ = simulate_full_epg_fse(
            rho * one, t1 * one, t2 * one, b1 * one,
            excitation_fa=ex, refocusing_fa=ref, echo_train_length=etl, te_spacing=esp,
            num_states=states,
        )  # fmt: skip
        echoes = sig[0, :, 0, 0]
        assert (echoes.imag == 0).all(), echoes
        n = etl + 1 if states is None else states
        head = [bits(rho), bits(t1), bits(t2), bits(b1), repr(ex), repr(ref), repr(esp)]
        rows.append("\t".join([*head, str(etl), str(n), *map(bits, echoes.real.tolist())]))
    OUT.write_text(f"# torch {torch.__version__}\n" + "\n".join(rows) + "\n")
    print(OUT, len(rows), "rows")


if __name__ == "__main__":
    main()
