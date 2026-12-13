"""ESPIRiT maps on a low-rank calibration, pinned bitwise: one image times a fixed complex coil
profile plus faint noise, so the calibration subspace is well separated and the maps are a
regression signal (unlike ``goldens/coils_golden.npz``'s random k-space, where the projector is
close to the identity and rounding picks the maps). Inputs use only the RNG and arithmetic, no
transcendentals, so their bytes are the same on every node."""

import hashlib

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")

C, N, ACS = 8, 48, 24
DIGEST = "15eb29e3118c96a35b02b86d6d62e83f"
KEPT = 36


def _kspace() -> np.ndarray:
    rng = np.random.default_rng(2)
    img = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    noise = rng.standard_normal((C, N, N)) + 1j * rng.standard_normal((C, N, N))
    c = np.arange(C)
    prof = (1.0 + c / C) + 1j * ((c % 3) / 4.0)
    return (prof[:, None, None] * img + 1e-3 * noise).astype(np.complex64)[None]


def test_espirit_maps_on_a_low_rank_calibration_are_pinned():
    k = _kspace()
    lo, hi = N // 2 - ACS // 2, N // 2 + ACS // 2
    maps = np.empty_like(k)
    kept = native.espirit_maps_into(k, maps, (lo, hi), (lo, hi), threads=1)
    digest = hashlib.blake2b(maps.tobytes(), digest_size=16).hexdigest()
    print(f"\nespirit low-rank: kept={kept} digest={digest}")
    again = np.empty_like(k)
    assert native.espirit_maps_into(k, again, (lo, hi), (lo, hi), threads=3) == kept
    assert np.array_equal(maps, again), "threads changed the maps"
    assert (int(np.asarray(kept).ravel()[0]), digest) == (KEPT, DIGEST)
