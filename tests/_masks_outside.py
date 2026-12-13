"""The mask builders outside ``masks/`` that Python reaches, recorded as digests (M1 of the masks SSOT).

The degradations build their masks inline and apply them in the same call, so the mask is read back
off the output: a centred delta image has a flat k-space, so ``fft2c`` of the output is the mask
times a constant, and thresholding at half of it returns the 0/1 mask exactly (the mask is checked
to be binary). Draws are the native ones (``master`` seed), not the owners', so the digests pin the
Rust code the masks SSOT moves. The owner-draw parity of the same ops stays with
``goldens/degrade_sampling_golden.npz`` and ``goldens/degrade_radial_golden.npz``.

``python_cases()`` is the one list the generator records and the test replays; the Rust-only
builders are recorded by ``crates/spectramr_io/tests/masks_outside_digest.rs``.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np

GOLDEN_FORMAT = 1
#: What the golden does not repeat: the owner-draw parity these ops already have.
COVERED_ELSEWHERE = {
    "degrade_sampling_golden.npz": "cartesian_undersamp, vd_cartesian, vd_undersamp and "
    "kspace_undersample on one 8x6 shape from the owners' recorded draws (test_degrade_kspace.py)",
    "degrade_radial_golden.npz": "radial_undersamp from the owners' recorded draw",
    "masks_golden.npz, mask_lines_golden.npz, mask_traj_golden.npz, mask_sle_golden.npz, "
    "mask_rep_golden.npz": "the masks/ builders themselves (test_masks.py)",
}


def fft2c(a: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(a, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )


def value(a: np.ndarray) -> str:
    """``"<shape> <dtype> ones=<n> sha256=<hex>"``, the line the golden holds for a mask."""
    a = np.ascontiguousarray(a)
    shape = "x".join(map(str, a.shape))
    return f"{shape} {a.dtype} ones={int(np.count_nonzero(a))} sha256={hashlib.sha256(a.tobytes()).hexdigest()}"


def hexf(x: float) -> str:
    return struct.pack(">d", x).hex()


def ensure_rank_rule(native) -> None:
    """``cs_recon_artifacts`` reads a quantile; the suite's conftest sets the rule, a bare run does not."""
    if native.quantile_rank_rule() is None:
        native.set_quantile_rank_rule(True)


def delta(h: int, w: int) -> np.ndarray:
    x = np.zeros((1, 1, h, w), np.complex64)
    x[0, 0, h // 2, w // 2] = 1
    return x


def recover(out: np.ndarray, h: int, w: int) -> np.ndarray:
    """The ``(h, w)`` uint8 mask a delta image went through; raises when it is not binary."""
    k = np.abs(fft2c(out.astype(np.complex128))[0, 0]) * np.sqrt(h * w)
    if not np.all(np.minimum(np.abs(k), np.abs(k - 1)) < 1e-3):
        raise AssertionError("the op's k-space multiplier is not a 0/1 mask")
    return (k > 0.5).astype(np.uint8)


def degrade_mask(native, source, axis, h, w, theta, master, options=None):
    x = delta(h, w)
    out = np.empty_like(x)
    native.degrade_into(source, axis, x, out, theta, master, options=options or {})
    return recover(out, h, w)


def twin_mask(native, h, w, acceleration, cf, theta, master):
    x = delta(h, w)
    out = np.empty_like(x)
    levels = {
        "acceleration": acceleration,
        "center_fraction": cf,
        "snr_min": 200.0,
        "snr_max": 200.0,
    }
    # The plan insists on a noise stage; 200 dB leaves the multiplier readable.
    native.degrade_twin_into(x, out, [("noise", 1.0), ("undersampling", theta)], levels, master)
    return recover(out, h, w)


SHAPES = ((20, 12), (17, 13), (32, 24), (25, 40))
SHAPES_X4 = ((20, 12), (32, 24), (24, 40), (16, 16))  # cs_recon pads to a multiple of 4


def degrade_cases(native) -> dict[str, str]:
    ensure_rank_rule(native)
    cases: dict[str, str] = {}

    def add(axis, h, w, tag, mask):
        cases[f"degrade/{axis}/{h}x{w}/{tag}"] = value(mask)

    for h, w in SHAPES:
        for r_max in (3.0, 6.0):
            for cf in (0.04, 0.1):
                for theta, master in ((1.0, 123), (0.5, 123), (1.0, 7)):
                    o = {"R_max": r_max, "center_fraction": cf}
                    m = degrade_mask(
                        native, "physics_registry", "cartesian_undersamp", h, w, theta, master, o
                    )
                    add("cartesian_undersamp", h, w, f"R{r_max}/cf{cf}/th{theta}/m{master}", m)
                    for alpha in (1.0, 3.0):
                        m = degrade_mask(
                            native,
                            "physics_registry",
                            "vd_cartesian",
                            h,
                            w,
                            theta,
                            master,
                            {**o, "alpha": alpha},
                        )
                        add(
                            "vd_cartesian", h, w, f"R{r_max}/cf{cf}/a{alpha}/th{theta}/m{master}", m
                        )
            for theta, master in ((1.0, 123), (0.5, 123), (1.0, 7)):
                for alpha in (1.0, 3.0):
                    o = {"R_max": r_max, "alpha": alpha}
                    m = degrade_mask(
                        native, "physics_registry", "vd_undersamp", h, w, theta, master, o
                    )
                    add("vd_undersamp", h, w, f"R{r_max}/a{alpha}/th{theta}/m{master}", m)
        for r_max in (3.0, 6.0, 10.0):
            for theta, master in ((1.0, 123), (0.5, 123), (1.0, 7)):
                m = degrade_mask(
                    native,
                    "physics_registry",
                    "radial_undersamp",
                    h,
                    w,
                    theta,
                    master,
                    {"R_max": r_max},
                )
                add("radial_undersamp", h, w, f"R{r_max}/th{theta}/m{master}", m)
        for theta in (0.3, 0.7, 1.0):
            for master in (123, 7):
                m = degrade_mask(native, "core_library", "kspace_undersample", h, w, theta, master)
                add("kspace_undersample", h, w, f"th{theta}/m{master}", m)
        for accel in (3.0, 6.0):
            for cf in (0.04, 0.1):
                for theta, master in ((1.0, 123), (0.5, 123), (1.0, 7)):
                    add(
                        "twin_undersampling",
                        h,
                        w,
                        f"R{accel}/cf{cf}/th{theta}/m{master}",
                        twin_mask(native, h, w, accel, cf, theta, master),
                    )
    for h, w in SHAPES_X4:
        for r_max in (3.0, 6.0):
            for cf in (0.04, 0.1):
                for alpha in (1.0, 3.0):
                    for master in (123, 7):
                        o = {
                            "r_max": r_max,
                            "center_fraction": cf,
                            "alpha": alpha,
                            "lambda_max": 0.0,
                        }
                        m = degrade_mask(
                            native, "physics_registry", "cs_recon_artifacts", h, w, 1.0, master, o
                        )
                        add("cs_recon_artifacts", h, w, f"R{r_max}/cf{cf}/a{alpha}/m{master}", m)
    return cases


def poisson_cases(native) -> dict[str, str]:
    cases: dict[str, str] = {}
    for h, w in ((48, 40), (33, 17), (20, 24)):
        support = np.zeros((h, w), bool)
        support[:, 2 : w - 2] = True
        calib = np.zeros((h, w), bool)
        calib[h // 2 - 2 : h // 2 + 2, w // 2 - 2 : w // 2 + 2] = True
        for accel in (3, 6):
            count = int(support.sum()) // accel
            radius = native.masks.poisson_radius(support & ~calib, count - int(calib.sum()))
            tag = f"{h}x{w}/R{accel}"
            cases[f"poisson/radius/{tag}"] = hexf(radius)
            for seed, first in ((3, 0), (5, 2)):
                masks, topups = native.masks.poisson_masks(support, calib, count, radius, 4, seed, first)
                cases[f"poisson/masks/{tag}/s{seed}/i{first}"] = value(masks)
                cases[f"poisson/topups/{tag}/s{seed}/i{first}"] = value(topups)
            cases[f"poisson/disc/{tag}"] = value(native.masks.poisson_disc(support, radius, 3, 1))
            cases[f"poisson/qmap/{tag}"] = value(native.masks.poisson_quantised_radius(h, w, radius))
    return cases


def python_cases(native) -> dict[str, str]:
    return {**degrade_cases(native), **poisson_cases(native)}


def differences(got: dict[str, str], want: dict[str, str]) -> list[str]:
    """Moved, missing and extra case ids, one line each; empty when the two agree."""
    out = [
        f"moved {k}: {got[k]} != {want[k]}"
        for k in sorted(got.keys() & want.keys())
        if got[k] != want[k]
    ]
    out += [f"missing {k}" for k in sorted(want.keys() - got.keys())]
    out += [f"extra {k}" for k in sorted(got.keys() - want.keys())]
    return out
