"""Batch-contract cases of the L9f Subject stages (relabel, concatenate, check), for
`test_stage_cuda_contract.py`.

A stage that reads per-item host stamps gets them in `STAMPS[name]`: the host subject carries
them as entries, the device call as `meta=`. Every case here is compared value for value
(`BITWISE`, NaN payloads and signed zeros included) or at the tolerance in `TOLERANCE`, and the
float inputs carry NaN, +-Inf and float32 subnormals.
"""

from __future__ import annotations

import numpy as np
import torch

B = 2


def _x(shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, *shape), generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.roll(x, 1, -1))
    return x.to(dtype)


def _nf(x):
    """`x` with NaN, +Inf, -Inf and a float32 subnormal planted at fixed positions."""
    v = torch.view_as_real(x) if x.is_complex() else x
    flat = v.reshape(-1)
    for i, val in enumerate([float("nan"), float("inf"), float("-inf"), 1e-40, -0.0]):
        flat[(7 * i + 3) % flat.numel()] = val
    return x


def oca_opts(c, pe, keys=("kspace",), groups=("flip_pe", "flip_ro", "rot90", "shift")):
    """`OperatorConsistentAugmentation` options with a lower-triangular `c x c` Cholesky factor."""
    chol = [(1.0 if i == j else 0.25 * (i - j), 0.0 if i == j else 0.125 * j) if i >= j else (0.0, 0.0)
            for i in range(c) for j in range(c)]  # fmt: skip
    return {"groups": list(groups), "sigma": 0.1, "max_shift": 2, "pe_axis": pe, "kspace_keys": list(keys),
            "source_key": keys[0], "run_seed": 7, "chol": chol, "noise_scale": 0.5, "non_coil": []}


def cases(shell):
    """`{name: builder}`; `shell(name, opts)` makes the host stage."""

    def built(name, opts, entries, arrays=(), image="input"):
        def build():
            return shell(name, opts), entries(), opts, arrays, image

        return build

    concat = {"groups": [{"keys": ["_a", "b"], "into": "_ab"}, {"keys": ["_ab", "c"], "into": "joined"}]}
    fed = {"layout": "stacked", "sides": ["_s", "_t"], "combine": "_combine", "split": "_split"}
    side = lambda c, seed: _nf(_x((2, c, 6, 5), torch.complex64, seed))  # noqa: E731
    return {
        "ConcatRole": built("ConcatRole", concat, lambda: {
            "_a": _nf(_x((2, 5, 4, 3))), "b": _x((1, 5, 4, 3), seed=1),
            "c": _nf(_x((3, 5, 4, 3), torch.float64, seed=2))}, image="b"),
        "ContrastViews": built("ContrastViews", {"key": "input", "pair": "_pair", "into": ["va", "vb"]},
                               lambda: {"input": _nf(_x((3, 6, 5, 1)))}),
        "FederatedPair": built("FederatedPair", fed, lambda: {
            "_s_input": side(3, 0), "_s_target": side(3, 1), "_t_input": side(2, 2),
            "_t_target": side(2, 3)}, image="_s_input"),
        "RepetitionLayout": built("RepetitionLayout", {
            "keys": ["input", "target"], "combine": "_combine", "precision_mode": "double",
            "compute": None}, lambda: {"input": _nf(_x((2, 3, 6, 5), torch.complex64)),
                                       "target": _x((2, 3, 6, 5), torch.complex64, 1)}),
        "RefuseSpatialAugmentationOfPaddedSlice": built(
            "RefuseSpatialAugmentationOfPaddedSlice", {},
            lambda: {"input": _x((1, 6, 5, 1)),
                     "acquired_extent": torch.tensor([[0, 0, 0, 6, 5, 1]] * B)},
            arrays=("acquired_extent",)),
        "PhaseResidualTransform": built(
            "PhaseResidualTransform", {"kernel_size": 3, "keys": ["input"], "output_key": "pr"},
            lambda: {"input": _nf(_x((2, 7, 6, 2), torch.complex64))}),
        "RepetitionAverage": lambda: (_average("phase_aligned"), {"kspace": _nf(_x((6, 4, 8, 6), torch.complex64))},
                                      AVERAGE, (), "kspace"),
        "RepetitionTarget": built("RepetitionTarget", TARGET, lambda: {"_g": _nf(_x((6, 4, 8, 6), torch.complex64))},
                                  image="_g"),
        "RepetitionRegister": built("RepetitionRegister", REGISTER, lambda: {"_g": _nf(_x((6, 4, 8, 6), torch.complex64))},
                                    image="_g"),
        "BundleMultiEcho": built("BundleMultiEcho", ECHOES, lambda: {"aux": _x((1, 4, 3, 2))}, image="aux"),
        "B0FromEcho": built("B0FromEcho", {"image_key": "coils", "out_key": "b0", "layout_key": "_layout",
                                            "delta_te": 0.0023, "precision_mode": "single", "compute": None},
                            lambda: {"coils": _nf(_x((6, 7, 5, 1), torch.complex64))}, image="coils"),
        "MetaTaskUndersample": built("MetaTaskUndersample", {"acceleration": 4.0},
                                     lambda: {"target": _x((3, 16, 12, 1))}, image="target"),
        "SyntheticMarkerTransform": built("SyntheticMarkerTransform", {"num_markers": 4, "sigma_px": 1.5,
                                          "amplitude": 0.3, "seed": None, "run_seed": 7},
                                          lambda: {"input": _nf(_x((2, 13, 11, 2), torch.complex64))}, image="input"),
        "HomomorphicBiasFieldDecomposition": built(
            "HomomorphicBiasFieldDecomposition",
            {"epsilon": 1e-6, "smoothness": 1.3, "kernel_size": 5, "image_key": "input",
             "store_bias_key": "bias", "store_anatomy_key": "anat", "enabled": True},
            lambda: {"input": _nf(_x((2, 12, 9, 2), torch.complex64))}),
        "HomomorphicBiasFieldCorrection": built(
            "HomomorphicBiasFieldCorrection",
            {"smoothness": 2.0, "kernel_size": 4, "foreground_fraction": 0.1, "image_key": "input",
             "store_bias_key": "bias"},
            lambda: {"input": _x((2, 11, 13, 1)).abs()}),
        "SmartGeometricStandardization": built(
            "SmartGeometricStandardization", {"target_shape": [12, 20]},
            lambda: {"input": _nf(_x((2, 16, 16, 2))), "target": _x((1, 9, 23, 1), torch.complex64),
                     "mri": (_x((1, 10, 10, 1)) > 0).to(torch.uint8),
                     "sensitivity_complex": _x((2, 70, 70, 1), torch.complex128)}),
        "GraphEncodingTransform": built(
            "GraphEncodingTransform", {"k_neighbors": 4, "max_nodes": 20, "normalize_coords": True,
                                       "run_seed": 5},
            lambda: {"kspace": _nf(_x((3, 6, 5, 3), torch.complex64))}, image="kspace"),
        "JointKSpaceImageRotation": built(
            "JointKSpaceImageRotation", {"group": "SE2", "angle_distribution": "uniform", "max_shift_px": 3,
                                         "seed": None, "run_seed": 11, "include_keys": ["input", "target"]},
            lambda: {"input": _nf(_x((2, 9, 12, 2))), "target": _x((1, 9, 12, 1), torch.complex128),
                     "mri": _x((1, 5, 5, 1))}),
        "OperatorConsistentAugmentation": built("OperatorConsistentAugmentation", oca_opts(3, "W"), lambda: {
            "kspace": _x((6, 8, 8, 2), seed=4), "sensitivity_complex": _x((3, 8, 8, 2), torch.complex64, 5)},
            image="kspace"),
        "PhysicsSynchronization": built("PhysicsSynchronization", {"source_key": "input", "kspace_key": "k"},
                                        lambda: {"input": _nf(_x((2, 8, 6, 3)))}),
        "ScoutAcquisitionTransform": built("ScoutAcquisitionTransform", {
            "scout_resolution": [3, 4], "domain": "kspace", "keys": ["input", "target"]},
            lambda: {"input": _nf(_x((2, 8, 6, 3), torch.complex64)), "target": _x((1, 8, 6, 3), torch.float64)}),
    }  # fmt: skip


def _echo_f16():
    e = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).to(torch.float16)
    flat = e.reshape(-1)
    for i, v in enumerate([float("nan"), float("inf"), float("-inf"), 6e-8, -0.0]):
        flat[5 * i + 1] = v
    return e


ECHOES = {"echoes": [(torch.arange(24, dtype=torch.int32).reshape(2, 3, 4) * 2731 % 65536).to(torch.uint16),
                     _echo_f16()],
          "compute": "float32", "te_len": 2, "validate": True}  # fmt: skip
REGISTER = {"mode": "onto_input_kspace", "groups": ["_g"], "registration": "translation"}
AVERAGE = {"mode": "phase_aligned", "key": "kspace", "count": "_n"}
TARGET = {"groups": ["_g"], "target_mode": "phase_aligned_mean", "public": "_g", "alt": True,
          "heldout": True, "target_alt": True}  # fmt: skip


def merge(z, n, aligned):
    """`kernels::repetition`'s mean or phase-aligned mean of `z` `(N S, C, H, W)` in its order:
    float64 inner products summed in sequence (`cumsum`), rotations and sums in z's precision."""
    real = np.float32 if z.dtype == np.complex64 else np.float64
    reps = np.split(z, n)
    q = reps[0]
    acc = None
    for r in reps:
        if aligned:
            a = r.reshape(*r.shape[:2], -1)
            b = q.reshape(*q.shape[:2], -1)
            ar, ai, br, bi = (v.astype(np.float64) for v in (a.real, a.imag, b.real, b.imag))
            re = np.cumsum(ar * br + ai * bi, axis=-1)[..., -1]
            im = np.cumsum(ai * br - ar * bi, axis=-1)[..., -1]
            t = np.arctan2(im, re)
            c, s = np.cos(t).astype(real)[..., None, None], (-np.sin(t)).astype(real)[..., None, None]
            r = (r.real * c - r.imag * s) + 1j * (r.real * s + r.imag * c)
            r = r.astype(z.dtype)
        if acc is None:
            acc = r.copy()
        else:
            acc = (acc.real + r.real) + 1j * (acc.imag + r.imag)
            acc = acc.astype(z.dtype)
    k = real(1.0 / n)
    return ((acc.real * k) + 1j * (acc.imag * k)).astype(z.dtype)


def _average(mode):
    """The host merge as a stage on a Python subject (the plane serves k-space images only from
    its sources, so `RepetitionAverage` cannot be applied to a Python-built image)."""

    def stage(subject):
        x = subject["kspace"].data.numpy()
        n = int(subject["_n"])
        with np.errstate(all="ignore"):  # the plane's merge warns about nothing; numpy's would
            out = merge(x, n, mode == "phase_aligned")
        subject["kspace"].set_data(torch.from_numpy(out))
        return subject

    return stage


DATASET_LEVEL = {"ConcatRole", "ContrastViews", "FederatedPair", "RepetitionLayout",
                 "RepetitionTarget", "RepetitionRegister", "BundleMultiEcho", "B0FromEcho"}  # fmt: skip

STAMPS = {
    "ContrastViews": [{"_pair": [0, 2]}, {"_pair": [2, 1]}],
    "FederatedPair": [{"_combine": False}] * B,
    "RepetitionLayout": [{"_combine": False}] * B,
    "RepetitionAverage": [{"_n": 3}] * B,
    "B0FromEcho": [{"_layout": [3, 2]}, {"_layout": [2, 3]}],
    "SyntheticMarkerTransform": [{"file_id": "a", "slice_index": 3}, {"file_id": "b"}],
    "SfcConformalFmriKeys": [{"scanner": ["Siemens", "GE"], "site": ["a", "b"], "field_strength": [1.5, 3.0]},
                             {"vendor": ["Philips", "GE"], "site_id": ["c", "c"], "field_strength": 0.55}],
    "GraphEncodingTransform": [{"file_id": "a", "slice_index": 1}, {"file_id": "b"}],
    "JointKSpaceImageRotation": [{"file_id": "a", "slice_index": 2}, {"file_id": "b"}],
    "OperatorConsistentAugmentation": [{"file_id": "a", "slice_index": 0}, {"file_id": "c", "slice_index": 5}],
    "RepetitionTarget": [{"_g_order": [1, 0, 2], "_g_loo": "include", "_g_context": "c"},
                         {"_g_order": [2, 1, 0], "_g_loo": "exclude", "_g_context": "c"}],
    "RepetitionRegister": [{"_g_order": [1, 0, 2], "_g_context": "c",
                            "_g_shifts": np.array([[0.25, -1.5], [0.0, 0.0], [3.0, 0.75]])},
                           {"_g_order": [0, 1, 2], "_g_context": "c",
                            "_g_shifts": np.array([[0.0, 0.0], [0.0, 0.0], [-2.5, 1e-3]])}],
}

BITWISE = {"ConcatRole", "ContrastViews", "FederatedPair", "RepetitionLayout",
           "RefuseSpatialAugmentationOfPaddedSlice", "BundleMultiEcho", "ScoutAcquisitionTransform",
           "SmartGeometricStandardization", "GraphEncodingTransform",
           "JointKSpaceImageRotation", "SfcConformalFmriKeys", "_KSpaceToInputTransform",
           "KeptMeasurementCheck"}  # fmt: skip

# Ulps of float32 the device may differ by (its float64 atan2 is CUDA's, rounded once).
TOLERANCE = {"PhaseResidualTransform": 1, "RepetitionAverage": 1, "RepetitionTarget": 1,
             "RepetitionRegister": 2, "B0FromEcho": 1,
             "SyntheticMarkerTransform": 2}  # fmt: skip


def same_bits(d, w):
    """Bitwise equality of two tensors of one dtype (NaN payloads, signed zeros)."""
    d, w = d.cpu().contiguous(), w.cpu().contiguous()
    if d.is_complex():
        d, w = torch.view_as_real(d), torch.view_as_real(w)
    ints = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    if d.dtype.is_floating_point:
        k = ints[d.element_size()]
        return torch.equal(d.view(k), w.view(k))
    return torch.equal(d, w)


def ulps(d, w):
    """The largest float32 ulp distance between finite entries; NaN/Inf positions must match."""
    d, w = d.cpu().float(), w.cpu().float()
    assert torch.equal(torch.isnan(d), torch.isnan(w))
    fin = torch.isfinite(w)
    assert torch.equal(d[~fin & ~torch.isnan(w)], w[~fin & ~torch.isnan(w)])
    a, b = d[fin].view(torch.int32).long(), w[fin].view(torch.int32).long()
    a = torch.where(a < 0, -(a & 0x7FFFFFFF), a)
    b = torch.where(b < 0, -(b & 0x7FFFFFFF), b)
    return int((a - b).abs().max()) if a.numel() else 0

# FFT stages: |device - host| <= rel * max|host| over the finite values, non-finite positions equal.
ATOL = {"PhysicsSynchronization": 2e-6, "MetaTaskUndersample": 2e-6,
        "HomomorphicBiasFieldDecomposition": 2e-6, "HomomorphicBiasFieldCorrection": 2e-6,
        "OperatorConsistentAugmentation": 2e-6}
# Stages whose outputs pass through a library FFT, compared under `assert_close(fft_specials=True)`,
# with the axis of their real outputs' interleaved (Re, Im) channel pairs (None: not paired).
THROUGH_FFT = {"PhysicsSynchronization": 1, "MetaTaskUndersample": None, "OperatorConsistentAugmentation": 1}


def close(d, w, rel):
    d, w = d.cpu(), w.cpu()
    if d.is_complex():
        d, w = torch.view_as_real(d), torch.view_as_real(w)
    fin = torch.isfinite(w)
    if not torch.equal(fin, torch.isfinite(d)) or not torch.equal(torch.isnan(w), torch.isnan(d)):
        return False
    if not fin.any():
        return True
    err = (d[fin].double() - w[fin].double()).abs().max()
    return bool(err <= rel * w[fin].double().abs().max())


def compare(name, key, d, w):
    """Compare one device output with the host's at the case's declared precision."""
    from _device_parity import assert_close

    if torch.is_tensor(w) and name in BITWISE:
        assert same_bits(d, w), key
    elif torch.is_tensor(w) and name in TOLERANCE:
        assert ulps(d, w) <= TOLERANCE[name], (key, ulps(d, w))
    elif torch.is_tensor(w) and name in ATOL and (w.is_floating_point() or w.is_complex()):
        pa = THROUGH_FFT.get(name)
        if pa is not None and (w.is_complex() or w.dim() <= pa or w.shape[pa] % 2):
            pa = None
        assert_close(d, w, ATOL[name], key, fft_specials=name in THROUGH_FFT, pair_axis=pa)


def project():
    import spectramr.data.plane.project as P

    return P


def twin(chain):
    from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
    from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    def make(size):
        flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
        flags.update({_NATIVE_STAGE_FLAGS[s]: True for s in chain})
        return DigitalTwinSimulator(im_size=size, marker_type="none", mask_axis="phase",
                                    phase_encode_axis=-2, **flags)  # fmt: skip

    return project().DigitalTwinDegradation(TwinProvider(make, size=(16, 12)), pe_axis="W", run_seed=13)
