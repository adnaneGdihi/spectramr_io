"""The batch contract of every CUDA Subject stage: the device batch carries the keys, containers,
dtypes and shapes that the host stage plus `spectramr_io`'s collate gives for the same items.

The device batch is built from the host collate of the input subjects: an image is the
collate's dict with `data` on the device. On the way out an image dict must match field by field
(`data` in shape and dtype, `affine` bitwise, the rest in value), an image the stage creates
included. Any other entry (a tensor, a list of tuples, `file_id`'s list) must match
in container and value. A Subject stage without a case here fails `test_every_subject_stage_has_a_case`.
"""

from __future__ import annotations

import warnings

import pytest

nat = pytest.importorskip("spectramr_io")
import _stage_cuda_sim_cases as S  # noqa: E402
from spectramr_io import gpu  # noqa: E402

import _heads_cases as H  # noqa: E402

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
if gpu.available():
    from spectramr_io import gpu_stage
B = 2
IDS = [f"f{k}" for k in range(B)]


def _shell(name, options):
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    if name in DATASET_LEVEL:  # built from the options the plane hands them, not from attributes
        return lambda subject: nat.plane_stage_apply(Shell(), subject, overrides=dict(options))
    return Shell()


DATASET_LEVEL = H.DATASET_LEVEL | {
    "CentredFit", "DoubleAngleB1", "FixedScale", "NufftAdjointRecon", "_ResampleToReferenceTransform"}  # fmt: skip


def _x(shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, *shape), generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.roll(x, 1, -1))
    return x.to(dtype)


def _acquired():
    from spectramr.data.plane.project.acquired_measurement import AcquiredMeasurement

    x = _x((4, 16, 12, 3), torch.complex64)
    x[..., 1::3, :] = 0
    return AcquiredMeasurement(-1), {"kspace": x}, {"phase_encode_axis": -1}, (), "kspace"


def _rep():
    from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking

    opts = {"acceleration": 4.0, "center_fraction": 0.08, "mode": "independent", "seed": 3,
            "pattern": "cartesian_1d"}  # fmt: skip
    e = {"input": _x((2, 6, 40, 2)), "input_alt": _x((1, 6, 40, 2), seed=1)}
    return ComplementaryRepMasking(**opts), e, opts, (), "input"


def _real(make, entries=None, image="input"):
    def build():
        st = make()
        return st, entries or {"input": _x((2, 9, 8, 5)) + 3.0}, st._plane_options(), (), image

    return build


def _znorm():
    from spectramr.data.plane import intensity

    return intensity.ZNormalization()


def _shelled(name, opts, entries, arrays=(), image="input"):
    def build():
        return _shell(name, opts), entries(), opts, arrays, image

    return build


def _u8():
    return {"input": torch.randint(0, 256, (B, 1, 6, 5, 4), dtype=torch.uint8)}


def _noise_power():
    # The host stage reads k-space-domain images, which a Python subject cannot hold; its stamp
    # is the host math's float32 (K,) array, as the stage writes it into the subject.
    import numpy as np

    def host(subject):
        subject["noise_power"] = np.array(
            [nat.noise_power_ref(subject["_a"].data.numpy())], dtype=np.float32)
        return subject

    entries = {"_a": _x((3, 6, 5, 1), torch.complex64)}
    return host, entries, {"keys": ["_a"], "into": "noise_power"}, (), "_a"



def _espirit():
    from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform

    stage = ESPIRiTSensitivityTransform(acs_size=8, kernel_size=3, keys=("kspace",))
    return (stage, {"kspace": _x((2, 12, 10, 1), torch.complex64)}, stage._plane_options(), (),
            "kspace")


SFC = {"conformal_jacobian": True, "cortex_flatten_grid": True, "glm_design_matrix": True,
       "scanner_id": True, "site_id": True, "field_strength": True, "dc_alpha": 0.5,
       "conformal_map": "mobius", "conformal_mobius_alpha_re": 0.25, "conformal_mobius_alpha_im": -0.5}

CASES = {
    "AcquiredMeasurement": _acquired,
    "ComplementaryRepMasking": _rep,
    "SfcConformalFmriKeys": _shelled(
        "SfcConformalFmriKeys", SFC,
        lambda: {"input": _x((2, 7, 5)), "target": _x((2, 7, 5), torch.float64)},
        arrays=("input", "target")),
    "ZNormalization": _real(_znorm),
    "Crop": _real(lambda: T.Crop((1, 2, 0, 1, 1, 0))),
    "Pad": _real(lambda: T.Pad((1, 2, 0, 1, 1, 0), padding_mode="maximum")),
    "CropOrPad": _real(lambda: T.CropOrPad((6, 10, 5))),
    "CentredFit": _shelled("CentredFit", {"key": "kspace", "order": [0, 1, 2], "shape": [3, 6, 9]},
                           lambda: {"input": _x((1, 4, 4, 4)), "kspace": _x((2, 7, 8),
                                                                           torch.complex64)},
                           arrays=("kspace",)),
    "FixedScale": _shelled("FixedScale", {"keys": ["input"], "divisor": 255.0,
                                          "precision": "single", "compute": None}, _u8),
    "SelectMiddleSlice": _shelled("SelectMiddleSlice", {"include": ["input"]},
                                  lambda: {"input": _x((2, 6, 5, 7))}),
    "_EnsureMinimumSpatialSize": _shelled(
        "_EnsureMinimumSpatialSize", {"min_size": [9, 5, 9]},
        lambda: {"input": _x((2, 6, 5, 7)), "acquired_extent": torch.tensor([[6, 5, 7]] * B)},
        arrays=("acquired_extent",)),
    "SlabToChannel": _shelled("SlabToChannel", {"include": ["input"],
                                                "flatten_when": "depth_above_one"},
                              lambda: {"input": _x((2, 6, 5, 3))}),
    "ComplexToRealTransform": _shelled(
        "ComplexToRealTransform",
        {"keys": ["input"], "interleave": True, "interleaved_dtype": "float32"},
        lambda: {"input": _x((2, 6, 5, 3), torch.complex64)}),
    "CoordinateGridTransform": _shelled(
        "CoordinateGridTransform", {"enabled": True, "normalize": True, "include_batch_dim": False},
        lambda: {"input": _x((1, 6, 5, 3))}),
    "CoilSubset": _shelled(
        "CoilSubset", {"keep": [0, 2], "reference": "full", "non_coil_keys": []},
        lambda: {"input": _x((4, 6, 5, 3), torch.complex64),
                 "target": _x((4, 6, 5, 3), torch.complex64, seed=1),
                 "noise_covariance": _x((4, 4), torch.complex64, seed=2)},
        arrays=("noise_covariance",)),
    "CoilDropout": _shelled(
        "CoilDropout", {"probability": 0.9, "min_coils": 1, "non_coil_keys": []},
        lambda: {"input": _x((4, 6, 5, 3), torch.complex64)}),
    "_KSpaceToInputTransform": _shelled(
        "_KSpaceToInputTransform", {}, lambda: {"kspace": _x((2, 6, 5, 1), torch.complex64)}, image="kspace"),
    "Sim2RankDegradationTransform": _real(
        lambda: H.project().Sim2RankDegradationTransform(axis="gibbs", theta=0.5, phase_encode_axis=-1),
        {"input": _x((2, 16, 12, 1), torch.complex64)}),
    "DigitalTwinDegradation": _real(lambda: H.twin(("b0", "gibbs")), {"kspace": _x((4, 16, 12, 1))},
                                    image="kspace"),
    "KeptMeasurementCheck": _shelled(
        "KeptMeasurementCheck", {},
        lambda: {"measured_kspace": _x((4, 8, 6, 2), torch.complex64),
                 "mask": torch.ones((B, 4, 8, 6, 2)),
                 "sensitivity_complex": _x((4, 8, 6, 2), torch.complex64, seed=1)},
        image="measured_kspace"),
    "KSpaceTruncation": _shelled(
        "KSpaceTruncation", {"size": [4, 3], "kspace_dataset": True},
        lambda: {"input": _x((2, 8, 6, 2)), "kspace": _x((2, 8, 6, 2), torch.complex64, seed=1),
                 "voxel_spacing_mm": torch.tensor([[1.0, 1.5]] * B)},
        arrays=("voxel_spacing_mm",)),
    "_ResampleToReferenceTransform": _shelled(
        "_ResampleToReferenceTransform", {"name": "seg", "reference": "input", "crop_pad": True},
        lambda: {"input": _x((1, 6, 5, 3)),
                 "seg": torch.randint(0, 4, (B, 1, 9, 4, 3), dtype=torch.int16)}),
    "Resample": _real(lambda: T.Resample((1.3, 0.8, 2.1))),
    "Resize": _real(lambda: T.Resize((7, 10, 5))),
    "NoiseGateTransform": _shelled(
        "NoiseGateTransform", {"keys": ["input"], "threshold_percentile": 40.0, "mask_value": 0.0},
        lambda: {"input": torch.randint(0, 9, (B, 1, 5, 4, 3), dtype=torch.int16)}),
    "AcquiredNoisePower": _noise_power,
    "CoilWhitening": _shelled(
        "CoilWhitening", {"source": "scan", "committed_cov": None, "non_coil": []},
        lambda: {"input": _x((3, 6, 5, 2), torch.complex64),
                 "noise_covariance": torch.eye(3, dtype=torch.complex64).expand(B, 3, 3) * 2},
        arrays=("noise_covariance",)),
    "SVDCoilCompressionOnInput": _shelled(
        "SVDCoilCompressionOnInput", {"num_virtual_coils": 2, "calibration_lines": None,
                                      "basis_solver": "svd", "non_coil": []},
        lambda: {"input": _x((4, 6, 5, 2), torch.complex64)}),
    "CoilCombineTransform": _shelled(
        "CoilCombineTransform", {"method": "rss_image", "keys": ["input"],
                                 "sensitivity_key": "sensitivity_complex", "channel_groups": 1,
                                 "real_input": "even_channels_are_pairs",
                                 "pairing": "slice_interleave", "mount": "chain",
                                 "precision": "single"},
        lambda: {"input": _x((4, 8, 6, 2), torch.complex64)}),
    "ESPIRiTSensitivityTransform": _espirit,
    "ForegroundMaskExtractor": _shelled(
        "ForegroundMaskExtractor", {"source_image": "input", "mask_name": "fg", "threshold": 0.1},
        lambda: {"input": _x((2, 9, 8, 5))}),
    "DoubleAngleB1": _shelled(
        "DoubleAngleB1", {"key": "input", "output": "b1_map", "layout": "bart_flip_layout",
                          "flip_deg": 60.0},
        lambda: {"input": _x((4, 6, 5, 2)).abs() + 0.5}),
    "PhysicsInformedMasking": _real(
        lambda: H.project().PhysicsInformedMasking(acceleration=4, mask_direction="y"),
        {"kspace": _x((4, 16, 12, 1))}, image="kspace"),
    "RetrospectiveImageUndersampling": _shelled(
        "RetrospectiveImageUndersampling",
        {"acceleration": 4.0, "center_fraction": 0.08, "mask_type": "equispaced",
         "image_key": "input"},
        lambda: {"input": _x((2, 16, 12, 2)).abs()}),
    "KSpaceNormalizationTransform": _shelled(
        "KSpaceNormalizationTransform",
        {"percentile": 0.99, "eps": 1e-6, "log_scaling": True, "center_fraction": None,
         "scale_domain": "kspace", "phase_encode_axis": None, "scale_reference": "target",
         "patch_dims": "owner_magnitude_shape"},
        lambda: {"kspace": _x((2, 8, 6, 1), torch.complex64)}, image="kspace"),
}  # fmt: skip
CASES.update(H.cases(_shell))
CASES.update(S.cases(_real, _shell, _x))


# Host-held entries a stage reads, per item, beside the tensors (the dataset writes them).
HOST_FIELDS = {
    "KeptMeasurementCheck": {"measurement_grid": [8, 6],
                             "coil_maps_calibration": "acs_size=4;kernel_size=6"},
    "DoubleAngleB1": {"bart_flip_layout": [2, 2]},
}  # fmt: skip


# Entries a case hands the host as label maps rather than scalar images.
LABELS = {"_ResampleToReferenceTransform": {"seg"}, "SmartGeometricStandardization": {"mri"}}


def _subject(entries, arrays, k, name, stamps=None):
    def image(key, v):
        kind = T.LabelMap if key in LABELS.get(name, ()) else T.ScalarImage
        return kind(tensor=v[k].clone())

    fields = {key: v[k].clone() if key in arrays else image(key, v) for key, v in entries.items()}
    extra = {"file_id": IDS[k]} | HOST_FIELDS.get(name, {}) | (stamps or {})
    return T.Subject(**fields, **extra)


@GPU
def test_every_subject_stage_has_a_case() -> None:
    subject = set(gpu_stage.stage_ops()) - set(gpu.transform_ops())
    assert subject - set(CASES) == set(), "Subject stages with no batch-contract case"


@GPU
@pytest.mark.parametrize("name", sorted(CASES))
def test_the_device_batch_is_the_host_collated_batch(name) -> None:
    stage, entries, opts, arrays, image = CASES[name]()
    stamps = H.STAMPS.get(name, [{}] * B)
    host = []
    with warnings.catch_warnings(record=True) as host_warned:
        warnings.simplefilter("always")
        for k in range(B):
            with T.draw_scope(IDS[k], pass_index=0, seed=13):
                host.append(stage(_subject(entries, arrays, k, name, stamps[k])))
    for h in host:  # stamps passed as meta stay with the caller, and need not be on every item
        for key in {k for st in stamps for k in st} - {"file_id"}:
            if key in h:
                del h[key]
    want = nat.plane_collate(host)
    ids = [{"file_id": st["file_id"]} if "file_id" in st else {} for st in stamps]
    given = nat.plane_collate([_subject(entries, arrays, k, name, ids[k]) for k in range(B)])
    batch = {k: _to_device(v) for k, v in given.items()}
    seeds = [nat.plane_draw_seed(13, 0, f, name, "0") for f in IDS]
    meta = [{"file_id": IDS[k], **stamps[k]} for k in range(B)] if name in H.STAMPS else None
    with warnings.catch_warnings(record=True) as dev_warned:
        warnings.simplefilter("always")
        dev = dict(gpu_stage.stage(name, batch, opts, image=image, seeds=seeds, meta=meta).check())
    shown = [[(w.category, str(w.message)) for w in r] for r in (dev_warned, host_warned)]
    assert shown[0] == shown[1], "the device stage's warnings are not the host's"
    assert set(dev) == set(want), (sorted(dev), sorted(want))
    for key, w in want.items():
        d = dev[key]
        if isinstance(w, dict) and "data" in w:
            assert isinstance(d, dict), (key, type(d))
            assert set(d) == set(w), (key, sorted(d), sorted(w))
            for field, wf in w.items():
                _same(f"{key}.{field}", d[field], wf, exact=field == "affine")
            d, w = d["data"], w["data"]
        else:
            _same(key, d, w)
        H.compare(name, key, d, w)


def _to_device(v):
    if torch.is_tensor(v):
        return v.cuda()
    if isinstance(v, dict) and torch.is_tensor(v.get("data")):
        return {**v, "data": v["data"].cuda()}
    return v


def _same(key, d, w, exact=False):
    import numpy as np

    if isinstance(w, np.ndarray):
        w = torch.from_numpy(w)
    if isinstance(d, np.ndarray):
        d = torch.from_numpy(d)
    if torch.is_tensor(w):
        assert torch.is_tensor(d), (key, type(d))
        assert (tuple(d.shape), d.dtype) == (tuple(w.shape), w.dtype), key
        if exact:
            assert torch.equal(d.cpu().view(torch.int64), w.view(torch.int64)), (key, d, w)
    else:
        assert type(d) is type(w) and d == w, (key, d, w)


def test_merge_outputs_is_the_one_builder_of_image_dicts() -> None:
    """Plan.like picks the dict a new image copies; data, affine and dotted host fields go on top;
    an affine for a key with no image and no like row makes a fresh dict."""
    from spectramr_io import gpu_stage

    aux = {"data": 0, "affine": 1, "type": ["label", "label"], "path": ["", ""]}
    res = {"aux": aux}
    out = {"input": "x", "input.affine": "eye", "aux": "y", "plain": "z", "alias": "w",
           "keep": "v", "keep.affine": "a2"}  # fmt: skip
    host = [("input.type", ("intensity",)), ("input.path", ("",)), ("n", (3,))]
    like = [("alias", "aux", "intensity"), ("keep", "aux", ""), ("ghost", "absent", "label")]
    gpu_stage._merge_outputs(res, {"aux": aux}, out, host, like, 2)
    assert res["input"] == {"data": "x", "affine": "eye", "type": ["intensity"], "path": [""]}
    assert res["aux"] == {**aux, "data": "y"}
    assert res["alias"] == {**aux, "data": "w", "type": ["intensity", "intensity"]}
    assert res["keep"] == {**aux, "data": "v", "affine": "a2"}
    assert "ghost" not in res
    assert res["plain"] == "z" and res["n"].tolist() == [3]


@GPU
def test_an_array_list_option_reaches_the_stage_as_its_tensors() -> None:
    """A spec's `ArrayList` option (BundleMultiEcho's read echoes) is split off as a resource,
    not refused as a value with no plane form."""
    from spectramr_io import gpu_stage

    if "BundleMultiEcho" not in gpu_stage.stage_ops():
        pytest.skip("no CUDA BundleMultiEcho on this build")
    e = [torch.arange(6, dtype=torch.int16).reshape(1, 2, 3), torch.ones((1, 2, 3), dtype=torch.float64)]
    opts = {"echoes": e, "compute": "float32", "te_len": 2, "validate": True}
    dev = gpu_stage.stage("BundleMultiEcho", {"aux": torch.zeros((2, 1, 1, 1, 1), device="cuda")}, opts)
    assert dev["input"]["data"].shape == (2, 2, 3, 2, 1)
    assert dev["input"]["data"][:, 0, :, :, 0].cpu().equal(torch.tensor([[0.0, 3], [1, 4], [2, 5]]).expand(2, 3, 2))
    assert dev["n_echoes"].tolist() == [2, 2]


# Device-only batch entries the host collate never holds: the masked modes read the mask the
# host computes from `masking_method` as `<image>.mask` (bool / uint8, the image's shape).
DEVICE_ONLY = {"input.mask"}


@GPU
@pytest.mark.parametrize("name", ["ZNormalization", "RescaleIntensity"])
def test_a_masked_mode_keeps_the_host_batch_and_names_its_mask(name) -> None:
    stage = getattr(T, name)(masking_method="brain")
    x, brain = _x((1, 9, 8, 5)), (_x((1, 9, 8, 5), seed=1) > 0).to(torch.int16)
    entries = {"input": x, "brain": brain}
    subjects = [T.Subject(input=T.ScalarImage(tensor=x[k].clone()),
                          brain=T.LabelMap(tensor=brain[k].clone()), file_id=IDS[k])
                for k in range(B)]  # fmt: skip
    want = nat.plane_collate([stage(s) for s in subjects])
    batch = {k: _to_device(v) for k, v in nat.plane_collate(subjects).items()}
    batch["input.mask"] = entries["brain"].bool().cuda()
    res = gpu_stage.stage(name, batch, stage._plane_options(), image="input").check()
    assert set(res) - DEVICE_ONLY == set(want), (sorted(res), sorted(want))
    assert res.provenance["mask_source"] == "input.mask"
    unmasked = gpu_stage.stage(name, batch, {**stage._plane_options(), "masked": False})
    assert "mask_source" not in unmasked.provenance

