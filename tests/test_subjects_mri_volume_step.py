"""The stages on whole volumes by their public names: alone, in a ``Compose`` and as a batch."""

from __future__ import annotations

import functools
import subprocess
import sys

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _volume_samples import OPTIONS, affine, head, linked, stage, subject, write_template
from spectramr_io.gpu_chain import PlaneKey, UnevenBatchError
from spectramr_io.subjects.batch_steps import run_with_batch_steps
from spectramr_io.subjects.image_names import share_names
from spectramr_io.subjects.mri.volume_step import outlined_chain, regridding_steps

NAMES = sorted(OPTIONS)


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> str:
    return write_template(tmp_path_factory.mktemp("template") / "t1.nii")


@pytest.fixture(autouse=True)
def no_spectramr(monkeypatch):
    monkeypatch.setitem(sys.modules, "spectramr", None)


def test_every_stage_loads_where_spectramr_cannot_be_imported():
    code = (
        "import sys; sys.modules['spectramr'] = None; import spectramr_io as sio; "
        f"print(all(issubclass(getattr(sio, n), sio.Transform) for n in {NAMES}))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.split()[-1] == "True"


@pytest.fixture(scope="module")
def alone(template):
    """The stage on sample 0, run once for the tests that compare with it."""

    @functools.cache
    def run(name):
        return stage(name, template)(subject(name))

    return run


def _key(samples):
    return PlaneKey(None, 0, samples)


@pytest.mark.parametrize("name", NAMES)
def test_a_stage_gives_one_result_alone_in_a_loader_and_as_a_batch(name, template, alone):
    step, given = stage(name, template), subject(name)
    out = alone(name)
    changed = "target" if name == "BrainExtraction" else "input"
    assert not torch.equal(out[changed].data, given[changed].data)
    pair = [given, subject(name, 1)]
    raw, [want] = (
        sio.SubjectsLoader(sio.SubjectsDataset(pair, transform=chain), batch_size=2)
        for chain in (None, sio.Compose([step]))
    )
    assert torch.equal(given["input"].data, subject(name)["input"].data)
    for key, value in out.items():
        if hasattr(value, "affine"):
            assert torch.equal(want[key]["data"][0], value.data), key
            np.testing.assert_allclose(want[key]["affine"][0], value.affine)
            assert want[key]["type"][0] == value.type
        elif torch.is_tensor(value):
            assert torch.equal(want[key][0], value), key
    nested = sio.Compose([sio.Compose([step])])
    done = run_with_batch_steps(nested, next(iter(raw)), key=_key(["a", "b"]))
    assert {*done} == {*want} and done.draws == [0, 0]
    for key, value in want.items():
        got, value = (v["data"] if isinstance(v, dict) else v for v in (done[key], value))
        assert torch.equal(got, value) if torch.is_tensor(value) else got == value, key


@pytest.mark.parametrize("name", NAMES)
def test_an_outline_has_the_shapes_and_grids_of_the_stage(name, template, alone):
    ran = alone(name)
    drawn = outlined_chain(sio.Compose([stage(name, template)]))(subject(name))
    assert {*ran} == {*drawn}
    for key, image in ran.items():
        if hasattr(image, "affine"):
            assert image.data.shape == drawn[key].data.shape, key
            np.testing.assert_allclose(image.affine, drawn[key].affine)


def test_the_steps_that_change_the_grid_are_named(template):
    chain = sio.Compose([stage(n, template) for n in NAMES])
    assert [type(m).__name__ for m in regridding_steps(chain)] == [
        "CanonicalOrientation", "NormaliseToTemplate", "RegisterToReference",
    ]  # fmt: skip
    assert regridding_steps(None) == [] and outlined_chain(sio.Compose([])) is None


def test_every_name_of_a_defaced_image_is_cleared():
    given = linked()
    out = sio.Deface()(given)
    gone = out["target"].data == 0
    assert gone.float().mean() > 0.05
    for name in ("image", "kspace", "input"):
        assert float(out[name].data[gone].abs().max()) == 0, name
    assert given.one_image is None and out.one_image is None


def test_a_subject_made_without_its_constructor_runs_a_chain():
    bare = sio.Subject.__new__(sio.Subject)
    for name, image in linked().items():
        bare[name] = image
    bare.applied_transforms = []
    for chain in (sio.Flip(0), sio.Compose([sio.SpatialSmoothing(9.0)])):
        assert set(chain(bare)) == set(bare)


def test_an_image_replaced_after_a_chain_is_an_image_apart():
    step = sio.SpatialSmoothing(9.0)
    out = sio.Compose([step])(linked())
    assert torch.equal(out["image"].data, out["input"].data)
    other = sio.ScalarImage(tensor=torch.rand(out["image"].data.shape), affine=affine())
    out.add_image(other, "image")
    assert torch.equal(step(out)["image"].data, other.data)


def test_a_batch_may_tell_the_names_of_one_image_by_another_batch():
    [batch] = sio.SubjectsLoader(sio.SubjectsDataset([linked()]))
    share_names(batch, [linked()])
    chain, apart = sio.Compose([sio.SpatialSmoothing(9.0)]), dict(batch)
    apart["image"] = {**batch["image"], "data": batch["image"]["data"].clone()}
    for source, together in ((None, True), (apart, False)):
        out = run_with_batch_steps(chain, batch, key=_key(["a"]), source=source)
        assert torch.equal(out["image"]["data"], out["input"]["data"]) is together
        assert torch.equal(out["kspace"]["data"], out["input"]["data"])


def test_a_stage_before_it_makes_each_name_an_image_of_its_own():
    with pytest.raises(ValueError, match="would keep the face"):
        sio.Compose([sio.ZNormalization(), sio.Deface()])(linked())


def test_rows_of_unlike_shapes_are_left_to_a_run_item_by_item():
    x, turn = torch.rand(1, 8, 9, 10), np.eye(4)[:, [1, 0, 2, 3]]
    batch = {
        "input": {
            "data": torch.stack([x, x]),
            "affine": torch.as_tensor(np.stack([np.diag([2.0, 2, 2, 1]), turn])),
            "type": ["intensity"] * 2,
        }
    }
    with pytest.raises(UnevenBatchError, match="unlike shapes"):
        sio.CanonicalOrientation().apply_device_batch(batch, batch)


def test_a_keep_has_no_device_form():
    tree = sio.Compose([sio.Compose([sio.Deface()], keep={"input": "raw"})])
    with pytest.raises(NotImplementedError, match="no device form"):
        run_with_batch_steps(tree, {}, key=_key(["a"]))


@pytest.mark.parametrize(
    "tree", [lambda s: sio.OneOf([s]), lambda s: sio.Compose([s], p=0.5)], ids=["one_of", "gate"]
)
def test_a_gate_and_a_choice_run_as_on_the_host(tree):
    chain, ids = tree(sio.SpatialSmoothing(9.0)), list("abcdef")
    [batch] = sio.SubjectsLoader(sio.SubjectsDataset([linked()] * len(ids)), batch_size=len(ids))
    share_names(batch, [linked()] * len(ids))
    got = run_with_batch_steps(chain, batch, key=PlaneKey(3, 0, ids))
    for k, sample in enumerate(ids):
        with sio.draw_scope(sample, seed=3):
            want = chain(linked())
        assert got.draws[k] == want._plane_draws
        for name in ("image", "kspace", "input", "target"):
            assert torch.equal(got[name]["data"][k], want[name].data), (k, name)


WRONG_OPTIONS = [
    ("BrainExtraction", {"threshold": 1.0}, "threshold must be"),
    ("BrainExtraction", {"iterations": 2.5}, "iterations must be"),
    ("Deface", {"apply_to": ["input"]}, "a face left"),
    ("Deface", {"fill": float("nan")}, "fill finite"),
    ("DiffusionMotionCorrection", {"kind": "quadratic"}, "'affine', 'rigid'"),
    ("DiffusionMotionCorrection", {"reference": -1}, "reference must be a whole number >= 0"),
    ("GibbsUnringing", {"axes": [0, 0]}, "in-plane voxel axes"),
    ("GibbsUnringing", {"images": []}, "names no image"),
    ("GibbsUnringing", {"window": [3, 1]}, "first <= last"),
    ("N4BiasFieldCorrection", {"images": ["input", "input"]}, "twice"),
    ("N4BiasFieldCorrection", {"mesh": [1, 1]}, "one count per voxel axis"),
    ("N4BiasFieldCorrection", {"noise": 0}, "noise must be a positive number"),
    ("NormaliseToTemplate", {"template": "/no/such.nii"}, "no template ships"),
    ("NormaliseToTemplate", {"apply_to": ["input"]}, "always moves"),
    ("NormaliseToTemplate", {"mask": "brain_mask"}, "needs template_mask"),
    ("RegisterToReference", {"metric": "ncc"}, "metric must be one of"),
    ("RegisterToReference", {"moving": ["target"]}, "other than the reference"),
    ("SeriesMotionCorrection", {"target": "both"}, "'follow', 'own', 'keep'"),
    ("SliceTimingCorrection", {"times": []}, "names no slice"),
    ("SliceTimingCorrection", {"times": [0.0, 2.0]}, "below the repetition time"),
    ("SliceTimingCorrection", {"slice_axis": None}, "needs slice_axis"),
    ("SpatialSmoothing", {"fwhm_mm": True}, "fwhm_mm must be"),
    ("SusceptibilityUnwarp", {"like_up": ["target"]}, "one phase-encode direction"),
]


@pytest.mark.parametrize(("name", "options", "match"), WRONG_OPTIONS)
def test_a_wrong_option_is_refused_when_the_stage_is_built(name, options, match, template):
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        stage(name, template, **options)


WRONG_SAMPLES = [
    ("SeriesMotionCorrection", {"reference": 9}, {}, "has 3 volumes"),
    ("SeriesMotionCorrection", {"target": None}, {}, "say in `target`"),
    ("SliceTimingCorrection", {"tr_s": 3.0}, {"tr": torch.tensor(2.0)}, "the sample's tr"),
    ("SliceTimingCorrection", {"tr_s": None}, {}, "no repetition time"),
    ("SliceTimingCorrection", {"times": "sidecar"}, {}, "no source_path"),
    ("SusceptibilityUnwarp", {"axis": 0}, {}, "contradicts"),
    ("SusceptibilityUnwarp", {}, {"phase_encode_axis": None}, "declare axis"),
    ("DiffusionMotionCorrection", {}, {"b_vectors": None}, "no b_values and b_vectors"),
    ("CanonicalOrientation", {}, {"b_vectors": torch.zeros(1, 3)}, "gradient directions"),
    ("NormaliseToTemplate", {"apply_to": []}, {}, "would stay on the scan's grid"),
    ("N4BiasFieldCorrection", {"field_from": "echo2"}, {}, "no image 'echo2'"),
]


@pytest.mark.parametrize(("name", "options", "entries", "match"), WRONG_SAMPLES)
def test_a_sample_the_stage_cannot_serve_is_refused(name, options, entries, match, template):
    given = subject(name)
    for key, value in entries.items():
        given[key] = value
    with pytest.raises(ValueError, match=match):
        stage(name, template, **options)(given)


def test_an_image_that_cannot_be_placed_is_refused():
    x, elsewhere = head()[None], affine((5.0, 0.0, 0.0))
    for image, match in (
        (sio.ScalarImage(tensor=x), "identity affine"),
        (sio.ScalarImage(tensor=x[..., :2], affine=affine()), "whole volume"),
        (sio.LabelMap(tensor=x, affine=affine()), "label map"),
        (sio.ScalarImage(tensor=torch.complex(x, x), affine=affine()), "is complex"),
    ):
        given = subject()
        given.add_image(image, "input")
        with pytest.raises(ValueError, match=match):
            sio.RegisterToReference()(given)
    given = subject()
    given["target"].affine = elsewhere
    with pytest.raises(ValueError, match="not on the grid"):
        sio.Deface()(given)
