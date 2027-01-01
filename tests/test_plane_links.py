"""Dataset links kept from the item to the batch: keys a subject serves over one buffer
(``input``/``measured_kspace``, ``target``/``kspace``) come out of ``ComplementaryRepMasking`` and
``KSpaceNormalizationTransform`` as one tensor, are stacked once by the native collate, and stay
one region when pinned. Every value is bitwise that of the same subjects with each key in its own
buffer, which is the path without links. Wherever Python code may write in place (a Python
``apply_transform``, a ``collate_fn``, the result of a copying call) each key has its own buffer
again, so a write on one key never reaches its link."""

from __future__ import annotations

import pytest
import torch

io = pytest.importorskip("spectramr_io")
T = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
from spectramr.data.plane._native import native
from spectramr_io import transfer

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="pinning needs CUDA")
PAIRS = (("measured_kspace", "input"), ("kspace", "target"))
NORM = {"percentile": 0.99, "eps": 1e-6, "log_scaling": True, "center_fraction": None,
        "scale_domain": "kspace", "phase_encode_axis": None, "scale_reference": "target",
        "patch_dims": "owner_magnitude_shape"}  # fmt: skip


def _norm():
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = "KSpaceNormalizationTransform"

        def _plane_options(self):
            return dict(NORM)

    return Shell()


def _transform():
    from spectramr.data.plane.project.complementary_rep_masking import ComplementaryRepMasking

    rep = ComplementaryRepMasking(acceleration=4.0, center_fraction=0.08, mode="independent",
                                  seed=3, pattern="cartesian_1d")  # fmt: skip
    return T.Compose([rep, _norm()])


def _subjects(linked: bool, n: int = 4) -> list:
    out = []
    for i in range(n):
        g = torch.Generator().manual_seed(11 + i)
        x, t = (torch.randn(2, 6, 16, 2, dtype=torch.complex64, generator=g) for _ in "xt")
        s = T.Subject(
            input=T.ScalarImage(tensor=x),
            measured_kspace=T.ScalarImage(tensor=x if linked else x.clone()),
            target=T.ScalarImage(tensor=t),
            kspace=T.ScalarImage(tensor=t if linked else t.clone()),
            file_id=f"f{i}",
        )
        s._plane_links = [(a, b) for a, b in PAIRS]
        out.append(s)
    return out


def _data(v):
    return v["data"] if isinstance(v, dict) else v


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    return torch.view_as_real(t).view(torch.uint8) if t.is_complex() else t.view(torch.uint8)


def _assert_bitwise(got: dict, want: dict) -> None:
    assert list(got) == list(want)
    for k in got:
        a, b = _data(got[k]), _data(want[k])
        if isinstance(a, torch.Tensor):
            assert a.shape == b.shape and a.dtype == b.dtype, k
            assert torch.equal(_bits(a), _bits(b)), k
        else:
            assert a == b, k


def _region(batch: dict, k: str) -> tuple[int, int]:
    d = _data(batch[k])
    return d.untyped_storage().data_ptr(), d.data_ptr()


def _assert_linked(batch: dict, linked: bool) -> None:
    for a, b in PAIRS:
        same = _region(batch, a) == _region(batch, b)
        assert same == linked, (a, b)


@pytest.mark.parametrize("fresh", [False, True], ids=["copying", "fresh"])
@pytest.mark.parametrize("linked", [False, True])
def test_the_stages_hand_back_one_tensor_per_kept_link(linked, fresh):
    from spectramr_io.subjects.compose import call_fresh

    s = _subjects(linked, 1)[0]
    s = call_fresh(_transform(), s) if fresh else _transform()(s)
    for a, b in PAIRS:
        x, y = s[a].data, s[b].data
        assert (x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()) == (
            # rep masking serves its masked input under both; a copying call's result is the
            # caller's to write, so it splits every link
            fresh and (linked or a == "measured_kspace")
        )
        assert torch.equal(_bits(x), _bits(y))


def _pass(linked: bool, collate=None, pin: bool = False) -> list[dict]:
    ds = T.SubjectsDataset(_subjects(linked), transform=_transform())
    live = native.plane_item_pass(ds, True, [[0, 1], [2, 3]], 0, 5, None, 0, 1, collate, pin=pin)
    return list(live)


def _image_collate(samples):
    return native.collate_image("image", samples)


@pytest.mark.parametrize("collate", [None, _image_collate], ids=["native", "image"])
def test_the_item_pass_stacks_a_link_once_and_the_values_do_not_change(collate):
    got, want = _pass(True, collate), _pass(False, collate)
    for g, w in zip(got, want, strict=True):
        _assert_bitwise(g, w)
        # A collate_fn may write its samples: each key reaches it in its own buffer.
        _assert_linked(g, collate is None)
        # Without the dataset's link only rep masking's own pair shares a buffer.
        assert _region(w, "kspace") != _region(w, "target")


@cuda
@pytest.mark.parametrize("collate", [None, _image_collate], ids=["native", "image"])
def test_a_pinned_batch_keeps_one_region_per_link(collate):
    got, want = _pass(True, collate, pin=True), _pass(False, collate)
    for g, w in zip(got, want, strict=True):
        _assert_bitwise(g, w)
        for a, b in PAIRS:
            assert _data(g[a]).is_pinned()
            assert (_data(g[a]).data_ptr() == _data(g[b]).data_ptr()) == (collate is None)
        moved = transfer.to_device(g, "cuda")
        for a, b in PAIRS:
            assert (_data(moved[a]).data_ptr() == _data(moved[b]).data_ptr()) == (collate is None)


def _items(n=3, shape=(2, 5, 4, 1)):
    g = torch.Generator().manual_seed(2)
    return [torch.randn(*shape, generator=g) for _ in range(n)]


def test_the_image_collate_shares_only_what_every_sample_shares():
    xs = _items()
    linked = [{"a": x, "b": x, "c": x.clone()} for x in xs]
    got = native.collate_image("image", linked)
    assert got["a"] is got["b"] and got["c"] is not got["a"]
    assert got["a"].untyped_storage().data_ptr() != got["c"].untyped_storage().data_ptr()
    assert torch.equal(got["a"], torch.stack(xs)) and torch.equal(got["c"], got["a"])
    partial = [{"a": x, "b": x if i else x.clone()} for i, x in enumerate(xs)]
    got = native.collate_image("image", partial)
    assert got["a"] is not got["b"] and torch.equal(got["a"], got["b"])


def test_the_image_collate_shares_the_padding_record_and_respects_out():
    xs = [torch.randn(1, 4, 3 + i, 1) for i in range(3)]
    batch = [{"a": x, "b": x} for x in xs]
    got = native.collate_image("image", batch)
    assert got["a"] is got["b"] and got["a_padding"] is got["b_padding"]
    out = {"b": torch.empty(3, 1, 4, 5, 1)}
    got = native.collate_image("image", batch, None, out)
    assert got["b"] is out["b"] and got["a"] is not got["b"]
    assert torch.equal(got["a"], got["b"])


def test_materialising_a_copy_gives_every_linked_key_its_own_buffer():
    s = _subjects(True, 1)[0]
    c = s._plane_copy(False)
    c._plane_materialize()
    regions = {_region(c, k) for k in ("input", "measured_kspace", "target", "kspace")}
    assert len(regions) == 4 and not regions & {_region(s, k) for k in ("input", "target")}
    for a, _ in PAIRS:
        assert torch.equal(_bits(c[a].data), _bits(s[a].data))


def _add_in_place(key: str):
    """Planted: a Python ``apply_transform`` that writes one key's tensor in place."""
    from spectramr_io.subjects.transform import Transform

    class AddInPlace(Transform):
        def apply_transform(self, subject):
            subject[key].data.add_(1)
            return subject

    return AddInPlace()


def _images(s) -> dict:
    return {k: _bits(s[k].data).clone() for k in ("input", "measured_kspace", "target", "kspace")}


@pytest.mark.parametrize("fresh", [False, True], ids=["copying", "fresh"])
@pytest.mark.parametrize("native_first", [False, True], ids=["item", "hand-back"])
def test_a_python_write_on_one_key_does_not_reach_its_link(fresh, native_first):
    from spectramr_io.subjects.compose import call_fresh

    # "hand-back": the norm leaves each link on one buffer before the Python step sees it.
    steps = [_norm(), _add_in_place("input")] if native_first else [_add_in_place("input")]
    run = (lambda s: call_fresh(T.Compose(steps), s)) if fresh else T.Compose(steps)
    got, want = (_images(run(_subjects(linked, 1)[0])) for linked in (True, False))
    _assert_bitwise(got, want)
    source = _subjects(True, 1)[0]
    raw = _images(source)
    run(source)
    _assert_bitwise(_images(source), raw)


@pytest.mark.parametrize("linked", [False, True])
def test_a_collate_fn_writing_one_key_does_not_reach_its_link(linked):
    def collate(samples):
        samples[0]["input"].data.add_(1)
        return native.collate_image("image", samples)

    got, want = _pass(linked, collate)[0], _pass(linked, _image_collate)[0]
    assert not torch.equal(_bits(got["input"]), _bits(want["input"]))
    _assert_bitwise({k: v for k, v in got.items() if k != "input"},
                    {k: v for k, v in want.items() if k != "input"})  # fmt: skip
