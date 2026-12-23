"""How ``spectramr_io.solvers`` lays out a call that no foundation method makes: coupled axes, a
method's own arrays and an image series."""

import inspect

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import CALIBRATED, fft2c, line_mask, m4raw, sense_methods, synthetic
from spectramr_io import solvers


def coupled_row():
    """A row as a multi-echo, multi-flip-angle method would declare it."""
    row = solvers.solver_meta("cg_sense")
    basis = {"dtype": "complex64", "rank": 2, "required": True, "per_item": False, "doc": ""}
    return row | {"coupled": ["echo", "flip_angle"], "arrays": {"basis": basis}}


def test_a_call_splits_coupled_axes_and_carries_the_methods_arrays():
    from spectramr_io.solvers.call import Call

    k = torch.randn(3, 5, 2, 4, 8, 6, dtype=torch.complex64)
    maps, basis = k[:, :1, :1], torch.randn(10, 4, dtype=torch.complex64)
    per_echo = torch.ones(5, 1, 1, 6)
    of = lambda row, k, mask, **own: Call.of(  # noqa: E731
        row, k, mask, maps, None, None, None, own, map_sets=False
    )
    c = of(coupled_row(), k, per_echo, basis=basis)
    s = c.shapes
    assert (c.lead, s["dims"], s["axes"]) == ((3,), [3, 10, 1, 4, 8, 6], [5, 2])
    assert (s["maps"], s["mask"], s["arrays"]) == ((3, 1), (1, 10), [("basis", [10, 4])])
    assert c.mask.shape == (1, 5, 2, 8, 6)  # spread over the flip angles it is shared by
    with pytest.raises(ValueError, match="flip_angle"):
        of(coupled_row(), k[0, 0], per_echo[0])
    with pytest.raises(TypeError, match="basis must be a complex64"):
        of(coupled_row(), k, per_echo, basis=basis.real)
    with pytest.raises(ValueError, match="basis holds a NaN"):
        of(coupled_row(), k, per_echo, basis=basis * float("nan"))
    with pytest.raises(ValueError, match="does not read the array te"):
        solvers.solve("cg_sense", k[0], mask=per_echo, maps=maps[0], arrays={"te": torch.ones(5)})


def test_an_image_series_is_one_coil_and_needs_no_mask():
    from spectramr_io.solvers.call import Call

    row = coupled_row() | {"input_domain": "image", "arrays": {}}
    x = torch.randn(3, 5, 2, 8, 6, dtype=torch.complex64)
    c = Call.of(row, x, None, None, None, None, None, map_sets=False)
    assert c.shapes["dims"] == [3, 10, 1, 1, 8, 6] and c.shapes["inputs"] == []
    assert c.root().shape == (1, 1, 8, 6) and bool((c.root() == 1).all())


def test_a_row_says_what_it_returns_and_which_regimes_it_serves():
    for name in sense_methods(solvers):
        m = solvers.solver_meta(name)
        if m["input_domain"] != "kspace":
            continue
        assert m["outputs"] and m["task"] == "reconstruction", name
        assert m["workflows"] and "mri_spectroscopy" not in m["workflows"], name
        assert bool(m["arrays"]) == (m["trajectory"] == "non_cartesian" or name == "muse"), name
    for name in CALIBRATED:
        assert solvers.solver_meta(name)["outputs"] == [("kspace", "complex64", "as_input")]
    # A method that takes one image at a time serves every reconstructing regime.
    for name in ("zero_filled", "cg_sense", "l1_wavelet", "l1_image"):
        m = solvers.solver_meta(name)
        assert m["outputs"] == [("image", "complex64", "as_input")]
        assert m["task"] == "reconstruction" and m["coupled"] == [] and m["arrays"] == {}
        assert len(m["workflows"]) == 8 and "mri_spectroscopy" not in m["workflows"]


def adjoint(k, mask, maps):
    return (maps.conj() * fft2c(mask * k, inverse=True)).sum(-3)


@pytest.mark.parametrize("name", ["cg_sense", "l1_image"])
def test_the_adjoint_replaces_kspace(name):
    k, maps = synthetic(items=2)
    mask = line_mask(48, 2, 8)
    b = adjoint(k, mask, maps)
    kw = {"mask": mask, "maps": maps, "max_iter": 20} | ({"lam": 0.01} if name[0] == "l" else {})
    full, r = solvers.solve(name, k, **kw), solvers.solve(name, adjoint=b, **kw)
    assert (r.image - full.image).abs().max() < 1e-5 * full.image.abs().max()
    assert r.info["data_residual"].isnan().all()
    assert (full.info["objective_constant"], r.info["objective_constant"]) == (
        "included",
        "omitted",
    )
    constant = (mask * k).abs().double().square().sum((1, 2, 3)) / 2
    gap = full.info["objective"] - r.info["objective"]
    assert torch.allclose(gap, constant, rtol=1e-4)
    with pytest.raises(ValueError, match="either kspace or adjoint"):
        solvers.solve(name, k, adjoint=b, **kw)
    with pytest.raises(ValueError, match="either kspace or adjoint"):
        solvers.solve(name, **kw)
    with pytest.raises(ValueError, match="maps must be"):
        solvers.solve(name, adjoint=b[..., :40], **kw | {"mask": mask[:, :40]})
    with pytest.raises(ValueError, match="does not read adjoint"):
        solvers.solve("zero_filled", adjoint=b, mask=mask, maps=maps)


def test_strict_sees_the_weights_and_a_single_coil():
    k, maps = synthetic(items=1)
    full, keep = torch.ones(64, 48), torch.zeros(64, 48)
    keep[:, ::4] = 1
    with pytest.raises(ValueError, match="l1_image needs incoherence"):
        solvers.solve("l1_image", k, mask=full, weights=keep, maps=maps, lam=0.01, strict=True)
    eighth = torch.zeros(1, 48)
    eighth[:, ::8] = 1
    with pytest.raises(ValueError, match="cg_sense needs g_factor_p95"):
        solvers.solve("cg_sense", k[:, :1], mask=eighth, strict=True)
    dots = (torch.rand(64, 48) < 0.5).float()
    q = solvers.check("cg_sense", k, mask=dots, maps=maps, strict=True)["quality"]
    assert q["g_factor_p95"]["value"] is None and q["g_factor_p95"]["ok"] is None


def g_factor_p95(maps, r):
    """Pruessmann 1999, Eq. 13, for lines on the last axis, over pixels of half the peak power."""
    c, h, w = maps.shape
    w = w // r * r
    e = maps[..., :w].numpy().astype(np.complex128).reshape(c, h, r, w // r)
    gram = np.einsum("chaq,chbq->hqab", e.conj(), e)
    power = np.einsum("hqaa->hqa", gram).real
    ridge = 1e-6 * power.mean(-1)
    ridge[ridge == 0] = 1
    inverse = np.linalg.inv(gram + ridge[..., None, None] * np.eye(r))
    g = np.sqrt(np.einsum("hqaa->hqa", inverse).real * power)
    return np.percentile(g[power >= power.max() / 2], 95)


@pytest.mark.parametrize("r", [2, 3, 4])
def test_the_g_factor_of_m4raw_is_eq_13_along_either_axis(r):
    k, maps = m4raw()
    line = torch.zeros(1, 256)
    line[:, ::r] = 1
    for mask, m in ((line, maps[0]), (line.mT, maps[0].mT)):
        q = solvers.check("cg_sense", k, mask=mask, maps=maps)["quality"]["g_factor_p95"]
        want = g_factor_p95(m, r)
        print(f"g-factor p95 of M4Raw at R = {r}: {q['value']:.3f}, all lines {want:.3f}")
        # A quarter of the points along each line, and R need not divide 256.
        assert abs(q["value"] / want - 1) < 0.1


def test_an_array_is_given_per_item_or_for_all():
    from spectramr_io.solvers.call import Call

    row = solvers.solver_meta("cg_sense")
    b0 = {"dtype": "float32", "rank": 2, "required": True, "per_item": True, "doc": ""}
    row["arrays"] = {"b0": b0}
    k, maps = torch.randn(3, 5, 4, 8, 6, dtype=torch.complex64), None
    maps = k[:1, :1]
    mask = torch.ones(8, 6)
    of = lambda t: Call.of(row, k, mask, maps, None, None, None, {"b0": t}, map_sets=False)  # noqa: E731
    each, shared = torch.randn(3, 5, 8, 6), torch.randn(8, 6)
    assert of(each).shapes["arrays"] == [("b0", [15, 8, 6])]
    assert of(shared).shapes["arrays"] == [("b0", [1, 8, 6])]
    slices = of(each[:1])
    assert slices.shapes["arrays"] == [("b0", [15, 8, 6])]
    assert torch.equal(slices.arrays["b0"].reshape(3, 5, 8, 6), each[:1].expand(3, 5, 8, 6))
    with pytest.raises(ValueError, match="leading dims of b0"):
        of(torch.randn(2, 5, 8, 6))


def test_no_parameter_has_the_name_of_an_argument_of_solve():
    """``solve`` would swallow it."""
    taken = set(inspect.signature(solvers.solve).parameters)
    for name in solvers.list_solvers():
        assert not taken & set(solvers.solver_meta(name)["parameters"]), name
