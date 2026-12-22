"""How ``spectramr_io.solvers`` lays out a call that no foundation method makes: coupled axes, a
method's own arrays and an image series."""

import pytest

torch = pytest.importorskip("torch")
from spectramr_io import solvers


def coupled_row():
    """A row as a multi-echo, multi-flip-angle method would declare it."""
    row = solvers.solver_meta("cg_sense")
    basis = {"dtype": "complex64", "rank": 2, "required": True, "doc": ""}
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
    for name in solvers.list_solvers():
        m = solvers.solver_meta(name)
        assert m["outputs"] and m["task"] in ("reconstruction", "parameter_mapping"), name
        assert m["workflows"] and "mri_spectroscopy" not in m["workflows"], name
    # A method that takes one image at a time serves every reconstructing regime.
    for name in ("zero_filled", "cg_sense", "l1_wavelet", "l1_image"):
        m = solvers.solver_meta(name)
        assert m["outputs"] == [("image", "complex64", "as_input")]
        assert m["task"] == "reconstruction" and m["coupled"] == [] and m["arrays"] == {}
        assert len(m["workflows"]) == 8
