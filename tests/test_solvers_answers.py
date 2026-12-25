"""``spectramr_io.solvers`` on the host: what comes back with an answer or instead of one, for every
method: refusals by name, ``no_signal``, the quality warnings and the residual of the returned iterate.
"""

import logging

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import (
    CALIBRATED,
    any_call,
    call_of,
    line_mask,
    required_options,
    sense_methods,
    synthetic,
)
from spectramr_io import coverage, solvers

#: The methods that reconstruct k-space; the voxelwise fits are held in ``test_solvers_fit*.py``.
RECON = sense_methods(solvers)


def test_an_item_without_a_sample_or_without_maps():
    k, maps = synthetic(items=2)
    mask, w = torch.ones(2, 64, 48), torch.ones(2, 64, 48)
    mask[1] = 0
    with pytest.raises(ValueError, match="item 1 has no sample"):
        solvers.solve("cg_sense", k, mask=mask, maps=maps)
    mask[1, :, :24], w[1, :, :24] = 1, 0
    with pytest.raises(ValueError, match="mask times weights"):
        solvers.solve("cg_sense", k, mask=mask, maps=maps, weights=w)
    maps[0] = 0
    r = solvers.solve("cg_sense", k, mask=torch.ones(64, 48), maps=maps)
    assert r.status() == ["no_signal", "converged"] and not r.image[0].any()


@pytest.mark.parametrize("name", [*RECON, *CALIBRATED])
def test_an_item_with_all_zero_data_has_no_signal_and_a_zero_image(name):
    k, maps = synthetic(items=2)
    k = k.clone()
    k[0] = 0
    kw = required_options(name)
    if "x_init" in solvers.solver_meta(name)["optional"]:
        kw["x_init"] = torch.ones(2, 64, 48, dtype=torch.complex64)
    data, kwargs = call_of(solvers, name, k, line_mask(48, 2, 8), maps, **kw)
    r = solvers.solve(name, data, **kwargs)
    assert r.status()[0] == "no_signal" != r.status()[1]
    image = r.outputs["kspace" if "kspace" in r.outputs else "image"]
    assert not image[0].any() and image[1].any()


def test_maps_of_two_sets_need_map_sets():
    """``(2, C, H, W)`` maps of two items are one per item, the documented shape; nothing in them
    tells two sets apart from that, so ``map_sets=True`` has to be said. For another number of items
    they are refused."""
    k, maps = synthetic(items=2)
    maps[1] *= torch.polar(torch.ones(64, 48), torch.linspace(0, 3, 48).expand(64, 48))
    mask = line_mask(48, 2, 8)
    r = solvers.solve("cg_sense", k, mask=mask, maps=maps)
    for i in range(2):
        assert torch.equal(
            r.image[i], solvers.solve("cg_sense", k[i], mask=mask, maps=maps[i]).image
        )
    for n in (1, 3):
        with pytest.raises(ValueError, match="leading dims of maps"):
            solvers.solve("cg_sense", k[:1].expand(n, -1, -1, -1), mask=mask, maps=maps)
    r = solvers.solve("cg_sense", k[:1], mask=mask, maps=maps[None], map_sets=True)
    assert r.image.shape == (1, 2, 64, 48)


# ---- metadata and refusals ----


def test_the_table_describes_every_solver():
    assert {"zero_filled", "cg_sense", "l1_wavelet", "l1_image"} <= set(solvers.list_solvers())
    for name in RECON:
        m = solvers.solver_meta(name)
        assert m["dtype"] == "complex64" and m["citation"] and m["doc"]
        # Off the grid there is no mask.
        assert ("mask" in m["required"]) == (m["trajectory"] == "cartesian"), name
    m = solvers.solver_meta("l1_wavelet")
    assert m["parameters"]["wavelet"]["choices"] == ["haar", "db2", "db4"]
    assert m["quality"] == [("incoherence", "<=", 0.55, "warn")]
    m["parameters"].clear()  # a copy: the table does not change
    assert solvers.solver_meta("l1_wavelet")["parameters"]
    assert not [v for v in coverage.violations() if "solvers" in v]


@pytest.mark.parametrize("name", RECON)
def test_a_missing_requirement_names_the_method_and_what_was_given(name):
    k, maps = synthetic()
    mask = line_mask(48, 2, 8)
    meta = solvers.solver_meta(name)
    reads_maps, masked = "maps" in meta["required"], "mask" in meta["required"]
    data, kw = call_of(solvers, name, k, mask, maps)
    lam = required_options(name)

    def without(key):
        return {k: v for k, v in kw.items() if k != key}

    for call in (solvers.solve, solvers.check):
        if reads_maps:
            with pytest.raises(ValueError, match=rf"{name}: requires maps.*4 coil"):
                # Off the grid the maps give the image size, so it is given in their place.
                shape = {} if masked else {"image_shape": (64, 48)}
                call(name, data, **without("maps"), **shape)
            with pytest.raises(ValueError, match=rf"{name}: the leading dims of maps"):
                call(name, data, **(kw | {"maps": maps[[0, 0, 0]]}))
        with pytest.raises(ValueError, match=rf"{name}.*no option .iters."):
            call(name, data, iters=3, **kw)
        with pytest.raises(TypeError, match=rf"{name}: kspace must be a complex64"):
            call(name, data.to(torch.complex128), **kw)
        if not masked:  # off the grid: the refusals are in test_solvers_noncart.py
            continue
        with pytest.raises(ValueError, match=rf"{name}: requires mask"):
            call(name, data, **without("mask"))
        with pytest.raises(ValueError, match="only 0 and 1"):
            call(name, data, **(kw | {"mask": mask * 0.5} | lam))
        if reads_maps:
            with pytest.raises(ValueError, match=rf"{name}: maps must be"):
                call(name, data, **(kw | {"maps": maps[..., :40]}))
        with pytest.raises(ValueError, match=rf"{name}: mask .*does not broadcast"):
            call(name, data, **(kw | {"mask": mask[:, :40]}))
    with pytest.raises(ValueError, match="requires grad"):
        solvers.solve(name, data.clone().requires_grad_(), **kw)


def test_other_refusals():
    k, maps = synthetic()
    mask = line_mask(48, 2, 8)
    with pytest.raises(ValueError, match="l1_wavelet: lam is required"):
        solvers.solve("l1_wavelet", k, mask=mask, maps=maps)
    with pytest.raises(ValueError, match="unknown solver 'cg'.*cg_sense"):
        solvers.solve("cg", k, mask=mask, maps=maps)
    with pytest.raises(ValueError, match="zero_filled.*x_init"):
        solvers.solve("zero_filled", k, mask=mask, maps=maps, x_init=k[:, 0])
    with pytest.raises(ValueError, match="one map set only"):
        solvers.solve(
            "l1_image", k, mask=mask, maps=torch.stack([maps, maps], 1), map_sets=True, lam=0.1
        )
    with pytest.raises(ValueError, match="divisible by 32.*at most 4"):
        solvers.solve("l1_wavelet", k, mask=mask, maps=maps, levels=5, lam=0.1)
    for what, bad in (("kspace", k), ("maps", maps)):
        t = {"kspace": k, "maps": maps} | {what: bad.clone()}
        t[what][1, 2, 3, 4] = float("nan")
        with pytest.raises(ValueError, match=f"{what} holds a NaN"):
            solvers.solve("cg_sense", t["kspace"], mask=mask, maps=t["maps"])


def test_a_coherent_mask_is_reported_and_strict_refuses_it(caplog):
    k, maps = synthetic()
    mask = torch.zeros(1, 48)
    mask[:, ::2] = 1
    with caplog.at_level(logging.WARNING, logger="spectramr_io.solvers"):
        q = solvers.check("l1_wavelet", k, mask=mask, maps=maps, levels=2, lam=0.1)["quality"]
    assert q["incoherence"]["ok"] is False and q["incoherence"]["value"] == pytest.approx(1)
    assert "incoherence" in caplog.text
    with pytest.raises(ValueError, match="l1_wavelet needs incoherence"):
        solvers.solve("l1_wavelet", k, mask=mask, maps=maps, levels=2, lam=0.1, strict=True)
    q = solvers.check("cg_sense", k, mask=mask, maps=maps, strict=True)["quality"]
    assert list(q) == ["g_factor_p95"] and 1 < q["g_factor_p95"]["value"] < 4


@pytest.mark.parametrize("kind", ["lines", "columns", "plane"])
def test_the_incoherence_is_the_weighted_side_lobe(kind):
    """Against numpy: lines weighted by half the distance between their sampled neighbours."""
    g = np.random.default_rng(3)
    k, maps = synthetic(items=1, h=64, w=48)
    n = 48 if kind == "lines" else 64
    p = g.random(n) < 0.3
    p[n // 2 - 3 : n // 2 + 3] = True
    q = np.flatnonzero(p)
    d = np.zeros(n)
    d[q] = ((q - np.roll(q, 1)) % n + (np.roll(q, -1) - q) % n) / 2
    m = {"lines": p[None, :], "columns": p[:, None], "plane": g.random((64, 48)) < 0.3}[kind]
    f = np.abs(np.fft.ifft2(m) if kind == "plane" else np.fft.ifft(d)).ravel()
    out = solvers.check(
        "l1_image",
        k,
        mask=torch.from_numpy(np.broadcast_to(m, (64, 48)).copy()),
        maps=maps,
        lam=0.1,
    )
    assert out["quality"]["incoherence"]["value"] == pytest.approx(f[1:].max() / f[0], rel=1e-4)


#: Every row that stops on ``tol``, of any lane: each reports ``residual``.
STOPPING = [n for n in solvers.list_solvers() if "tol" in solvers.solver_meta(n)["parameters"]]


@pytest.mark.parametrize("name", STOPPING)
def test_at_tol_0_the_residual_is_that_of_the_returned_iterate_or_nan(name):
    k, kw = any_call(name)
    # Seven full iterations of these reach 1e-6, which would end the second solve.
    long = {"gmres_sense_b0": "restart", "prox_newton_l1_wavelet_tv": "inner"}
    if name in long:
        kw[long[name]] = 2
    none, some = (solvers.solve(name, k, tol=t, max_iter=7, **kw) for t in (0.0, 1e-6))
    got, want = (float(r.info["residual"].flatten()[0]) for r in (none, some))
    for key, out in none.outputs.items():
        same = np.array_equal(out.numpy(), some.outputs[key].numpy(), equal_nan=True)
        assert same, f"{key} depends on tol at a fixed count"
    assert none.status() == ["max_iter"]
    assert want > 0
    assert np.isnan(got) or abs(got - want) <= 0.01 * want, f"{got:e} against {want:e}"
