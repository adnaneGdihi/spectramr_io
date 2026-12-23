"""``nlinv_temporal``, ``enlive`` and ``jsense`` against float64 NumPy versions of the same
schemes (``_nonlinear_refs``), and, as plausibility checks only, against the stored BART and sigpy
images of the golden M4Raw slice.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import _nonlinear_refs as refs
from spectramr_io import solvers
from test_solvers_nonlinear import (
    SOLVER_GOLDENS,
    combined,
    golden,  # noqa: F401  (fixture)
    interleaved,
    magnitude_error,
)

#: One float32 rounding per radix-2 stage of a 96 x 128 transform, per application of the
#: operator, added up linearly over the applications: 8 outer (or Newton) steps of 8 CG rounds.
ROUNDING = 8 * 8 * np.finfo(np.float32).eps * np.log2(96 * 128)


@pytest.fixture(scope="module")
def slice_r2(golden):  # noqa: F811
    k, mask = golden[:2]
    full = np.broadcast_to(mask.numpy().reshape(-1, k.shape[-1]), k.shape[-2:])
    return k, mask, k.numpy().astype(np.complex128), full.astype(np.float64)


def off(got, want):
    got = got.numpy().astype(np.complex128)
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


def test_nlinv_temporal_is_the_numpy_scheme():
    if not (SOLVER_GOLDENS / "inputs.npz").exists():
        pytest.skip(f"no solver goldens at {SOLVER_GOLDENS}")
    k = torch.from_numpy(np.load(SOLVER_GOLDENS / "inputs.npz")["kspace"].copy())
    data, mask = interleaved(k)
    lines = mask.numpy().reshape(len(data), -1, mask.shape[-1])
    full = np.broadcast_to(lines, (len(data), *k.shape[-2:])).astype(np.float64)
    want = refs.temporal(data.numpy().astype(np.complex128), full)
    got = solvers.solve("nlinv_temporal", data, mask=mask).image
    errors = [off(a, b) for a, b in zip(got, want, strict=True)]
    print(f"nlinv_temporal against NumPy, per frame: {errors}, bound {ROUNDING:.1e}")
    assert max(errors) < ROUNDING


@pytest.mark.parametrize("sets", [2, 3])
def test_enlive_is_the_numpy_scheme(slice_r2, sets):
    k, mask, y, full = slice_r2
    want_image, want_maps = refs.enlive(y, full, sets=sets)
    r = solvers.solve("enlive", k, mask=mask, sets=sets)
    fit = refs.root_sum_squares((want_maps * want_image[:, None]).sum(0))
    errors = (
        off(r.image, want_image),
        off(r.outputs["maps"][0], want_maps[0]),
        off(r.outputs["coil_rss"], fit),
    )
    print(f"enlive {sets} sets against NumPy: {errors}, bound {ROUNDING:.1e}")
    assert max(errors) < ROUNDING
    # The bound tells a changed penalty apart.
    other = solvers.solve("enlive", k, mask=mask, sets=sets, q=0.55)
    assert off(other.image, want_image) > ROUNDING  # the comparison above would fail


def test_jsense_is_the_numpy_scheme_step_for_step(slice_r2):
    k, mask, y, full = slice_r2
    history = refs.jsense(y, full)
    for outer, (image, maps) in enumerate(history, 1):
        r = solvers.solve("jsense", k, mask=mask, outer_iterations=outer)
        errors = off(r.image, image), off(r.outputs["maps"], maps)
        print(f"jsense {outer} outer against NumPy: {errors}, bound {ROUNDING:.1e}")
        assert max(errors) < ROUNDING, outer
    # The bound tells a changed ridge and a changed degree apart.
    for changed in ({"map_ridge": 1e-4}, {"poly_order": 4}):
        other = solvers.solve("jsense", k, mask=mask, **changed)
        away = off(other.image, history[-1][0])
        print(f"jsense with {changed}: {away:.1e}")
        assert away > ROUNDING, changed  # the comparison above would fail


@pytest.mark.parametrize(
    ("name", "agreement"),
    # Plausibility only. BART's second set stays empty here (norm 1e-7), so its image is nlinv's:
    # 0.0175 measured with the sets' root-sum-of-squares. sigpy's maps are a kernel model, not polynomials: 0.080 measured, as large
    # as either image's own error.
    [("enlive", 0.03), ("jsense", 0.1)],
)
def test_it_is_plausible_against_the_third_party_image(golden, name, agreement):  # noqa: F811
    k, mask, full, zero, _ = golden
    reference = torch.from_numpy(np.load(SOLVER_GOLDENS / "nonlinear.npz")[f"{name}_grappa_r2"])
    reference = combined(reference.movedim(-1, 0)) if reference.dim() == 3 else reference.abs()
    r = solvers.solve(name, k, mask=mask)
    # BART combines the sets through the coils, which is enlive's coil_rss.
    image = r.outputs["coil_rss"] if name == "enlive" else r.image.abs()
    ours, theirs = magnitude_error(image, full), magnitude_error(reference, full)
    between = magnitude_error(image, reference)
    print(
        f"{name}: ours {ours:.4f}, reference {theirs:.4f}, between {between:.4f}, zero {zero:.4f}"
    )
    assert between < agreement
    assert ours < theirs + 0.005
