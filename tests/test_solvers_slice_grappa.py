"""``solver:slice_grappa`` against the float64 NumPy fit of ``_slice_grappa_reference``, on slices
of M4Raw collapsed with a known CAIPI shift and on synthetic data with planted kernels, and CUDA
against the host.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _slice_grappa_reference import centre, errors, reference, rss, shifted
from _solver_problems import VAL, peak, rel, synthetic
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def problem(k, calib, shifts):
    """``(collapsed, arrays)`` of slices ``k (S, C, h, w)`` and their calibration crops."""
    collapsed = shifted(k, shifts).sum(0).astype(np.complex64)
    arrays = {
        "calibration": torch.from_numpy(np.ascontiguousarray(calib, np.complex64)),
        "shifts": torch.tensor(shifts, dtype=torch.float32),
    }
    return torch.from_numpy(np.ascontiguousarray(collapsed)), arrays


def separate(k, arrays, **kw):
    return solvers.solve("slice_grappa", k, arrays=arrays, **kw).outputs["kspace"]


def planted(slices=2, coils=4, size=(48, 48), seed=0):
    """Slices whose coil k-space differs from coil to coil, and unit shifts."""
    k, _ = synthetic(items=slices, coils=coils, h=size[0], w=size[1], seed=seed)
    shifts = [s / slices for s in range(slices)]
    return k.numpy().astype(np.complex128), shifts


@pytest.mark.parametrize(
    ("size", "acs", "split", "axis"),
    [
        ((48, 48), (24, 24), False, "w"),
        ((48, 48), (24, 24), True, "w"),
        ((48, 48), (24, 24), False, "h"),
        ((40, 33), (24, 20), False, "w"),
        ((40, 33), (24, 20), True, "w"),
    ],
)
def test_slice_grappa_is_the_numpy_fit(size, acs, split, axis):
    """Three slices: with two, shifts of 0 and 1/2 hide the sign of the CAIPI phase, and the split
    fit is within the bound of the plain one."""
    k, shifts = planted(slices=3, size=size)
    top, left = size[0] // 2 - acs[0] // 2, size[1] // 2 - acs[1] // 2
    y, arrays = problem(k, k[..., top : top + acs[0], left : left + acs[1]], shifts)
    want = reference(y.numpy(), arrays["calibration"].numpy(), shifts, split=split)
    if axis == "h":  # the same problem with the two plane axes exchanged
        y, arrays["calibration"] = y.mT.contiguous(), arrays["calibration"].mT.contiguous()

    def error_of(split, shifts):
        given = {**arrays, "shifts": torch.tensor(shifts, dtype=torch.float32)}
        got = separate(y, given, split=split, pe_axis=axis, lam=1e-3)
        got = (got.mT if axis == "h" else got).numpy()
        return float(np.abs(got - want).max() / np.abs(want).max())

    err = error_of(split, shifts)
    # The two faults the bound has to see: the other shift sign, and `split` ignored.
    faults = error_of(split, [-d for d in shifts]), error_of(not split, shifts)
    print(f"slice_grappa {size} split={split} {axis}: {err:.2e} against numpy, faults {faults}")
    assert err < 1e-4
    assert min(faults) > 5e-4


@pytest.mark.parametrize("split", [False, True])
def test_slices_in_coils_of_their_own_are_separated_exactly(split):
    """White noise, slice 0 in coils 0 and 1 only and slice 1 in the others: the kernel that copies
    its coils' centre sample is the only exact one, and it lets nothing through."""
    g = np.random.default_rng(0)
    k = g.standard_normal((2, 4, 32, 32)) + 1j * g.standard_normal((2, 4, 32, 32))
    k[0, 2:], k[1, :2] = 0, 0
    y, arrays = problem(k, centre(k, 24), [0.0, 0.5])
    out = separate(y, arrays, split=split, lam=1e-9)
    assert rel(out, torch.from_numpy(k.astype(np.complex64))) < 1e-5


def test_split_lowers_leakage_and_own_error_on_its_calibration():
    """Its objective, measured outside the solver: each kernel's error on its own slice and what it
    lets through of the others, on the region it was fitted on."""
    k, shifts = planted(slices=4)
    calib = centre(k, 32)
    got = {}
    for split in (False, True):
        _, arrays = problem(k, calib, shifts)
        total = 0.0
        for j in range(4):
            y = torch.from_numpy(shifted(k, shifts)[j].astype(np.complex64)).contiguous()
            out = separate(y, arrays, split=split, lam=1e-6).numpy()
            want = np.zeros_like(out)
            want[j] = k[j]
            total += np.linalg.norm(centre(out - want, 24)) ** 2
        got[split] = total
    print(f"own error and leakage on the calibration: {got}")
    assert got[True] < got[False]


def m4raw_slices(rep, slices):
    if not VAL.is_dir():
        pytest.skip("needs M4Raw under $SPECTRAMR_DATABASES")
    h5py = pytest.importorskip("h5py")
    with h5py.File(VAL / f"2022061203_T1{rep:02d}.h5", "r") as f:
        return np.stack([f["kspace"][s] for s in slices])


@pytest.mark.parametrize("slices", [(5, 11), (3, 8, 13)])
def test_slice_grappa_on_m4raw(slices):
    """The second repetition calibrates, the first is collapsed."""
    s = len(slices)
    k, shifts = m4raw_slices(1, slices), [i / s for i in range(s)]
    calib = centre(m4raw_slices(2, slices), 48)
    _, arrays = problem(k, calib, shifts)
    each = shifted(k, shifts)

    def collapsed_of(which):
        return each[list(which)].sum(0).astype(np.complex64)

    collapsed = np.broadcast_to(collapsed_of(range(s)), each.shape)
    zero = shifted(collapsed, [-d for d in shifts])
    base = np.mean(
        [np.linalg.norm(rss(zero[i]) - rss(k[i])) / np.linalg.norm(rss(k[i])) for i in range(s)]
    )
    for split in (False, True):

        def run(_, which, split=split):
            y = torch.from_numpy(np.ascontiguousarray(collapsed_of(which)))
            return separate(y, arrays, split=split).numpy()

        error, leakage = errors(run, k)
        print(
            f"M4Raw S={s} split={split}: collapsed {base:.3f}, error "
            f"{np.round(error, 3).tolist()}, leakage {np.round(leakage, 3).tolist()}"
        )
        assert np.mean(error) < 0.5 * base
    y = torch.from_numpy(np.ascontiguousarray(collapsed_of(range(s))))
    want = reference(y.numpy(), arrays["calibration"].numpy(), shifts)
    got = separate(y, arrays).numpy()
    assert float(np.abs(got - want).max() / np.abs(want).max()) < 1e-3


def test_an_item_alone_and_in_a_batch_and_one_without_signal():
    k, shifts = planted()
    y, arrays = problem(k, centre(k, 24), shifts)
    other, _ = planted(seed=1)
    y1, arrays1 = problem(other, centre(other, 24), shifts)
    batch = torch.stack([y, torch.zeros_like(y), y1])
    calib = torch.stack([arrays["calibration"], arrays["calibration"], arrays1["calibration"]])
    whole = solvers.solve(
        "slice_grappa", batch, arrays={"calibration": calib, "shifts": arrays["shifts"]}
    )
    assert whole.status() == ["converged", "no_signal", "converged"]
    out = whole.outputs["kspace"]
    assert not out[1].any()
    assert torch.equal(out[0], separate(y, arrays)) and torch.equal(out[2], separate(y1, arrays1))
    shared = separate(batch, arrays)
    assert torch.equal(shared[0], out[0])


def test_slice_grappa_refusals():
    k, shifts = planted()
    y, arrays = problem(k, centre(k, 24), shifts)
    cal = arrays["calibration"]
    with pytest.raises(ValueError, match="requires the array calibration"):
        solvers.solve("slice_grappa", y, arrays={"shifts": arrays["shifts"]})
    with pytest.raises(ValueError, match="does not read mask"):
        solvers.solve("slice_grappa", y, mask=torch.ones(48, 48), arrays=arrays)
    with pytest.raises(ValueError, match="one value for each of the 2 slices"):
        separate(y, arrays | {"shifts": torch.zeros(3)})
    for pixels in ([0.0, 24.0], [0.0, 1.0], [-1.0, 0.0]):
        with pytest.raises(ValueError, match="slice_grappa: shifts are fractions of the field"):
            separate(y, arrays | {"shifts": torch.tensor(pixels)})
    with pytest.raises(ValueError, match="5 slices cannot be separated with 4 coils"):
        separate(y, {"calibration": cal[[0, 1, 0, 1, 0]], "shifts": torch.zeros(5)})
    with pytest.raises(ValueError, match="smaller than the window"):
        separate(y, arrays | {"calibration": cal[..., :3, :3].contiguous()})
    with pytest.raises(ValueError, match="coils"):
        separate(y, arrays | {"calibration": cal[:, :3].contiguous()})
    with pytest.raises(ValueError, match="must be odd"):
        separate(y, arrays, window_w=4)
    with pytest.raises(ValueError, match="need lam > 0"):
        separate(y, arrays | {"calibration": cal[..., :8, :8].contiguous()}, lam=0.0)


@CUDA
@pytest.mark.parametrize("split", [False, True])
def test_cuda_agrees_with_the_host(split):
    k, shifts = planted(slices=3, coils=5, size=(44, 44))
    y, arrays = problem(k, centre(k, 24), shifts)
    other, _ = planted(slices=3, coils=5, size=(44, 44), seed=1)
    y1, arrays1 = problem(other, centre(other, 24), shifts)
    batch = torch.stack([y, y1])
    arrays["calibration"] = torch.stack([arrays["calibration"], arrays1["calibration"]])
    host = separate(batch, arrays, split=split)
    dev = separate(batch.cuda(), {n: v.cuda() for n, v in arrays.items()}, split=split)
    err = max(peak(d, h) for d, h in zip(dev.cpu(), host, strict=True))
    print(f"slice_grappa split={split}: cuda against host {err:.2e}")
    assert err < 1e-4
