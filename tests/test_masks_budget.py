"""The acquired-line budget against its Python owner, given the owner's recorded draws.

``goldens/gen_acquired_budget_golden.py`` records the owner's inputs (nested cascades, acquired
supports, rungs, dynamic draws, per-seed shuffles) and outputs for a grid of configs. The native
ranking, budget counts, kept lines and defect messages must equal them bitwise. The owner's
``argsort(descending=True)`` leaves equal keys in an unspecified order, so the ranking is compared
by its keys (first drop, then distance to the centre), the native ties fall to the lower index, and
the kept lines are compared given the owner's own order, where the tie order decides them. Planted
violations at the end show that a wrong drop order or budget fails the same comparison.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
torch = pytest.importorskip("torch")
mb = pytest.importorskip("spectramr_io.masks")

TAPE = Path(__file__).parent / "goldens" / "acquired_budget_golden.npz"


def _group(prefix):
    with np.load(TAPE) as z:
        ids = sorted({int(k.split("_")[0][1:]) for k in z.files if k[0] == prefix})
        return [
            {k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{prefix}{i}_")}
            for i in ids
        ]


LINES, BINS, DEFECTS = _group("L"), _group("B"), _group("D")
T = torch.from_numpy


def _keys(order, drop, centre_dist):
    return list(zip(drop[order].tolist(), centre_dist[order].tolist(), strict=True))


def _native(c):
    strict = bool(c["strict"])
    rk = mb.rank_lines(T(c["cascade"]).bool(), strict=strict)
    return strict, rk


def test_the_tape_covers_the_grid():
    assert len(LINES) == 24 and len(BINS) == 8 and len(DEFECTS) == 54


@pytest.mark.parametrize("c", LINES, ids=lambda c: f"T{len(c['kept'])}N{len(c['order'])}s{int(c['strict'])}")
def test_line_ranking_budget_and_lines_are_the_owners(c):
    strict, (order, kept, core) = _native(c)
    n = len(c["order"])
    dist = np.abs(np.arange(n) - n // 2)
    assert _keys(order.numpy(), c["drop"], dist) == _keys(c["order"], c["drop"], dist)
    assert np.array_equal(np.sort(order.numpy()), np.arange(n))
    ks, o = _keys(order.numpy(), c["drop"], dist), order.numpy()
    assert all(o[j] < o[j + 1] for j in range(n - 1) if ks[j] == ks[j + 1])
    assert np.array_equal(kept.numpy(), c["kept"])
    assert np.array_equal(core.numpy().astype(np.uint8), c["core"])
    counts = mb.acquired_budget(kept, T(c["acq"]).sum(-1), n, strict=strict)
    assert np.array_equal(counts.numpy(), c["counts"])
    owner_rank = (T(c["order"]), kept, core)
    lines = mb.budget_lines(owner_rank, T(c["steps"]), T(c["acq"]).bool(), strict=strict)
    assert np.array_equal(lines.numpy().astype(np.uint8), c["lines"])
    dyn = mb.dynamic_lines(
        T(c["draws"]).bool(), T(c["acq"]).bool(), core, T(c["shuffle"]), T(c["budget"])
    )
    assert np.array_equal(dyn.numpy().astype(np.uint8), c["dyn"])


@pytest.mark.parametrize("c", BINS, ids=lambda c: f"T{len(c['kept'])}core{len(c['core'])}")
def test_bin_ranking_is_the_owners(c):
    core = T(c["core"]).bool() if c["core"].size else None
    order, kept, rcore = mb.rank_bins(T(c["cascade"]).bool(), strict=True, core=core)
    h, w = c["cascade"].shape[1:]
    yy, xx = np.divmod(np.arange(h * w), w)
    dist = (yy - h // 2) ** 2 + (xx - w // 2) ** 2
    lead = c["core"] if c["core"].size else np.zeros(h * w, np.uint8)
    def key(o):
        return list(zip(lead[o].tolist(), c["drop"][o].tolist(), dist[o].tolist(), strict=True))
    assert key(order.numpy()) == key(c["order"])
    assert np.array_equal(kept.numpy(), c["kept"])
    assert np.array_equal(rcore.numpy().astype(np.uint8), c["rcore"])


@pytest.mark.parametrize("c", DEFECTS)
def test_core_defect_message_is_the_owners(c):
    got = mb.core_budget_defect(
        int(c["n_core"]), T(c["kept"]), int(c["num_lines"]), int(c["min_acquired"]),
        strict=bool(c["strict"]),
    )  # fmt: skip
    assert (got or "") == str(c["msg"])


def test_cuda_selects_the_device_backend_and_other_devices_raise():
    on_cuda = SimpleNamespace(device=torch.device("cuda", 0))
    entry = hasattr(mb._masks(), "gpu_masks_budget_rank")
    if not entry:
        with pytest.raises(NotImplementedError, match="CUDA budget"):
            mb.backend(on_cuda, op="budget")
    elif torch.cuda.is_available():
        assert mb.backend(on_cuda, op="budget") == "cuda"
    with pytest.raises(ValueError, match="no acquired-line budget backend"):
        mb.backend(torch.empty(1, device="meta"), op="budget")


# Planted violations: the tape comparison must be able to fail.


def _case(strict):
    return next(c for c in LINES if bool(c["strict"]) == strict and len(c["kept"]) == 10 and len(c["order"]) == 256)


def test_planted_wrong_drop_order_fails_the_tape():
    c = _case(True)
    ascending = T(c["cascade"][::-1].copy()).bool()  # the rungs read backwards: wrong first-drop map
    order, _, _ = mb.rank_lines(ascending, strict=True)
    assert not np.array_equal(order.numpy(), c["order"])


def test_planted_wrong_budget_fails_the_tape():
    c = _case(True)
    kept = T(c["kept"])
    n = len(c["order"])
    plain = mb.acquired_budget(kept, T(c["acq"]).sum(-1), n, strict=False)
    assert not np.array_equal(plain.numpy(), c["counts"])  # dropping the strict lift changes it
    shifted = mb.acquired_budget(kept, T(c["acq"]).sum(-1) + 1, n, strict=True)
    assert not np.array_equal(shifted.numpy(), c["counts"])


def test_planted_swapped_ranking_changes_the_kept_lines():
    c = _case(True)
    strict, (_, kept, core) = _native(c)
    bad = (T(c["order"]).flip(0), kept, core)
    lines = mb.budget_lines(bad, T(c["steps"]), T(c["acq"]).bool(), strict=strict)
    assert not np.array_equal(lines.numpy().astype(np.uint8), c["lines"])
