"""Digests of every mask builder outside ``masks/`` (M1 of the masks SSOT), the guard M2 moves the
code under: after the move each case must reproduce its sha256 bitwise.

The Python-reachable builders (the degradations' inline ACS bands, the spoke cover, Poisson) are
replayed here against ``goldens/masks_outside_digest.json``; the Rust-only ones (``mask_gen``,
``LoaderMask``, the ``meta_task`` schedule, ``rep_draw``) are replayed by
``cargo test --test masks_outside_digest`` against the same file. Recorded by
``goldens/gen_masks_outside_digest.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import _masks_outside as mo
import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
GOLDEN = json.loads((Path(__file__).parent / "goldens" / "masks_outside_digest.json").read_text())
GOT = mo.python_cases(native)

KINDS = (
    "uniform_cartesian cartesian_lines equispaced gaussian variable_density random "
    "cartesian_peripheral radial spiral sle_kappa"
).split()


def test_every_python_case_reproduces_its_digest():
    assert mo.differences(GOT, GOLDEN["python"]) == []


def test_the_golden_covers_every_builder_outside_masks():
    py, rs = GOLDEN["python"], GOLDEN["rust"]
    for axis in (
        "cartesian_undersamp vd_cartesian vd_undersamp kspace_undersample radial_undersamp "
        "cs_recon_artifacts twin_undersampling"
    ).split():
        assert any(k.startswith(f"degrade/{axis}/") for k in py), axis
    for part in ("radius", "masks", "topups", "disc", "qmap"):
        assert any(k.startswith(f"poisson/{part}/") for k in py), part
    for kind in KINDS:
        assert any(k.startswith(f"mask_gen/{kind}/") for k in rs), kind
    for prefix in (
        "mask_gen/unknown_kind",
        "mask_gen/empty_plane",
        "sle_budget/",
        "meta_task/schedule/",
        "meta_task/mask/",
    ):
        assert any(k.startswith(prefix) for k in rs), prefix
    for pattern in ("random_cartesian", "variable_density_1d", "sle_kappa"):
        assert any(k.startswith(f"loader/{pattern}/") for k in rs), pattern
    for pattern in ("cartesian_1d", "poisson_disk", "radial", "spiral"):
        assert any(k.startswith(f"rep_draw/{pattern}/") for k in rs), pattern


def test_no_recorded_case_panicked():
    assert [k for k, v in {**GOLDEN["rust"], **GOLDEN["python"]}.items() if v == "panic"] == []


def test_cases_are_not_all_the_same_mask():
    # A recovery that read a constant would digest as one value for every case of an op.
    for axis in ("vd_cartesian", "radial_undersamp", "kspace_undersample"):
        digests = {
            v.split("sha256=")[1] for k, v in GOT.items() if k.startswith(f"degrade/{axis}/")
        }
        assert len(digests) > 10, axis


# ---- planted violations: the comparison must see a moved mask -----------------------------------


def test_a_planted_flipped_bin_changes_the_digest():
    mask = mo.degrade_mask(
        native, "physics_registry", "vd_cartesian", 20, 12, 1.0, 123, {"R_max": 3.0}
    )
    moved = mask.copy()
    moved[0, 0] ^= 1
    assert mo.value(mask) != mo.value(moved)
    assert mo.value(mask) != mo.value(mask[::-1].copy()) or (mask == mask[::-1]).all()


def test_a_planted_moved_missing_and_extra_case_are_reported():
    want = dict(GOT)
    got = dict(GOT)
    first, second = sorted(want)[:2]
    got[first] = "20x12 uint8 ones=0 sha256=00"
    del got[second]
    got["degrade/new/1x1/x"] = "1x1 uint8 ones=1 sha256=00"
    diff = mo.differences(got, want)
    assert [d.split(":")[0] for d in diff] == [
        f"moved {first}",
        f"missing {second}",
        "extra degrade/new/1x1/x",
    ]


def test_a_planted_non_binary_multiplier_is_refused():
    out = mo.delta(8, 8) * np.float32(0.5)
    with pytest.raises(AssertionError, match="not a 0/1 mask"):
        mo.recover(out, 8, 8)
