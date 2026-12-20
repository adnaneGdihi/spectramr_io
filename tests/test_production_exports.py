"""Shipped Python never calls a `_native` binding that only a `parity` build registers.

`python/spectramr_io` is parsed (AST) for every spelling of a `_native` / `_masks` call, and the
Rust sources for what the production wheel (no `parity`) leaves out; an overlap is a shipped
function that raises `AttributeError` in the wheel users install.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from _parity_scan import native_calls, parity_only_names, violations

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "crates" / "spectramr_io" / "src" / "py"
SHIPPED = ROOT / "python" / "spectramr_io"


def test_shipped_python_calls_no_parity_only_binding() -> None:
    assert violations(SHIPPED, parity_only_names(PY)) == []


def test_the_scan_sees_the_parity_surface_and_the_shipped_calls() -> None:
    parity = parity_only_names(PY)
    assert {
        "noise_power_ref",
        "affine_py_inverse",
        "trajectory_bins",
        "stream_fill_uniform",
    } <= parity
    promoted = {
        "flip_into", "crop_into", "gaussian_filter_into", "correlate1d_into", "unary_into",
        "shift_kspace_inplace", "fourier_shift_inplace", "zscore_into", "minmax_into",
        "percentile_into", "kspace_normalize_into", "kspace_denormalize_into",
    }  # fmt: skip
    assert not parity & {
        "topk_into",
        "kth_value",
        "kth_value_into",
        "argsort_into",
        "eigh_into",
        "percentile_numpy",
        "percentile_plan",
        "fit_coil_bases_into",
        "resample_into",
        "timestep_masks_into",
        "masks_device_plan",
        *promoted,
    }
    assert {"permute_into", "fftc_into", "quantile_torch", "min_max"} <= parity
    shipped = {n for f in SHIPPED.rglob("*.py") for n in native_calls(f.read_text())}
    assert promoted <= shipped
    assert {
        "resample_into",
        "timestep_masks_into",
        "masks_device_plan",
        "topk_into",
        "kth_value_into",
        "argsort_into",
    } <= shipped


@pytest.mark.parametrize(
    "source",
    [
        "_native.planted(x)",
        "from spectramr_io import _native\n_native.planted()",
        "getattr(_native, 'planted')(x)",
        "_masks().planted(x)",
        "_native._masks.planted(x)",
        "_require('planted')(x)",
        "from spectramr_io._native import other, planted",
    ],
)
def test_every_spelling_of_a_parity_only_call_is_red(source: str, tmp_path: Path) -> None:
    (tmp_path / "shipped.py").write_text(source)
    assert violations(tmp_path, {"planted"}) == ["shipped.py: planted"]


@pytest.mark.parametrize(
    "source",
    [
        "hasattr(_native, 'planted')",
        "getattr(_native, 'planted', None)",
        "_native.other(x)",
        "other.planted(x)",
    ],
)
def test_a_probe_or_an_unrelated_call_is_green(source: str, tmp_path: Path) -> None:
    (tmp_path / "shipped.py").write_text(source)
    assert violations(tmp_path, {"planted"}) == []


def test_a_register_parity_module_is_parity_only(tmp_path: Path) -> None:
    (tmp_path / "mod.rs").write_text(
        "fn register_parity(m: &M) -> R {\n    planted::register(m)\n}\n"
    )
    (tmp_path / "planted.rs").write_text("m.add_function(wrap_pyfunction!(planted_into, m)?)?;")
    assert parity_only_names(tmp_path) == {"planted_into"}


def test_a_gated_registration_line_is_parity_only(tmp_path: Path) -> None:
    (tmp_path / "x.rs").write_text(
        '    #[cfg(feature = "parity")]\n    m.add_function(wrap_pyfunction!(gated_into, m)?)?;\n'
        "    m.add_function(wrap_pyfunction!(open_into, m)?)?;\n"
    )
    assert parity_only_names(tmp_path) == {"gated_into"}


def test_a_gated_block_and_a_gated_register_call_are_parity_only(tmp_path: Path) -> None:
    (tmp_path / "mod.rs").write_text(
        "pub fn register(m: &M) -> R {\n    open::register(&m)?;\n"
        '    #[cfg(feature = "parity")]\n    {\n        blocked::register(&m)?;\n    }\n'
        '    #[cfg(feature = "parity")]\n    single::register(&m)?;\n    Ok(())\n}\n'
    )
    for mod in ("open", "blocked", "single"):
        (tmp_path / f"{mod}.rs").write_text(f"m.add_function(wrap_pyfunction!({mod}_fn, m)?)?;")
    assert parity_only_names(tmp_path) == {"blocked_fn", "single_fn"}


def test_a_gated_block_of_registrations_is_parity_only(tmp_path: Path) -> None:
    (tmp_path / "x.rs").write_text(
        "    m.add_function(wrap_pyfunction!(open_fn, m)?)?;\n"
        '    #[cfg(feature = "parity")]\n    {\n        m.add_function(wrap_pyfunction!(a_fn, m)?)?;\n'
        "        m.add_function(wrap_pyfunction!(b_fn, m)?)?;\n    }\n"
    )
    assert parity_only_names(tmp_path) == {"a_fn", "b_fn"}


def test_the_python_name_of_a_renamed_binding_is_what_counts(tmp_path: Path) -> None:
    (tmp_path / "x.rs").write_text(
        '#[pyo3(name = "planted_into", signature = (x))]\n#[cfg(feature = "parity")]\nfn planted_into_py(x: u8) {}\n'
        '    #[cfg(feature = "parity")]\n    m.add_function(wrap_pyfunction!(planted_into_py, m)?)?;\n'
    )
    assert parity_only_names(tmp_path) == {"planted_into"}
