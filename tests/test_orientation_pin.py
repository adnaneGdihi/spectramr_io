"""Both orientation owners against nibabel 5.4 on ``goldens/io_orientation.npz``
(``goldens/gen_orientation_golden.py``). Standalone: run with ``pytest --noconftest``.

``geometry_of`` (``sample/geometry.rs``) follows nibabel: strongest input axis first, rank cut at
``3 * eps``, a dropped axis is ``None``. ``header.axcodes`` (``core/orientation.rs``) assigns axes
in input order and raises below a 1e-7 relative singular value; its differences are pinned here
and in ``core/orientation_tests.rs``.
"""

import numpy as np
import pytest
from _golden import Golden

native = pytest.importorskip("spectramr_io", reason="build it first: maturin develop")
from spectramr_io import header  # noqa: E402

G = Golden("io_orientation")
CASES = G.out_cases("codes")
# core's answer where it differs from nibabel; "raises" where core refuses the affine
CORE_DIFFERS = {"oblique_conflict": "SLP", "near_singular": "raises", "flat": "raises"}


def _nibabel(case):
    return "".join(G.out("codes", case))


@pytest.mark.parametrize("case", CASES)
def test_geometry_orientation_equals_nibabel(case):
    got = native.geometry_of(np.ascontiguousarray(G.out("aff", case)))["orientation"]
    assert "".join("-" if c is None else c for c in got) == _nibabel(case)


@pytest.mark.parametrize("case", CASES)
def test_header_axcodes_equals_nibabel_or_its_pinned_difference(case):
    aff = G.out("aff", case)
    want = CORE_DIFFERS.get(case)
    if want == "raises":
        with pytest.raises(ValueError):
            header.axcodes(aff)
        return
    got = "".join(header.axcodes(aff))
    assert got == (want or _nibabel(case))
    assert (got == _nibabel(case)) == (want is None)
