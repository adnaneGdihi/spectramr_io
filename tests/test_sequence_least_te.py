"""A sequence that an echo time leaves no room for is refused with the least echo time that plays."""

import re
from typing import Any

import pytest
from spectramr_io.sequence_library import write_sequence

FINE: dict[str, Any] = {
    "matrix": (416, 416),
    "fov_mm": (400.0, 400.0),
    "slice_mm": 6.0,
    "dwell_us": 20.0,
}
ROWS: dict[str, tuple[dict[str, Any], float, float]] = {
    # family: (options, too short an echo time, the least step of it, ms)
    "gradient_echo": ({"tr_ms": 40, "flip_deg": 12}, 5.0, 0.01),
    "radial": ({"tr_ms": 40, "flip_deg": 12, "spokes": 4}, 5.0, 0.01),
    "spin_echo": ({"tr_ms": 500}, 15.0, 0.02),
}


@pytest.mark.parametrize("family", ROWS)
def test_the_least_echo_time_named_is_written_and_a_step_less_is_not(family):
    own, te, step = ROWS[family]
    options = FINE | own
    with pytest.raises(ValueError, match="te_ms.*too short.*shorter dwell_us") as why:
        write_sequence(family, te_ms=te, **options)
    named = re.search(r"(?:at least|which take) ([0-9.]+)", str(why.value))
    assert named is not None
    least = float(named[1])
    assert te < least < te + 5
    write_sequence(family, te_ms=least, **options)
    with pytest.raises(ValueError, match="too short"):
        write_sequence(family, te_ms=round(least - step, 3), **options)


def test_a_shorter_dwell_plays_the_echo_time_asked_for():
    for family, (own, te, _) in ROWS.items():
        options: dict[str, Any] = {**FINE, **own, "dwell_us": 10.0}
        write_sequence(family, te_ms=te, **options)
