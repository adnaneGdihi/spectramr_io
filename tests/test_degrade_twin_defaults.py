"""The plane's twin defaults (``degrade/twin_kwargs.rs``) against the live Python twin.

A default changed in ``DigitalTwinConfig``, in ``DigitalTwinSimulator.__init__``'s signature or in
a stage function the twin calls without that kwarg turns this red, and so does a twin kwarg or an
unpassed stage kwarg the plane neither mirrors nor declares unreached.
"""

from __future__ import annotations

import inspect

import pytest

native = pytest.importorskip("spectramr_native")
pytest.importorskip("torch")

from spectramr.data.transforms.sim2rank_twin_source import _OWNED  # noqa: E402
from spectramr.infrastructure.physics.digital_twin import (  # noqa: E402
    fields,
    image_geometry,
    kspace_phase,
    magic_angle,
    motion,
    receiver_noise,
    rf_interference,
    undersampling,
)
from spectramr.infrastructure.physics.digital_twin.levels import _level  # noqa: E402
from spectramr.infrastructure.physics.digital_twin.simulator import (  # noqa: E402
    DigitalTwinSimulator,
)

NUMBERS, REPRS, INERT, OWNED = native.degrade_twin_defaults()
SIGNATURE = inspect.signature(DigitalTwinSimulator.__init__).parameters
#: The stage functions a one-slice, profile-free, marker-free twin calls, and the kwargs its call
#: sites pass (``stages_image.py``, ``stages_kspace.py``, ``forward_pass.py``).
PASSED = {
    motion.simulate_rigid_motion_kspace: {"max_translation", "max_rotation"},
    image_geometry.simulate_b0_geometric_distortion: {
        "dwell_time", "b0_strength", "return_field", "external_b0_field", "sequence",
    },
    image_geometry.simulate_gradient_nonlinearity: {"severity"},
    magic_angle.simulate_magic_angle: {
        "te", "t2_base", "t2_magic", "collagen_fraction", "tissue_class", "foreground_mask",
    },
    fields.simulate_b1_bias_field: {"strength", "b0_T"},
    fields.simulate_b0_inhomogeneity: {"strength", "external_b0_field"},
    kspace_phase.simulate_gibbs_ringing: {"truncation_fraction"},
    kspace_phase.simulate_chemical_shift: {"shift_pixels"},
    kspace_phase.simulate_eddy_current: {"strength"},
    rf_interference.simulate_spike_noise: {"probability"},
    rf_interference.simulate_rf_zipper: {"fe_location", "intensity_ratio"},
    undersampling.simulate_undersampling: {
        "acceleration", "center_fraction", "return_mask", "line_dim",
    },
    rf_interference.simulate_rf_crosstalk: {"crosstalk_fraction"},
}  # fmt: skip
STAGES = {fn.__name__: fn for fn in PASSED}
#: Unpassed stage kwargs no native stage reads: torch plumbing, a branch the twin never takes
#: (``sigma_cs_ppm`` needs ``b0_T``), or a stage not ported yet.
NOT_REACHED = {
    "simulate_rigid_motion_kspace.generator",
    "simulate_b0_inhomogeneity.device",
    "simulate_chemical_shift.sigma_cs_ppm",
    "simulate_b1_bias_field.nominal_alpha",
}
#: Kwargs the plane refuses by name (``snr_range`` is a tuple; its ends are checked below).
REFUSED = {"snr_range"}


def python_default(name):
    if name == "RECEIVER_SNR_CLEAN_DB":
        return receiver_noise.RECEIVER_SNR_CLEAN_DB
    if name in ("snr_min", "snr_max"):
        return _level(name)
    if "." in name:
        fn, kwarg = name.split(".")
        return inspect.signature(STAGES[fn]).parameters[kwarg].default
    return SIGNATURE[name].default


@pytest.mark.parametrize("name", sorted(NUMBERS))
def test_a_native_number_is_the_live_python_default(name):
    assert NUMBERS[name] == python_default(name)


@pytest.mark.parametrize("name", sorted(REPRS))
def test_a_native_fixed_value_is_the_live_python_default(name):
    assert REPRS[name] == repr(python_default(name))


def test_the_snr_range_default_is_the_two_native_ends():
    assert SIGNATURE["snr_range"].default == (NUMBERS["snr_min"], NUMBERS["snr_max"])


def test_every_twin_kwarg_has_a_native_place():
    owned = {k for k in _OWNED if not k.startswith("enable_") and k != "arm_name"}
    assert set(OWNED) == owned
    placed = set(NUMBERS) | set(REPRS) | set(INERT) | set(OWNED) | REFUSED
    kwargs = {k for k in SIGNATURE if k != "self"} - set(_OWNED)
    assert kwargs - placed == set()
    assert set(INERT) <= kwargs


def test_every_unpassed_stage_default_is_mirrored_or_unreached():
    unplaced = [
        f"{fn.__name__}.{k}"
        for fn, passed in PASSED.items()
        for k, p in inspect.signature(fn).parameters.items()
        if p.default is not inspect.Parameter.empty and k not in passed
    ]
    mirrored = set(NUMBERS) | set(REPRS)
    assert [k for k in unplaced if k not in mirrored | NOT_REACHED] == []
    assert set(unplaced) >= NOT_REACHED
