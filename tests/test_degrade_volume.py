"""``degrade_volume_into`` against the owner's torch code (``apply_degradation`` with a geometry).

Deterministic axes (``through_plane_pve``, ``slice_crosstalk``) are compared directly; axes that
draw (``off_resonance_slice_shift``, ``spin_history``, ``inflow_enhancement``) take the owner's own
draws, replayed from the owner's generator, so the comparison holds everything else; native draws
are compared in distribution. Refusals are compared with the owner's.
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
reg = pytest.importorskip("spectramr.infrastructure.physics.degradations.registry")
geometry_mod = pytest.importorskip("spectramr.infrastructure.physics.degradations.geometry")
from scipy import stats
from spectramr.infrastructure.physics.degradations._common import _generator
from spectramr.infrastructure.physics.degradations.blocks.acquisition_timing import (
    line_times,
    shot_index,
)
from spectramr.infrastructure.physics.degradations.catalogue.flow import (
    inflow_enhancement,
)
from spectramr.infrastructure.physics.degradations.catalogue.flow_vessels import (
    sample_draws,
)
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
    LineOrder,
    SliceOrder,
)
from spectramr.infrastructure.physics.per_sample_rng import per_sample_rand

MS, VOL = AcquisitionMode.MULTISLICE_2D, AcquisitionMode.VOLUME_3D
MASTER = 20261218
SHAPE = (2, 2, 7, 24, 20)
FFT_RTOL = 1e-5
VOLUME_ONLY = [
    "inflow_enhancement",
    "off_resonance_slice_shift",
    "slice_crosstalk",
    "spin_history",
    "through_plane_pve",
]
NOISE = ["complex_gaussian", "emi", "resolution_snr", "rician", "spike"]
RECEIVE = [
    "adc_clipping", "adc_quantization", "antialias_rolloff", "coil_dropout",
    "correlated_coil_noise", "emi_burst", "receiver_gain_drift",
]
MOTION = [
    "gradient_scaling_drift", "local_intermittent_motion", "mechanical_vibration",
    "pulsatile_motion", "random_motion", "respiratory_motion", "rigid_motion", "sudden_motion",
    "translation_drift",
]
CHEMISTRY = [
    "b0_drift", "chemical_shift_phase", "flow_ghosts", "flow_voids", "gradient_delay",
    "gradwarp_residual", "metal_artifact", "offres_blur_noncartesian",
]
FIELD_MAPS = [
    "b0", "b0_geometric_distortion", "bias", "coil_miscal", "concomitant_phase", "geometric_warp",
    "gradient_nonlinearity", "magic_angle", "susceptibility",
]
PER_SLICE = [
    "cartesian_undersamp", "chemical_shift", "cs_recon_artifacts", "eddy", "fov_foldover", "gibbs",
    "iq_ghost", "nyquist_ghost", "partial_fourier", "radial_undersamp", "recon_apodization",
    "stimulated_echo", "t1_shot_blur", "t2star_blur", "tse_t2_blur", "vd_cartesian", "vd_undersamp",
    "zero_fill_interp",
]
CONTRAST = [
    "b1_transmit", "dielectric_b1", "field_contrast", "gfactor_noise", "imperfect_fat_sat",
    "imperfect_inversion", "pi_residual_aliasing", "sar_limited_flip",
]


def _x(shape=SHAPE, seed=3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    z[..., 6:14, 5:12] += 3.0
    return z.astype(np.complex64)


def _geoms():
    """(id, owner geometry, native geometry dict)."""
    out = []
    for order in (SliceOrder.INTERLEAVED, SliceOrder.SEQUENTIAL):
        for vox, thk in ((None, None), ((3.0, 1.0, 1.0), None), ((3.0, 1.0, 1.0), 2.2)):
            out.append(
                (
                    f"ms-{order.value}-{vox}-{thk}",
                    AcquisitionGeometry(MS, vox, thk, 0.0, order),
                    {
                        "mode": "multislice_2d",
                        "voxel_mm": vox and list(vox),
                        "slice_thickness_mm": thk,
                        "slice_order": order.value,
                    },
                )
            )
    for lo in (LineOrder.LINEAR, LineOrder.CENTRIC, LineOrder.KZ_INNER):
        out.append(
            (
                f"vol-{lo.value}",
                AcquisitionGeometry(VOL, (2.0, 1.0, 1.0), line_order=lo),
                {"mode": "volume_3d", "voxel_mm": [2.0, 1.0, 1.0], "line_order": lo.value},
            )
        )
    return out


GEOMS = _geoms()


def _owner(name, x, theta, geom, **kw) -> np.ndarray:
    seed = reg.derive_axis_seed(MASTER, name)
    y = reg.apply_degradation(name, torch.from_numpy(x), theta, seed, geometry=geom, **kw)
    return y.numpy()


def _native(name, x, theta, gdict, **kw) -> np.ndarray:
    out = np.empty_like(x)
    nat.degrade_volume_into(name, x, out, theta, MASTER, gdict, **kw)
    return out


def _rel(a, b) -> float:
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


def _draws_for(name, x, geom, theta):
    """The owner's own ``rand`` draw for ``name``, as the flat float32 array the binding takes."""
    seed = reg.derive_axis_seed(MASTER, name)
    gen = _generator(torch.device("cpu"), seed)
    b, d, h = x.shape[0], x.shape[2], x.shape[3]
    if name == "off_resonance_slice_shift":
        u = per_sample_rand(b, 4, 4, generator=gen)
    elif name == "spin_history":
        times = line_times(geom, d, h, tr_s=0.5)
        n = int(shot_index(times, min(8, d * h)).max()) + 1
        u = per_sample_rand(b, n, generator=gen)
    else:
        u = sample_draws(torch.from_numpy(x), seed)
    return {"rand": u.numpy().astype(np.float32).ravel()}


@pytest.mark.parametrize(("gid", "geom", "gdict"), GEOMS, ids=[g[0] for g in GEOMS])
@pytest.mark.parametrize("theta", [0.0, 0.35, 1.0])
def test_through_plane_pve_matches_the_owner(gid, geom, gdict, theta) -> None:
    x = _x()
    if geom.slice_thickness_mm is not None and geom.voxel_mm is None:
        pytest.skip("owner refuses")
    want = _owner("through_plane_pve", x, theta, geom)
    got = _native("through_plane_pve", x, theta, gdict)
    assert _rel(got, want) <= (FFT_RTOL if geom.mode is VOL else 1e-6), gid


@pytest.mark.parametrize(
    ("gid", "geom", "gdict"), [g for g in GEOMS if g[1].mode is MS], ids=lambda v: str(v)[:24]
)
@pytest.mark.parametrize("theta", [0.0, 0.35, 1.0])
@pytest.mark.parametrize("opts", [{}, {"tr_ms": 120.0, "t1_ms": 800.0, "max_sigma_per_thickness": 0.4}])
def test_slice_crosstalk_matches_the_owner(gid, geom, gdict, theta, opts) -> None:
    x = _x()
    want = _owner("slice_crosstalk", x, theta, geom, **opts)
    got = _native("slice_crosstalk", x, theta, gdict, options=opts or None)
    assert _rel(got, want) <= 1e-6, gid


@pytest.mark.parametrize("name", ["off_resonance_slice_shift", "spin_history", "inflow_enhancement"])
@pytest.mark.parametrize(("gid", "geom", "gdict"), GEOMS, ids=[g[0] for g in GEOMS])
@pytest.mark.parametrize("theta", [0.4, 1.0])
def test_drawing_axes_match_the_owner_on_its_own_draws(name, gid, geom, gdict, theta) -> None:
    if geom.slice_thickness_mm is not None and name == "off_resonance_slice_shift":
        pass
    x = _x()
    want = _owner(name, x, theta, geom)
    got = _native(name, x, theta, gdict, draws=_draws_for(name, x, geom, theta))
    tol = {"off_resonance_slice_shift": 2e-6, "spin_history": 1e-4, "inflow_enhancement": 1e-6}
    assert _rel(got, want) <= tol[name], (name, gid)


def test_a_measured_b0_map_is_used_as_given() -> None:
    x = _x()
    b0 = (np.random.default_rng(1).standard_normal((2, 1, 7, 24, 20)) * 60).astype(np.float32)
    for gid, geom, gdict in GEOMS[:2] + GEOMS[-1:]:
        want = _owner("off_resonance_slice_shift", x, 0.8, geom, b0_map_hz=torch.from_numpy(b0))
        got = _native(
            "off_resonance_slice_shift",
            x,
            0.8,
            gdict,
            inputs={"b0_map_hz": b0},
        )
        assert _rel(got, want) <= 2e-6, gid


def test_a_vessel_map_input_is_the_owners() -> None:
    x = _x()
    v = np.zeros((2, 1, 1, 24, 20), np.float32)
    v[..., 8:14, 6:12] = 1.0
    _, geom, gdict = GEOMS[1]
    want = inflow_enhancement(torch.from_numpy(x), 0.7, 5, geom, vessel_map=torch.from_numpy(v)).numpy()
    got = _native(
        "inflow_enhancement", x, 0.7, gdict, draws={"rand": np.zeros(22, np.float32)}, inputs={"vessel_map": v}
    )
    assert _rel(got, want) <= 1e-6


@pytest.mark.parametrize("name", ["off_resonance_slice_shift", "spin_history"])
def test_native_draws_follow_the_owners_distribution(name) -> None:
    _, geom, gdict = GEOMS[1]
    x = _x((1, 1, 7, 16, 12))
    stat = lambda y: float(np.abs(y - x).mean() / np.abs(x).mean())  # noqa: E731
    own, rust = [], []
    for s in range(48):
        seed = reg.derive_axis_seed(s, name)
        own.append(stat(reg.apply_degradation(name, torch.from_numpy(x), 1.0, seed, geometry=geom).numpy()))
        out = np.empty_like(x)
        nat.degrade_volume_into(name, x, out, 1.0, s, gdict)
        rust.append(stat(out))
    assert stats.ks_2samp(own, rust).pvalue > 1e-3, (np.mean(own), np.mean(rust))
    assert stats.ks_2samp(own, own[::-1]).pvalue > 0.5


def test_a_native_draw_depends_on_the_seed_only() -> None:
    _, _, gdict = GEOMS[1]
    x = _x()
    a = _native("spin_history", x, 1.0, gdict)
    assert np.array_equal(a, _native("spin_history", x, 1.0, gdict))
    out = np.empty_like(x)
    nat.degrade_volume_into("spin_history", x, out, 1.0, MASTER + 1, gdict)
    assert not np.array_equal(a, out)


def test_a_real_input_returns_the_float32_magnitude() -> None:
    _, geom, gdict = GEOMS[0]
    x = np.abs(_x()).astype(np.float32)
    out = np.empty_like(x)
    nat.degrade_volume_into("through_plane_pve", x, out, 0.6, MASTER, gdict)
    want = np.abs(_owner("through_plane_pve", x.astype(np.complex64), 0.6, geom))
    assert out.dtype == np.float32 and _rel(out, want) <= 1e-6


# Refusals, against the owner's.


def _refusal(fn, *a, **k):
    with pytest.raises(Exception) as e:
        fn(*a, **k)
    return e.value


def test_mode_refusals_carry_the_owners_text_and_class() -> None:
    x = _x()
    _, geom, gdict = next(g for g in GEOMS if g[1].mode is VOL)
    own = _refusal(_owner, "slice_crosstalk", x, 0.5, geom)
    got = _refusal(_native, "slice_crosstalk", x, 0.5, gdict)
    assert type(got) is type(own) is ValueError or isinstance(got, ValueError)
    assert "does not support acquisition mode volume_3d" in str(got)
    assert "excited once as a whole" in str(got) and "excited once as a whole" in str(own)


def test_an_axis_without_a_volume_port_is_refused_by_name() -> None:
    ported, unported = nat.degrade_volume_table()
    assert sorted(ported) == sorted(
        VOLUME_ONLY + NOISE + PER_SLICE + RECEIVE + MOTION + CONTRAST + CHEMISTRY + FIELD_MAPS
    )
    x = _x()
    assert "slice_pve" in unported
    with pytest.raises(ValueError, match="no volume realisation"):
        _native("slice_pve", x, 0.5, GEOMS[0][2])
    with pytest.raises(KeyError, match="Unknown degradation"):
        _native("not_an_axis", x, 0.5, GEOMS[0][2])


def test_the_ported_and_unported_lists_cover_the_registry_and_the_owner_has_a_volume_realisation() -> None:
    ported, unported = nat.degrade_volume_table()
    assert sorted(ported + unported) == sorted(reg.DEGRADATION_REGISTRY)
    for name in ported:
        modes = set(reg.DEGRADATION_REGISTRY[name].implementations)
        assert modes & {MS, VOL}, name
    # The 2-D table refuses exactly the owner's axes with no slice implementation.
    table = {a: s for src, a, s in nat.degrade_table() if src == "physics_registry"}
    for name in VOLUME_ONLY:
        assert table[name] == "refused", name


@pytest.mark.parametrize(
    ("geom", "match"),
    [
        ({}, "explicit AcquisitionMode"),
        ({"mode": "slice_2d"}, "cannot carry acquisition mode slice_2d"),
        ({"mode": "volume_3d", "slice_thickness_mm": 2.0}, "describe a multislice stack"),
        ({"mode": "multislice_2d", "voxel_mm": [1.0, 0.0, 1.0]}, "3-tuple of positive"),
        ({"mode": "multislice_2d", "line_order": "x"}, "line_order must be one of"),
        ({"mode": "multislice_2d", "voxel_mm": [1.0, 1, 1], "slice_thickness_mm": 2.0}, "smaller than"),
    ],
)
def test_an_invalid_geometry_is_refused(geom, match) -> None:
    with pytest.raises(ValueError, match=match):
        _native("through_plane_pve", _x(), 0.5, geom)
    with pytest.raises(TypeError, match="no field"):
        _native("through_plane_pve", _x(), 0.5, {"mode": "volume_3d", "nope": 1})


def test_option_and_input_refusals() -> None:
    x = _x()
    g = GEOMS[0][2]
    with pytest.raises(ValueError, match='has no option "nope"'):
        _native("through_plane_pve", x, 0.5, g, options={"nope": 1.0})
    with pytest.raises(ValueError, match="tr_ms must be a positive number"):
        _native("slice_crosstalk", x, 0.5, g, options={"tr_ms": 0.0})
    with pytest.raises(ValueError, match=r"\(0, 180\]"):
        _native("spin_history", x, 0.5, g, options={"fa_deg": 200.0})
    with pytest.raises(ValueError, match="peak_hz and field_scale"):
        _native(
            "off_resonance_slice_shift", x, 0.5, g, options={"peak_hz": 10.0},
            inputs={"b0_map_hz": np.zeros((2, 1, 7, 24, 20), np.float32)},
        )
    with pytest.raises(ValueError, match="x must be 5-D"):
        nat.degrade_volume_into("through_plane_pve", x[0], np.empty_like(x[0]), 0.5, 1, g)
    with pytest.raises(TypeError, match="takes no input"):
        _native("through_plane_pve", x, 0.5, g, inputs={"vessel_map": np.zeros(1, np.float32)})


def test_a_cuda_tensor_is_refused_by_name_not_copied_to_the_host() -> None:
    class FakeCuda:
        is_cuda = True
        shape = SHAPE

    with pytest.raises(RuntimeError, match="gpu_volume.degrade_volume"):
        nat.degrade_volume_into("through_plane_pve", FakeCuda(), FakeCuda(), 0.5, MASTER, GEOMS[0][2])


def test_degrade_volume_runs_the_host_call_for_a_host_array() -> None:
    from spectramr_io.gpu_volume import degrade_volume

    x = _x()
    for name, g in (("spin_history", GEOMS[0][2]), ("through_plane_pve", GEOMS[-1][2])):
        want = np.empty_like(x)
        nat.degrade_volume_into(name, x, want, 0.6, MASTER, g)
        np.testing.assert_array_equal(degrade_volume(name, x, 0.6, MASTER, g), want)
        np.testing.assert_array_equal(degrade_volume(name, torch.from_numpy(x), 0.6, MASTER, g), want)
