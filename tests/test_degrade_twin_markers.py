"""Markers and the coil-map RSS path of the twin (``degrade/markers.rs``) against the Python twin.

The Python twin runs ``degradation_only=False`` with every torch RNG call recorded and injected
(``test_degrade_twin.py``); the plan comes from the same twin built without markers (the plan
layer refuses ``degradation_only=False``; the levels do not depend on the marker type).
"""

from __future__ import annotations

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")

from spectramr.data.plane.project.digital_twin_plan import twin_plan
from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from test_degrade_twin import MASTER, draws_of, make_x, recording, relmax

H, W = 16, 12
BOUND = 1e-6  # measured max 2.6e-7 (an ulp of exp in the gaussian template)


def twin_of(chain, marker_type, **kw):
    flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
    flags.update({_NATIVE_STAGE_FLAGS[s]: True for s in chain})
    return DigitalTwinSimulator(
        im_size=(H, W), marker_type=marker_type, mask_axis="phase", phase_encode_axis=-2,
        **flags, **kw,
    )  # fmt: skip


def counts_for(chain, b):
    all_counts = {
        "motion": ("motion.rand", b * (2 * H + min(8, H))),
        "b1": ("b1.rand", 4 * b),
        "magic_angle": ("magic_angle.rand", None),
    }
    return [all_counts[s] for s in chain if s in all_counts]


def both(chain, marker_type, shape, coil=False, **mk):
    b = shape[0]
    x = make_x(shape)
    cs = None
    if coil:
        g = torch.Generator().manual_seed(5)
        cs = torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g)) * 0.5
        cs = cs.to(torch.complex64)
    twin = twin_of(chain, marker_type, **mk.get("twin", {}))
    with recording() as log:
        want = twin(x, corruption_factor=1.0, degradation_only=False, seed=99, coil_sensitivities=cs)
    draws = draws_of(log, b, counts_for(chain, b), False)
    stages, levels = twin_plan(twin_of(chain, "none", **mk.get("twin", {})), cf=1.0)
    got = np.empty_like(x.numpy())
    spec = {"marker_type": marker_type, **mk.get("spec", {})}
    side = native.degrade_twin_into(
        x.numpy(), got, stages, levels, MASTER, draws=draws, markers=spec,
        coil_sensitivities=None if cs is None else cs.numpy(),
    )  # fmt: skip
    return got, side, [w.numpy() for w in want]


CHAINS = [("b1",), ("motion", "b1"), ("motion", "magic_angle")]


@pytest.mark.parametrize("chain", CHAINS)
@pytest.mark.parametrize("marker_type", ["gaussian", "cross"])
@pytest.mark.parametrize("shape", [(2, 1, H, W), (2, 3, H, W)])
def test_markers_match_the_twin(chain, marker_type, shape):
    got, side, want = both(chain, marker_type, shape)
    assert relmax(got, want[0]) <= BOUND
    assert side["marker_prior"].shape == want[1].shape
    assert relmax(side["marker_prior"], want[1]) <= BOUND
    assert relmax(side["joint_clean"], want[2]) <= BOUND


def test_per_channel_prior_matches_the_twin():
    _, side, want = both(
        ("b1",), "gaussian", (2, 3, H, W),
        twin={"per_channel_marker_prior": True}, spec={"per_channel_marker_prior": True},
    )  # fmt: skip
    assert side["marker_prior"].shape == want[1].shape == (2, 3, H, W)
    assert relmax(side["marker_prior"], want[1]) <= BOUND


@pytest.mark.parametrize("chain", CHAINS[:2])
def test_the_coil_map_rss_path_matches_the_twin(chain):
    got, side, want = both(chain, "gaussian", (2, 4, H, W), coil=True)
    assert relmax(got, want[0]) <= BOUND
    assert relmax(side["marker_prior"], want[1]) <= BOUND
    assert relmax(side["joint_clean"], want[2]) <= BOUND


def test_marker_type_none_embeds_nothing():
    got, side, want = both(("b1",), "none", (2, 1, H, W))
    assert not np.abs(side["marker_prior"]).any()
    assert relmax(got, want[0]) <= BOUND


def test_template_matches_the_owner():
    from spectramr.infrastructure.physics.digital_twin.fiducials import CornerFiducialEmbedder

    for kind in ("gaussian", "cross"):
        emb = CornerFiducialEmbedder((H, W), marker_type=kind)
        x = np.ones((1, 1, H, W), np.complex64)
        out = np.empty_like(x)
        side = native.degrade_twin_into(
            x, out, [("noise", 0.0)], {}, MASTER, markers={"marker_type": kind}
        )
        # tissue = 2 q75(|ones|) = 2, so the prior is twice the template
        assert np.abs(side["marker_prior"][0, 0] - 2 * emb.marker_template[0, 0].numpy()).max() <= 4e-6


def test_refusals():
    x = np.ones((1, 2, H, W), np.complex64)
    out = np.empty_like(x)
    with pytest.raises(ValueError, match="Unknown marker_type"):
        native.degrade_twin_into(x, out, [("noise", 0.0)], {}, MASTER, markers={"marker_type": "x"})
    with pytest.raises(TypeError, match="markers has no field"):
        native.degrade_twin_into(x, out, [("noise", 0.0)], {}, MASTER, markers={"bogus": 1})
    with pytest.raises(ValueError, match="only with markers"):
        native.degrade_twin_into(x, out, [("noise", 0.0)], {}, MASTER, coil_sensitivities=x)
    bad = np.ones((3, 2, H, W), np.complex64)
    with pytest.raises(ValueError, match="coil_sensitivities must be"):
        native.degrade_twin_into(
            x, out, [("noise", 0.0)], {}, MASTER, markers={}, coil_sensitivities=bad
        )
