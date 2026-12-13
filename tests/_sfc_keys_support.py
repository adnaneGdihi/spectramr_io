"""The owner's `SFCConformalFMRIKeysWrapper` over a one-sample dataset, the native stage, and a bitwise
comparer, shared by the attach-keys tests."""

from __future__ import annotations

import copy

import torch
from spectramr.data.builders.sfc_conformal_fmri_keys_wrapper import SFCConformalFMRIKeysWrapper

FLAGS = (
    "conformal_jacobian",
    "cortex_flatten_grid",
    "glm_design_matrix",
    "scanner_id",
    "site_id",
    "field_strength",
)

CONFORMAL = (
    "conformal_map",
    "dc_alpha",
    "conformal_radius",
    "conformal_mobius_alpha_re",
    "conformal_mobius_alpha_im",
    "conformal_mobius_theta",
)


class _One(torch.utils.data.Dataset):
    def __init__(self, sample):
        self.sample = sample

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return self.sample


def owner_apply(sample, flags, default=None, n=32):
    """The owner's wrapper on a copy of `sample`; the keys it attaches, in its order."""
    kw = {f"expose_{k}": k in flags for k in FLAGS}
    wrapper = SFCConformalFMRIKeysWrapper(
        _One(sample), field_strength_default=default, glm_design_n_timepoints=n, **kw
    )
    return wrapper[0]


def native_stage(native, flags, default=None, n=32):
    opts = {k: k in flags for k in FLAGS}
    return native.SfcKeysCore(field_strength_default=default, glm_design_n_timepoints=n, **opts)


def clone(sample):
    return {
        k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v) for k, v in sample.items()
    }


def _bytes(t: torch.Tensor) -> bytes:
    c = t.detach().cpu().contiguous()
    return c.view(torch.uint8).numpy().tobytes() if c.numel() else b""


def same(got: dict, want: dict) -> None:
    """Same keys in the same order; each tensor the same dtype, shape, device type and bytes."""
    assert list(got) == list(want)
    for k, w in want.items():
        g = got[k]
        if isinstance(w, torch.Tensor):
            assert isinstance(g, torch.Tensor), k
            assert (g.dtype, tuple(g.shape), g.device.type) == (
                w.dtype,
                tuple(w.shape),
                w.device.type,
            ), k
            assert _bytes(g) == _bytes(w), k
        else:
            assert g == w, k


def outcome(call):
    """`("ok", value)` or `("raise", exception type, message)`."""
    try:
        return "ok", call()
    except Exception as e:
        return "raise", type(e), str(e)


def parity(native, sample, flags, default=None, n=32):
    """Owner and native agree: the same keys and bytes, or the same exception type and text."""
    want = outcome(lambda: owner_apply(clone(sample), flags, default, n))
    got = outcome(lambda: native_stage(native, flags, default, n)(clone(sample)))
    assert got[0] == want[0], (got, want)
    if want[0] == "ok":
        same(got[1], want[1])
    else:
        assert got[1:] == want[1:]
    return want


def tensors(device="cpu"):
    f32 = torch.arange(150, dtype=torch.float32, device=device).reshape(2, 5, 15) / 7
    return {
        "f32": f32,
        "f64": f32[:1].double().reshape(1, 3, 25),
        "c64": torch.complex(f32, -f32),
    }


def samples(device="cpu"):
    t = tensors(device)
    over = torch.full((2, 4), 0.5, device=device)
    return {
        "recon_f32_lists": {
            "input": t["f32"],
            "target": t["f32"] + 1,
            "scanner": ["Siemens", "GE"],
            "site": ("a", "b"),
            "field_strength": [1.5, 3.0],
        },
        "image_f64_scalar_fs": {
            "image": t["f64"],
            "vendor": ("x",),
            "site_id": ["s"],
            "field_strength": 0.55,
            "keep": 3,
        },
        "no_tensor": {"scanner": "Siemens", "site": ["a"], "field_strength": 3, "meta": {"a": 1}},
        "target_only_falsy_first": {
            "target": t["f32"],
            "scanner": "",
            "vendor": ["V1", "V2"],
            "site": [],
            "site_id": ["p", "q"],
            "field_strength": [1.0],
        },
        "kspace_batch_mixed_labels": {
            "kspace": torch.zeros(4, 2, dtype=torch.complex64, device=device),
            "scanner": [1, True, None, 2.5],
            "site": ["", "0", "None", "True"],
            "field_strength": [True, 2, 0.1, 1e39],
        },
        "existing_and_overrides": {
            "input": t["f32"],
            "scanner_id": torch.tensor([7, 8], device=device),
            "design_matrix": torch.zeros(2, 3, device=device),
            "_design_matrix_override": over,
            "_cortex_flatten_grid_override": over + 1,
            "field_strength": torch.tensor([9.0]),
            "cortex_flatten_grid": torch.zeros(1, device=device),
            "site": ["u", "v"],
        },
        "jacobian_override": {"input": t["f32"], "_conformal_jacobian_override": over},
        "jacobian_present": {"input": t["f32"], "conformal_jacobian": over + 2},
        "bare": {"label": "x"},
        "c64_reference": {"input": t["c64"]},
    }
