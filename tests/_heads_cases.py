"""Batch-contract cases of the L9f Subject stages (relabel, concatenate, check), for
`test_stage_cuda_contract.py`.

A stage that reads per-item host stamps gets them in `STAMPS[name]`: the host subject carries
them as entries, the device call as `meta=`. Every case here is compared value for value
(`BITWISE`, NaN payloads and signed zeros included) or at the tolerance in `TOLERANCE`, and the
float inputs carry NaN, +-Inf and float32 subnormals.
"""

from __future__ import annotations

import torch

B = 2


def _x(shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, *shape), generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.roll(x, 1, -1))
    return x.to(dtype)


def _nf(x):
    """`x` with NaN, +Inf, -Inf and a float32 subnormal planted at fixed positions."""
    v = torch.view_as_real(x) if x.is_complex() else x
    flat = v.reshape(-1)
    for i, val in enumerate([float("nan"), float("inf"), float("-inf"), 1e-40, -0.0]):
        flat[(7 * i + 3) % flat.numel()] = val
    return x


def cases(shell):
    """`{name: builder}`; `shell(name, opts)` makes the host stage."""

    def built(name, opts, entries, arrays=(), image="input"):
        def build():
            return shell(name, opts), entries(), opts, arrays, image

        return build

    concat = {"groups": [{"keys": ["_a", "b"], "into": "_ab"}, {"keys": ["_ab", "c"], "into": "joined"}]}
    fed = {"layout": "stacked", "sides": ["_s", "_t"], "combine": "_combine", "split": "_split"}
    side = lambda c, seed: _nf(_x((2, c, 6, 5), torch.complex64, seed))  # noqa: E731
    return {
        "ConcatRole": built("ConcatRole", concat, lambda: {
            "_a": _nf(_x((2, 5, 4, 3))), "b": _x((1, 5, 4, 3), seed=1),
            "c": _nf(_x((3, 5, 4, 3), torch.float64, seed=2))}, image="b"),
        "ContrastViews": built("ContrastViews", {"key": "input", "pair": "_pair", "into": ["va", "vb"]},
                               lambda: {"input": _nf(_x((3, 6, 5, 1)))}),
        "FederatedPair": built("FederatedPair", fed, lambda: {
            "_s_input": side(3, 0), "_s_target": side(3, 1), "_t_input": side(2, 2),
            "_t_target": side(2, 3)}, image="_s_input"),
        "RepetitionLayout": built("RepetitionLayout", {
            "keys": ["input", "target"], "combine": "_combine", "precision_mode": "double",
            "compute": None}, lambda: {"input": _nf(_x((2, 3, 6, 5), torch.complex64)),
                                       "target": _x((2, 3, 6, 5), torch.complex64, 1)}),
        "RefuseSpatialAugmentationOfPaddedSlice": built(
            "RefuseSpatialAugmentationOfPaddedSlice", {},
            lambda: {"input": _x((1, 6, 5, 1)),
                     "acquired_extent": torch.tensor([[0, 0, 0, 6, 5, 1]] * B)},
            arrays=("acquired_extent",)),
        "PhaseResidualTransform": built(
            "PhaseResidualTransform", {"kernel_size": 3, "keys": ["input"], "output_key": "pr"},
            lambda: {"input": _nf(_x((2, 7, 6, 2), torch.complex64))}),
    }  # fmt: skip


DATASET_LEVEL = {"ConcatRole", "ContrastViews", "FederatedPair", "RepetitionLayout"}

STAMPS = {
    "ContrastViews": [{"_pair": [0, 2]}, {"_pair": [2, 1]}],
    "FederatedPair": [{"_combine": False}] * B,
    "RepetitionLayout": [{"_combine": False}] * B,
}

BITWISE = {"ConcatRole", "ContrastViews", "FederatedPair", "RepetitionLayout",
           "RefuseSpatialAugmentationOfPaddedSlice"}  # fmt: skip

# Ulps of float32 the device may differ by (its float64 atan2 is CUDA's, rounded once).
TOLERANCE = {"PhaseResidualTransform": 1}


def same_bits(d, w):
    """Bitwise equality of two tensors of one dtype (NaN payloads, signed zeros)."""
    d, w = d.cpu().contiguous(), w.cpu().contiguous()
    if d.is_complex():
        d, w = torch.view_as_real(d), torch.view_as_real(w)
    ints = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    if d.dtype.is_floating_point:
        k = ints[d.element_size()]
        return torch.equal(d.view(k), w.view(k))
    return torch.equal(d, w)


def ulps(d, w):
    """The largest float32 ulp distance between finite entries; NaN/Inf positions must match."""
    d, w = d.cpu().float(), w.cpu().float()
    assert torch.equal(torch.isnan(d), torch.isnan(w))
    fin = torch.isfinite(w)
    assert torch.equal(d[~fin & ~torch.isnan(w)], w[~fin & ~torch.isnan(w)])
    a, b = d[fin].view(torch.int32).long(), w[fin].view(torch.int32).long()
    a = torch.where(a < 0, -(a & 0x7FFFFFFF), a)
    b = torch.where(b < 0, -(b & 0x7FFFFFFF), b)
    return int((a - b).abs().max()) if a.numel() else 0
