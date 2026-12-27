"""Blood that has seen some pulses of an ideally spoiled sequence, by the one follower of blood that the library has."""

from __future__ import annotations

import numpy as np
import torch
from spectramr_io.balanced_history import over_rest
from spectramr_io.chamber_flow import Track

#: Pulses after which blood is as if it had always been there, for the tests that use this.
_MANY = 5000


def rested(*, flip_rad, tr_s, t1_s):
    """The longitudinal magnetisation that a pulse finds in blood at rest, of an equilibrium of 1."""
    e1 = np.exp(-tr_s / t1_s)
    return (1 - e1) / (1 - e1 * np.cos(flip_rad))


def over_rested(pulses, *, flip_rad, tr_s, t1_s):
    """What a pulse finds after ``pulses`` earlier ones, over :func:`rested`."""
    seen = np.minimum(np.asarray(pulses, np.int64), _MANY)
    wanted, which = np.unique(seen, return_inverse=True)
    on = {"dtype": torch.float64}
    flips, e1 = torch.full((1, 1), flip_rad, **on), torch.full((1,), np.exp(-tr_s / t1_s), **on)
    kw = {"flip_rad": flip_rad, "tr_s": tr_s, "t1_s": t1_s}
    still = torch.full((1, 1), 1j * np.sin(flip_rad) * rested(**kw), dtype=torch.complex128)
    edges = np.linspace(-1.0, 1.0, 5)
    many = int(wanted[-1]) + 1
    standing = Track(np.stack([edges, edges]), 0.0, 1.0, np.full(many, 1e6))
    got = over_rest(
        [standing], np.zeros(many), np.zeros(many), wanted, flips=flips, e1=e1,
        e2=torch.zeros(1, **on), turns=torch.zeros(1, **on), still=still, low=-1.0, width=2.0,
        periodic=False,
    )  # fmt: skip
    return got[:, 0, 0].abs().double().numpy()[which].reshape(seen.shape)
