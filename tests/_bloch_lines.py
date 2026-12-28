"""Lines of a running Cartesian scan from a Bloch recursion of its own: isochromats, instantaneous pulses,
the cells of each material summed one readout at a time. Of the library it takes the maps, the coils and
the moments of the samples."""

import math

import torch
from spectramr_io.scanner_fields import positions
from spectramr_io.scanner_twin import object_coils

R, C = torch.float64, torch.complex128


def shots(kind, t1, t2, hz, flip_deg, tr, te, count, *, isochromats=400, ideal=False):
    """``(material, shot)`` at the echo of ``count`` shots from equilibrium, the receiver on the phase of
    the pulse: balanced with alternating pulses and half a one ahead, or spoiled with 117 degrees.
    A phase of the file counts as the precession of a positive frequency does: it falls."""
    balanced, flip = kind == "balanced_ssfp", math.radians(flip_deg)
    turns = (torch.arange(1 if balanced else isochromats, dtype=R) + 0.5) / isochromats
    spoil = torch.exp(2j * math.pi * turns * (not balanced)) * (not ideal)
    m, z = torch.zeros(len(t1), len(turns), dtype=C), torch.ones(len(t1), len(turns), dtype=R)

    def pulse(m, z, angle, phase):
        p = complex(math.cos(phase), math.sin(phase))
        u, c, s = m * p.conjugate(), math.cos(angle), math.sin(angle)
        return torch.complex(u.real * c + z * s, u.imag) * p, z * c - u.real * s

    def wait(m, z, t):
        turned = torch.exp(-t / t2 - 2j * math.pi * hz * t)[:, None]
        return m * turned, 1 + (z - 1) * torch.exp(-t / t1)[:, None]

    if balanced:
        m, z = wait(*pulse(m, z, flip / 2, math.pi), tr / 2)
    out = []
    for i in range(count):
        phase = math.pi * (i % 2) if balanced else -math.radians(117.0 * i * (i + 1) / 2 % 360)
        m, z = wait(*pulse(m, z, flip, phase), te)
        out.append(m.mean(1) * complex(math.cos(phase), -math.sin(phase)))
        m, z = wait(m, z, tr - te)
        m = m * spoil
    return torch.stack(out, 1)


def materials(maps, b0_hz=0.0):
    """``((T1 s, T2 s, off-resonance Hz) per material, which one each cell is)``."""
    b0 = torch.as_tensor(b0_hz).expand(maps.pd.shape)
    hz = maps.ppm * 42.577 * maps.field_t + b0
    rows = torch.stack([v.flatten().double() for v in (maps.t1_ms, maps.t2_ms, hz)])
    kinds, which = torch.unique(rows, dim=1, return_inverse=True)
    return (kinds[0] * 1e-3, kinds[1] * 1e-3, kinds[2]), which.reshape(maps.pd.shape)


def lines(maps, scanner, matrix, seq, kinds, which, seen):
    """``(coil, line, sample)`` in the order of ``seq``, ``seen`` ``(material, line)`` from ``shots``."""
    (_, t2, hz), events = kinds, seq.timeline()
    where = positions(maps.pd.shape, matrix, maps.fov_mm) * 1e-3
    k = torch.tensor([e.k[:, :2].tolist() for e in events], dtype=R)
    first = events[0]
    t = torch.tensor(first.sample_times_s - first.t_excitation_s - first.te_s, dtype=R)
    along = torch.exp(-2j * math.pi * k[0, :, 0:1] * where[0, 0])
    across = torch.exp(-2j * math.pi * k[:, 0, 1:2] * where[1, :, 0])
    coils, out = object_coils(scanner, maps, matrix).to(C), 0
    for i in range(len(t2)):
        part = across @ (coils * maps.pd.double() * (which == i)) @ along.T
        out = out + part * seen[i][:, None] * torch.exp(-t / t2[i] - 2j * math.pi * hz[i] * t)
    return out / (maps.oversample**2 * math.sqrt(matrix[0] * matrix[1]))
