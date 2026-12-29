"""Sequences with long pulses and uniform objects for the tests of ``play(..., physics=...)``."""

import math

import torch
from _pulse_helpers import FOV, N
from _sequence_helpers import CRUSH, RAMP, Builder
from spectramr_io.pulseq import read_pulseq
from spectramr_io.tissue_pools import SOLUTES, TissuePools


class LongBuilder(Builder):
    """A Builder whose block pulses may have any even length."""

    def __init__(self):
        super().__init__()
        self.lengths = []

    def long_pulse(self, us, b1_hz, *, hz=0.0, phase=0.0, use="s"):
        if us not in self.lengths:
            self.lengths.append(us)
        shape = 4 + self.lengths.index(us)
        row = f"{b1_hz!r} 1 2 {shape} {us // 2} 0 0 0 {hz!r} {math.radians(phase)!r} {use}"
        self.blocks.append((us, self._id(self.rf, row), (0, 0, 0), 0))

    def sequence(self, **kw):
        lines = ["[VERSION]", "major 1", "minor 5", "revision 0", "", "[DEFINITIONS]",
                 "AdcRasterTime 1e-07", "BlockDurationRaster 1e-05", "GradientRasterTime 1e-05",
                 "RadiofrequencyRasterTime 1e-06", "", "[BLOCKS]"]  # fmt: skip
        for i, (dur, rf, g, adc) in enumerate(self.blocks):
            assert dur % 10 == 0
            lines.append(f"{i + 1} {dur // 10} {rf} {g[0]} {g[1]} {g[2]} {adc} 0")
        for name, table in (("RF", self.rf), ("TRAP", self.trap), ("ADC", self.adc)):
            lines += ["", f"[{name}]", *(f"{i + 1} {row}" for i, row in enumerate(table))]
        lines += ["", "[SHAPES]", ""]
        for i, (a, b) in enumerate([(1, 1), (0, 0), (0, 100), *((0, us) for us in self.lengths)]):
            lines += [f"shape_id {i + 1}", "num_samples 2", str(a), str(b), ""]
        return read_pulseq("\n".join(lines).encode(), **kw)


def one_line(b, *, flip, phase=0.0, te=3000, sampled=True, spoil=True, ky=0.0):
    """An excitation, a readout of ``N`` samples at ``ky`` and a spoiler; returns its length in us."""
    before = sum(x[0] for x in b.blocks)
    b.pulse(flip, phase, "e")
    b.grad(1000, x=-0.5 * (N + 10) / (FOV[1] * 1e-3), y=ky)
    b.wait(te - 1000 - 50 - RAMP - N * 5)
    b.read(N, 10, FOV[1] * 1e-3, phase=phase, sampled=sampled)
    b.grad(1000, y=-ky, z=CRUSH if spoil else 0.0)
    return sum(x[0] for x in b.blocks) - before


def bound_pools(m, *, ratio=0.15, rate=20.0, t2_us=10.0, ppm=0.0, solutes=(), solute_ratio=0.002, solute_rate=100.0, t1=1000.0):  # fmt: skip
    """Uniform ``TissuePools`` on the grid of ``m``."""
    rows = [ratio, rate, t2_us, ppm] + [solute_ratio, solute_rate] * len(solutes)
    values = (
        torch.tensor(rows, dtype=torch.float32)[:, None, None].expand(-1, *m.pd.shape).contiguous()
    )
    return TissuePools(values, {s: SOLUTES[s] for s in solutes}, m.field_t, bound_t1_ms=t1)
