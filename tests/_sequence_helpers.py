"""Hand-built ``.seq`` files of several families for the sequence engine: blocks of rectangular
pulses, trapezoids and ADCs on the 10 us raster, version 1.5.0."""

import math

import numpy as np
from spectramr_io.pulseq import read_pulseq

RAMP = 100  # us
PULSE = 100  # us, a rectangular pulse with its centre at 50 us


class Builder:
    """Collects blocks. Areas are in cycles/m, times in us, angles in degrees."""

    def __init__(self):
        self.blocks, self.rf, self.trap, self.adc = [], [], [], []

    def _id(self, table, row):
        if row not in table:
            table.append(row)
        return table.index(row) + 1

    def _trap(self, area, flat):
        if area == 0.0:
            return 0
        return self._id(self.trap, f"{area / ((flat + RAMP) * 1e-6)!r} {RAMP} {flat} {RAMP} 0")

    def pulse(self, flip, phase=0.0, use="u", hz=0.0):
        row = (
            f"{flip / 360.0 / (PULSE * 1e-6)!r} 1 2 3 50 0 0 0 {hz!r} {math.radians(phase)!r} {use}"
        )
        self.blocks.append((PULSE, self._id(self.rf, row), (0, 0, 0), 0))

    def grad(self, duration, x=0.0, y=0.0, z=0.0):
        ids = tuple(self._trap(a, duration - 2 * RAMP) for a in (x, y, z))
        self.blocks.append((duration, 0, ids, 0))

    def wait(self, duration):
        if duration:
            self.blocks.append((duration, 0, (0, 0, 0), 0))

    def read(self, n, dwell, fov_m, *, sign=1, phase=0.0, sampled=True):
        """A flat-top readout of ``n`` samples; the area includes both ramps."""
        flat = n * dwell
        amp = sign / (fov_m * dwell * 1e-6)
        trap = self._id(self.trap, f"{amp!r} {RAMP} {flat} {RAMP} 0")
        adc = self._id(self.adc, f"{n} {dwell * 1000} {RAMP} 0 0 0 {math.radians(phase)!r} 0")
        self.blocks.append((flat + 2 * RAMP, 0, (trap, 0, 0), adc if sampled else 0))
        return sign * (n + RAMP / dwell) / fov_m

    def sequence(self):
        lines = ["[VERSION]", "major 1", "minor 5", "revision 0", "", "[DEFINITIONS]",
                 "AdcRasterTime 1e-07", "BlockDurationRaster 1e-05", "GradientRasterTime 1e-05",
                 "RadiofrequencyRasterTime 1e-06", "", "[BLOCKS]"]  # fmt: skip
        for i, (dur, rf, g, adc) in enumerate(self.blocks):
            assert dur % 10 == 0
            lines.append(f"{i + 1} {dur // 10} {rf} {g[0]} {g[1]} {g[2]} {adc} 0")
        for name, table in (("RF", self.rf), ("TRAP", self.trap), ("ADC", self.adc)):
            lines += ["", f"[{name}]", *(f"{i + 1} {row}" for i, row in enumerate(table))]
        lines += ["", "[SHAPES]", "", "shape_id 1", "num_samples 2", "1", "1", "", "shape_id 2",
                  "num_samples 2", "0", "0", "", "shape_id 3", "num_samples 2", "0", "100", ""]  # fmt: skip
        return read_pulseq("\n".join(lines).encode())


#: Whole turns over a 5 mm slice, so an ideal slice is fully crushed.
CRUSH = 4 / 5e-3


def gradient_echo(n, *, flip, tr, te, fov=0.224, dummies=0, dwell=20):
    """Spoiled by a gradient and by quadratic RF phase; blocks sum to ``tr`` us exactly."""
    b, half = Builder(), (n / 2 + 0.5 + RAMP / dwell / 2) / fov
    for i in range(dummies + n):
        phase = (117.0 * i * (i + 1) / 2) % 360.0
        ky = 0.0 if i < dummies else (i - dummies - n // 2) / fov
        b.pulse(flip, phase)
        b.grad(1000, x=-half, y=ky)
        b.wait(te - 1000 - PULSE // 2 - RAMP - (n // 2) * dwell - dwell // 2)
        used = PULSE + te - PULSE // 2 - RAMP - (n // 2) * dwell - dwell // 2
        # A dummy keeps the readout gradient: every repetition must have one net moment.
        b.read(n, dwell, fov, phase=phase, sampled=i >= dummies)
        b.grad(1000, y=-ky, z=CRUSH)
        b.wait(tr - used - n * dwell - 2 * RAMP - 1000)
    return b.sequence()


def fast_spin_echo(n, *, etl, esp, tr, refocus=180.0, inversion_ti=None, fov=0.224, dwell=20):
    """``n / etl`` trains, centre-out; ``inversion_ti`` us adds a crushed inversion (FLAIR)."""
    b, half = Builder(), (n / 2 + 0.5 + RAMP / dwell / 2) / fov
    shots = n // etl
    order = sorted(range(n), key=lambda r: (abs(r - n // 2), r))
    gap = esp // 2 - PULSE // 2
    read = n * dwell + 2 * RAMP
    side = (esp - PULSE - read) // 2
    # The echo is on sample n // 2, half a dwell after the readout's centre.
    assert side >= 600 and side % 10 == 0 and dwell % 20 == 0
    for shot in range(shots):
        start = sum(x[0] for x in b.blocks)
        if inversion_ti:
            b.pulse(180.0)
            b.grad(2000, z=CRUSH)
            b.wait(inversion_ti - 2000 - PULSE)
        b.pulse(90.0)
        b.grad(gap, x=half, z=CRUSH)
        for e in range(etl):
            ky = (order[e * shots + shot] - n // 2) / fov
            b.pulse(refocus, 90.0)
            b.grad(side, y=ky, z=CRUSH)
            b.read(n, dwell, fov)
            b.grad(side, y=-ky, z=CRUSH)
        b.grad(2000, z=9 * CRUSH)
        b.wait(tr - (sum(x[0] for x in b.blocks) - start))
    rows = [order[e * shots + shot] for shot in range(shots) for e in range(etl)]
    return b.sequence(), np.array(rows)


def echo_planar(n, *, te, fov=0.224, dwell=10):
    """One excitation, ``n`` alternating readouts."""
    b, half = Builder(), (n / 2 + 0.5 + RAMP / dwell / 2) / fov
    read, blip = n * dwell + 2 * RAMP, 300
    b.pulse(90.0)
    b.grad(1000, x=-half, y=-(n // 2) / fov)
    b.wait(te - PULSE // 2 - 1000 - (n // 2) * (read + blip) - read // 2)
    for i in range(n):
        b.read(n, dwell, fov, sign=1 if i % 2 == 0 else -1)
        b.grad(blip, y=1 / fov)
    return b.sequence()
