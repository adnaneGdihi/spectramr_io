# RF pulse design

`spectramr_io.rf_design` designs slice-selective pulses by the Shinnar-Le Roux transform and sums
them into multiband pulses, and designs adiabatic pulses. It is design on the host: it returns samples and plays nothing.
The [sequence writers](scanner-twin.md#writing-sequences) take the pulses as `excitation`, `refocusing` and `inversion`, and the
scanner twin plays them with [`pulses=FullPulses()`](scanner-twin.md#rf-pulses-in-full-pulsesfullpulses).

```python
from spectramr_io.rf_design import multiband, slr_pulse

pulse = slr_pulse("refocusing", samples=256, duration_ms=4.0, tbw=6.0, phase="linear")
pulse.rf_hz, pulse.dt_s           # complex gamma B1 / 2 pi per sample, and its length
pulse.passband_hz, pulse.stopband_hz
three = multiband(slr_pulse("excitation", samples=256, duration_ms=4.0, tbw=4.0),
                  [-4000.0, 0.0, 4000.0])
```

| Kind | Flip | `d1`, `d2` bound |
| --- | --- | --- |
| `small_tip` | `flip_deg`, up to 30 | \|Mxy\| / sin(flip) |
| `excitation` | 90 | \|Mxy\| |
| `inversion` | 180 | Mz |
| `refocusing` | 180 | the amplitude of the crushed spin echo |

## Method

Pauly, Le Roux, Nishimura and Macovski, "Parameter relations for the Shinnar-Le Roux selective
excitation pulse design algorithm", IEEE Trans. Med. Imaging 10:53-65, 1991: the ripples asked of
the magnetisation become ripples of the beta polynomial (their table), beta is an equiripple low-pass
filter (the Remez exchange of McClellan, Parks and Rabiner, 1973), alpha is its minimum-phase partner
by the cepstrum, and the inverse SLR recursion gives the samples. `minimum` and `maximum` phase
factor beta from a filter of twice the length. `minimum` has its main lobe late, `maximum` early.

The paper's formula for the transition width is approximate, so the width is widened by 4% at a time
until the filter keeps the ripple asked: `passband_hz` and `stopband_hz` report the edges reached.

`multiband` adds copies of a pulse at the band offsets with Schroeder's phases (IEEE Trans. Inf.
Theory 16:85, 1970), `phi_k = -pi k (k - 1) / N`, which lower the peak of equal, equally spaced tones.
The optimised phase tables published for multiband imaging are not reproduced. `phases` also takes one angle per band:
`caipi_phases(bands, shift, shot)` are those that move band `k` by `k / shift` of the field of view.

`adiabatic_pulse(kind, samples=, duration_ms=, bandwidth_hz=, peak_hz=)` is the hyperbolic secant
`peak sech(beta t)^(1 + i mu)`: `beta` follows from the amplitude at the ends (`cutoff`, 1 % of the peak), `mu` from the bandwidth
`mu beta / pi`. A `peak_hz` under `sqrt(mu) beta / 2 pi` is refused as not adiabatic. That is a rule of thumb, not a
guarantee: with 1200 Hz over 10 ms and a peak of 1200 Hz the inversion stayed under `Mz = -0.98` from 0.7 to 1.4 of the nominal B1.

## Checked

A Bloch simulation in the test (one 3 x 3 rotation per sample, not the design's recursion) finds
every kind and phase at `d1 = d2 = 0.01`, 128 samples and `tbw` 6 within 0.0115 in and outside the
slice. Stopbands were simulated to four times their edge.

## Limits

* Long designs with a narrow band can fail to converge and raise: seen at 512 samples (and at 256
  with `minimum` or `maximum` phase) with `tbw` of 4 or less.
* Multiband sums are exact only for small flip angles; at 90 and 180 degrees the bands disturb each
  other. Simulate the sum. Peak B1 is bounded by nothing here.
* No VERSE, no saturation kind, no SAR. The one adiabatic shape is the hyperbolic secant, and a single one
  refocuses with a phase that varies through the slice.
* The writers put the centre of every pulse in its middle, so a `minimum` or `maximum` phase excitation keeps the phase that
  its true centre would have refocused.
