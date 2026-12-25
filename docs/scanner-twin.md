# Scanner twin

`spectramr_io.pulseq` reads Pulseq `.seq` files (1.4.x and 1.5.x text) and writes a Cartesian spin
echo with an optional diffusion pair. `spectramr_io.scanner_twin.scan` plays such a sequence through
tissue maps and returns k-space. The result is SIMULATED data and supports no statement about a real
scanner or patient.

```python
from spectramr_io.pulseq import SpinEchoProtocol, read_pulseq, write_spin_echo
from spectramr_io.scanner_twin import ScannerCondition, scan

text = write_spin_echo(SpinEchoProtocol(tr_ms=4000, te_ms=90, matrix=(128, 128), fov_mm=(224, 224),
                                        slice_mm=5, dwell_us=20, lines=range(128), b_value=1000))
result = scan(read_pulseq(text.encode()), maps, ScannerCondition(3.0, 4, coil_seed=0), noise_seed=1)
```

`maps` is any object with `t1_ms`, `t2_ms`, `pd`, `adc`, `ppm` (float32 tensors on the object grid,
a whole multiple of the image matrix), `adc_known`, `field_t`, `fov_mm` and `slice_mm`. Their device
picks the CPU or the CUDA path.

## Model

Hard pulses at the RF centres with flip angles scaled by B1, ideal crushers, no transverse
magnetisation left at the next excitation. For line `l`,
`S_l = PD |Mz_l sin a| sin^2(r/2) exp(-TE/T2) exp(-b_l ADC)`. The noise standard deviation per coil,
sample and component is `1 / (snr0 (field_t/3) V sqrt(T_acq))`, `V` the voxel volume in mm^3 and
`T_acq` the sampled time of the full matrix in s. The default `snr0` and the linear field dependence
are assumptions.

Not modelled: slice profile, motion, T2*, eddy currents, gradient delay, concomitant fields,
magnetisation transfer, exchange, perfusion, anisotropic diffusion, flow, coil coupling.

## Any sequence: `play`

`scan` is the closed form of one spin echo. `play` takes any text `.seq`: gradient echo, inversion
recovery, fast spin echo, echo planar, balanced or fingerprinting trains.

```python
from spectramr_io import scanner_fields as sf
from spectramr_io.scanner_twin import ScannerCondition, play

where = sf.positions(cells=(256, 256), matrix=(128, 128), fov_mm=(224.0, 224.0))
scanner = ScannerCondition(
    0.05, 1, coil_seed=None,
    coil_maps=sf.coil_maps(where, [sf.solenoid(20, length_mm=220, radius_mm=130)],
                           field_t=0.05, b0_axis="x"),
    b0_hz=sf.b0_harmonics(where, {"x2-y2": 400.0, "z2": 250.0}, radius_mm=100.0),
    b0_axis="x", concomitant=True)
out = play(read_pulseq("tse.seq"), maps, scanner, matrix=(128, 128), noise_seed=1)
```

It is an extended phase graph. A state carries the gradient moment `(kx, ky, kz)` and the net
dephasing time, so gradients, off-resonance and T2' follow from one rule, and each coherence has its
own diffusion weighting. `out.signal` is `(coil, sample)` in play order with the trajectory `out.k`;
nothing is assumed Cartesian. States below `min_amplitude` are left out and `out.dropped` reports
the largest of them.

| Input | Where |
|---|---|
| B0 strength and direction | `field_t`, `b0_axis` (`"z"` in a solenoid, `"x"` or `"y"` across the bore) |
| B0 inhomogeneity | `b0_hz`, a number or a map; `scanner_fields.b0_harmonics` makes one |
| B1+ | `b1_scale`, a number or a map |
| B1- | `coil_maps`, or `coil_seed`; `scanner_fields.coil_maps` makes them from wire loops |
| Concomitant fields | `concomitant=True`: the exact field magnitude, without expansion in 1 / B0 |
| T2* | `t2_prime_ms`, a map |
| Gradients, pulses, readouts | the `.seq` file |

Limits:

* A pulse is one rotation at its centre. A frequency offset, an adiabatic or a multiband pulse is
  refused by name, so fat saturation and slice shifts are not available.
* The slice is excited uniformly; a crusher that is not a whole number of turns across it leaks
  as the sinc of a box.
* `scanner_fields.coil_maps` is quasi-static and refuses fields above 1.5 T. Pass the maps of an
  electromagnetic solver there.
* Concomitant fields assume a gradient coil symmetric about B0, and hold the gradient over 8 samples
  when it changes during a readout.
* Not modelled: motion, eddy currents, gradient delay, magnetisation transfer, exchange, perfusion,
  anisotropic diffusion, flow, coil coupling.

Cost grows with cells x samples x states. A 4-coil scan on a V100 takes 1.4 s for a 64 x 64 gradient
echo and 11 s at 128 x 128; use `scan` where a spin echo is enough.

The engine is tested against the sum of single spins on random pulse trains, the library's fast
spin echo kernel and the closed form of `scan`.

## Sources

The reader and writer were written from the Pulseq file format specification (CC BY 4.0). pypulseq
(MIT) is used only as a reference in one test; no code was copied from it.
