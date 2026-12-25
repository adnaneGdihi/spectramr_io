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
sample and component is `1 / (snr0 g V sqrt(T_acq))`, `V` the voxel volume in mm^3 and `T_acq`
the sampled time of the full matrix in s. `g` is the SNR over that at 3 T: signal grows as `B^2`, body
noise as `B` and coil noise as `B^(1/4)` (Hoult and Lauterbur 1979), so SNR goes as `B^(7/4)` where the
coil dominates and as `B` where the body does. They are equal at `noise_crossover_t`, 0.5 T by default;
published values lie between 0.25 and 1 T and depend on the coil. The default `snr0` is an assumption.
Measured SNR above 3 T rises faster, as `B^1.5` to `B^1.65`, which is not modelled.

Not modelled: slice profile, motion, T2*, eddy currents, gradient delay, concomitant fields,
magnetisation transfer, exchange, perfusion, anisotropic diffusion, flow, coil coupling.

## Thick slices

`tissue_maps.slab(layers)` makes one thick slice of several thin ones. `scan` images each layer and
averages the signals, as a voxel does, with the noise of one acquisition. The slab's own maps are the
averages with PD as weight, which is not the same: an ADC read from the averaged signals lies below the
averaged ADC wherever fluid is in the voxel. `play` takes the layers one at a time.

## The converter

`ScannerCondition(digitiser=Digitiser(bits=16, fill=0.8, oversampling=1))` rounds and clips the noisy
samples as the receiver's analogue-to-digital converter. The gain is common to the coils and puts the
largest component of the scan at `fill` of the full scale; above 1 it clips. Averaging `oversampling`
conversions divides the step by its square root where the noise spans at least half a step; below that,
averaging gains nothing. `result.digitised` holds the full scale, the step, the noise in steps
and the share clipped. Not modelled: converter nonlinearity, clock jitter, a gain per coil.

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

Cost grows with cells x samples x states. A 4-coil scan of 128 x 128 on a V100 takes 0.1 s
for echo planar, 0.2 s for a gradient echo and 1.8 s for a fast spin echo of 8 echoes.

The engine is tested against the sum of single spins on random pulse trains, the library's fast
spin echo kernel and the closed form of `scan`.

## Writing sequences

`spectramr_io.sequence_library.write_sequence(family, **options)` writes a signed 1.5.0 file of a
common family, which `play` and Pulseq interpreters read:

| Family | Options besides the geometry |
| --- | --- |
| `spin_echo` | those of `SpinEchoProtocol` |
| `gradient_echo` | `tr_ms`, `te_ms`, `flip_deg`, `dummies`; RF and gradient spoiled |
| `balanced_ssfp` | `tr_ms`, `flip_deg`, `dummies`; the echo is at TR / 2 |
| `inversion_recovery` | `tr_ms`, `te_ms`, `ti_ms`, `dummies` |
| `fast_spin_echo` | `tr_ms`, `te_ms`, `echo_train`, `echo_spacing_ms`, `refocus_deg`, `ti_ms`, `dummies` |
| `echo_planar` | `tr_ms`, `te_ms`, `flip_deg`, `dummies` |

The geometry is `matrix`, `fov_mm`, `slice_mm`, `dwell_us`, `pulse_ms` and the gradient limits. An
option a family does not have is refused, and so is a timing the gradients cannot play.
`sequence_encoding.encode(text)` gives the k-space of each sample and the TE, TR, TI, flip angle and
echo train of any file. `played_kspace` places the samples of a Cartesian one on their grid.

```python
from spectramr_io.sequence_encoding import encode, played_kspace
from spectramr_io.sequence_library import write_sequence

flair = write_sequence(
    "fast_spin_echo", matrix=(128, 128), fov_mm=(224.0, 224.0), slice_mm=5.0,
    tr_ms=9000, te_ms=80, ti_ms=2300, echo_train=16, echo_spacing_ms=10,
)
code = encode(flair)
out = play(code.sequence, maps, scanner, matrix=(128, 128), noise_seed=1)
kspace, sampled = played_kspace(out.signal, code, (128, 128), (224.0, 224.0))
```

## Sources

The reader and writer were written from the Pulseq file format specification (CC BY 4.0). pypulseq
(MIT) is used only as a reference in one test; no code was copied from it.
