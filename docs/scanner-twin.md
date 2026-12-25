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

## Sources

The reader and writer were written from the Pulseq file format specification (CC BY 4.0). pypulseq
(MIT) is used only as a reference in one test; no code was copied from it.
