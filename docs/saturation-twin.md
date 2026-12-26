# Saturation twin: magnetisation transfer and CEST

A simulated patient whose water exchanges protons with a bound pool and with dissolved pools, scanned
after an off-resonance saturation train. The result is SIMULATED data.

```python
from spectramr_io import patient_twin as pt
from spectramr_io.saturation_scan import Readout, SaturationTrain, acquire_cest, acquire_mt
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.tissue_pools import tissue_pools

patient = pt.PatientSpec("brain", "tumour", seed=3)
maps = pt.render_patient(patient, matrix=64, fov_mm=220, field_t=3.0, device="cuda")
pools = tissue_pools(maps, solutes=("amide", "guanidinium", "noe"))
scanner = ScannerCondition(3.0, 4, coil_seed=1)

mt = acquire_mt(maps, pools, scanner, offset_hz=2000.0, noise_seed=1,
                train=SaturationTrain(b1_ut=5.0, pulse_ms=10.0, shape="gaussian"),
                readout=Readout("gradient_echo", (64, 64), tr_ms=40.0, te_ms=8.0, flip_deg=8.0,
                                sequence={"dummies": 60}))
without, saturated = mt.kspace                    # (coil, ny, nx) each: MTR = 100 (S0 - S) / S0

cest = acquire_cest(maps, pools, scanner, offsets_ppm=[-300, -4, -3.5, -3, 0, 3, 3.5, 4], noise_seed=1,
                    train=SaturationTrain(b1_ut=1.5, pulse_ms=100.0, pulses=20),
                    readout=Readout("echo_planar", (64, 64), tr_ms=5000.0, te_ms=40.0, flip_deg=90.0,
                                    sequence={"dwell_us": 4.0}))
series, offsets = cest.kspace, cest.offsets_ppm   # (offset, coil, ny, nx)
```

`weight` of the result is the noise-free truth: water magnetisation before the excitation over the
steady state of a single pool without saturation (gradient echo) or over equilibrium (echo planar). `bound_fraction` is the bound pool's share of the protons. B0, B1+,
coils, noise, T2' (`t2_prime_ms=`), gradient delay, eddy currents and nonlinear gradients are those of
[the scanner twin](scanner-twin.md); `Readout.lines` undersamples. The maps' device chooses the backend.

Offsets are in ppm from the nominal water line, positive downfield: amide at +3.5, the Overhauser pool
at -2.75. A positive `b0_hz` moves every line up. Saturation amplitudes are in microtesla, root mean
square over one pulse, times the local `b1_scale`.

## Model

The Bloch-McConnell equations of each cell: `x, y, z` of water and of every solute, `z` of the bound
pool, exchange of first order between water and each pool, matrix exponentials over steps of constant
RF (`kernels/saturation`, float64). The bound pool absorbs RF at the rate `pi w1^2 g(offset)`
([Henkelman 1993](https://doi.org/10.1002/mrm.1910290607)) with a super-Lorentzian `g`
([Morrison 1995](https://doi.org/10.1006/jmrb.1995.1111)), or `lineshape="gaussian"` / `"lorentzian"`.

A cycle is excitation, recovery, train, spoiler, `delay_ms`. A gradient echo has one train per line and
every image is in its steady state. An echo-planar image has one train and one excitation; images
follow each other every `tr_ms`, the first from equilibrium, and each starts with what the one before
left. The proton density times `weight` is then scanned by `play`; inverted cells (a train near the
water line can leave them) are played alone and subtracted.

T1 and T2 of the maps are observed values. The water pool's own R1 is set so that the slowest rate of the
exchanging system is `1/T1`; T2 is taken as that of water with its bound pool.

## Values

`pool_table()` lists every number with its status and reference. Ratios are protons per proton of water
(111 M). Relaxation of the pools and their ppm are the same for all tissues.

| Tissue | Bound ratio | Rate, 1/s | T2, us | Status |
|---|---|---|---|---|
| cortical grey | 0.050 | 40 | 9 | [van Zijl 2018](https://doi.org/10.1016/j.neuroimage.2017.04.045), Table 1 |
| white matter | 0.139 | 23 | 10 | [Stanisz 2005](https://doi.org/10.1002/mrm.20605), in vitro; copied from the pulseq-cest library, the paper's table was not read |
| deep grey | as cortical grey | | | assumption |
| cerebellum and brainstem | mean of grey and white | | | assumption |
| CSF, ventricle, fat | none | | | assumption |
| tumour | white matter x 0.27 | as white | as white | from the fractions 6.0 % and 1.7 % of [Tozer 2011](https://doi.org/10.1002/nbm.1614) (glioma) |
| oedema | white matter x 0.35 | as white | as white | from 2.2 % around the tumour, same source |
| MS lesion, enhancing lesion | white matter x 0.65, x 0.4 | as white | as white | sizes are assumptions; the fall is reported by [Davies 2004](https://doi.org/10.1191/1352458504ms1105oa), which also found a longer bound T2, not modelled |
| stroke | mean of grey and white | | | assumption |

| Pool | ppm | Protons, mM | Rate, 1/s | T2, ms |
|---|---|---|---|---|
| `amide` | 3.5 | 72 | 30 | 100 |
| `guanidinium` (creatine) | 2.0 | 20 | 1100 | 170 |
| `amine` (glutamate) | 3.0 | 20 | 5500 | 200 |
| `noe` | -2.75 | 500 | 16 | 5 |

These are grey-matter values of van Zijl 2018; `noe` joins its five lines (-1.75 to -3.75 ppm, 100 mM
each) into one at their mean. Other tissues have the same solutes, an assumption, except:

* tumour: amide x 1.4 (higher: [Zhou 2003](https://doi.org/10.1002/mrm.10651)), `noe` x 0.5 (lower in
  glioma: [Heo 2016](https://doi.org/10.1002/jmri.25108));
* oedema: `noe` x 0.7 (asymmetry around the tumour above that of white matter:
  [Paech 2014](https://doi.org/10.1371/journal.pone.0104181));
* stroke: amide rate x 0.40 (slower with acidosis: [Zhou 2003](https://doi.org/10.1038/nm907); a pH fall
  of 0.4 assumed).

The papers give the direction; the sizes are assumptions. The two `noe` factors were chosen so that the
asymmetry at 3.5 ppm of the tumour lies above that of white matter, as observed: with the amide change
alone it lies below at 1.5 uT, because less of the bound pool leaves more of the Overhauser effect visible.

T1 of the bound pool (1 s) and of the solutes (1.3 s) are assumptions.

Every other tissue (muscle, liver, cartilage, blood, ...) is **unknown and refused by name**; give
`tissue_pools(values={"muscle": {"bound_ratio": ...}})` for it. The values serve 1.5 to 7 T; other
fields need `extrapolate=True`, which the record then says. Line positions scale with the field, pool
sizes and exchange rates do not.

## Limits

* The super-Lorentzian diverges on resonance. Within 1 kHz of the line a parabola in the offset replaces
  it, with the same value and slope at 1 kHz. This is a convention; it sets the bound pool's share of a
  CEST spectrum near water.
* Fat is not a pool of water: it keeps its own line near -3.5 ppm, and a train there saturates it
  directly.
* Transverse water is taken as spoiled before each train and each excitation. For a gradient echo with a
  short TR the weight multiplies the steady state of the phase graph, which has its own small transverse
  coherences.
* The approach to the steady state of a gradient echo is that of the single pool: give enough `dummies`.
* The pulses of a train keep one phase and nothing is spoiled between them. The excitation does not
  saturate the bound pool.
* The ratio of a lesion depends on its longer T1 as well as on its bound pool, and the two oppose each
  other: at 3 T the MS lesion of the table is 3 points below white matter at a flip of 15 degrees and
  less than 1 point below at 8. Simulate the PD- and T1-weighted scans too (other `flip_deg` and `tr_ms`)
  to correct for T1.
* The train is not in the `.seq` file and its power is not checked against SAR or hardware limits.
* Not modelled: a dipolar reservoir, exchange between solutes, pH and temperature (other than through
  `values`), spread of the values between patients.
* Refused by name: stacks, flowing blood, motion, slice profiles, frozen contrasts, 3-D readouts.

Fits of such data are inverse problems and not part of the twin. The percentage
`100 (S0 - S) / S0` and the asymmetry `Z(-d) - Z(+d)` have the signs used here.
