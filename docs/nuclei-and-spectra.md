# Other nuclei, spectra and T1rho

What a patient of the [patient twin](patient-twin.md) looks like beyond the T1, T2 and density of its water: sodium images, proton and phosphorus
spectra, and spin-lock contrast. Everything is SIMULATED, runs on the device of the maps, and is off until it is called: no scan of protons changes.

## Another nucleus on the same engines (`nuclei`)

`nuclei.PROTON`, `SODIUM`, `PHOSPHORUS`, `CARBON`, `XENON`, `FLUORINE` and `DEUTERIUM` hold the gyromagnetic ratios (42.577, 11.2695, 17.235, 10.708, 11.777, 40.05 and 6.536 MHz/T) and spins. The scan engines are written for
protons, and take the ratio only through the Larmor frequency `f0 = gamma B0`: the chemical shift is `ppm f0`, the concomitant field `|G|^2 / 2 f0` with G in
Hz/m, the noise a function of `f0`. A nucleus X at `B0` therefore plays exactly as protons at `B0 gamma_X / gamma_H`. `Nucleus.scanner(scanner)` and
`Nucleus.maps(maps, share, t1_ms=..., ...)` make that change:

| Quantity | What happens to it |
|---|---|
| k-space | in the sequence: Pulseq gradients are in Hz/m, so a file has the k-space of the nucleus it is played for |
| gradients | `Nucleus.limits()` gives `sequence_library` 40 mT/m and 150 T/m/s in the units of that nucleus: 3.8 times less for sodium |
| B0 map in Hz (`b0_hz`, of protons) | times `gamma_X / gamma_H` |
| signal | `share` (nuclei over water protons) times `gamma_X / gamma_H` times `I(I+1) / (3/4)`; one more power is in the field |
| noise | the coil's and the body's, at the frequency of the nucleus |

The coil is a proton coil retuned: `snr0` and the noise crossover stay. RF exposure is not computed here: a pulse of sodium needs 3.8 times the field of one of protons.
`FatPulse` is refused for other nuclei. The number 42.577 is written once in Python (`nuclei`) and once in Rust (`kernels`); a test compares them with the CUDA sources.

## Sodium (`sodium`)

```python
from spectramr_io.nuclei import SODIUM
from spectramr_io.sodium import acquire_sodium
seq = parsed_sequence("gradient_echo", ..., te_ms=2.0, **SODIUM.limits())
played = acquire_sodium(play, seq, maps, scanner, matrix=(64, 64), noise_seed=1)   # maps and scanner as for protons
```

In tissue 60 percent of the signal have a short T2 and 40 percent a long one, as a spin of 3/2 in slow motion has; fluid has one T2. `scan` or `play` runs once per part, so
sodium costs two scans. `record["sodium"]` lists concentration, T1, T2 and DOI of each tissue. A tissue without a value (liver, kidney, stroke, ...) is refused by
name until `concentrations={"liver": 30.0}` gives mmol/l.

| Tissue | mM | T1 ms | T2 short / long ms | Read in |
|---|---|---|---|---|
| grey matter | 46.9 (deep: 40.3) | 25 | 5.0 / 31.5 | doi:10.1038/s41598-018-22711-0 (7 T, T2*); T1: middle of a review's range, doi:10.1002/jmri.24168 |
| white matter | 38.2 | 25 | 4.4 / 38.3 | the same |
| CSF | 145 | 52.5 | 60 | middles of the review's ranges |
| MS lesion | 51.2 | as white matter | as white matter | 46.8 over 34.9 mM, doi:10.1093/brain/awt149 |
| tumour, oedema | 103, 98 | as white matter | as white matter | doi:10.1148/radiol.2272020483 |
| blood | 87 | 30 | 2.5 / 16 | doi:10.1002/mrm.27996 and the review |
| muscle | 17 | 28.2 | 3.0 / 12.9 | doi:10.1002/mrm.28428, doi:10.1186/s12891-022-05879-5 |
| cartilage | 207 | 14.5 | 0.4 / 12.6 | doi:10.3390/diagnostics11122301 |
| myocardium, infarct | 45, 59 | as muscle | as muscle | doi:10.1148/radiol.2481071027 |

"As ..." is an assumption, and so is the use of these times at every field. Studies of the brain differ by a third (52 and 42 mM at 3 T in doi:10.1002/jmri.26705). The tumour's 103 mM comes from a
paper with 69 mM in white matter, not 38. A T2* measured in a voxel is used as T2, so a field map on top of it counts part of the dephasing twice.
Not modelled: residual quadrupolar splitting, multiple-quantum signals, sodium inside and outside cells apart.

## Proton spectra (`spectroscopy`)

```python
from spectramr_io.spectroscopy import Press, single_voxel, spectroscopic_image
press = Press(tr_ms=2000, te1_ms=15, te2_ms=20, averages=64, water_residual=0.001, linewidth_hz=3)
one = single_voxel(maps, scanner, press, centre_mm=(10, 25), size_mm=(20, 20), noise_seed=1)
ppm, spectrum = one.spectrum()          # one.truth: {"NAA": mM, ...}
csi = spectroscopic_image(maps, scanner, press, matrix=(16, 16), noise_seed=1)   # csi.image(): (coil, y, x, sample)
```

Every object cell gives the decay of its tissue at its own frequency: `maps.b0_hz` (gas, `patient_field`) and `scanner.b0_hz` widen, split and shift the lines. `maps` is a slice, a Slab
or the slices of a volume, all of them excited. The signal is the mean over the excited volume with the protons of pure water counting 1, so a scan with
`water_residual=1` is the concentration reference; the noise is that of `scan` for the same volume and readout time.

* **Metabolites** (`metabolites.TISSUES`): NAA, total creatine and choline, myo-inositol, glutamate, glutamine and lactate for grey and white matter, MS lesion, stroke, tumour rim and core, and oedema. The
  record gives each amount, T1 and T2 its status and DOI. Amounts of normal tissue: doi:10.1002/mrm.20901 (NAA, Cr, Cho), doi:10.1002/jmri.21453 and doi:10.1002/nbm.1754 (the others); T2: doi:10.1002/nbm.1767; T1: doi:10.1002/jmri.21453.
  Assumptions: the T1 of inositol, glutamate and glutamine (7 T values), the lactate of a stroke (10 mM; it was seen, not measured) and of a necrotic core, whatever a lesion does not have measured (as white matter), oedema and cerebellum
  as white matter, no metabolites in fluid and scalp. `concentrations={"stroke": {"Lac": 5.0}}` replaces an amount.
* **Coupled spins** (`spin_systems`): the density matrix of each molecule through ideal pulses, strong coupling included. The doublet of lactate at 1.31 ppm is inverted at TE 144 ms and upright at 288 ms.
  Shifts and couplings are those of Govindaraju 2000 as FID-A's files state them; the table of the paper itself was not read.
* **Fat** is one line at the shift of the maps (1.25 ppm). In an image the scalp is excited too and its fat reaches the brain through the side lobes of the voxels, as in a scan without outer-volume suppression.
* `basis(names, press, field_t)` is the `basis` of the solvers [`quest` and `spectrum_basis_fit`](solvers.md); a test fits a noisy tumour voxel back to its amounts within 10 percent.

* **Macromolecules** (`Press(macromolecules=True)`, `macromolecules.LINES`): ten broad lines at the shifts of a consensus paper (doi:10.1002/nbm.4393), 11.1 mmol/kg of methyl groups at 0.94 ppm and the others by ratios
  measured in a rat (doi:10.1002/mrm.28910). T2 is 32 ms, T1 300 ms (assumption), the same for grey and white matter (assumption). Off by default.
* **Body** (`body_metabolites`): breast, shoulder, lumbar spine, neck and fetus are served. Read: choline of the healthy breast, 0.48 mmol/kg (doi:10.1002/jmri.23748), and T1 and T2 of the creatine of muscle (doi:10.1002/nbm.4266).
  **All other amounts there are assumptions**, those of a breast cancer (2 mM of choline) and of the fetal brain among them. Cartilage, tendon, ligament, discs, vertebral marrow and amniotic fluid hold nothing (assumption).

Not modelled: lipids inside muscle cells, the displacement of the voxel by the chemical shift (and what it costs coupled spins), the other lines of fat, eddy currents, motion, spoiling errors, water exchange. `b1_scale` acts on every line as on a
single spin. `ScannerErrors`, `b0_spread_hz` and a digitiser are refused. No sequence file is played: `play` has no spectroscopy.

## GABA by editing (`edited_spectra`)

```python
from spectramr_io.edited_spectra import MegaPress, edited_voxel, fit_edited
mega = MegaPress(averages=128, linewidth_hz=4, macromolecules=True)     # TE 68 ms, pulses at 1.9 and 7.5 ppm, 60 Hz wide
scan = edited_voxel(maps, scanner, mega, centre_mm=(0, 0), size_mm=(30, 30), noise_seed=1)
fit_edited(scan, mega)["GABA"]     # mM; scan.on.truth["GABA"] is the truth
```

The two editing pulses are in the density matrix: each turns a spin by half a turn at its centre and by less beside it, with crushers around it. Half the difference holds 0.49 of the two protons at 3.01 ppm; three scanners
gave 0.37 to 0.44 (doi:10.1016/j.mri.2017.04.013). NAA is lost in part, Glx is edited at 3.75 ppm, and the macromolecule at 3.00 ppm, coupled to 1.70 ppm, is edited with GABA (its coupling of 7.3 Hz is an assumption).
GABA: 1.5 mM in cortex, 1.7 in deep grey matter, 1.5 in the cerebellum (doi:10.1002/nbm.1754, 7 T), 0.6 in white matter (assumption); T1 1310 ms (doi:10.1002/jmri.23817), T2 88 ms (doi:10.1002/jmri.22865). A lesion holds none until
`concentrations` gives it, and `Press` never adds GABA by itself. In a flat field the fit returns the truth within 1 percent, in a drawn head within 10 percent (it takes the relaxation of one tissue).
Not modelled: drift between the scans, homocarnosine, the displacement of the voxel. Shifts and couplings of GABA are recalled (assumption).

## Phosphorus spectra (`phosphorus`)

`phosphorus.PulseAcquire(flip_deg=..., delay_ms=..., tr_ms=...)` goes where `Press` goes. Its default bandwidth of 6000 Hz holds the spectrum at 7 T; a line outside the bandwidth of any readout is refused by name, not folded. The twelve lines (PCr, three of ATP, inorganic phosphate inside and outside cells, four of membranes, NAD, UDPG) with
shift, width, T1 and concentration are the table of doi:10.1002/nbm.3384 for the brain at 7 T, one set for all of its tissue; another field, and lesions without amounts of the caller's, are refused. The couplings of ATP are in the widths, so there is no
echo.

`phosphorus.BODY` holds muscle, liver and heart at 7 T in the same names, and `phosphorus.BODY_3T` at 3 T, the highest field at which `render_patient` draws them. The field of the maps chooses:

| Tissue | Read | Assumed |
|---|---|---|
| `muscle` | T1 of calf muscle and the width of PCr (11.2 Hz), doi:10.1002/mrm.22057 | amounts (PCr 33 mM, ATP 8.2 mM, Pi 4 mM, diesters 3 mM), other widths |
| `liver` | amounts, doi:10.1002/jmri.26225 (no PCr) | T1, widths; ATP-beta as ATP-alpha |
| `myocardium` | PCr over ATP, 1.78, doi:10.64898/2026.09.04.26362251 (a preprint) | ATP 5 mM, T1, widths; no 2,3-DPG of the blood |

At 3 T the amounts are the same. Read were the T1 of PCr, Pi and ATP in calf muscle (6.4, 5.2, and 4.5, 2.6 and 3.5 s for ATP-gamma, -alpha and -beta, doi:10.1002/mrm.10426)
and those of PCr and ATP-gamma in a heart (5.8 and 3.1 s, doi:10.1002/mrm.21867). Assumed are every other T1, those of the liver among them, and all widths: 3/7 of those at 7 T, and 35 Hz for ATP, whose couplings do not shrink with the field.

A tissue in the voxel for which nothing is held, such as blood or cartilage, is refused by name until `concentrations` names it. `concentrations={"blood": {}}` says that it has no phosphorus to see, at any field, and an amount
of 0 of any signal of the table says the same of that signal. An amount above 0 of a signal that the tissue does not hold takes shift, width and T1 of the brain, so it is served at 7 T alone.

Not modelled: exchange between PCr and ATP, other fields than 7 T and, for a body, 3 T.

## T1rho (`t1rho`)

```python
from spectramr_io.t1rho import SpinLock, locked
series = [locked(scan, seq, maps, scanner, SpinLock(ms, 500.0, kind="rotary_echo"), noise_seed=i) for i, ms in enumerate((0, 20, 40, 60))]
```

**The engine plays no spin-lock pulse**: its RF pulses are instants. `locked` computes in closed form what a 90 degree pulse, a lock of `lock_ms` and a pulse back leave of the magnetisation of each cell, and runs `scan` or `play` on it. B0 and B1+ of the scanner act
on the pulses and on the lock, whose field tilts: `simple` shows the bands of both errors, `rotary_echo` only those of B0. The form agrees with a step-by-step solution of the Bloch equations to 1e-6. It is exact for a sequence whose every
excitation is one of 90 degrees right after its own lock, and otherwise ignores the order of the lines.

Values at 3 T, 500 Hz unless said: grey matter 72.3 and white matter 67.4 ms (doi:10.1038/s41598-018-19452-5), MS lesion 112 at 300 Hz (doi:10.21037/qims-2025-1075), liver 43.0 (doi:10.1259/bjr/98745548), muscle 26.9 (doi:10.1038/s41598-017-14581-9), cartilage 32.6
(doi:10.1002/nbm.3760), meniscus 80 at 575 Hz (doi:10.1186/s12891-017-1560-y), myocardium 54 and chronic infarct 79 at 750 Hz (doi:10.1186/s12968-014-0104-y; the field of that study was not read). T1rho depends on the frequency of the lock, so a lock more than a quarter
away from the measurement, or another field, is refused until `t1rho_ms={tissue: ms}` gives a value; so are tissues without one. CSF and fat take the T2 of the maps (assumption). Not modelled: two T1rho in a tissue, the
angle of collagen to B0, relaxation in the two short pulses.
