# Branches of the patient twin

Scans beyond water and fat of the [patient twin](patient-twin.md): heat, hyperpolarised gas and pyruvate, deuterium, fluorine, EEG in the
scanner, and small animals. Each has a patient, a scan, its known truth and an analysis that gets the truth back. All are torch on the
device of the maps, CPU or CUDA. Nothing here runs unless it is called, and every result is SIMULATED.

The lines of a sequence may be played in any order: samples go to their place in k-space, and a sequence that does not fill the matrix is refused.
A scan of another nucleus takes the proton maps of one slice and refuses flowing blood; use `replace(maps, flow=None)`.

Spectra of protons and phosphorus are in [nuclei-and-spectra.md](nuclei-and-spectra.md), waves and stiffness in [elastography.md](elastography.md).

| Branch | Scan | Analysis | Error of the analysis (tests) |
|---|---|---|---|
| heating | `ablation.acquire_thermometry` | `ablation.temperature_change` | 1 degree (focus), 1.5 degrees (beside a needle), medians |
| carbon-13 | `hyperpolarised_carbon.acquire_carbon` | `fit_kpl` | median 3 % without noise, 10 % with |
| xenon-129 | `lung_xenon.acquire_xenon` | `gas_exchange` | median 3 % without noise; mean of the lungs 15 % with |
| ventilation | `lung_ventilation.ventilation_series` | `fractional_ventilation` | 0.02 to 0.025 of a share of 0.15 |
| deuterium | `spectroscopy` with `deuterium.DeuteriumPulse` | `fit_deuterium` | 1 % without noise; unbiased with |
| fluorine-19 | `fluorine.acquire_fluorine` | `count_cells` | 3 % without noise; within its own error with |
| EEG with fMRI | `eeg_fmri.record_eeg` | `remove_gradient`, `remove_pulse`, `alpha_course` | 13 % of the rhythm |
| mouse and rat | `rodent.measure_relaxation` | `fit_relaxation` | median 4 % without noise; mean of a region 15 % with |

## Heating and ablation: `tissue_heating`, `ablation`

```python
from spectramr_io.tissue_heating import Spot, heat, heated
from spectramr_io.ablation import Needle, acquire_thermometry, temperature_change

needle = Needle(tip_mm=(-60, 0, 0), entry_mm=(-160, 0, 0), watts=3, on_s=(0, 240))
heating = heat(maps, [needle], times_s=(0, 60, 120, 240))
scan = acquire_thermometry(seq, maps, scanner, heating, matrix=(128, 128), noise_seed=1)
change = temperature_change(scan)
```

`heat` steps the bioheat equation of Pennes and keeps temperature, thermal dose and the damage integral; `Heating.dead()` is the
tissue lost. `heated` gives the maps at one time. A temperature of 100 degrees is refused, for boiling is not modelled. A needle
thinner than a cell of the maps hits no cell: render finer maps. Values of liver and of the damage were read (doi:10.1038/s41598-021-84546-6);
those of other tissue are assumptions, and so is the shift of water, -0.01 ppm per degree. Fat does not shift with temperature, so `temperature_change` holds for tissue with water only.

## Hyperpolarised carbon-13: `hyperpolarised_carbon`

`acquire_carbon(maps, scanner, CarbonProtocol(...), noise_seed=)` images pyruvate, lactate and bicarbonate over time. The magnetisation
does not come back after an excitation. `fit_kpl` finds the conversion to lactate from the images without the arterial input. The rates of a
brain and a glioma were read; the bolus, its polarisation, T1 and T2 are assumptions.

## Lungs: `lung_xenon`, `lung_ventilation`, `lung_regions`

`LungRegion(centre_mm, radius_mm, ventilation=, membrane=, blood=)` weakens a part of the lungs, in both scans.

`acquire_xenon` takes a gas image and a dissolved image in one breath-hold; `gas_exchange` parts barrier and red cells by their phase at
`dixon_te_ms`. Do not read the blood from the brightness of the dissolved image: barrier and red cells add with their phases, so what less blood does to it depends on the echo time. With 46 % of the blood left, behind a clot
(`perfusion_behind`), the image at 1.5 T is 4 % darker at the default echo time of 2.23 ms, 34 % brighter at 1.5 ms and 14 % darker at 2.97 ms, while `blood_to_gas` falls to 0.46. T2* was read at 1.5 T; another field needs `XenonProtocol(t2_star_ms=)`. One voxel of the ratio of red cells to barrier is noisy, so
compare means of regions.

`ventilation_series` images protons in free breathing, `PatientSpec("heart", ..., lungs=LungBreath())`; `fractional_ventilation` reads the
share of fresh gas from the change of the signal. The regions follow the drawn lungs: no registration is tested.

## Deuterium: `deuterium`

```python
from spectramr_io.deuterium import DeuteriumPulse, fit_deuterium

pulse = DeuteriumPulse(minutes=60, linewidth_hz=5, averages=4000)
voxel = single_voxel(maps, scanner, pulse, centre_mm=(0, 0), size_mm=(42, 42), noise_seed=1)
fit_deuterium(voxel, pulse)  # {"HDO": ..., "Glc": ..., "Glx": ..., "Lac": ...} in mM
```

At 7 T only. The amounts come from the brain and a glioma of the rat (doi:10.1126/sciadv.aat7314). With one coil, the voxel of the example (8.8 ml, 20 minutes) has
a spread of 1.8 mM in water, 0.6 in glucose, 1.1 in Glx and 0.8 in lactate, as much as the metabolites themselves; 2.9 ml in two minutes has 17 mM in water.
Take the mean of voxels, more coils or a longer scan. A field that is
not flat over the voxel makes the amounts low.

## Fluorine-19: `fluorine`

`acquire_fluorine(seq, maps, scanner, [CellDepot(...)], ReferenceTube(...), ...)` images cells with a fluorine label and a tube beside
the patient. `count_cells` gives the number of cells and its error. The label falls by half in 24 hours, as read; the fluorine of a cell and its T1
and T2 are assumptions. The sequence must keep to `FLUORINE.limits()`.

## EEG with fMRI: `eeg_fmri`

`record_eeg(protocol, spec, slices=, slice_mm=, heartbeat=, seed=)` takes the `FunctionalProtocol` and the `FunctionalSpec` of a
[functional series](functional-twin.md), so both see one activity: the alpha rhythm falls while the task raises the BOLD signal. The gradient artefact is
the slope of the gradients of the sequence that is played, through the loop of the wires of each electrode.

* The series is not gated: a `Heartbeat` with `gate_ms` or `triggers_s` is refused. An irregular one (`beats_ms`) is served.
* `EegSetup(clock_ppm=)` lets the clocks drift apart, which leaves a rest of the gradient artefact.
* The mean of 50 epochs carries some of the rhythm, so the cleaned rhythm is about 10 % off even without artefacts.
* A rhythm that stays on a harmonic of the slices goes with their artefact. `alpha_width_hz` is how far its frequency wanders.

There is no model of the head: electrodes differ by a weight, and no source can be localised.

## Mouse and rat: `rodent`

```python
from spectramr_io.rodent import RodentSpec, fit_relaxation, measure_relaxation, render_rodent, rodent_scanner

maps = render_rodent(RodentSpec("rat", "trunk"), matrix=48, fov_mm=48, field_t=9.4, z_mm=-16)
scan = measure_relaxation(maps, rodent_scanner(9.4, "rat"), matrix=48, noise_seed=1)
t1_ms, t2_ms = fit_relaxation(scan)
```

`matrix` and `fov_mm` take one side or `(y, x)`; `fit_relaxation(scan, region=)` fits the mean signal of a region. Serves 7 to 11.75 T. The maps are ellipsoids. The volumes of cortex, hippocampus and deep nuclei of the mouse were read
(doi:10.1002/mrm.30529), as were T1 and T2 of the heart of the rat and T1 of that of the mouse at 9.4 T; every other value is an assumption, and
`record["tissues"]` says which. A T2 below the first echo time, as in the lungs, is not measured well. Use `rodent.LIMITS` for your own sequences: a
clinical gradient cannot encode such a field of view in time. Seven spin echoes of 48 x 48 take about 3 s on two CPU threads, of 96 x 96 about 50 s.

## Not modelled

* Heat: large vessels, water cooling, boiling, and the sound, light or current that makes the heat.
* Carbon and xenon: flow within an image, oxygen, exchange with lactate that was there before.
* Fluorine: anaesthetic gases, and cells that die and leave their label.
* EEG: radio-frequency pulses, motion of the head and vibration.
* Animals: heartbeat, breathing, T2*, disease, and differences between strains beyond the size.
