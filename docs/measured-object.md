# A measured scan as the object

These functions turn a measured magnitude image into `TissueMaps`, so that the scanner twin can image
the same object again with another sequence, field or hardware. Every later acquisition is SIMULATED,
and what the maps hold beyond the input image is an assumption unless the text below says it was
fitted. No result here supports a diagnostic statement.

| Function | Input | Contrast under a new sequence |
|---|---|---|
| `measured_object.object_from_image` | one image | frozen: other sequences are refused |
| `measured_labels.object_from_labels` | one image and tissue labels or probabilities | follows the class values of the tissue table |
| `measured_head.head_from_t1w` | one T1-weighted head volume | follows the tissue table; the voxels hold shares of five tissues |
| `measured_fit.fit_contrasts` | several registered images | follows the fitted T1 and T2, at the images' field |

```python
from spectramr_io.contrast_signal import Contrast
from spectramr_io.measured_labels import object_from_labels
from spectramr_io.scanner_twin import ScannerCondition, scan

obj = object_from_labels(
    image, labels, label_names=("background", "white_matter", "cortical_grey", "csf"),
    contrast=Contrast("spin_echo", tr_ms=500, te_ms=18.4), field_t=0.3, target_field_t=3.0,
    fov_mm=(240.0, 240.0), slice_mm=5.0, noise_std=1.5,
)
result = scan(seq, obj.maps, ScannerCondition(3.0, 1, coil_seed=None), noise_seed=None)
# result.kspace * obj.unit is in the units of the input image.
```

## A real head, matched to a real scan (`measured_head`)

The drawn brain of `patient_twin` has sharp borders, and its scans hold more fine detail than those of a person. `measured_head` takes
the outlines of a person instead:

```python
from spectramr_io.fat_spectrum import FAT_TRAIN
from spectramr_io.measured_head import head_from_t1w, object_from_shares
from spectramr_io.receive_band import ReceiveBand
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import parsed_sequence

ny, nx, fov, dwell_us = 396, 768, (226.8, 440.0), 6.0
head = head_from_t1w(volume, voxel_mm)                      # (z, y, x), to the vertex, to the back, across
shares = head.shares(45.0, slice_mm=5.0, fov_mm=fov, shape=(2 * ny, 2 * nx), turned=True)
maps = object_from_shares(shares, field_t=3.0, fov_mm=fov, slice_mm=5.0, oversample=2, fat=FAT_TRAIN)
seq = parsed_sequence(
    "fast_spin_echo", matrix=(ny, nx), fov_mm=fov, slice_mm=5.0, tr_ms=6190.0, te_ms=112.86, echo_train=22,
    echo_spacing_ms=10.26, refocus_deg=180.0, view_order="linear", dummies=1, dwell_us=dwell_us, pulse_ms=2.0,
)
scanner = ScannerCondition(
    3.0, 4, coil_seed=1, snr0=18.0, noise_covariance=[[1.0 if i == j else 0.3 for i in range(4)] for j in range(4)],
    receive_band=ReceiveBand(filter_hz=0.76e6 / dwell_us, filter_order=4),
)
play(seq, maps, scanner, matrix=(ny, nx), noise_seed=1, method="tissues")
```

What decides whether such a scan looks like a real one, in the order of its effect:

* **The acquired matrix and slice, not the stored pixels.** Stored images are often interpolated to half the acquired pixel.
* **`turned`.** Head scans usually read from front to back and encode phase from left to right.
* **The order of the train** (`view_order`), the fat (`FAT_TRAIN`), and the noise. Measure real noise in the middle of the readout: at its
  oversampled edges the filter of the receiver has taken most of it.

Checked against public data, nothing fitted to the scans that were compared. Heads are 6 of the 11 people at 3 T of Zenodo 15374450, the raw scans
are 32 T2-weighted brains of 396 lines at 3 T of fastMRI, a slice of each. Medians:

| Figure | Real | From a real head | Drawn brain |
|---|---|---|---|
| energy at 4 to 5 cycles/cm along the readout, over that at 1 to 2 | -18.4 dB | -16.9 dB | -16.0 dB |
| the same at 7 to 8 cycles/cm | -28.5 dB | -28.2 dB | -19.4 dB |
| energy at 7 to 8 cycles/cm along the phase encoding, both halves | -18.8, -18.0 dB | -21.2, -19.5 dB | -14.9, -15.3 dB |
| turn of the coil phase from left to right | 0.13 rad/cm | 0.15 rad/cm | |
| the same from front to back | 0.14 rad/cm | 0.05 rad/cm | |

The tissue signals, from the T2-weighted (echo time 80 ms) and the fluid-suppressed scan (125 ms) of the same 11 people whose T1-weighted
scan gave the shares, against the signal equation:

| Signal over that of white matter | Real | Simulated |
|---|---|---|
| fat, T2-weighted | 1.83 | 1.65 with `FAT_TRAIN`, 0.67 with one T2 |
| fat, fluid-suppressed | 3.09 | 2.25 with `FAT_TRAIN`, 0.50 with one T2 |
| grey matter, T2-weighted | 1.40 | 1.42; 1.38 with `BRAIN_T1` |
| grey matter, fluid-suppressed | 1.17 | 1.40; 1.21 with `BRAIN_T1` |
| fluid in the ventricles, T2-weighted (5 people) | 3.1 | 2.2; 3.3 with `restore=True` |

Two of the differences go with options that are off by default (180 degree refocusing; at 120 degrees grey matter has 1.33 and 1.16, and fluid 1.9 and 2.7 without and with the pulse):

* The T2-weighted scans show more fluid than their repetition time allows. `restore=True` of `fast_spin_echo` turns the last echo back to z, which brings the fluid near. The scan data
  we read does not say whether the scanner played such a pulse.
* Grey matter in a fluid-suppressed scan is too bright, since its T1 of 1331 ms, from saturation recovery, relaxes it too far within the inversion time. With 1607 ms, which an
  inversion-prepared sequence gave (doi:10.1007/s10334-008-0104-8, the study that the twin has its values at 1.5 and 7 T from), it is near: `PatientSpec(tissue_scale=brain_t1_scale())` for a patient,
  `tissue_values={"cortical_grey": {"t1": 1607.0}}` for a measured head. What does not explain it: another echo spacing or repetition time (no change), a
  T2 of grey matter short enough (95 ms, which takes the T2-weighted ratio to 1.27), an inversion time of 2050 ms in the place of the 2800 ms of the scan data, and
  magnetisation transfer, which weakens white matter more than grey (doi:10.1002/mrm.21999) and so raises the ratio.

The table compares pure tissue. In scans played from the shares of three of these heads (128 x 128, 5 mm), where voxels called grey hold up to a fifth of other tissue, fluid goes from 2.1 to 3.2 with the pulse,
and grey matter from 1.27 to 1.10 in the fluid-suppressed scan with `BRAIN_T1`: from too bright to somewhat too dark. In the T2-weighted scan it is 1.46 with neither and 1.51 with both, for 1.40 in people.

Known differences: the scalp of
the raw scans is about 2.5 times as bright as simulated, in other people than those of the heads; the phase turns less from
front to back, which an echo that comes late by up to a sample would explain (`EchoError`).

`head_from_t1w` splits tissues by brightness. It is not a segmentation for measuring volumes, and it needs a T1-weighted gradient echo with
the scalp, axes and voxel size right. The grid of `shares` should be at least twice the matrix.

## Protocols

`Contrast(family, tr_ms, te_ms, flip_deg, refocus_deg, ti_ms, b_value)` is the protocol that made an
image; `flip_deg` is the excitation. A `PulseqSequence` that the closed form reads (spin echo,
spoiled gradient echo) can be given instead. The families are `spin_echo`, `gradient_echo` and
`inversion_recovery`, all with the transverse magnetisation spoiled and an ideal inversion, and
`fast_spin_echo`: the echo nearest `te_ms` of a train of `etl` echoes spaced `esp_ms`, from the
extended phase graph of `scanner_closed_echo`, after an ideal inversion if `ti_ms` is given. It has
no slice profile, and one echo stands for the whole image: the blur of a train is not in it.

## The density, and where it is not measured

`object_from_labels` divides the image by the signal of each voxel's tissues at the original protocol
and field. T1 and T2 come from `patient_twin.tissue_table` at both fields; PD and ADC are those of
its 3 T rows at every field (assumption). A tumour's rim and core, oedema and an MS lesion have the values of white matter times
their 3 T ratios, as in the patient twin, and `cerebellum_brainstem` the mean of cerebellar grey and white matter (assumption); a
`stroke`, whose values depend on its age, and other labels without a row of the table are refused; call `bone`, which gives no
signal, background. `tissue_values={tissue: {"t1_ms", "t2_ms"}}` replaces T1 and T2
of every tissue with effective values, at one field only. A voxel is ill-conditioned when its signal is below
`min_signal` of the strongest class's (a nulled tissue) or it is half background or more.
`MeasuredObject.ill_conditioned` marks it. Its density is 0 (`unresolved="zero"`) or the table's
(`"tissue_pd"`); neither is measured. Probabilities give a `Slab` with one layer per class, which
`scan` adds as a voxel does and `play` refuses.

## Frozen contrast

`object_from_image` sets T1 and T2 to values that are not tissue values. `scan`, `play`,
`play_volume` and `scan_volume` refuse such maps with a sequence of another contrast. For an original
that is an inversion or an echo train, pass its `.seq` as `original=`, or the refusal also covers it.
`other_sequences="frozen"` lifts the refusal: the image keeps its relative contrast and changes its
overall level with TE and flip angle.

## Several contrasts

`determinable(contrasts, field_t, assume=())` says which of `t1_ms`, `t2_ms` and `pd` a set of
protocols determines at white and grey matter. `fit_contrasts` refuses a set that leaves one of the
parameters it has to fit undetermined; `assume=` takes a known or assumed T1 or T2. It needs the
noise per component of each image and returns Cramer-Rao bounds, a misfit map and two masks:

- `undetermined`: background, a bound above `max_relative_std`, a solution on the edge of the range,
  `ambiguous`, or a mean squared misfit per contrast above `max_misfit` (noise units): the model
  does not explain the data, as happens with real tissue or an assumed value that is wrong. Also
  `min_signal` and `max_density`, below.
- `ambiguous`: two different solutions fit equally well. This is common with few contrasts. For a
  spin echo of TR 500 / TE 18.4 ms, one of 5500 / 128 ms and an inversion recovery of 7500 / 98 ms,
  TI 1655 ms (the protocols of a 0.3 T brain set), more than half of random T1 in 300 to 1800 ms and
  T2 in 40 to 240 ms have a second exact solution. `ranges=` narrows the search and can remove it,
  at the price of an assumption.

With no more distinct contrasts than unknowns, a wrong assumed value is fitted exactly and no
misfit shows it. `FittedObject.checked` is False there (and `record["checkable"]`): treat such a
map as an unverified consequence of its assumptions. Two guards remain without a spare image: a
voxel where no contrast reaches `min_signal` (0.05) of the density's full signal, or whose density
is above `max_density` (2), is undetermined. They remove the gross divisions, not a moderate bias.
On measured 0.3 T data, predicting a T1-weighted image from a T2-weighted and an inversion-recovery
one failed by orders of magnitude before these guards.

The search starts from six bands of the first fitted time; two solutions inside one band can be
missed. Magnitudes are fitted: the noise floor of a low signal biases it.

## Noise

`noise_std=` records the input's noise per component in `maps.record["input_noise_std"]`.
`measured_noise.missing_noise(obj, target_std, contrast)` returns what a replay still has to add and
raises for less than the input has; `add_missing_noise` adds it to noiseless single-coil k-space.
Their levels are in replay units (image units over
`unit`). Both treat the carried noise as white and even (median over the voxels), which a division by a signal
is not. The input's noise itself stays in the object as structure and is scaled like signal.

## Limits

- The object grid is the image grid. `oversample=` repeats voxels and adds no detail; the record
  holds the input's matrix and resolution.
- A replay applies the T2 decay across its readout to an image that already has its own, and nothing
  undoes the input's blur, distortion or artefacts.
- A phase given with `phase=` is put in the receive field (`MeasuredObject.coil_maps`), which does
  not separate coil phase from off-resonance.
- `shading=` divides the image by a map the caller estimated; none is estimated here.
- One tissue per voxel in the fit; no flow, magnetisation transfer or exchange; chemical shift 0.

## Limit on measured data

Contrast changed with tissue classes (`object_from_labels`) has not been shown to predict a real
second contrast better than simple baselines. On M4Raw (public, 0.3 T), a T2-weighted and a FLAIR
image were predicted from the T1-weighted one with labels clustered from that image; settings and
fitted values came from 20 people, and 10 other people were scored once. Mean NRMSE in the brain:

| Method | T2w | FLAIR |
|---|---|---|
| tissue table values | 0.59 | 0.25 |
| effective T1 and T2 fitted on other people | 0.40 | 0.20 |
| class mean intensity of other people | 0.41 | 0.24 |
| rescaled T1-weighted image (gain fitted on the scored image) | 0.49 | 0.20 |
| repeat scan | 0.12 | 0.12 |

The fitted values are not physical and hold only for the labels they were fitted with. Treat a
changed contrast of a real image as unvalidated.

## Measured errors (synthetic data, 32 x 32, CPU)

Relative L2 error against the input or against the known maps.

| Case | Error |
|---|---|
| frozen or labelled replay of a spin echo, 4 us dwell | 7e-5, 5e-5 |
| the same, 20 us dwell | 4e-4, 3e-4 |
| labelled object, new spin echo (TR 4000, TE 90) at 0.3 T and 3 T, against the known maps | 6e-6 |
| inversion recovery played by `play`: frozen, labelled | 1e-5, 1e-4 |
| echo train of 8 played by `play`: frozen, labelled | 0.03, 0.18 |

The last row is the limit of the effective-TE assumption: an echo train blurs each tissue differently.
