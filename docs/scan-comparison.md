# Holding a simulation against a real scan

Does the simulator give what a scanner gives? These modules take the same figures from both and set them in one
table. The library ships no scans, no results and no values of a product: you bring them. Everything the simulator
makes is SIMULATED, and agreement on a phantom says nothing about a diagnosis.

## The way of a comparison

1. Read the scan with the library's readers (`docs/readers.md`) and its protocol from the file. A value that is not in
   the file belongs in the table as not tested, not as a guess.
2. Build the object. `vial_phantom.vial_phantom` draws round vials in a bath with the T1, T2, density and ADC you give, from
   the data sheet or from a fit of one scan (`docs/solvers.md`). People have `docs/measured-object.md`.
3. Play the protocol on it, with the real Pulseq file where there is one (`docs/scanner-twin.md`).
4. Take the figures below from both images, with the same labels and the same functions.
5. Put them in a `compare_table.Comparison`.

```python
from spectramr_io.compare_image import contrast_deviation, region_medians
from spectramr_io.compare_table import Comparison, Figure
from spectramr_io.vial_phantom import Vial, disc_labels, vial_phantom

vials = [Vial("bath", (0, 0), 70, t1_ms=2000, t2_ms=1500), Vial("a", (30, 0), 8, t1_ms=300, t2_ms=90)]
maps = vial_phantom(vials, matrix=(64, 64), fov_mm=(200.0, 200.0), slice_mm=10.0, field_t=0.05)
labels = disc_labels([(50, 0), (30, 0)], 5.0, matrix=(64, 64), fov_mm=(200.0, 200.0))
_, rms = contrast_deviation(region_medians(real, labels), region_medians(simulated, labels))
table = Comparison("scanner A", "phantom, spin echo", "version", (
    Figure("contrast, rms", 0.0, rms, kind="difference", tolerance=0.05),
    Figure("T2*", untested="no gradient echo in the data"),
))
print(table.markdown())
```

## Figures

| Function | Gives |
|---|---|
| `compare_noise.noise_figures` | level, balance of the channels, colour, tails and coil correlation of signal-free samples |
| `compare_noise.repeat_snr` | SNR per region from two repeats of one scan |
| `compare_noise.received_snr0` | the `snr0` of `ScannerCondition` that gives this SNR; use it with `snr0_field_t` = field of the scan |
| `compare_image.contrast_deviation` | error of the signal of each region after one common gain |
| `compare_image.ghost_level` | ghost at half the field of view over the object |
| `compare_image.histogram_distance` | distance of two intensity distributions, in medians |
| `compare_image.spectrum_bands` | energy per ring of spatial frequency: sharpness |
| `compare_image.phase_figures` | how far from real the image is, slope and roughness of its phase |
| `compare_geometry.find_discs`, `distortion` | places and edges of discs; scale, shear and the rest of their error |

`Figure.status` is `agrees` within `tolerance`, or within twice the `spread` of repeats if that is more; `off`; `set` for a value the
simulator was given from the same scan (`fitted=True`), which never counts as agreement; or `not tested` with its reason.

## Limits

- The figures judge what they measure. Two images can agree in all of them and differ.
- `repeat_snr` counts drift, motion and unstable ghosts as noise, and one gain and one phase as the scanner's. Two
  magnitude images need an SNR above 3.
- `received_snr0` puts all that lowers the SNR (coil, filling, noise figure, filters) into one number.
- `ghost_level` sees only the ghost at half the field of view, and nothing where the object fills the field.
  Noise that is stronger in the middle of the receive band reads as a ghost along the read axis: divide by the profile of the
  noise first.
- `find_discs` fits one disc in even surroundings; a neighbour or a shaded edge in its window moves the result.
- `contrast_deviation` cannot see a common error of all regions, which the gain hides.
- Values fitted to one scan of a phantom and tested on another of the same session share its errors (B1, temperature).
- `vial_phantom` is one slice with one liquid per cell: no wall, no bubble, no partial volume along the slice.
