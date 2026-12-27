# Stimulation and RF estimates

> **Research estimates only. Nothing here is a safety check or clears a sequence for use on a person
> or an animal.** The models are simplified, the hardware numbers are yours and unverified, and only
> the scanner's own monitor, with its manufacturer's model of its own coils, decides what may be
> played.

`spectramr_io.sequence_safety` works on waveforms as tensors, on their device (CPU or CUDA).

| Function | What it gives | You supply |
| --- | --- | --- |
| `safe_pns(grad_t_m, dt_s, hardware)` | SAFE model, percent of limit per axis and their root sum of squares | a `SafeAxis` for x, y and z: three time constants, their weights, the stimulation limit, the gradient scale |
| `iec_pns(grad_t_m, dt_s, reach_m=, mode=)` | the hyperbolic dB/dt limit of IEC 60601-2-33, percent | `reach_m`, the coil's largest field change per gradient at the patient (T per T/m) |
| `rf_exposure(rf_hz, dt_s, period_s=)` | integral of \|B1+\|^2 and B1+rms | the period to average over |
| `sequence_rf_exposure(sequence, period_s=)` | the same for every pulse of a `.seq` file | the period, by default the sequence's duration |

`grad_t_m` is `(n, 3)` in T/m on a uniform raster and starts at 0. No vendor's parameters are
shipped and there are no defaults for them.

For a sequence file:

```python
seq = read_pulseq("scan.seq")
grad = torch.from_numpy(seq.gradients(dt_s=1e-5)).to("cuda")   # (n, 3), T/m
result = safe_pns(grad, 1e-5, hardware)
exposure = sequence_rf_exposure(seq)
```

`gradients(start_s=, duration_s=)` takes a window; begin it where the gradients are 0.

## Sources

* SAFE: F. X. Hebrank and M. Gebhardt, "SAFE-Model: a new method for predicting peripheral nerve
  stimulations in MRI", Proc. ISMRM 8, 2000. The form used (which term takes the magnitude before
  the filter, the backward-difference RC filter `a = dt / (tau + dt)`) follows the published open
  implementation by Szczepankiewicz and Witzel (`safe_pns_prediction`); it was written again here.
* IEC: `dB/dt = 20 T/s (1 + 0.36 ms / d)` (rheobase 20 T/s, chronaxie 0.36 ms), 80% in the normal
  operating mode and 100% in the first level controlled mode, `d` the change in gradient over the
  largest slew rate. These values are from secondary literature (for instance mriquestions.com) and
  **were not checked against the text of the standard**.

## Limits

* The estimates were not compared with a scanner's monitor or with measured thresholds.
* `iec_pns` treats every run of one slew sign as a stimulus of its own and ignores what came before;
  the standard's treatment of trains and of exposure limits other than whole-body stimulation
  (cardiac, E-field, specific coils) is not implemented.
* RF: B1+rms is not SAR. SAR needs the electric field in the body.
* A `.seq` file describes the gradients as designed, on the logical axes x, y and z. An oblique scan
  turns them on the scanner, and the stimulation of the turned axes is another one.
