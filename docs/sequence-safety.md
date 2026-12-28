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

## Limits for a sequence of the library

`sequence_limits.sequence_report(text, limits=None, device="cpu")` gives all of it for the text of any 1.4 or 1.5 file, of every family of
`sequence_library` among them: `grad_mt_m`, `slew_t_m_s`, `pns_percent`, `b1_ut`, `b1rms_ut` and `b1rms_window_ut`, the B1+rms over the worst
`window_s`. `write_sequence(family, limits=SequenceLimits(pns_percent=, b1rms_ut=, b1_ut=), ...)` refuses a file that
is beyond a limit and names it; None, the default, is no limit and leaves every file as it was.

```python
from spectramr_io.sequence_library import write_sequence
from spectramr_io.sequence_limits import SequenceLimits, sequence_report

limits = SequenceLimits(pns_percent=80.0, b1rms_ut=3.0, reach_m=0.3)
text = write_sequence("echo_planar", limits=limits, matrix=(64, 64), fov_mm=(224.0, 224.0),
                      slice_mm=5.0, te_ms=40.0, dwell_us=10.0, max_slew_t_m_s=80.0)
report = sequence_report(text, limits)
```

`pns_percent` is that of `iec_pns` with `reach_m` (0.3 m) and `mode`, or of `safe_pns` with `hardware`. The reach and the window of 10 s are
assumptions. The gradients are followed on a raster of 10 us in parts of 2 s, up to about 0.6 s of two CPU threads per second of sequence, only when a report or a
limit is asked for. **A file within its limits is not thereby safe to play on anyone.**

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
