# Raw data of other vendors

Siemens TWIX and ISMRMRD are described in [readers](readers.md). This page covers the raw files and
reconstructed images of the other vendors.

**No scanner's own raw file has been read by the raw readers on this page.** None was available. They are written from
published descriptions and tested on files the tests write from those descriptions. Check the first
scan you read, for example by reconstructing it.

Every raw reader returns `(array, attrs)` with a complex64 array `[line, channel, sample]`, as `read_twix`
and `read_ismrmrd` do. Lines come in the order they are stored: nothing is sorted, averaged, reversed or cropped.
The per-line arrays in `attrs` have ISMRMRD's names (`kspace_encode_step_1`, `kspace_encode_step_2`,
`slice`, `contrast`, `repetition`, ...), count from 0 and follow the selection, so sorting is one assignment:

```python
import numpy as np, spectramr_io as sio

lines, a = sio.load("study/7")                       # the folder of a Bruker experiment
grid = np.zeros((a["slices"], *a["encoded_matrix"][1::-1], a["channels"]), np.complex64)
grid[a["slice"], a["kspace_encode_step_1"]] = lines.swapaxes(1, 2)
```

A quantity the file does not state, or that cannot be told for sure, is `None`. Files are parsed on the
host. Sizes a header declares are checked against the file before memory is allocated; a truncated
or inconsistent file raises `ValueError`, and a variant that is not read raises `NotImplementedError` naming it.

## Bruker ParaVision

| call | file | array |
|---|---|---|
| `read_bruker(path, key=None, selector=None)`, `read_bruker_into` | `fid`, `rawdata.job0`, `rawdata.<name>`, or the experiment folder with `key` naming one | complex64 `[line, channel, sample]` |
| `read_bruker_2dseq(path, selector=None, rescale=True, float_dtype=None)` | `pdata/<n>/2dseq` | `[x, y, frame]` or `[x, y, z, frame]` |

`acqp` and `method` must lie beside the raw file, `visu_pars` beside the `2dseq`.

**Layout.** One scan is one block of interleaved (real, imaginary) numbers per receiver, `ACQ_size[0]`
numbers each. `BYTORDA` gives the byte order and `GO_raw_data_format` the type (int16, int32 or
float32). With `GO_block_size = Standard_KBlock_Format` every scan is padded to a multiple of 1024
bytes. A `rawdata` job has no padding; its scan size and count are in `ACQ_jobs` and its type in
`ACQ_ScanPipeJobSettings` (int32 or float64). Numbers become the nearest float32.

**Order of lines.** The acquisition loops nest, fastest first: echo train (`ACQ_phase_factor`), objects
(`NI`), remaining phase encodings, repetitions (`NR`). `ky` and `kz` are the steps of `PVM_EncSteps1/2` (or
`PVM_EncGenSteps1/2`), 0 at the centre of k-space; `kspace_encode_step_1/2` count the same steps from
the smallest, and `kspace_center_step` is where the centre falls. `line_order` names the parameter used. It is
`"acquisition"` when the step lists do not apply (EPI, radial, spiral, spectroscopy): the steps then only
count the scans. It is `None` when the scans are not a product of these loops, for instance
in a raw job that keeps every average. `object` is the entry of `ACQ_obj_order`; `slice` or `contrast` is given
when the objects are only slices or only the echoes of one slice.

**Left to the caller.** An EPI scan is one long line whose odd echoes run backwards. The digital
filter delays the signal by `group_delay_samples`.

**Images.** A value is `stored * VisuCoreDataSlope + VisuCoreDataOffs` of its frame, in float64, or in
float32 with `float_dtype="float32"`; `rescale=False` returns the stored numbers. `frame_groups` lists what the
frames run over, fastest first. `affine` maps `(x, y, slice)` to LPS millimetres; it is `None` for several slice
packages or uneven steps, and `frame_positions` and `frame_orientations` are always given.

**Refused.** Real-only detection (`AQ_mod = qf`), a `fid` without `ACQ_size`, a `2dseq` without
`visu_pars` (before ParaVision 5), and frames of unequal sides stored with their axes exchanged
(`VisuCoreTransposition`). TopSpin `ser` files are not read.

Source: [brukerapi-python](https://github.com/isi-nmr/brukerapi-python) (MIT), its property tables and
documentation. The `acqp` and `method`
of a real ParaVision 6.0.1 EPI scan in that project were also read, with random samples of the size they declare.
