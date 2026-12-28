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

## Philips

| call | file | array |
|---|---|---|
| `read_philips(path, key=None, selector=None)`, `read_philips_into` | `.list` + `.data` (either name, or the stem) | complex64 `[line, channel, sample]` |
| `read_parrec(path, selector=None, rescale=True, float_dtype=None, scaling="dv")` | `.par` + `.rec` | `[x, y, slice, volume]` |

**Raw data.** The `.list` text file has one row per sample vector: type, labels, size and offset in
the `.data` file, whose samples are little-endian float32 pairs. `key` is the vector type: `STD` (the
data) by default, or `NOI` (noise), `PHX`, `NAV` and so on; `attrs["vectors"]` counts them. Rows that differ
only in the channel form one line. The labels keep ISMRMRD's names where it has one (`dyn` is `repetition`, `echo`
`contrast`, `loca` `slice`, `card` `phase`, `aver` `average`) and the file's otherwise. `ky` and `kz` are as in
the file, and `kspace_encode_step_1/2` count from the smallest. A line measured with a negative read
gradient has `is_reverse` set and is returned as stored. `general_info` holds the general
information as `(name, (mix, echo, n.a.), value)`.

Exports of scanner release 12 and later are known to drop rows of the index, which also shifts the
offsets after them. A line without all channels is therefore refused, not repaired. The packed
`.raw`/`.lab`/`.sin` files are refused: the public description of them is partial and
reverse-engineered, and there was no file to check it on. Export `.list`/`.data`, or convert to ISMRMRD.

Source: the description in [PhilipsDataList.jl](https://github.com/oscarvanderheide/PhilipsDataList.jl) (MIT).

**Images.** Header versions V4, V4.1 and V4.2 are read. `scaling="dv"` returns the console's values
(`pixel * RS + RI`), `"fp"` the values that compare between images (`/ (RS * SS)`). A volume is the
images that share echo, dynamic, cardiac phase, type, sequence, diffusion and label numbers;
`attrs["volumes"]` lists them. `affine` is LPS, and `None` when the images have several orientations.
A header that lists other numbers of slices, echoes or dynamics
than it announces raises; `permit_truncated=True` reads the volumes it lists, which must be whole.

The images and the affine equal nibabel's on the scanner headers nibabel ships, one with its own `.rec`
file and the others with random pixels. Not compared: a header with three orientations, and one cut out of
a larger file, which is refused. One difference: the
`index in REC file` of each row places the image, where nibabel takes the order of the rows. Header layout and
rotation convention: [nibabel](https://nipy.org/nibabel/) `parrec.py` (MIT).

## GE

`read_ge(path, selector=None)` and `read_ge_into` read the frames of a P-file (`P12345.7`) as complex64
`[line, channel, sample]`.

GE publishes no description of its raw files. The place of each header field changes with the revision
number at the start of the file, so only the revisions whose offsets are published under a permissive
licence are read: 24.000, 25.001 to 25.004, 26.000 to 26.002, 27.000, 27.001, 28.000, 28.002, 28.003,
29.1, 30.0, 30.1 and 31.0. Every other one is refused by its number, and so are files of several passes or
receiver groups. ScanArchive files need GE's own library. For all of these, convert the scan to ISMRMRD
with GE's tools.

A receiver holds its slices, a slice its echoes, an echo one baseline frame (left out) and the
phase-encoding frames. The size of the file must be exactly what the header implies; a field read at a wrong
offset therefore raises in most cases. The file does not say which phase encoding a frame holds: the pulse sequence
decides. `kspace_encode_step_1` is the frame number, `slice` the slice slot, `contrast` the echo, and matrix and field of
view are not reported.

Sources: the header field lists of the Vespa project as distributed with
[spec2nii](https://github.com/wtclarke/spec2nii) (BSD), and the data order of `loadpfile.m` in
[toppe](https://github.com/toppeMRI/toppe) (MIT).
