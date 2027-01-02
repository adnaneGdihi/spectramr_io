# File readers

Raw data of vendors other than Siemens: [vendor-raw](vendor-raw.md).

Every reader against the library it replaces: what is bit-exact, what is bounded, what is refused, and the throughput.

## Reader cache (`data.caching.strategy`, default on for chunked compressed HDF5)

`core/read_cache.rs` keeps, per process, up to `ram_budget_mb` of decoded compressed blocks: filtered
HDF5 chunks a selection uses partly, and whole inflated `.nii.gz` streams.

Default (owner ruling 2026-12-06): with no `strategy` in the config the readers decide per file
from the dataset's layout, through the existing filter check of the chunk read
(`hdf5_data.rs`, `plan.filters`): a chunked and compressed HDF5 dataset is cached under 512 MiB
(`read_cache::DEFAULT_CHUNK_BUDGET`, the schema's `ram_budget_mb` default), while contiguous or
unfiltered HDF5, `.nii.gz` streams and compressed volume bodies stay uncached. An explicit setting
wins both ways: `strategy: none` configures 0 in every process (workers through `ReaderCacheInit`),
`ram` configures `ram_budget_mb` for every kind. The data provenance stamp `reader_cache` records
`strategy: auto`, `applied: per_file` and what each layout gets
(`data/readers/read_cache.py::apply_reader_cache`). Results are byte-identical with the cache on and
off (`native/tests/test_read_cache.py::test_the_default_caches_chunked_compressed_hdf5_only`). The
measurement behind it is the M4Raw matrix below: on column-chunked gzip files 3.9-4.1 items/s off
against 39-63 on (one thread), for 300-370 MiB more peak; contiguous files unchanged. Keys are the file's
identity from `fstat` (dev, inode, size, mtime, ctime), so a rewrite in place or a rename is read
again. A hit is a copy. It also holds the HDF5 open handles and owns fork safety for both. Each
DataLoader worker configures its own budget through `ReaderCacheInit` in its `worker_init_fn`, so the
bound is `(workers + 1) x ram_budget_mb`. Bitwise identical to the uncached read
(`tests/test_read_cache.py`).

`profile/read_cache.py`, one niced process on the i5-1145G7, median of 21, warm-up discarded (ms,
off / on):
- M4Raw column chunks (18, 4, 256, 1) gzip 4: warm slice 83.4 / 3.5 (24x); cold full 171.5 / 171.8;
  cold slice 83.4 / 95.0, because the chunks are allocated anew to be kept.
- Rechunked one-chunk-per-slice: not cached, since a slice uses its chunk whole; 1.0x.
- `.nii.gz` (256, 256, 96) int16: warm slice 33.1 / 0.013; warm full 32.9 / 1.25 (26x); cold full
  32.9 / 42.8 (+30%): the stream is inflated into the cache, then copied into a second buffer.
- Loader over the column file, epoch 2, slices/s: 1 worker 11.8 / 277; 4 workers 40 / 699. Each
  worker's peak RSS rises by its 36 MiB resident.
- With an 8 MiB budget under the 36 MiB working set, the scan evicts every chunk before reuse:
  no hits, 11.6 vs 12.0 slices/s, and the worker's peak RSS rises by 8 MiB, the budget.

## Node-local copies of a file (`staged_register`)

`core/staged.rs` holds one table per process from a data file's path to a finished copy of it. Every
reader opens its files through `staged::open`; `staged_tests` fails on a direct `File::open` in
`core/`, `datasets/` or `py/`. A copy registered in the middle of a pass serves the next open, and
the paths in a dataset index do not change. spectramr_io makes no copies: the caller does, and calls

1. `staged_identity(source)` before the copy. It raises `ValueError` for a file changed in the last
   2 s, because a rewrite within the same clock tick would leave the same identity,
2. `staged_register(source, copy, identity)` once the copy is complete. It raises `ValueError` if the
   source changed since step 1 or the sizes differ. Give the copy the source's mtime first.

- A copy has its source's identity, so cached blocks and memos survive the switch. An open HDF5
  handle on the source is replaced at the file's next use.
- Each open compares the source's `stat` with the registered identity, and the copy's `fstat` with
  the copy that was registered. When either differs, the entry is dropped, `staged_stats()` counts it
  (`stale` for a changed source, `vanished` for a missing or replaced copy), and the source is read.
- Limits: a source on a file server whose clock is more than 2 s behind this host can be rewritten
  unseen. A copy is known by inode, size and mtime, so one that kept the mtime of its own writing, and
  is replaced by a file of the same size within the same clock tick, is still served.
- With nothing registered, an open costs one atomic load and one atomic add more than before.
- `staged_stats()` counts opens since the process started: `served` from a copy, `source` from the
  file itself. A cached HDF5 handle is not opened again, so these are opens, not reads.
- The entries survive `fork`. `staged_clear()` drops them all.
- `staged_first_use(index, order)` lists the files that items `order` read, each once, by first use;
  a DICOM folder gives its files (`read.dicom_files`).

## Deflated `.npz` members (`read_npy`, streamed)

`npz_stream.rs` decodes a deflated member forward into the output; a reversed selection visits its
runs in storage order with no run table. Measured on the i5-1145G7 with a `(256, 256, 96)` int16
member (12 MiB, `np.savez_compressed`), one niced process per call, a fresh child per rep: 11 reps
per back end, the first dropped, medians with IQR, peak RSS growth from `VmHWM` after a reset of the
high-water mark. Back ends: `np.load(p)[key][sel]` (inflates the whole member), `4fc865b` (the
streamed commit, whose reversed path kept a 24-byte run table), and this HEAD. The 1-minute load
average stayed between 5 and 7 on 8 threads.

| selection | `np.load` time (IQR) / peak | `4fc865b` time (IQR) / peak | HEAD time (IQR) / peak |
|---|---|---|---|
| `[:, :, :]`, forward | 118.6 ms (32.4) / 25.8 MiB | 65.0 ms (11.3) / 12.9 MiB | 62.1 ms (5.7) / 12.8 MiB |
| `[:, :, 10:20]`, forward | 104.0 ms (11.5) / 15.1 MiB | 71.6 ms (17.4) / 2.1 MiB | 62.1 ms (8.1) / 2.1 MiB |
| `[::-1, :, :]`, reversed outer | 108.4 ms (9.2) / 25.9 MiB | 63.8 ms (12.5) / 12.9 MiB | 64.3 ms (9.4) / 12.9 MiB |
| `[:, :, ::-1]`, reversed inner | 111.8 ms (30.4) / 25.8 MiB | 619.8 ms (169.5) / 156.9 MiB | 224.6 ms (96.1) / 12.9 MiB |

The 4fc865b row shows the run table: the reversed inner axis is 6.3 M one-element runs at 24 bytes
each, about 150 MB over a 12 MiB output. HEAD holds the output and nothing per run. The reversed inner
selection is still about 2x `np.load` in time, because each element is one decoder call; a row
reversal (read the stored row forward, reverse it in place) would close that gap and is not done.
Not measured: other CPUs, the cluster, cold disk reads.

## MetaImage, NRRD and GIPL (`read_metaimage`, `read_nrrd`, `read_gipl`)

`core/metaimage*.rs` and `core/nrrd*.rs` read `.mha`, `.mhd` (raw or zraw data) and NRRD 1 to 5
(inline or detached, raw or gzip). Output is in file axis order (x first) in Fortran layout. The affine
is in LPS for MetaImage and for NRRD `left-posterior-superior`, and in RAS for NRRD
`right-anterior-superior`; `affine_frame` says which. Data is bit-exact against SimpleITK 2.5.8 and
pynrrd; the affine agrees within 1e-9 (`tests/test_metaimage.py`, `tests/test_nrrd.py`). Corrupt
input raises in a child process capped by `RLIMIT_AS` (`tests/test_volume_corrupt.py`).

`selector` is NumPy basic indexing of the file's axes, as for NIfTI and npy: None, an int, a slice
(any step), Ellipsis, or a tuple of those; the result equals the whole read then indexed
(`tests/test_volume_selector.py`). An index out of range raises `IndexError`; arrays, bools, floats
and `None` inside a tuple raise `ValueError`. A raw body reads only the selected runs, where runs
shorter than 4 KiB and closer than 4 KiB share one read of at most 64 KiB. A flip or a step on the
first axis reads each covering line (up to 64 KiB) and copies its elements in one loop. A zlib or gzip body
has no random access: with the reader cache on it is decoded whole once and later selections are
copies; with it off, or when the body is larger than the budget, it is decoded forward and stops at
the last selected byte (within 8 KiB of it when the selection is several runs).

Peak memory is the output plus a 32 KiB decoder window, a 64 KiB read buffer and at most 64 KiB of
header; a compressed selection skips unselected bytes through an 8 KiB scratch, and one served from the
reader cache also holds the decoded body there. Only a raw selection made of runs of 8 MiB or more uses
threads (scoped, one in a loader worker), and the bytes do not depend on their number.

Measured with `profile/volume_read.py` on an 11th Gen i5-1145G7 (AVX-512), 256x256x96 uint16 (12 MiB),
release build, one niced process. Peak RSS growth over the imported interpreter, 5 runs, from
`ru_maxrss`:

| file | native | SimpleITK |
|---|---|---|
| raw `.mha` | 12.7 MiB | 27.3 MiB |
| zlib `.mha` | 12.8 MiB | 27.3 MiB |
| zraw `.mhd` | 12.8 MiB | 27.4 MiB |
| raw `.nrrd` | 12.7 MiB | 27.3 MiB |
| gzip `.nrrd` | 12.8 MiB | 27.6 MiB |

Throughput is not claimed. Two runs on the same machine disagreed on the raw `.mha` path (6.1 ms against
28.4 ms in one, 17.6 ms against 4.8 ms in another), with IQRs of the same size as the medians, and the
load average moved between 8 and 28. The compressed paths are within the same noise of SimpleITK
(about 55 to 65 ms, zlib-backed on that side). The compressed bodies use flate2's default backend
(miniz_oxide); a zlib-rs or libdeflate backend was not tried. Not measured: other CPUs, the cluster, cold
disk reads.


## TWIX reader (`read_twix`, Siemens `.dat`, VB and VD/VE)

`profile/twix_read.py`: a 49.8 MiB synthetic VD file (16,000 imaging lines x 32 channels x 8 samples,
output 31.2 MiB complex64), one niced process per build on the i5-1145G7 (laptop, 2.60 GHz),
`RAYON_NUM_THREADS=1`, one warm-up, median of 9 calls, each call `read_twix(path)` (attrs and samples).
`syscr` is the read-syscall count of one call from `/proc/self/io`.

| build | median per call | read syscalls per call | child VmHWM |
|---|---|---|---|
| before: review branch (attrs and samples collected in one GIL release, attrs read 2 bytes per channel header) | 135 ms (173, 206 and 132 ms in earlier runs) | 544,008 | 67.3 MiB |
| after: one read per line, attrs from the samples' read | 24.4 ms (26.5, 30.5 and 38.8 ms in other runs) | 32,008 | 66.7 MiB |

The import-only floor is 14.1 to 14.5 MiB. Above it, the read peaks at 52 to 53 MiB for a 31.2 MiB output;
the module doc's `out + one line + index` formula does not yet account for the other ~20 MiB, which
is not investigated. The original author's figures (53 ms, 79 MiB on 50 MB VD) are not in the
repository, so they are not quoted here; the numbers above are the re-measurement.

### ECG, pulse and breathing (`read_twix_pmu`)

A Siemens scan stores the physiological signals between the readouts. `read_twix_pmu(path, key=None)`
returns them for the measurement `key` (an index; the last one by default):

| key | value |
|---|---|
| `trigger_timestamp` | float64 `[beat]`, the times of the ECG triggers; `None` without an ECG channel |
| `signals` | per channel (`ECG1` to `ECG4`, `PULS`, `RESP`, `EXT1`, `EXT2`): `timestamp` float64, `value` uint16, `mark` uint16, `period_ms` |
| `line_timestamp` | uint32 `[line]`, the times of the imaging lines, as `read_twix` gives them |
| `packet_timestamp`, `packet_duration_ms` | uint32 and float64 `[packet]`, the first sample and the length of each packet |
| `tick_ms` | 2.5, the unit of every time above |
| `other_sync_lines` | the number of sync lines with another name, which are not decoded (pilot tone, adjustments, the learning phase) |

```python
p = sio.read_twix_pmu("meas.dat")
rr_ms = np.diff(p["trigger_timestamp"]) * p["tick_ms"]
beat = np.searchsorted(p["trigger_timestamp"], p["line_timestamp"], side="right") - 1  # -1: before the first
since_r_ms = (p["line_timestamp"] - p["trigger_timestamp"][beat]) * p["tick_ms"]       # where beat >= 0
breathing = np.interp(p["line_timestamp"], p["signals"]["RESP"]["timestamp"], p["signals"]["RESP"]["value"])

start = p["packet_timestamp"].astype(float)
end = start + p["packet_duration_ms"] / p["tick_ms"]
for g in np.flatnonzero(start[1:] - end[:-1] > 1):     # packets are missing: np.interp drew a line there
    breathing[(p["line_timestamp"] > end[g]) & (p["line_timestamp"] < start[g + 1])] = np.nan
```

- All times are ticks since midnight on one clock, returned as stored. They restart at midnight, after
  34,560,000 ticks: the samples of a packet that spans it run past that number, and the next packet and the next
  lines start near 0. Add 34,560,000 to those before sorting, interpolating or taking differences.
- Missing packets are not filled. A packet that lacks a channel it is long enough to sample raises.
- A trigger held over consecutive samples counts once, at its first sample.
- `value` is the stored number. The file gives no unit, so none is stated.
- `mark` is one event word for all channels, sampled at each channel's period. `0x4000` is an ECG trigger;
  the rare `0x2000` is not documented and not counted as one. `PULS` and `RESP` are sampled more coarsely and
  keep only some of the ECG triggers: their marks are neither pulses nor breaths.
- One packet layout is read, checked on six free-running heart scans (syngo MR XA20,
  [Zenodo 13868462](https://zenodo.org/records/13868462)). twixtools describes it for VD and VE, and two others for
  newer XA versions. Those, VB files and any other layout raise `NotImplementedError`; `read_twix` still reads
  the k-space of such a file.


## BART `.cfl` and MATLAB v5 readers (vs numpy, scipy)

`profile/cfl_mat_vs_python.py`, one niced process on an Intel i5-1145G7 laptop (8 MiB cache, shared
with other builds: load average 4.5 to 8.6 during the runs). Each case runs in a fresh child; peak RSS
is VmHWM minus the import-only floor (50 MiB). Medians of 9 and 15 timed reads after warm-up, two
separate invocations:
- BART pair, 256x256x32 complex64 (16 MiB), whole array: `np.fromfile` 2.7 to 5.7 ms (2.8 to 5.8
  GiB/s); `read_cfl` 3.2 to 7.0 ms (2.3 to 5.0 GiB/s); peak +32 MiB for both, which is the output.
  The zeroed allocation was the gap. With the uninitialised decode (2026-12-03, same laptop, load
  average 11 to 16, 60 interleaved reps in one process): `np.fromfile` into a zeroed buffer 3.8 ms,
  into an empty buffer 3.1 ms, `read_cfl` 2.9 ms (min 2.4 ms). The rest is the page-cache copy.
- MATLAB v5, zlib-compressed float32 256x256x64, one slice along the last axis (0.25 MiB output):
  `scipy.io.loadmat` 74 to 87 ms, peak +33 MiB (it inflates the whole variable); `read_mat` 4.6 to
  4.9 ms (51 to 54 MiB/s of output, 16 to 18x), peak +1.2 to 1.4 MiB.
- Not measured: the v7.3 path, other machines, and a warm cluster node.


## torch `.pt` reader vs `torch.load(weights_only=True)`

`core/pt_read.rs` reads one tensor of a zip `.pt` file; the numbers are for reading every tensor of a
121 MiB state dict (float32 x7, float16, int64), bitwise equal to `torch.load`. `profile/pt_read.py`,
release build (fat LTO), one niced process on the i5-1145G7 with the load average at 5 to 9 from
other jobs, each variant in a fresh child, peak = child `VmHWM` above an import-only child:

| reader | median s (3 runs) | MB/s | peak MiB |
|---|---|---|---|
| `torch.load(weights_only=True)` | 0.037 to 0.074 | 1640 to 3260 | 282 to 298 |
| native, keeps every tensor | 0.075 to 0.109 | 1110 to 1620 | 122 to 129 |
| native, one tensor at a time | 0.029 to 0.035 | 3480 to 4190 | 17 |

Throughput is measured warm (page cache) and is not a clean win on this laptop: the native reader
re-parses the zip and pickle on every tensor read (10 parses here), and its wall time moved with the
load. Memory is the stable result: keeping every tensor peaks at about 0.45x of `torch.load`, and
streaming peaks at one tensor.


## ISMRMRD read: header-table bound and attrs (`read_ismrmrd`)

`profile/ismrmrd_read.py` times the 77 MiB-out read and the h5py path; the two rows below come from
the same file (616 imaging acquisitions and 5 others, 32 coils, 512 samples kept, 80.3 MiB on disk) on the i5-1145G7 laptop, one
niced process at a time, load average 4.1-4.5 (1 min) during the runs. Per-read costs are timed inside
the call (`Instant` around `table_bytes` and `attrs`, in a scratch build that is not shipped): median of
40 reads, warm-up discarded. The chunk index has 156 entries (621 rows in chunks of 4).

- Bound check (`table_bytes`, index walk included): median 48.5 us (min 36.8, max 116.4), 0.05% of a read.
- Attrs, GIL released inside the same detached call: median 137 us (min 124, max 291), 0.13% of a read.
- Whole read in a child process, 27 timed reads: median 105.8 ms (min 79.8); the host was shared, so
  wall medians from runs with and without either check (143-156 ms) do not separate the two costs.
- Peak: child `VmHWM` 107.1 MiB against 28.0 MiB for an import-only child, so the read adds 79.1 MiB,
  which is the 77.0 MiB output plus 2 MiB.

## npy whole-array read and the zero-fill question (vs numpy)

Measured 2026-12-03 on an Intel i5-1145G7 laptop, one niced process per call, shared box (load
average 3.7 to 6.4). Median of 31 interleaved reps after one warm-up, rotating order; VmHWM is the
peak above the value after `import numpy` and `spectramr_io`.

- npy 16 MiB float32, whole array: `np.load` 20.1 ms (IQR 16.6 to 36.6), VmHWM +16.1 MiB; native
  base (`numpy.zeros`) 22.1 ms (19.3 to 32.2), +16.6 MiB; native final (`numpy.empty`) 22.1 ms
  (17.7 to 34.2), +16.6 MiB. The spread overlaps: no speed-up is claimed.
- npy 819 KB float32, whole array: `np.load` 0.79 ms (0.61 to 1.04), VmHWM +0.9 MiB; native base
  0.82 ms (0.56 to 1.06), +1.4 MiB; native final 0.73 ms (0.57 to 0.89), +1.3 MiB.
- Zero fill for readers without `read_into_uninit` (NIfTI, HDF5), `numpy.zeros` (base commit)
  against `numpy.empty` + fill(0): 32 interleaved reps per case, 2026-12-04, same laptop (THP
  `always`, defrag `madvise`). 16 MiB: within noise (HDF5 3.00 vs 3.02 ms, NIfTI 2.76 vs 2.65 ms).
  96 MiB: HDF5 43.4 vs 115.2 ms, NIfTI 41.6 vs 119.4 ms. Readers without an override therefore keep
  `numpy.zeros` (`WRITES_EVERY_BYTE = false`); with that, 96 MiB HDF5 44.6 vs 43.4 ms and NIfTI 45.7
  vs 43.0 ms against the base.
- The same run, npy whole array: 16 MiB base 3.18 ms, `numpy.empty` 2.46 ms; 96 MiB base 36.4 ms,
  `numpy.empty` 116.9 ms. numpy madvises its `empty` allocations for huge pages, and faulting them
  in compacts memory: a numpy-only copy into 96 MiB takes 34.9 ms (`zeros`) against 77.3 ms
  (`empty`), and 42.4 against 40.0 ms with `NUMPY_MADVISE_HUGEPAGE=0`. Not measured on the cluster
  nodes, whose THP settings are unknown.

## DICOM series (vs pydicom)

`profile/dicom_vs_pydicom.py`, one niced process on an Intel i5-1145G7 laptop (load average 7 to 9
from other builds during the runs). Fixture: 96 MR slices of 256x256 uint16 in the page cache. Each
case runs in a fresh child; peak RSS is VmHWM minus the import-only floor (45 MiB). Medians of 9 timed
reads after warm-up, two invocations:
- Whole series (12 MiB output): `pydicom.dcmread` per file, stacked, 58 to 64 ms (187 to 207 MiB/s),
  peak +36 MiB; `read_dicom` 4.1 to 9.5 ms (1.3 to 2.9 GiB/s), peak +27 MiB. 6x to 15x faster.
- One slice of the same series (0.12 MiB output), selector `(48,)`: `read_dicom` 1.3 to 1.8 ms with
  8 threads and 2.3 ms with one (2026-12-03 re-run, 9 reps, load average 10 to 12: 1.4 ms and 2.3 ms).
  Peak +2 MiB over the numpy import floor. The earlier pydicom "0.6 to 0.7 ms" was one file read
  with `dcmread`, not an ordered series read. The library facade reads every header to order the
  series (`stop_before_pixels` on all 96 files), which is 40 ms here, so the Rust series read is
  about 20x faster than the facade. Its cost is the header scan: all 96 headers are needed for the
  IPP order and the spacing, so a series read cannot skip files.
- One file (256x256 uint16, not in a series folder): `read_dicom` 0.17 ms against
  `pydicom.dcmread(...).pixel_array` 0.9 ms. A file path never indexes its folder. Not done: a
  single-parse path for one file (the picked file is opened twice, once for the header and once
  for PixelData, because dicom-object exposes no PixelData offset). Not measured.
- Not measured: compressed transfer syntaxes, enhanced multi-frame objects, cold cache, other CPUs.

### Several volumes in one folder

Hospital folders often hold more than one volume. `read.list_dicom(path)` returns one record per
volume, from the headers only; `load(path, key=name)` (or `read_dicom(path, volume=name)`) reads one,
and `read.read_dicom_volumes(path)` returns `{name: (array, attrs)}`. A plain `load` of such a folder
raises and lists the names.

Images belong to one volume when they share series, size, sample type, orientation, image type and
part (magnitude, phase, real, imaginary), echo and repetition time, flip angle, field, b-value and
direction. Inversion times separate volumes only where one position occurs at several, so a volume
with one inversion time per slice stays whole, as `load` reads it. Images that agree in all of these
at one position are time points, in the order of temporal position, acquisition number and instance
number; a time point with a missing slice raises.
Names hold what differs: `echo1`, `ti2`, `fa15`, `b1000_dir3`, `b0_t2`, `phase`, `s5_echo1`, `t01`
(echo, TI and TR are ranks; flip angle and b are values). Read the numbers from the record, not from
the name: `echo_time`, `repetition_time`, `inversion_time` (ms), `flip_angle`, `b_value`, and

- `b_vector`: the diffusion direction in LPS patient axes, as DICOM stores it;
- `b_vector_image`: its cosines with increasing (row, column, slice) of the returned array. This is
  not an FSL `bvec`, whose axis order and sign convention differ.

Each record also holds what it takes to write a result back beside the scan, from the headers alone:

- `affine`: RAS, of the volume's (x, y, z) array, as a `dicom_series` item carries it (not the LPS
  affine of `load`). `None` when the slices have no position, or form no even stack; the other volumes
  of the folder are listed as usual.
- `acquisition`: the values present, ready for `write_dicom(acquisition=...)`. Where slices differ in
  inversion time it is that of the first slice.
- `file`: the path of the volume's first slice, for `write_dicom(source=...)`; `None` for a buffer.

b-values and directions come from the public elements and from the private ones Siemens documents,
(0019,xx0C) and (0019,xx0E). GE's and Philips' private forms are not read: such volumes are told apart
only as time points and their `b_value` is `None`.

A Siemens mosaic (one picture tiled with the slices of a volume) is cut into its slices. Tile count
and slice normal come from the CSA image header, the slice step from SpacingBetweenSlices; the first
tile's position is corrected for the size of the picture, as nibabel documents. A mosaic without those
values, or with a reversed slice order (`ProtocolSliceNumber` not 0), raises. Only synthetic mosaics
were at hand, so this path has not met a scanner's file.

### Compressed pixels

| transfer syntax | decoder | checked against |
|---|---|---|
| RLE (1.2.840.10008.1.2.5) | `core/dicom_rle.rs`, PS3.5 Annex G | pydicom's encoder |
| JPEG lossless, any predictor (.4.57) and predictor 1 (.4.70) | `core/dicom_jpeg.rs` over `jpeg-decoder` | GDCM's encoder and decoder |
| JPEG-LS lossless (.4.80) | `core/dicom_jpegls.rs`, ITU-T T.87 | the example of T.87 H.3, GDCM's decoder |
| JPEG 2000 lossless (.4.90) | `core/dicom_j2k.rs` over `hayro-jpeg2000` | OpenJPEG's and GDCM's encoders |

All comparisons are bit for bit. Refused by name: every lossy syntax, JPEG-LS presets that change
MAXVAL or RESET, restart intervals and colour. The three compressed copies of `MR_small.dcm` that
pydicom ships (RLE, JPEG-LS, JPEG 2000) read equal to the original. A frame's decoded size may be at most 1024 times the
stored bytes or 256 MiB, whichever is larger, so a small file cannot ask for unbounded memory. One
256 x 256 slice (12-bit content, one thread, a shared and busy node, median of 30) takes 0.04 ms raw,
0.25 ms RLE, 1.9 ms JPEG lossless, 2.9 ms JPEG-LS and 10.6 ms JPEG 2000; slices decode in parallel. No
compressed file from a scanner or an archive was at hand.

## Header-only reads and container probes (`read_headers`, `data/readers/containers.py`)

What a file stores, with no array decoded, on the native backend; the python backend answers the
same calls through the libraries, and neither keeps a handle open after a call.

| facade call | Rust | oracle | parity |
|---|---|---|---|
| `read_headers(path)` for `.nii`, `.nii.gz`, a pair's `.hdr`: `ArrayHeader(shape, dtype, affine, zooms, scl_slope, scl_inter)` | `core/nifti_header.rs` (the reader's `parse_header`, `affine`, `spacing`, attrs builder) | `nib.load` + `img.affine`, `get_zooms()`, `get_data_dtype()`, `dataobj.slope/inter` | bitwise on a 1152-case grid (8 dtypes, 2-D/3-D/4-D, sform/qform/both/neither, scaled, both byte orders, `.nii`/`.nii.gz`) and on pairs (`test_headers_nifti.py`) |
| `read_headers(path)` for `.h5` | `core/hdf5_list.rs` | `visititems` + `ds.shape`/`ds.dtype` | names, order, shapes, dtypes equal (`test_hdf5_probe.py`) |
| `containers.list_members(path, group)`, `has_member`, `read_attrs(path, name)` | `core/hdf5_list.rs`, attrs through `hdf5_source::attr_dict` | `f[group].items()`, `key in f`, `dict(obj.attrs)` | equal, type included; h5py's iteration order (bytes of the name, creation order under `track_order`) |
| `containers.read_string(path, key)` (`ismrmrd_header`) | `hdf5_list::string_bytes` | `f[key][()]` | `bytes` (vlen) / `np.bytes_` (fixed) equal for UTF-8, non-UTF-8, embedded NUL, null-term, null-pad and space-pad types |
| `native_only.is_ismrmrd_container` | the listing above | the h5py walk it replaced | same decision on 8 synthetic files |
| `containers.list_members(x.npz)`, `has_member` | `core/npz_list.rs` (central directory of `npz.rs`, headers of `npy.rs`) | `NpzFile.files` + `np.load(...)[k].shape/dtype` | equal, stored and deflated |
| `headers.read_dicom_elements(path, names)`; `force=True` also takes a buffer | `core/dicom_elements.rs` (the reader's dicom-rs parse up to PixelData; `force` framing from `core/dicom_bytes.rs`) | `pydicom.dcmread(stop_before_pixels=True[, force=True])` with `float(DS)`, `int(IS)`, stripped `str` | equal on explicit/implicit VR LE and explicit BE |

Peak memory per call, none growing with an array: NIfTI 544 header bytes (`.nii.gz`: the
inflater's 256 KiB input buffer and window plus 540 bytes; extension records 8 bytes at a time);
HDF5 the object headers and link tables of the group walked, plus the one string read; npz the
central directory plus one npy header (at most 1 MiB; deflated members inflated only to the
header's end); DICOM the data set up to PixelData. Each module's `//!` doc lists its differences
from the library, each pinned by a test. Not served, by name: data reads of a NIfTI pair (the
header reads; the single-file reader refuses the `ni1` magic), dangling or external links and
committed datatypes in a listing, compound dtypes other than complex (listed as `None`),
non-scalar string datasets, DICOM files without the Part 10 preamble, sequences and binary VRs.
`.pt` payload dicts, `mmap`, GIFTI/CIFTI and an in-memory bytes source are not served.

## Goldens from the retired Python readers (DICOM, MAT, PNG)

The Python data path is being deleted, so where a Rust reader differed from it, the Rust reader now
returns the old result. The oracle is a frozen golden, not a live Python reader:
`tests/goldens/{dicom,mat,png}_strategy.npz` hold each case's input file bytes and the Python output,
with the library versions; `tests/goldens/make_*_golden.py` regenerate them while the Python path
still exists (`PYTHONPATH=src python native/tests/goldens/make_dicom_golden.py`).

- **DICOM** (`read_dicom(..., float_dtype="float32" | "float64")`): bitwise `DicomStrategy` in
  single and double precision. A lone RescaleSlope or RescaleIntercept is applied with the other at
  its identity; float32 rescales as NumPy does (`f32(x) * f32(slope)`, then `+ f32(inter)`, each
  rounded), so the route casts nothing. Slice order, affine and Enhanced MR frames still differ
  (`core/dicom_plan.rs`); that is an open owner decision.
- **MAT v7.3**: the HDF5 dataspace's axes in C order, as h5py and `MatStrategy` returned them
  (MATLAB's dims stay in `attrs["matlab_dims"]`), read as the HDF5 box with no transpose. Bitwise for
  real, complex, integer and logical data, 1-D to 4-D, except where `MatStrategy` built complex values
  as `real + 1j * imag`: an infinite or NaN imaginary part gave a NaN real part, and -0.0 became +0.0.
  `tests/test_mat_golden.py` pins exactly those cases.
- **PNG** (`read_png(path, mode="L")`, `core/png_luma.rs`): bitwise Pillow 13 `convert("L")` for every
  kind (grey 1-16 bit, grey+alpha, RGB, RGBA, palette, tRNS, Adam7). The as-stored `read_png` is
  unchanged.
