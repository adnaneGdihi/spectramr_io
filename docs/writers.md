# Writers

The file writers, their parity and throughput.

## DICOM series

```python
import spectramr_io as sio
from spectramr_io.write import write_dicom

array, attrs = sio.load("series_dir")                        # (slice, row, column), LPS affine
info = write_dicom(
    "denoised_series", network(array), attrs["affine"],
    source="series_dir/IM0001.dcm",                          # patient and study; omit for none
    description="denoised", series_number=901, acquisition=attrs["acquisition"],
)
info["max_error"], info["error_bound"]
```

`write_dicom` (`core/dicom_writer.rs`) writes one MR image (MR Image Storage, explicit VR little
endian) per slice into a new folder, or one slice to a `.dcm` path. The folder appears complete or not
at all, and one that holds files is refused. `save(path, array, format="dicom", affine=...)` is the
same call.

- **Axes.** The array is (slice, row, column) and the affine maps (row, column, slice) to LPS
  millimetres, as the reader returns them. `write.to_dicom_axes(array, affine)` turns an (x, y, z)
  array with a RAS affine, as NIfTI readers give, into that form. A sheared affine raises.
- **Values.** `uint8`, `uint16`, `int16`, and integers that fit 16 bits, are stored exactly. Floats are
  stored as 16-bit integers with one slope for the volume and intercept 0: `max / 65535` when nothing
  is negative, else `max |x| / 32767`. No value moves by more than half a slope (`error_bound`), and
  `max_error` is the largest change found. One bright voxel therefore coarsens the whole volume. NaN,
  infinite and complex values raise.
- **Identity.** Without `source` the patient and study elements are empty and the study is new. With
  it, only the elements whose keywords are in `write.DICOM_IDENTITY` are copied: patient, study, frame of
  reference, patient position and body part. Institution, operator, device, comments and private
  elements are not. Copying names a patient in the output; this is not a de-identification tool.
- **Labels.** Every series and image gets a new UID and the image type `DERIVED\SECONDARY\OTHER`,
  or `M`, `P`, `R` or `I` as the third value for `part=`. `acquisition` takes the names of `attrs["acquisition"]`; nothing is
  filled in that was not given.

RescaleSlope in an MR image makes it a Standard Extended object, as vendors' own rescaled images are.
Not written: Enhanced MR, compressed pixels, links to the source images, and window settings. Files
were read back with pydicom and GDCM; no clinical archive (PACS) or `dciodvfy` has checked them.

References: DICOM PS3.3 A.4, C.7.6.2, C.8.3.1, C.11.1; PS3.5 6.2, B.2.

## Writers (`core/*_writer.rs`, `py/writers*.rs`, `plane/writers/`, not wired)

One row per feature the Python owners offer (`data/writers/`, `data/nifti_export.py`, the write
side of `data/volumes/encodings.py`) and per direct file write elsewhere under `data/`. Status:
**exists** (Rust code serving it is in the library), **to write**, **Python by design** (reason).
Parity: L1 = read back by the original library (and the Rust reader where one exists) gives
bitwise arrays, dtype, shape, affine and the fields the owner sets; L2 = byte-identical file.

Counts: 37 rows; exists 1, written 29, to write 0, Python by design 7.

| # | feature (owner file:line) | status | Rust owner | parity target |
|---|---|---|---|---|
| 1 | `.nii` encoder `python_nifti` (python_encoders.py:24) | written (`write_nifti`) | `core/nifti_writer.rs` (header offsets and datatype codes from `core/nifti.rs`) | L2 for axis-aligned affines; oblique: L2 bar the f32 quaternion (bytes 256..268) |
| 2 | `.nii.gz` encoder `python_nifti_gz`/`native_nifti_gz` (python_encoders.py:32, native_encoders.py:59) | written (`write_nifti(gzip_level=1)`) | `core/nifti_writer.rs` over `gzip_writer::Members` | L1 (libdeflate is not zlib); inflated bytes = row 1 |
| 3 | NIfTI dtypes: nibabel's set (u8 i8 i16 u16 i32 u32 f32 f64 c64 c128); bool, f16 refused; i64/u64 refused without an explicit dtype | written | `core/nifti_writer.rs` | same accept/refuse set |
| 4 | NIfTI geometry: sform from the affine (code 2), qform code 0 with nibabel's quaternion and pixdim from column norms, `set_zooms`, `set_xyzt_units` (service.py:80) | written | `core/nifti_writer.rs` | L1 affine; L2 except quaternion ulps |
| 5 | `encodings.write_nifti` recipe: qform code 1, sform 0, `(X,Y,Z,1,C)` vector intent for C > 1 (encodings.py:117; callers `plane/image.py:136`, `volumes/image.py:248`) | written (`recipe="scanner"`) | `core/nifti_writer.rs` (same builder, other recipe) | L1 |
| 6 | PNG encoder `python_png`/`native_png` (python_encoders.py:38, native_encoders.py:69) | exists (encoder); `write_png` writes the path in place, `atomic=True` publishes | `core/png_writer.rs` | L1 (pixels via Pillow) |
| 7 | PNG grid `python_png_grid`/`native_png_grid` (`make_grid`, `*255+0.5`, clamp) (native_encoders.py:76) | written (`write_image_grid`): grid pixels by the owner's torch `png_io.png_grid_pixels`, not Rust | encode `core/png_writer.rs` | L1 pixels |
| 8 | HDF5 encoder `python_h5`: one contiguous dataset per key (python_encoders.py:53) | written (`write_h5`; dataset paths with intermediate groups and big-endian arrays as h5py writes them, 2026-12-05) | `core/hdf5_writer*.rs`, `core/hdf5_writer_groups.rs` | L1 (h5py + `read_hdf5`; big-endian through h5py only); datatype messages L2 |
| 9 | HDF5 chunked + gzip (+shuffle), complex `{r,i}` compound, bool enum, vlen UTF-8 string attributes (kspace_export.py:71, h5_kspace_layout.py:26) | written (`write_h5(compression="gzip", compression_opts, shuffle, chunks, attrs)`; attrs: `str`, `bytes`, numeric scalars and arrays, little-endian) | `core/hdf5_writer*.rs`, type conventions from `core/hdf5_types.rs` | L1 |
| 10 | `.npy` encoder `python_npy` (python_encoders.py:62) | written (`write_npy`) | `core/npy_writer.rs` (descr table shared with `core/npy.rs`) | L2 |
| 11 | `.npz` deflated `python_npz` (`np.savez_compressed`) (python_encoders.py:70) | written (`write_npz`) | `core/npz_writer.rs` | L1 (zip dates, deflate bytes and sizes differ; members inflate to row 10's bytes) |
| 12 | `.npz` stored (`np.savez`; no owner caller) | written (`compressed=False`) | `core/npz_writer.rs` | L2 bar the zip dates |
| 13 | atomic publish: temp sibling keeping the suffix, fsync, rename, temp removed on failure (safe_io.py:93) | written | `core/publish.rs` | same visible behaviour |
| 14 | `format_for` suffix table (service.py:107) | written | `plane/writers/service.py` (closed table) | same names and errors |
| 15 | `VolumeLayout.AS_GIVEN` (service.py:59) | written | strided gather in `core/strided.rs` | as rows 1, 8, 10 |
| 16 | `VolumeLayout.SLICE_LAST` (array and affine columns permuted) (service.py:67) | written (a transposed view; copied only where the owner's `.npy` header needs C order) | `core/strided.rs` + affine column permutation | L2 `.nii`, `.npy` |
| 17 | `VolumeLayout.CHANNEL_LAST` (a `moveaxis` view, affine kept) (service.py:77) | written | `core/strided.rs` | L2 `.nii`, `.npy` |
| 18 | `WriterService.cast`: `OUTPUT_DTYPES`, round half to even then clip for integers, complex refused (service.py:127) | written (`cast_output`; a NaN bound for an integer raises, naming the file in `OutputWriter`, where the owner writes 0: owner ruling 2026-12-05) | `sample/cast_output.rs`, f16 via `core/half.rs` | bitwise, layout (`order="K"`) included |
| 19 | `write_image` mode check `(dtype, channels)` -> PNG mode (service.py:171) | written | `plane/writers/service.py` | same errors |
| 20 | writer registry names `nifti`, `nifti_gz`, `png`, `png_grid`, `h5`, `npy`, `npz` (registry.py:20) | written | `plane/writers/registry.py`, `encoders.py` (one encoder per format, no backend) | same names |
| 21 | `OutputWriter` channel transform: f64 `x * scale + offset`, then `cast` (output_writer.py:45) | written (`cast_output(scale=, offset=)`, one pass) | `sample/cast_output*.rs` (row 18) | bitwise, layout included |
| 22 | `OutputWriter` frame order restore and frame-axis permutation (output_writer.py:59,70) | written (`plane/writers/output_writer.py`): the permutation is a view; the restore keeps the owner's `np.take` (a copy; dormant, no caller passes `frame_order`) | `core/strided.rs` reads the view | bitwise, `.npy` L2 |
| 23 | `OutputWriter` filename template and extension (output_writer.py:222) | Python by design: `str.format` over config placeholders | — | — |
| 24 | `OutputWriter._to_numpy` (torch -> numpy) (output_writer.py:52) | Python by design: a torch detach at the boundary | — | — |
| 25 | `VolumeAssembler` / `assemble_volume`: slices per `file_id`, gap/repeat refused, each volume written once (volume_assembler.py:19,47) | written (`plane/writers/volume_assembler.py`): `stack_into` places the slices in one `(D, ...)` buffer, the volume is its slice-last view | `kernels/math/stack.rs` | arrays bitwise (strides differ), `.npy` L2 |
| 26 | `KSpaceVolumeExporter`: slices per rung and volume, flush on the next `file_id`, manifest (kspace_export.py:101) | written (`plane/writers/kspace_export.py`): slices stacked straight into complex64/uint8 | rows 9, 25 | L1; manifest equal bar `bytes_on_disk` |
| 27 | `write_kspace_volume` (kspace_export.py:48) | written (`write_h5`, gzip 1, `atomic=True`) | rows 9, 13 | L1 |
| 28 | `read_kspace_volume` (kspace_export.py:81) | written (plane function over `read_hdf5`; reads h5py's files too) | `core/hdf5.rs` | bitwise |
| 29 | `is_kspace_export_dir` and the export manifest JSON (kspace_export.py:96,154) | Python by design: a path test and a JSON text file | — | — |
| 30 | `nifti_export.write_slice_first_nifti` / `write_slice_last_nifti` (nifti_export.py:322,362) | written (`plane/writers/nifti_export.py`, `VoxelGeometry` from the owner) | rows 2, 4, 16 | `.nii` L2 bar the quaternion; `.nii.gz` L1 |
| 31 | `nifti_export` geometry parse and read-back checks (nifti_export.py:215,395-595) | Python by design: XML header parsing and verification, no file write | — | — |
| 32 | `writer_backend_provenance` (service.py:200) | written | plane provenance (encoder settings, formats) | same keys |
| 33 | `resolve_writer_backend` / `require_native` (native_encoders.py:36,41) | Python by design: the selector retires at the switch | — | — |
| 34 | `h5_kspace_layout.rechunk_file` (h5py `w`, `src.copy`) (h5_kspace_layout.py:44) | written (`plane/writers/h5_copy.py`: probes + `read_hdf5` + `write_h5`; group attributes and fixed-length strings refused; unreplaced datasets contiguous) | `core/hdf5_writer*.rs`, `core/hdf5_list.rs` | L1 |
| 35 | `contrast_registration.write_kspace_copy` (h5py `w`) (contrast_registration.py:140) | written (as row 34; `reconstruction_*` dropped and listed in `dropped_kspace_derived_datasets`) | `core/hdf5_writer*.rs`, `core/hdf5_list.rs` | L1 |
| 36 | `regions.mask_cache.write_volume_cache` `np.savez_compressed` with an object array (mask_cache.py:322) | Python by design until the owner stores `qc_keys` as a string array: object arrays need pickle | row 11 for the numeric members | — |
| 37 | `torch.save` stores (`lazy_encode.py:164`, `m4raw_coil_maps.py:204`, `hardware_warp_pose_set_builder.py:203`) and JSON/text writes | Python by design: pickle archives and text; the plane reads `.pt` only | — | — |

### Parity, behaviour and throughput of the written rows

Python surface (`py/writers_files.rs`): `write_npy(path, array)`, `write_npz(path, arrays,
compressed=True)`, `write_nifti(path, array, affine, *, zooms, units, recipe="image"|"scanner",
vector, gzip_level=None, threads=1)`. Arrays of any strides, either byte order, are borrowed as a
`core/strided.rs` view and gathered a chunk at a time; nothing is copied before the encode. Every
writer, `write_png` and `write_gzip` included, takes `atomic=False`: the default writes the given
path in place (create or truncate, fsync), which the owner's `WriterService` relies on because it
hands a temp path it renames itself; `atomic=True` publishes through `core/publish.rs` (hidden
sibling keeping the suffix, fsync, rename, removed on failure, parents created). The plane
`WriterService` (`src/spectramr/data/plane/writers/`) is the one caller passing `atomic=True`, so
each file is renamed once on either path (pinned by
`test_the_native_encoders_write_the_temp_in_place_so_each_file_is_renamed_once`). The borrow
checks the strides' extent in i128 (`strided::extent`, the one `View::new` uses) and against the
memory that owns the array (the owning array up the `base` chain, or the exporter's buffer; where
the chain names no owner, as for a torch tensor's `.numpy()`, the last array on it, whose extent its
creator set), and holds numpy's shared borrow for native byte order; an `as_strided` view reaching
outside raises `ValueError`, over foreign memory too (`test_writers_borrow.py`). A conflicting
rust-numpy borrow is reachable only from another thread while a native `*_into` holds its output
with the GIL released; there is no deterministic hook for it, so it is not tested. `threads` is one parser (`threads_arg`), bounded at
`GZIP_MAX_THREADS` = 64 (2 MiB a thread); a zip member name over 16 bits and an HDF5 rank over 32
raise instead of truncating; a panicking encoder leaves no temp.

| writer | level | what differs from the owner (pinned by) |
|---|---|---|
| npy | L2, every dtype numpy saves, C/F/strided/negative strides/0-d/empty/big-endian; `read_npy` reads every one back, float16 included | object, str, datetime arrays raise `TypeError` where `np.save` pickles or stores them (`test_writers_npy.py`) |
| npz stored | L2 bar the member date | date fixed at 1980-01-01; numpy stamps local time (`test_stored_archive_equals_numpy_savez_but_for_the_dates`) |
| npz deflated | L1 | date as above; deflate bytes and compressed size (zlib-rs, not CPython's zlib 1.3.2); every other record field equal (`test_deflated_records_match_zipfile_but_for_dates_and_sizes`) |
| `.nii` image recipe | L2 for identity, permutation and 90-degree affines, all 10 dtypes, every layout | oblique affines: the f32 quaternion (bytes 256..268) may differ by < 2e-7, the rest is equal; nothing read back uses it under sform code 2 (`test_oblique_affines_differ_at_most_in_the_quaternion`, 40 random rotations) |
| `.nii` scanner recipe | L2 bar the quaternion | as above (`test_scanner_recipe_matches_encodings_write_nifti`) |
| `.nii.gz` | L1 | inflates to the `.nii` bytes; members of `gzip_writer::MIN_BLOCK`, libdeflate level 1 |

Owner behaviour reproduced: nibabel refuses bool and float16 and refuses int64/uint64 without an
explicit dtype; a 0-d array gets pixdim[1:] = 1 (nibabel reads `dim[0] = 0` back as shape `(0,)`
and re-sets the shape on save); `set_zooms` values are written even when they disagree with the
affine; the scanner recipe silently becomes sform code 2 / qform code 0 whenever the f32
quaternion does not read back `np.allclose` to the affine, which includes a plain 90-degree
in-plane turn, not only shears (`encodings.write_nifti` does this today). Refused where nibabel
writes something odd: a temporal unit passed as the spatial one (`units="sec"` gives xyzt 8),
and FreeSurfer's `(N > 32767, 1, 1)` shape hacks.

Throughput, `numpy` input already in memory, owner = `WriterService("python")` (nibabel,
`np.save`, `np.savez_compressed`) through `atomic_publish`, plane = the functions above; median of
7 after a warm-up, one child process per row, two runs (both shown when they differ), i5-1145G7,
load ~1.7, page cache warm, `~/.cache` on NVMe:

| case | owner MiB/s | plane MiB/s | owner peak MiB | plane peak MiB |
|---|---|---|---|---|
| 320x320x32 float32 `.nii` | 245 / 238 | 375 / 385 | 635 | 73 |
| 320x320x32 float32 `.nii.gz` (level 1) | 31 | 98 | 636 | 73 |
| 320x320x32 float32 `.npy` | 941 / 995 | 989 / 1043 | 634 | 73 |
| (16, 320, 320) complex64 `.npy` | 976 / 1011 | 1026 / 1033 | 634 | 86 |
| (16, 320, 320) complex64 `.npz` (deflated) | 30 | 51 | 670 | 86 |
| (16, 320, 320) complex64 `.h5` contiguous (`write_arrays`) | 913 / 957 / 862 | 185 / 966 / 898 | 638 | 87 |
| `write_kspace_volume` (pred, target (16, 320, 320, 1) complex64, mask uint8, gzip 1, 3 attrs) | 21 / 20 / 20 | 58 / 57 / 55 | 672 | 87 |

The two HDF5 rows ran three times (2026-12-05, load 1.5 to 2.7); the plane's first `.h5` run
(185) is an outlier the two repeats and a direct timing (20 ms, as `write_npy`) do not show.
`write_kspace_volume` MiB/s counts one of the two complex volumes; the plane ran one thread.

`WriterService.cast` of the 320x320x32 volume (no file; owner = numpy `WriterService.cast`, plane =
`cast_output`; `copy` = `a.copy()` of the same bytes, the bandwidth floor; `plane 1t` =
`RAYON_NUM_THREADS=1`). Median and range of 5 runs alternating the sides, each the median of 7
calls after a warm-up, 2026-12-05, load 3.8 to 4.4, all under `nice -n 19`:

| case (MiB/s of input) | copy | owner | plane | plane 1t |
|---|---|---|---|---|
| float32 -> int16 | 12553 (8084-17146) | 2167 (615-2281) | 5531 (4200-7446) | 2703 (2277-2873) |
| float64 -> int16 | 12518 (7734-14648) | 906 (735-992) | 12300 (6459-14514) | 4716 (4513-4758) |
| float64 -> uint16 | 10098 (9048-13600) | 910 (681-1033) | 11319 (9089-12298) | 4661 (4468-4812) |
| float32 -> float16 | 12184 (5051-15826) | 1366 (1217-1414) | 9751 (4272-12780) | 6700 (2131-8124) |

The typed path (`sample/cast_output_fast.rs`: one monomorphised loop per (source, target) over
contiguous native-endian aligned input, `multiversion`, `elementwise::CHUNK` pieces over
`scoped_par`, NaN as a per-chunk flag) closed the earlier 3x gap (578 / 464 MiB/s). On one thread
it is 1.25x numpy for float32 -> int16 and 5x for float64 sources (numpy's integer cast runs
`rint`, `clip` and `astype` as three passes); the float64 sources reach the copy bandwidth on all
threads. float32 -> int16 on one thread is still 4.6x below a copy: the saturating `as i32` and the
NaN test are per-lane work a copy does not have. float16 and bool sources, unaligned, strided and
big-endian views keep the element path. Peak RSS owner 642 to 699 MiB (torch import), plane 74 MiB.

`KSpaceVolumeExporter` over one volume of 32 slices, each pred and target (16, 320, 320) complex64
and a (320, 320) mask, two runs (2026-12-05, load 3.9 to 4.9, `nice -n 19`, the median of 2 calls
after a warm-up; MiB/s counts pred's 400 MiB): owner 15 / 12 MiB/s (27.6 / 33.4 s), plane 51 / 43
(7.9 / 9.3 s). Peak RSS above the mark before the first call (input and imports, about 1040 MiB):
owner +1218 MiB, plane +796 MiB, which is the plane's bound: one buffer per stacked array (pred and
target, 400 MiB each; the mask's 3 MiB) plus `threads` gzip chunks; the held slices are the caller's.
The owner holds `np.stack` and `astype(complex64)` copies of each array. Write-side memory of
`VolumeAssembler`: the held slices, one volume buffer, and each channel's cast output, which
`written()` keeps as the owner's does.

Peak RSS is `ru_maxrss` of the child and is dominated by imports: the owner's module imports torch
(about 560 MiB more than the plane's process). The writes themselves were not isolated: the
high-water mark before the first write already holds the float64/complex128 temporaries that built
the input (26 to 52 MiB), so a writer's own peak below that does not show. The one visible case is
the owner's `.npz`, 36 MiB above it (zipfile buffering); the plane's bound is its module docs'
formula (one 1 MiB gather chunk plus the gzip or deflate state). `.npy` is bound by the write and
fsync, so both sides are close. Reproduce with `python native/profile/writers_bench.py --out DIR`.
Not measured: cold cache, the cluster's file systems, gzip
threads > 1.

### HDF5 (rows 8, 9): `write_h5`

`write_h5(path, arrays, *, compression=None, compression_opts=None, shuffle=False, chunks=None,
attrs=None, threads=1)` is h5py's `create_dataset(key, data=a, ...)` per array plus
`f.attrs[k] = str` per attribute. It is hand-written on the reader's definitions: `hdf5_types.rs`
owns both directions of the element types (`elem_of` reads, `type_message` writes),
`hdf5_filters.rs` owns the shuffle both ways, and checksums and filter ids come from
`hdf5-reader`. No second HDF5 library. The file is superblock v2, object headers v2, compact links
in the root group, contiguous or chunked layout (v3, v1 B-tree, every node at libhdf5's full 2K =
64-entry size), shuffle and zlib deflate (libdeflate, levels 0-9), and one global heap for the
string attributes. `chunks=None` with a filter on takes h5py's `guess_chunk` (ported, pinned on
the owners' shapes); `chunks=True` guesses without a filter; a dict gives shapes per key.

| what | level | pinned by (`test_writers_h5.py`, `core/hdf5_*_tests.rs`) |
|---|---|---|
| arrays, every dtype `np.save` takes bar object/str/datetime (float16 included), C/F/strided/reversed/0-d/empty, contiguous or chunked | L1: h5py and `read_hdf5` return them bitwise with their dtype | `test_every_dtype_and_layout_reads_back_as_h5py_writes_it` (14 dtypes x 5 option sets) |
| `str` attributes in number and size (41, one past 64 KiB) | values and `len(attrs)` equal through h5py (the root header carries libhdf5's attribute info message, without which h5py counts none) | `test_many_attributes_and_a_value_past_64_kib_read_back` |
| `guess_chunk` port | equal chunks to h5py on 300 random shapes, item sizes 1 to 16 | `test_guessed_chunks_equal_h5py_over_random_shapes` |
| datatype message per dtype, including the `{r, i}` compound and the bool enum | L2: the bytes h5py's own file holds | the same test (`get_type().encode()`), `every_message_is_the_one_h5py_writes` |
| chunk shape, filter ids, flags and client data, fill time, allocation time, fill value | equal to an h5py-written oracle | `_plists` in the same test |
| `str` attributes | variable-length UTF-8, as h5py writes them; values equal, `''` included | `test_the_kspace_export_volume_matches_the_owner` |
| multi-level chunk B-trees | random single-element and slice reads through libhdf5's B-tree lookup | `test_multi_level_chunk_trees_serve_random_reads` (9100 chunks, 3 levels) |
| the file as a whole | not L2: h5py writes superblock v0 with symbol-table groups and its own allocation order, and zlib's deflate stream | — |

float16, which the owners write to `.h5` and `.npy` (`OUTPUT_DTYPES`), round-trips: the writer
emits h5py's IEEE half type, and `read_hdf5` and `read_npy` now read float16 (both refused it
before).

Served as h5py serves them (2026-12-05; each pinned against an h5py-written oracle in
`test_writers_h5.py`, datatype messages compared with `get_type().encode()`):

- big-endian arrays: the bytes are written as they are under h5py's big-endian type (bit 0 of the
  class bits, in the `{r, i}` members too); h5py reads them back bitwise as `>f4` etc. The native
  reader still reads little-endian only, so these round-trip through h5py, not `read_hdf5`.
- dataset names with `/`: intermediate groups are created (`core/hdf5_writer_groups.rs`), a
  leading `/` is the root and repeated slashes are one; h5py's refusals and exception types are
  reproduced: a trailing slash and an existing name (`ValueError`), a path through a dataset
  (`TypeError`). A `.` or `..` component is refused by name (h5py gives a confusing
  "name already exists").
- attributes: `str` as variable-length UTF-8 (`np.str_` raises `TypeError` as in h5py), `bytes`
  as variable-length ASCII, anything else through `numpy.asarray` as a numeric (bool, int, uint,
  float, complex) scalar or array attribute. A big-endian attribute stays refused: h5py writes
  it, but the native reader refuses a whole file carrying one (`hdf5_source.rs::attr_value`). `None`, objects, unicode arrays
  and Python ints past int64 raise h5py's `TypeError` messages. Attribute names were never
  path-parsed (h5py stores `a/b` as a name), and the writer never refused them.

Still refused, each naming itself, where the owner writes: compression other than gzip,
fixed-length byte-string (`S`), void and datetime attributes, and an attribute message past
64 KiB (libhdf5 moves those to dense storage, which this writer does not write). Rows 34 and 35
(`plane/writers/h5_copy.py`) copy a source file through the probes and `write_h5` (`strings=`,
`dataset_attrs=`, `filtered=`); they refuse group attributes and fixed-length strings, store
every unreplaced dataset contiguous and write a variable-length string ASCII
(`tests/unit/data/plane/writers/test_h5_copy.py`).
