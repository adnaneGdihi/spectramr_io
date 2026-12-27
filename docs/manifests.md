# Manifests

A manifest is one JSON file that lists the records of a dataset: where each one is, whose it is, what it
shows and how it pairs. `manifest_build(root, profile, out)` scans a tree, `manifest_from_files` and
`manifest_from_pairs` take a list, `manifest_read` reads one strictly and `load_index` splits it.
`manifest_profiles()` names the profiles. The schema is `manifest/schema.rs` and `manifest/record.rs`.

## DICOM folders

```python
import spectramr_io as sio

m = sio.manifest_build("study", "dicom_folders", "study.json")     # study/<subject>/<series folders>
m["records"]["subject_id"], m["records"]["volume"], m["records"]["n_slices"]
```

One record per volume, not per file. A folder of two echoes gives two records with one `path`.

| Profile | Folders below the root |
|---|---|
| `dicom_folders` | `<subject>/...` |
| `dicom_session_folders` | `<subject>/<session>/...` |
| `dicom_split_folders` | `<train, val or test>/<subject>/...` |

| Column | Value |
|---|---|
| `path` | the folder, relative to the root |
| `volume` | the volume's name in it, as `read.list_dicom` gives it; always written |
| `id` | `path`, or `path#volume` where the folder holds several |
| `subject_id`, `session`, `split_hint` | the folder at that level |
| `contrast` | the folders below those levels, joined with `_`, then the volume when there are several |
| `n_slices`, `field_strength` | from the headers |
| `size_bytes`, `mtime_ns` | the sum and the latest of the volume's files |

A DICOM file is known by its content, so names without `.dcm` are found and other files are ignored.

**Pairs.** `manifest_from_pairs(root, "dicom_folders", rows)` takes the input's `path` and `volume`, and
`target_path`, `target_volume`, `target_contrast` and `pairing_status`. Input and target may be two
volumes of one folder. `volume` and `target_volume` may be left out where the folder holds one; the
headers fill them, and a declared `n_slices` or `field_strength` that differs from them raises. A dataset's own profile
(`"kind": "dicom"` with a `pairing` block) pairs in the scan.

**Splits.** The subject comes from the folder the profile names, never from a header, and every split
keeps a subject whole. `dicom_split_folders` stamps the side as `split_hint`; `load_index` with
`{"kind": "pre_split", "by": "hints"}` takes it, and raises when a subject has folders under two sides.

**Refused.** The scan opens every header, so what a dataset could not serve is refused here: volumes
without a place in space (scouts, screenshots, reports), uneven or missing slices, a folder above the
subject level, and a subject folder called `train`, `val` or `test` outside `dicom_split_folders`. One message lists
the volumes; `exclude_dirs=["sub1/scout"]` leaves folders out by name and is stamped into the manifest.

**Identity.** From the headers a manifest takes the slice count, the field strength and the volume's
name, which is built from numbers and fixed words. No name, patient ID, birth date, accession number,
study text or date is read into it. Folder names are written as they are, and an error message names
folders and files as they are on disk, relative to the root. Exported file names often begin with the
patient's name. Rename folders and files before a manifest is built or a message is shared. The images
themselves are not changed.
