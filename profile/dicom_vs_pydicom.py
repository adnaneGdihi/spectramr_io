"""DICOM series and single-slice reads: pydicom against the Rust reader, throughput and peak RSS.

The fixture is 96 MR slices of 256x256 uint16 written with pydicom into a temp dir and read from
the page cache, so the numbers are header parsing and decoding, not disk. Every measurement runs in
a fresh child process, because VmHWM restarts at exec. Throughput is the median of `--reps` timed
reads after `--warmup` discarded reads, in that child. Peak RSS is the child's VmHWM minus the VmHWM
of an import-only child, so it is the read's own peak above the modules it needs.

pydicom is the library reader; nibabel does not read DICOM, so it is not a baseline here.
Usage (one niced process, the venv's pydicom and a spectramr_native build on PYTHONPATH):

    nice -n 10 python native/profile/dicom_vs_pydicom.py [--reps 7] [--warmup 2]
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

N_SLICES, SHAPE, ONE = 96, (256, 256), 48
MIB = 2**20

_CHILD = """
import re, statistics, time
import numpy as np
{imports}
PATH, MODE, REPS, WARMUP = {path!r}, {mode!r}, {reps}, {warmup}
def call():
    if MODE == "floor":
        return None
    if MODE == "pydicom series":
        return np.stack([pydicom.dcmread(f).pixel_array for f in sorted(
            __import__("pathlib").Path(PATH).iterdir())])
    if MODE == "pydicom one slice":
        return pydicom.dcmread(f"{{PATH}}/slice_{one:03d}.dcm").pixel_array
    if MODE == "rust series":
        return n.read_dicom(PATH)[0]
    if MODE == "rust one slice":
        return n.read_dicom(PATH, ({one},))[0]
    raise SystemExit(MODE)
one = {one}
for _ in range(WARMUP):
    call()
times, out = [], None
for _ in range(REPS):
    t0 = time.perf_counter()
    out = call()
    times.append(time.perf_counter() - t0)
hwm = int(re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1])
nbytes = 0 if out is None else int(np.asarray(out).nbytes)
print(statistics.median(times), hwm, nbytes)
"""

CASES = [
    ("pydicom series", "rust series", "series 96x256x256 uint16"),
    ("pydicom one slice", "rust one slice", "one slice of 96 (256x256 uint16)"),
]


def write_series(folder: Path) -> Path:
    import numpy as np
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    series = generate_uid()
    for k in range(N_SLICES):
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        d = Dataset()
        d.file_meta = meta
        d.SeriesInstanceUID = series
        d.InstanceNumber = k + 1
        d.Rows, d.Columns = SHAPE
        d.BitsAllocated = d.BitsStored = 16
        d.HighBit = 15
        d.PixelRepresentation = 0
        d.SamplesPerPixel = 1
        d.PhotometricInterpretation = "MONOCHROME2"
        d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        d.ImagePositionPatient = [-128, -128, 2.5 * k]
        d.PixelSpacing = [0.9765625, 0.9765625]
        d.SliceThickness = 2.5
        d.PixelData = rng.integers(0, 3000, SHAPE).astype("<u2").tobytes()
        d.save_as(folder / f"slice_{k:03d}.dcm", enforce_file_format=True)
    return folder


def child(imports: str, path: Path, mode: str, reps: int, warmup: int) -> tuple[float, int, int]:
    code = _CHILD.format(
        imports=imports, path=str(path), mode=mode, reps=reps, warmup=warmup, one=ONE
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    secs, hwm, nbytes = r.stdout.split()
    return float(secs), int(hwm), int(nbytes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()
    imports = "import pydicom\nimport spectramr_native as n"
    tmp = Path(tempfile.mkdtemp(prefix="dicom_vs_pydicom_"))
    try:
        series = write_series(tmp / "series")
        floor = child(imports, series, "floor", 1, 0)[1]
        print(f"import-only VmHWM floor: {floor / 1024:.1f} MiB  (median of {args.reps} reps)")
        print(
            f"{'case':<34}{'output MiB':>11}{'pydicom ms':>12}{'MiB/s':>8}"
            f"{'rust ms':>9}{'MiB/s':>8}{'pydicom +MiB':>14}{'rust +MiB':>11}"
        )
        for lib_mode, rust_mode, label in CASES:
            lib_s, lib_hwm, nbytes = child(imports, series, lib_mode, args.reps, args.warmup)
            rs_s, rs_hwm, rs_bytes = child(imports, series, rust_mode, args.reps, args.warmup)
            assert rs_bytes == nbytes, (label, rs_bytes, nbytes)
            print(
                f"{label:<34}{nbytes / MIB:>11.2f}"
                f"{lib_s * 1e3:>12.1f}{nbytes / MIB / lib_s:>8.0f}"
                f"{rs_s * 1e3:>9.1f}{nbytes / MIB / rs_s:>8.0f}"
                f"{(lib_hwm - floor) / 1024:>14.1f}{(rs_hwm - floor) / 1024:>11.1f}"
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
