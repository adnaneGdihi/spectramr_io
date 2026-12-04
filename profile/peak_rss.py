"""Peak RSS of one read, library path against the Rust reader, each in a fresh child process.

Each child imports the same modules, then reads the file once and keeps the array alive; it
reports its peak RSS as `VmHWM`, which restarts at exec (`ru_maxrss` keeps the forking
parent's). An import-only child gives the floor, so every row is the read's own
peak above the floor, next to the output size: a reader at its memory budget peaks near the
output (plus a bounded scratch). Fixtures are written under a temp dir and read from the page
cache. Usage: `python native/profile/peak_rss.py [case-prefix ...]` (host memory only, so no
device).
"""

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from dicom_read import write_series
from hdf5_read import _kspace

_CHILD = """
import re, sys, numpy as np
{imports}
{read}
assert out is not None
hwm = re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1]
print(hwm, int(np.asarray(out).nbytes))
"""


def _child(imports: str, read: str, path: Path) -> tuple[int, int]:
    code = _CHILD.format(imports=imports, read=read.replace("PATH", repr(str(path))))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    rss, nbytes = map(int, r.stdout.split())
    return rss, nbytes


def _fixtures(tmp: Path) -> dict[str, Path]:
    import h5py
    import nibabel as nib
    from PIL import Image

    vol = (np.random.default_rng(0).standard_normal((256, 256, 96)) * 300).astype(np.int16)
    h = nib.Nifti1Header()
    h.set_data_shape(vol.shape)
    h.set_data_dtype(vol.dtype)
    h["vox_offset"] = 352
    raw = h.binaryblock + bytes(4) + vol.tobytes(order="F")
    (tmp / "v.nii").write_bytes(raw)
    (tmp / "v.nii.gz").write_bytes(gzip.compress(raw, 6, mtime=0))
    with h5py.File(tmp / "k.h5", "w") as f:
        f.create_dataset("kspace", data=_kspace())
    write_series(tmp / "dcm", np.int16, rescale=False)
    arr = np.random.default_rng(1).standard_normal((64, 512, 512)).astype(np.float32)
    np.save(tmp / "a.npy", arr)
    np.savez_compressed(tmp / "a.npz", a=arr[:16])
    img = np.random.default_rng(2).integers(0, 256, (2048, 2048, 3), dtype=np.uint8)
    Image.fromarray(img).save(tmp / "i.png")
    return {p.name: p for p in tmp.iterdir()}


_LIB = "from spectramr.data.readers import read"
_FACADE = "out = read(PATH).array"
CASES = [
    # (name, file, library imports, library read, native read)
    ("nifti .nii", "v.nii", _LIB, _FACADE, "out = n.read_nifti(PATH)[0]"),
    ("nifti .nii.gz", "v.nii.gz", _LIB, _FACADE, "out = n.read_nifti(PATH)[0]"),
    (
        "nifti .nii slice",
        "v.nii",
        _LIB,
        "out = read(PATH, (Ellipsis, 48)).array",
        "out = n.read_nifti(PATH, (Ellipsis, 48))[0]",
    ),
    ("hdf5 contiguous", "k.h5", _LIB, _FACADE, "out = n.read_hdf5(PATH, 'kspace')[0]"),
    (
        "hdf5 one slice",
        "k.h5",
        _LIB,
        "out = read(PATH, 3).array",
        "out = n.read_hdf5(PATH, 'kspace', 3)[0]",
    ),
    ("dicom series", "dcm", _LIB, _FACADE, "out = n.read_dicom(PATH)[0]"),
    ("npy", "a.npy", "", "out = np.load(PATH)", "out = n.read_npy(PATH)[0]"),
    (
        "npy one slice",
        "a.npy",
        "",
        "out = np.array(np.load(PATH, mmap_mode='r')[7])",
        "out = n.read_npy(PATH, None, 7)[0]",
    ),
    ("npz deflated", "a.npz", "", "out = np.load(PATH)['a']", "out = n.read_npy(PATH)[0]"),
    (
        "png rgb8",
        "i.png",
        "from PIL import Image",
        "out = np.asarray(Image.open(PATH))",
        "out = n.read_png(PATH)[0]",
    ),
]


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="peak_rss_"))
    try:
        files = _fixtures(tmp)
        print(f"{'case':<18} {'output MiB':>10} {'library +MiB':>13} {'native +MiB':>12}")
        rows = []
        for name, file, lib_imports, lib_read, nat_read in CASES:
            if sys.argv[1:] and not name.startswith(tuple(sys.argv[1:])):
                continue
            imports = f"{lib_imports}\nimport spectramr_native as n"
            floor, _ = _child(imports, "out = 0", files[file])
            lib, nbytes = _child(imports, lib_read, files[file])
            nat, nat_bytes = _child(imports, nat_read, files[file])
            assert nat_bytes == nbytes, (name, nat_bytes, nbytes)
            lib_mib, nat_mib = (lib - floor) / 1024, (nat - floor) / 1024
            print(f"{name:<18} {nbytes / 2**20:>10.1f} {lib_mib:>13.1f} {nat_mib:>12.1f}")
            rows.append({"case": name, "output_mib": nbytes / 2**20, "library_mib": lib_mib, "native_mib": nat_mib})
        if os.environ.get("PEAK_RSS_JSON"):  # machine-readable copy for the cluster collector
            Path(os.environ["PEAK_RSS_JSON"]).write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
