"""MetaImage and NRRD read, SimpleITK 2.5.8 (and pynrrd for NRRD) vs the native Rust readers.

Fixtures: a 256x256x96 uint16 smooth volume, written by SimpleITK as `.mha` raw, `.mha` zlib, `.mhd`
with `.zraw`, `.nrrd` raw and `.nrrd` gzip. Rows: the full volume through `spectramr_native.read_*`
and `read_*_into` (a reused Fortran buffer), and the oracle through its own reader. Each native row
is checked bit for bit against the oracle first (the oracle's (z, y, x) array is transposed). The
fixtures sit in the OS page cache, so this times decode and copy, not disk. Throughput is output
bytes per second.
"""

import importlib
import shutil
import tempfile
from pathlib import Path

import numpy as np
from _harness import Recorder, bench, load_native, parse_args, resolve_device

SHAPE = (256, 256, 96)


def _volume() -> np.ndarray:
    rng = np.random.default_rng(1)
    return (np.cumsum(rng.integers(0, 40, (96, 256, 256)), axis=2) % 65535).astype(np.uint16)


def _fixtures(tmp: Path) -> dict[str, Path]:
    sitk = importlib.import_module("SimpleITK")

    img = sitk.GetImageFromArray(_volume())
    img.SetSpacing((0.9, 0.9, 2.5))
    paths = {
        "raw.mha": (tmp / "raw.mha", False),
        "zlib.mha": (tmp / "zlib.mha", True),
        "zraw.mhd": (tmp / "zraw.mhd", True),
        "raw.nrrd": (tmp / "raw.nrrd", False),
        "gzip.nrrd": (tmp / "gzip.nrrd", True),
    }
    for path, compress in paths.values():
        sitk.WriteImage(img, str(path), useCompression=compress)
    return {name: p for name, (p, _) in paths.items()}


def main() -> None:
    sitk = importlib.import_module("SimpleITK")

    args = parse_args(__doc__)
    device = resolve_device(args.device)
    native = load_native()
    rec = Recorder("volume_read", device)
    kw = {"warmup": args.warmup, "reps": args.reps, "on_cuda": False}
    tmp = Path(tempfile.mkdtemp(prefix="volume_read_"))
    try:
        for name, path in _fixtures(tmp).items():
            is_nrrd = name.endswith(".nrrd")
            read_native = native.read_nrrd if is_nrrd else native.read_metaimage
            read_into = native.read_nrrd_into if is_nrrd else native.read_metaimage_into
            want = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).T
            got, _ = read_native(str(path))
            assert np.array_equal(got, want), name
            nbytes = want.nbytes
            tag = f"{name} {nbytes >> 20}MiB"

            def oracle(p=str(path)):
                return sitk.GetArrayFromImage(sitk.ReadImage(p))

            rec.add("simpleitk", tag, bench(oracle, bytes_moved=nbytes, **kw))
            rec.add(
                "native",
                tag,
                bench(lambda: read_native(str(path)), bytes_moved=nbytes, **kw),
            )
            out = np.empty(got.shape, got.dtype, order="F")
            rec.add(
                "native_into",
                tag,
                bench(lambda: read_into(str(path), out), bytes_moved=nbytes, **kw),
            )
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
