"""DICOM series read: pydicom (the facade reader) vs the Rust reader on a 96-slice 256x256 series.

The series is written once with pydicom (CT-like int16 with rescale, and MR uint16 without) under
results/_scratch and read from the warm page cache, so this measures header parsing and decoding,
not disk. `--threads N` sizes the rayon pool before the first native call.
"""

import sys
from pathlib import Path

import numpy as np
from _harness import RESULTS, Recorder, bench, load_native, resolve_device

N_SLICES, SHAPE = 96, (256, 256)


def write_series(folder: Path, dtype, rescale: bool) -> Path:
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    if folder.is_dir() and len(list(folder.iterdir())) == N_SLICES:
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    series = generate_uid()
    for k in rng.permutation(N_SLICES):
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        d = Dataset()
        d.file_meta = meta
        d.SeriesInstanceUID = series
        d.InstanceNumber = int(k) + 1
        d.Rows, d.Columns = SHAPE
        d.BitsAllocated = d.BitsStored = 16
        d.HighBit = 15
        d.PixelRepresentation = int(np.dtype(dtype).kind == "i")
        d.SamplesPerPixel = 1
        d.PhotometricInterpretation = "MONOCHROME2"
        d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        d.ImagePositionPatient = [-128, -128, 2.5 * int(k)]
        d.PixelSpacing = [0.9765625, 0.9765625]
        d.SliceThickness = 2.5
        if rescale:
            d.RescaleSlope, d.RescaleIntercept = 1, -1024
        d.PixelData = rng.integers(0, 3000, SHAPE).astype(dtype).tobytes()
        d.save_as(folder / f"slice_{k:03d}.dcm", enforce_file_format=True)
    return folder


def main() -> None:
    threads = None
    if "--threads" in sys.argv:
        i = sys.argv.index("--threads")
        threads = int(sys.argv[i + 1])
        del sys.argv[i : i + 2]
    from _harness import parse_args

    args = parse_args(__doc__)
    device = resolve_device(args.device)
    native = load_native()
    if native is None:
        raise SystemExit(1)
    if threads is not None:
        native.set_num_threads(threads)
    from spectramr.data.readers.dicom import read_dicom as facade_read
    from spectramr.data.readers.registry import Selector

    rec = Recorder("dicom_read", device)
    kw = {"on_cuda": False, "warmup": args.warmup, "reps": args.reps}
    nthreads = f"threads={native.num_threads()}"
    for name, dtype, rescale in [
        ("ct_int16_rescaled", np.int16, True),
        ("mr_uint16", np.uint16, False),
    ]:
        folder = write_series(RESULTS / "_scratch" / f"dicom_{name}", dtype, rescale)
        tag = f"{name} {N_SLICES}x{SHAPE[0]}x{SHAPE[1]}"
        ref = facade_read(folder, Selector(), None).kspace.numpy()
        arr, _ = native.read_dicom(str(folder))
        assert arr.dtype == ref.dtype and np.array_equal(arr, ref), "native != facade"
        size = arr.nbytes
        rec.add(
            "facade (pydicom)",
            tag,
            bench(lambda f=folder: facade_read(f, Selector(), None), bytes_moved=size, **kw),
        )
        rec.add(
            f"rust read_dicom {nthreads}",
            tag,
            bench(lambda f=folder: native.read_dicom(str(f)), bytes_moved=size, **kw),
        )
        out = np.empty_like(arr)
        rec.add(
            f"rust read_dicom_into {nthreads}",
            tag,
            bench(lambda f=folder: native.read_dicom_into(str(f), out), bytes_moved=size, **kw),
        )
        one = (N_SLICES // 2,)
        rec.add(
            "facade one slice",
            tag,
            bench(lambda f=folder: facade_read(f, Selector(index=one), None), **kw),
        )
        rec.add(
            f"rust one slice {nthreads}",
            tag,
            bench(lambda f=folder: native.read_dicom(str(f), one), **kw),
        )


if __name__ == "__main__":
    main()
