"""The synthetic 96-slice 256x256 DICOM series that dicom_read.py and dicom_vs_pydicom.py read."""

from pathlib import Path

import numpy as np

N_SLICES, SHAPE = 96, (256, 256)
CT_SOP, MR_SOP = "1.2.840.10008.5.1.4.1.1.2", "1.2.840.10008.5.1.4.1.1.4"


def write_series(
    folder: Path, dtype="uint16", rescale: bool = False, *, shuffle: bool = False, sop_class=MR_SOP
) -> Path:
    """Write the series into `folder`; `shuffle` writes the slices in a permuted order (the pixel
    draws follow the write order), `rescale` adds RescaleSlope 1 and RescaleIntercept -1024."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    series = generate_uid()
    for k in rng.permutation(N_SLICES) if shuffle else range(N_SLICES):
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = sop_class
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
