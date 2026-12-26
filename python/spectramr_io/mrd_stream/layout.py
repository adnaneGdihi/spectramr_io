"""Message identifiers and fixed headers of the MRD streaming protocol, little-endian.

From the MRD session protocol (ismrmrd.readthedocs.io, "Session Protocol"), ``ismrmrd.h`` and
``waveform.h`` of github.com/ismrmrd/ismrmrd (its headers assert these sizes and offsets) and the
framing of the MIT-licensed reference server github.com/kspaceKelvin/python-ismrmrd-server.
"""

from __future__ import annotations

import numpy as np

CONFIG_FILE, CONFIG_TEXT, HEADER, CLOSE, TEXT = 1, 2, 3, 4, 5
ACQUISITION, IMAGE, WAVEFORM = 1008, 1022, 1026
CONFIG_FILE_BYTES = 1024

_IDX = [
    (n, "<u2")
    for n in (
        "kspace_encode_step_1",
        "kspace_encode_step_2",
        "average",
        "slice",
        "contrast",
        "phase",
        "repetition",
        "set",
        "segment",
    )
]
IDX_DT = np.dtype([*_IDX, ("user", "<u2", (8,))])

ACQUISITION_DT = np.dtype([
    ("version", "<u2"), ("flags", "<u8"), ("measurement_uid", "<u4"), ("scan_counter", "<u4"),
    ("acquisition_time_stamp", "<u4"), ("physiology_time_stamp", "<u4", (3,)),
    ("number_of_samples", "<u2"), ("available_channels", "<u2"), ("active_channels", "<u2"),
    ("channel_mask", "<u8", (16,)), ("discard_pre", "<u2"), ("discard_post", "<u2"),
    ("center_sample", "<u2"), ("encoding_space_ref", "<u2"), ("trajectory_dimensions", "<u2"),
    ("sample_time_us", "<f4"), ("position", "<f4", (3,)), ("read_dir", "<f4", (3,)),
    ("phase_dir", "<f4", (3,)), ("slice_dir", "<f4", (3,)),
    ("patient_table_position", "<f4", (3,)), ("idx", IDX_DT), ("user_int", "<i4", (8,)),
    ("user_float", "<f4", (8,)),
])  # fmt: skip

IMAGE_DT = np.dtype([
    ("version", "<u2"), ("data_type", "<u2"), ("flags", "<u8"), ("measurement_uid", "<u4"),
    ("matrix_size", "<u2", (3,)), ("field_of_view", "<f4", (3,)), ("channels", "<u2"),
    ("position", "<f4", (3,)), ("read_dir", "<f4", (3,)), ("phase_dir", "<f4", (3,)),
    ("slice_dir", "<f4", (3,)), ("patient_table_position", "<f4", (3,)), ("average", "<u2"),
    ("slice", "<u2"), ("contrast", "<u2"), ("phase", "<u2"), ("repetition", "<u2"),
    ("set", "<u2"), ("acquisition_time_stamp", "<u4"), ("physiology_time_stamp", "<u4", (3,)),
    ("image_type", "<u2"), ("image_index", "<u2"), ("image_series_index", "<u2"),
    ("user_int", "<i4", (8,)), ("user_float", "<f4", (8,)), ("attribute_string_len", "<u4"),
])  # fmt: skip

# The one header of the standard that is naturally aligned, not 2-byte packed.
WAVEFORM_DT = np.dtype({
    "names": ["version", "flags", "measurement_uid", "scan_counter", "time_stamp",
              "number_of_samples", "channels", "sample_time_us", "waveform_id"],
    "formats": ["<u2", "<u8", "<u4", "<u4", "<u4", "<u2", "<u2", "<f4", "<u2"],
    "offsets": [0, 8, 16, 20, 24, 28, 30, 32, 36],
    "itemsize": 40,
})  # fmt: skip

IMAGE_DTYPES = {
    1: np.dtype("<u2"),
    2: np.dtype("<i2"),
    3: np.dtype("<u4"),
    4: np.dtype("<i4"),
    5: np.dtype("<f4"),
    6: np.dtype("<f8"),
    7: np.dtype("<c8"),
    8: np.dtype("<c16"),
}
MAGNITUDE, PHASE, REAL, IMAG, COMPLEX = 1, 2, 3, 4, 5


def data_type_of(dtype: np.dtype) -> int:
    """The ISMRMRD image data type code of a NumPy dtype; an unsupported dtype raises."""
    for code, known in IMAGE_DTYPES.items():
        if known == np.dtype(dtype).newbyteorder("<"):
            return code
    raise ValueError(f"MRD images have no data type for {dtype}")
