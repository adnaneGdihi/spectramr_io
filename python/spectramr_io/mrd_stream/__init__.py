"""The ISMRMRD (MRD) streaming session protocol: raw data in from a client, images back.

The protocol has NO AUTHENTICATION AND NO ENCRYPTION; see ``session``. Research software, not for
clinical use, and not tested against a scanner.
"""

from __future__ import annotations

from spectramr_io.mrd_stream.decode import Decoder, Limits, ProtocolError
from spectramr_io.mrd_stream.grid import (
    Grid,
    cartesian_grids,
    crop_to_recon,
    image_like,
    is_imaging,
)
from spectramr_io.mrd_stream.messages import (
    Acquisition,
    Close,
    ConfigFile,
    ConfigText,
    Header,
    Image,
    Message,
    Text,
    Waveform,
    acquisition,
    encode,
    image,
)
from spectramr_io.mrd_stream.session import (
    PORT,
    Channel,
    MrdServer,
    RemoteError,
    serve_session,
    stream,
)

__all__ = [
    "PORT", "Acquisition", "Channel", "Close", "ConfigFile", "ConfigText", "Decoder", "Grid",
    "Header", "Image", "Limits", "Message", "MrdServer", "ProtocolError", "RemoteError", "Text", "Waveform",
    "acquisition", "cartesian_grids", "crop_to_recon", "encode", "image", "image_like", "is_imaging",
    "serve_session", "stream",
]  # fmt: skip
