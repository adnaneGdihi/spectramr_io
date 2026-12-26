# MRD streaming: raw data in, images back

`spectramr_io.mrd_stream` speaks the streaming session protocol of ISMRMRD (MRD), which Gadgetron
and Siemens OpenRecon use between a client and a reconstruction server.

> **No authentication, no encryption.** Anyone who reaches the port can send data and read images,
> and everything, patient information included, travels in clear. The server and the client refuse
> every address that is not loopback unless you pass `allow_remote=True`. Do that only on an
> isolated network or behind a tunnel that authenticates and encrypts.

Research software, not for clinical use. **Nothing here has been run against a scanner, Gadgetron
or OpenRecon.**

## A server and a client

```python
import numpy as np
import spectramr_io.mrd_stream as mrd

def rss(config, header, data):
    for grid in mrd.cartesian_grids(header.xml, data):
        k = np.fft.ifftshift(grid.kspace, axes=(-2, -1))
        coils = np.fft.fftshift(np.fft.ifft2(k, norm="ortho"), axes=(-2, -1))
        image = np.sqrt((np.abs(coils) ** 2).sum(0))
        yield mrd.image_like(mrd.crop_to_recon(image, grid), grid)

with mrd.MrdServer(rss) as server:          # 127.0.0.1:9002
    server.serve_forever()
```

```python
acqs = [mrd.acquisition(kspace[:, j], kspace_encode_step_1=j) for j in range(kspace.shape[1])]
images = list(mrd.stream(acqs, config="rss", header=header_xml))
```

`MrdServer` serves one session at a time. A session that fails is answered with a text message that
starts with `ERROR [spectramr_io session <id>]` and names the exception type, and the server goes
on. `stream` raises `RemoteError` on it, after yielding what came before; other texts, `ERROR` log
lines included, are yielded. The exception's message stays in the server's log under that id, since
it may hold local paths; a `ProtocolError` is sent with its text. `mrd.encode` and `mrd.Decoder` work on any byte stream.
`spectramr_io._native.ismrmrd_header(header.xml)` gives the header fields.

## The session

A configuration (file name or text), the XML header, then acquisitions, images, waveforms and texts
from either side, and a close message from each. All integers are little-endian; every message
starts with a 2-byte identifier.

| Id | Message | Body |
|---|---|---|
| 1 | configuration file | 1024 bytes, null-padded name |
| 2, 3, 5 | configuration text, header, text | uint32 length, null-terminated UTF-8 |
| 4 | close | none |
| 1008 | acquisition | 340-byte header, float32 trajectory, complex64 `(channel, sample)` |
| 1022 | image | 198-byte header, uint64 length, attribute XML, data `(channel, z, y, x)` |
| 1026 | waveform | 40-byte header, uint32 `(channel, sample)` |

Other identifiers, the deprecated ones included, end the session.

## Limits on what a peer may send

`Limits` bounds one payload (256 MiB), one text or attribute string (16 MiB) and one session
(4 GiB), and times out an idle peer, a slow message and a long session. Every length is checked
before it is read, and memory grows only as bytes arrive. `cartesian_grids` bounds the grids it
allocates (2 GiB). The limits bound one session; they are not a defence against a hostile network.

## Gridding

`cartesian_grids` serves 2-D Cartesian data of the first encoding space: one grid per slice,
contrast, phase, repetition, set and average. It places each readout by `center_sample`,
`discard_pre` and `discard_post`, and each line by the header's `kspace_encoding_step_1` centre.
Noise, calibration-only, navigator and phase-correction readouts are left out. Reversed (EPI) and
compressed readouts, non-Cartesian and 3-D encodings and a line given twice raise. Partial Fourier
gaps stay zero, marked in `Grid.sampled`.

## What a site would need for OpenRecon

No container is packaged here. A site would need a Docker image that runs a server on port 9002,
the OpenRecon metadata label and parameter description of the vendor's SDK, the vendor's licence to
deploy it, its own handling of the JSON parameter text that follows the configuration, `ImageType`
and series numbering in the image attributes as the DICOM conversion expects them, and testing on the
scanner's simulator. None of that is done.

## Checks

The byte layout is compared with the `ismrmrd` Python package (1.15.0) where it is installed
(`tests/test_mrd_stream_oracle.py`): header offsets, and acquisitions, images and waveforms in both
directions. Raw data of the scanner twin streams over loopback and the image returns bit-exact.

## References

- MRD session protocol: <https://ismrmrd.readthedocs.io/en/latest/mrd_streaming_protocol.html>
- `ismrmrd.h` and `waveform.h`: <https://github.com/ismrmrd/ismrmrd>
- Reference server (MIT licence): <https://github.com/kspaceKelvin/python-ismrmrd-server>
- S. J. Inati et al., "ISMRM Raw data format: a proposed standard for MRI raw datasets," *Magn.
  Reson. Med.*, vol. 77, no. 1, pp. 411-421, 2017.
