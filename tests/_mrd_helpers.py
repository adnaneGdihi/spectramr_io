"""An MRD header and the acquisitions of a k-space grid, and a loopback server, for the tests."""

import threading
from contextlib import contextmanager

import numpy as np
from spectramr_io.mrd_stream import MrdServer, acquisition


def header_xml(ny, nx, *, fov=(224.0, 224.0, 5.0), trajectory="cartesian", recon=None, center=None):
    ry, rx = recon or (ny, nx)
    center = ny // 2 if center is None else center
    space = lambda name, y, x: (  # noqa: E731
        f"<{name}><matrixSize><x>{x}</x><y>{y}</y><z>1</z></matrixSize><fieldOfView_mm>"
        f"<x>{fov[1]}</x><y>{fov[0]}</y><z>{fov[2]}</z></fieldOfView_mm></{name}>"
    )
    return (
        '<?xml version="1.0"?><ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD"><encoding>'
        f"{space('encodedSpace', ny, nx)}{space('reconSpace', ry, rx)}<encodingLimits>"
        f"<kspace_encoding_step_1><minimum>0</minimum><maximum>{ny - 1}</maximum>"
        f"<center>{center}</center></kspace_encoding_step_1></encodingLimits>"
        f"<trajectory>{trajectory}</trajectory></encoding></ismrmrdHeader>"
    )


def lines(kspace, **fields):
    """The acquisitions of a ``(coil, ky, kx)`` grid, one per line."""
    k = np.asarray(kspace)
    return [acquisition(k[:, j], kspace_encode_step_1=j, **fields) for j in range(k.shape[1])]


@contextmanager
def serving(handler, sessions=1, **kw):
    """A loopback server on a free port serving ``sessions`` sessions; yields (port, results)."""
    results = []
    with MrdServer(handler, port=0, **kw) as server:

        def run():
            for _ in range(sessions):
                results.append(server.serve_one())

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        yield server.address[1], results
        thread.join(20)
        assert not thread.is_alive()
