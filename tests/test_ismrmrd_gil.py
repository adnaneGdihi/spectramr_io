"""An ISMRMRD read does not hold the GIL while it parses the XML header.

The header parse walks every element of the XML, so a header with many elements keeps the
interpreter busy for a while. The test measures the longest stretch of the call in which a
background thread gets no turn.
"""

import itertools
import sys
import threading
import time

import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
if not hasattr(native, "read_ismrmrd"):
    pytest.skip("spectramr_native predates read_ismrmrd", allow_module_level=True)

import ismrmrd_helpers as T  # noqa: E402

PARAMS = 60_000  # user parameters: enough header elements to make the parse outlast the floor


def _header(n):
    extra = "".join(
        f"<userParameterDouble><name>p{i}</name><value>{i}.5</value></userParameterDouble>"
        for i in range(n)
    )
    return T.XML.replace(
        "</ismrmrdHeader>", f"<userParameters>{extra}</userParameters></ismrmrdHeader>"
    )


@pytest.fixture(scope="module")
def big_header(tmp_path_factory):
    path = tmp_path_factory.mktemp("ismrmrd_gil") / "header.h5"
    return T.write(path, *T.acquisitions(), xml=_header(PARAMS))


def _longest_stall(call):
    """(duration, longest stretch inside the call with no tick from a background thread)."""
    ticks, stop = [], threading.Event()

    def tick():
        while not stop.is_set():
            ticks.append(time.perf_counter())

    worker = threading.Thread(target=tick)
    worker.start()
    time.sleep(0.02)
    t0 = time.perf_counter()
    call()
    t1 = time.perf_counter()
    stop.set()
    worker.join()
    marks = [t0, *(t for t in ticks if t0 <= t <= t1), t1]
    return t1 - t0, max(b - a for a, b in itertools.pairwise(marks))


def test_header_parse_releases_the_gil(big_header):
    def call():
        native.read_ismrmrd(str(big_header))

    call()  # warm-up
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-3)
    try:
        runs = [_longest_stall(call) for _ in range(3)]
    finally:
        sys.setswitchinterval(old)
    duration = min(d for d, _ in runs)
    stall = min(s for _, s in runs)
    assert duration >= 0.05, "the call is too short to tell a held GIL from a released one"
    assert stall < 0.5 * duration, (
        f"no turn for {stall * 1e3:.0f} ms of a {duration * 1e3:.0f} ms call"
    )
