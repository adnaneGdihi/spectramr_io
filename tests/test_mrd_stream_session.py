"""Scanner-twin raw data streams to a loopback server, which returns the image."""

import socket

import numpy as np
import pytest
import spectramr_io.mrd_stream as mrd
import torch
from _mrd_helpers import header_xml, lines, serving
from _twin_helpers import sequence, uniform_maps
from spectramr_io.scanner_twin import ScannerCondition, scan


def _rss(kspace):
    k = torch.fft.ifftshift(torch.as_tensor(np.asarray(kspace)), dim=(-2, -1))
    x = torch.fft.fftshift(torch.fft.ifft2(k, norm="ortho"), dim=(-2, -1))
    return x.abs().pow(2).sum(0).sqrt().numpy()


def _recon(config, header, data):
    for grid in mrd.cartesian_grids(header.xml, data):
        yield mrd.image_like(_rss(grid.kspace), grid, f"<config>{config.name}</config>")


def test_twin_acquisitions_stream_in_and_the_image_returns_bit_exact():
    maps = uniform_maps(16, 12, pd=0.0)
    maps.pd[9:20, 5:14] = 0.7
    got = scan(
        sequence(matrix=(16, 12), lines=list(range(16))),
        maps,
        ScannerCondition(3.0, n_coils=4, coil_seed=3),
        noise_seed=5,
    )
    k = got.kspace.numpy()
    acqs = lines(k, slice=2, measurement_uid=7, position=(1.0, 2.0, 3.0), read_dir=(0, 1, 0))
    with serving(_recon) as (port, results):
        out = list(mrd.stream(acqs, port=port, header=header_xml(16, 12), config="rss"))
    assert results == [True] and len(out) == 1
    image = out[0]
    np.testing.assert_array_equal(image.data[0, 0], _rss(k))
    assert image.attributes == "<config>rss</config>"
    head = image.head
    assert head["matrix_size"].tolist() == [12, 16, 1] and int(head["slice"]) == 2
    assert head["position"].tolist() == [1.0, 2.0, 3.0] and head["read_dir"].tolist() == [0, 1, 0]
    assert int(head["measurement_uid"]) == 7 and int(head["image_type"]) == 1


def test_replies_during_a_large_upload_do_not_deadlock():
    def echo(config, header, data):
        yield from data

    k = np.ones((8, 512, 2048), np.complex64)  # 64 MiB each way, over any socket buffer
    with serving(echo) as (port, results):
        n = sum(a.data.shape == (8, 2048) for a in mrd.stream(lines(k), port=port, header="<a/>"))
    assert n == 512 and results == [True]


def test_a_failing_handler_raises_on_the_client_without_its_paths(caplog):
    def fails_the_first_time(config, header, data):
        yield mrd.Text("ERROR   a log line of another server")
        if config.name == "bad":
            raise FileNotFoundError("/secret/site/weights.pt")

    got = []
    with serving(fails_the_first_time, sessions=2) as (port, results):
        with pytest.raises(mrd.RemoteError) as caught:
            got.extend(mrd.stream([], port=port, header="<a/>", config="bad"))
        good = list(mrd.stream([], port=port, header="<a/>"))
    assert results == [False, True]
    assert (
        [t.text for t in got] == [t.text for t in good] == ["ERROR   a log line of another server"]
    )
    report = str(caught.value)
    assert report.startswith("ERROR ") and report.endswith("FileNotFoundError")
    assert "secret" not in report and "/" not in report
    assert caught.value.session in caplog.text and "/secret/site/weights.pt" in caplog.text


def test_a_protocol_error_is_reported_with_its_text():
    with serving(lambda config, header, data: data) as (port, results):
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        with sock:
            sock.sendall(b"\x09\x00")
            report = mrd.Channel(sock).receive()
    assert results == [False] and "unknown MRD message identifier 9" in report.text


@pytest.mark.parametrize("host", ["0.0.0.0", "192.0.2.1", "::", ""])
def test_only_loopback_without_an_explicit_opt_in(host):
    with pytest.raises(ValueError):
        mrd.MrdServer(_recon, host=host, port=0)
    with pytest.raises(ValueError):
        next(mrd.stream([], host=host, port=9, header="<a/>"))


def test_allow_remote_binds_and_warns(caplog):
    with mrd.MrdServer(_recon, host="0.0.0.0", port=0, allow_remote=True):
        assert "NO authentication" in caplog.text


def test_bad_line_and_grid_refusals():
    k = np.ones((2, 4, 8), np.complex64)
    xml = header_xml(4, 8)
    with pytest.raises(ValueError, match="given twice"):
        mrd.cartesian_grids(xml, lines(k) + lines(k))
    with pytest.raises(ValueError, match="leave"):
        mrd.cartesian_grids(xml, [mrd.acquisition(k[:, 0], kspace_encode_step_1=4)])
    with pytest.raises(ValueError, match="leave"):
        mrd.cartesian_grids(xml, [mrd.acquisition(np.ones((1, 9), "c8"))])
    with pytest.raises(ValueError, match="reversed"):
        mrd.cartesian_grids(xml, [mrd.acquisition(k[:, 0], flags=1 << 21)])
    with pytest.raises(ValueError, match="channels"):
        mrd.cartesian_grids(xml, [lines(k)[0], mrd.acquisition(k[:1, 1], kspace_encode_step_1=1)])
    with pytest.raises(ValueError, match="exceed"):
        mrd.cartesian_grids(header_xml(60000, 60000), lines(k))


def test_partial_echo_discards_noise_and_counters():
    k = (np.arange(32).reshape(1, 4, 8) + 1j).astype(np.complex64)
    partial = mrd.acquisition(
        np.concatenate([[[9, 9]], k[:, 1, 2:], [[9]]], axis=1),
        kspace_encode_step_1=1, discard_pre=2, discard_post=1, center_sample=4,
    )  # fmt: skip
    noise = mrd.acquisition(np.ones((1, 99), "c8"), flags=1 << 18)
    other = mrd.acquisition(k[:, 1], kspace_encode_step_1=1, repetition=1)
    first, second = mrd.cartesian_grids(header_xml(4, 8), [noise, other, partial])
    np.testing.assert_array_equal(first.kspace[0, 1, 2:], k[0, 1, 2:])
    assert not first.kspace[0, 1, :2].any() and first.sampled.sum() == 6
    np.testing.assert_array_equal(second.kspace[0, 1], k[0, 1])
    assert second.counters == (0, 0, 0, 1, 0, 0)


def test_cropping_oversampling_and_other_messages():
    k = np.ones((1, 4, 8), np.complex64)
    xml = header_xml(4, 8, recon=(4, 4))
    (grid,) = mrd.cartesian_grids(xml, [mrd.Text("x"), *lines(k)])
    image = np.arange(32).reshape(4, 8).astype("f4")
    np.testing.assert_array_equal(mrd.crop_to_recon(image, grid), image[:, 2:6])
    with pytest.raises(ValueError, match="recon matrix"):
        mrd.image_like(image, grid)
    with pytest.raises(ValueError, match="Image"):
        mrd.cartesian_grids(xml, [mrd.image(image)])
    with pytest.raises(ValueError, match="no sample"):
        mrd.cartesian_grids(xml, [mrd.acquisition(k[:, 0], discard_post=10)])
