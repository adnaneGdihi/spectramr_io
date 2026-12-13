"""`read_twix_header` vs the owner's `dataclasses.asdict(parse_twix_header(path))`.

Synthetic files use the owner's own builders (copied from its `test_twix.py`) plus a text fuzz;
real scanner files are compared when present. A header-only read must not depend on the file size.
"""

# ruff: noqa: E501 -- the protocol-text tables are one case per line
import dataclasses
import glob
import math
import os
import random
import struct
import time

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
twix = pytest.importorskip("spectramr.data.twix", reason="the owner: PYTHONPATH=<spectraMR>/src")

ACQEND = 1
REAL = (
    "/project/johnsson/agdihi/gan_mri/databases/external/zenodo_17804539/raw/"
    "meas_MID000*_FID3298*.dat"
)


def ascconv(
    *,
    field=2.89362,
    seq=r"%SiemensSeq%\trufi",
    base=128,
    pe=128,
    contrasts=1,
    tr_us=5000,
    te_us=(2500,),
    flip=40.0,
    coils=4,
):
    lines = [
        f'<ParamLong."iMaxNoOfRxChannels">  {{ {coils}  }}',
        "### ASCCONV BEGIN object=MrProtDataImpl@MrProtocolData version=41340007 ###",
        f"sProtConsistencyInfo.flNominalB0\t = \t{field}",
        f'tSequenceFileName\t = \t"{seq}"',
        f"sKSpace.lBaseResolution\t = \t{base}",
        f"sKSpace.lPhaseEncodingLines\t = \t{pe}",
        f"lContrasts\t = \t{contrasts}",
        f"alTR[0]\t = \t{tr_us}",
    ]
    lines += [f"alTE[{i}]\t = \t{te}" for i, te in enumerate(te_us)]
    lines += [f"adFlipAngleDegree[0]\t = \t{flip}", "### ASCCONV END ###"]
    return "\n".join(lines) + "\n"


def scan_header(n_samp, n_chan, *, eval0=0, lin=0):
    buf = bytearray(192)
    struct.pack_into("<I", buf, 0, 192 + n_chan * (32 + n_samp * 8))
    struct.pack_into("<I", buf, 40, eval0)
    struct.pack_into("<H", buf, 48, n_samp)
    struct.pack_into("<H", buf, 50, n_chan)
    struct.pack_into("<H", buf, 52, lin)
    return bytes(buf)


def scan_block(n_chan, n_samp):
    return scan_header(n_samp, n_chan) + b"".join(
        bytes(32) + np.zeros(n_samp, np.complex64).tobytes() for _ in range(n_chan)
    )


def build_vd(path, measurements, ids=(0, None)):
    """`measurements`: [{"protocol": str, "acqs": [(n_chan, n_samp)], "tail": bytes}]."""
    cursor = 8 + 152 * len(measurements)
    offsets, bodies = [], []
    for m in measurements:
        ptext = m["protocol"].encode("latin-1")
        scans = b"".join(scan_block(*a) for a in m.get("acqs", []))
        scans += scan_header(16, 1, eval0=ACQEND) + m.get("tail", b"")
        body = struct.pack("<I", 4 + len(ptext)) + ptext + scans
        offsets.append(cursor)
        bodies.append(body)
        cursor += len(body)
    head = struct.pack("<II", ids[0], len(measurements) if ids[1] is None else ids[1])
    table = b"".join(
        struct.pack("<IIQQ64s64s", i + 1, 1, off, len(b), b"pat", b"prot")
        for i, (off, b) in enumerate(zip(offsets, bodies, strict=True))
    )
    path.write_bytes(head + table + b"".join(bodies))


def build_vb(path, protocol):
    ptext = protocol.encode("latin-1")
    path.write_bytes(struct.pack("<I", 4 + len(ptext)) + ptext)


def norm(x):
    """nan-safe, type-exact form of an outcome."""
    if isinstance(x, float):
        return ("float", "nan" if math.isnan(x) else repr(x))
    if isinstance(x, list):
        return ["list", [norm(v) for v in x]]
    if isinstance(x, dict):
        return {k: norm(v) for k, v in x.items()}
    return (type(x).__name__, x)


def python_outcome(path):
    try:
        return ("ok", norm(dataclasses.asdict(twix.parse_twix_header(path))))
    except ValueError:
        return ("err", None)


def native_outcome(path):
    try:
        return ("ok", norm(native.read_twix_header(str(path))))
    except ValueError as e:
        assert str(path) in str(e)
        return ("err", None)


def same(path):
    got, want = native_outcome(path), python_outcome(path)
    assert got == want
    return got


def test_vd_fields_and_types(tmp_path):
    p = tmp_path / "a.dat"
    build_vd(p, [{"protocol": ascconv(pe=120), "acqs": [(4, 64)]}])
    kind, got = same(p)
    assert kind == "ok"
    h = native.read_twix_header(str(p))
    assert list(h) == [f.name for f in dataclasses.fields(twix.TwixHeader)]
    assert h["version"] == "vd" and h["matrix"] == [128, 120] and h["n_coils"] == 4
    assert h["sequence"] == "trufi" and h["vendor"] == "Siemens" and h["n_measurements"] == 1
    assert isinstance(h["te_ms"], list) and isinstance(h["n_contrasts"], int)


def test_vd_reads_the_last_measurement(tmp_path):
    p = tmp_path / "m.dat"
    build_vd(
        p,
        [
            {"protocol": ascconv(field=0.5, seq=r"%AdjSeq%\noise"), "acqs": [(2, 8)]},
            {
                "protocol": ascconv(field=1.5, seq="A/B/Third", te_us=(1000, 2000, 3000)),
                "acqs": [(3, 16)],
            },
            {"protocol": ascconv(field=2.89362, seq=r"%SiemensSeq%\TruFi"), "acqs": [(4, 16)]},
        ],
    )
    assert same(p)[0] == "ok"
    assert native.read_twix_header(str(p))["n_measurements"] == 3


def test_vb(tmp_path):
    p = tmp_path / "b.dat"
    build_vb(p, ascconv(field=1.494, base=256))
    assert same(p)[0] == "ok"
    assert native.read_twix_header(str(p))["version"] == "vb"
    assert native.detect_twix_version(str(p)) == ("vb", 1)


def test_used_channels_fallbacks(tmp_path):
    p = tmp_path / "f.dat"
    for name, ms in {
        "acqend_first": [{"protocol": ascconv(coils=7), "acqs": []}],
        "zero_channels": [{"protocol": ascconv(coils=9), "acqs": [(0, 8)]}],
        "no_token": [{"protocol": ascconv().split("\n", 1)[1], "acqs": []}],
        "token_variants": [
            {"protocol": '<ParamLong."iMaxNoOfRxChannels">\x1f> {\x85 12x' + ascconv(), "acqs": []}
        ],
        "token_after": [
            {"protocol": ascconv() + '<ParamLong."iMaxNoOfRxChannels"> { 33 }', "acqs": []}
        ],
        "token_garbled": [{"protocol": 'iMaxNoOfRxChannels"> { x}\n' + ascconv(), "acqs": []}],
    }.items():
        build_vd(p, ms)
        assert same(p)[0] == "ok", name
    build_vd(p, [{"protocol": ascconv(coils=7), "acqs": []}])
    assert native.read_twix_header(str(p))["n_coils"] == 7
    build_vd(p, [{"protocol": ascconv().split("\n", 1)[1], "acqs": []}])
    assert native.read_twix_header(str(p))["n_coils"] is None


@pytest.mark.parametrize("n", [0, 1, 7])
def test_short_file_raises(tmp_path, n):
    p = tmp_path / "s.dat"
    p.write_bytes(bytes(range(n)))
    assert same(p) == ("err", None)
    with pytest.raises(ValueError, match="s.dat"):
        native.read_twix_header(str(p))


def test_no_ascconv_raises(tmp_path):
    p = tmp_path / "j.dat"
    p.write_bytes(b"not a twix file, just some random bytes without a protocol")
    assert same(p) == ("err", None)
    build_vd(p, [{"protocol": "no protocol block in here", "acqs": []}])
    assert same(p) == ("err", None)
    build_vb(p, "x" * 100)
    assert same(p) == ("err", None)


def test_ascconv_word_without_begin_gives_all_none(tmp_path):
    p = tmp_path / "w.dat"
    build_vb(p, "ASCCONV only mentioned, sKSpace.lBaseResolution = 5")
    kind, _ = same(p)
    assert kind == "ok"
    h = native.read_twix_header(str(p))
    assert h["matrix"] is None and h["te_ms"] is None and h["sequence"] is None


def test_empty_and_overrunning_tables_raise(tmp_path):
    p = tmp_path / "t.dat"
    for blob in [
        struct.pack("<II", 0, 1),
        struct.pack("<II", 0, 3) + bytes(100),
        struct.pack("<II", 9999, 64) + bytes(151),
    ]:
        p.write_bytes(blob)
        assert same(p) == ("err", None)
    # a table that lists more entries than the file holds: only the whole entries count
    build_vd(p, [{"protocol": ascconv(), "acqs": []}], ids=(0, 5))
    assert same(p)[0] in {"ok", "err"}
    build_vd(p, [{"protocol": ascconv(), "acqs": []}])
    raw = bytearray(p.read_bytes())
    raw[16:24] = struct.pack("<Q", 10**12)  # offset past the end of the file
    p.write_bytes(bytes(raw))
    assert same(p) == ("err", None)


def test_truncated_header_section(tmp_path):
    p = tmp_path / "h.dat"
    build_vd(p, [{"protocol": ascconv(), "acqs": [(2, 8)]}])
    full = p.read_bytes()
    for cut in [8, 100, 160, 162, 200, len(full) // 2, len(full) - 200, len(full) - 1]:
        p.write_bytes(full[:cut])
        same(p)
    build_vb(p, ascconv())
    full = p.read_bytes()
    for cut in [0, 3, 4, 5, 60, len(full) - 1]:
        p.write_bytes(full[:cut])
        same(p)


VALUES = [
    "1",
    "-3",
    "+4",
    " 5 ",
    "1_000",
    "1__0",
    "_1",
    "1_",
    "0x10",
    "1e3",
    "nan",
    "-inf",
    "Infinity",
    ".5",
    "5.",
    "",
    '"7"',
    '""7""',
    "1,5",
    "1e",
    "e5",
    "9" * 18,
    "0.1_5",
    "1_0.5",
    "\u00a07",
    "7\x1c",
]


def test_value_grammar_matches_python(tmp_path):
    p = tmp_path / "v.dat"
    for v in VALUES:
        text = "\n".join(
            [
                "### ASCCONV BEGIN ###",
                f"sProtConsistencyInfo.flNominalB0 = {v}",
                f"sKSpace.lBaseResolution = {v}",
                f"sKSpace.lPhaseEncodingLines = {v}",
                f"lContrasts = {v}",
                f"alTE[0] = {v}",
                f"alTE[2] = {v}",
                f"adFlipAngleDegree[0] = {v}",
                "### ASCCONV END ###",
            ]
        )
        build_vb(p, text)
        assert same(p)[0] == "ok", repr(v)


def test_line_and_key_grammar_matches_python(tmp_path):
    p = tmp_path / "g.dat"
    texts = [
        "### ASCCONV BEGIN ###\r\nalTE[1] = 2000\r\nalTE[0] = 1000\r\n### ASCCONV END ###",
        "### ASCCONV BEGIN ###\ralTE[0] = 1\x0balTE[1] = 2\x0calTE[2] = 3\x1calTE[3] = 4\x85alTE[4] = 5\n### ASCCONV END ###",
        "### ASCCONV BEGIN ### x ### y ###\nalTE[0] = 1\n### ASCCONV END ###\nalTE[1] = 9",
        "### ASCCONV BEGIN x\n### ASCCONV BEGIN ###\nalTE[0] = 4\n### ASCCONV END ###\n### ASCCONV BEGIN ###\nalTE[0] = 7",
        "### ASCCONV BEGIN ###\nalTE[0] = 1\nalTE[0] = 2\nalTE[00] = 3\nalTE[10] = 4\nalTE[9] = 5\nalTE[x] = 6\nalTE[] = 7\nxalTE[1] = 8\nalTE [3] = 9\n alTE[4] = 10\nal TE[5] = 11\nalTE[6]x = 12",
        '### ASCCONV BEGIN ###\nalTE[0] = 1 = 2\n = 5\nalTR[0]=1000\nalTR[1] \t= 2e3\nalTR[1]\t=\t3e3\ntSequenceFileName = "\\\\a\\\\B\\\\"\n',
        '### ASCCONV BEGIN ###\ntSequenceFileName = ""\nalTE[0] = 1',
        "### ASCCONV BEGIN ###\ntSequenceFileName = /x/Y.Z/\nalTE[0] = 1",
        '### ASCCONV BEGIN ###\ntSequenceFileName = "%CustomerSeq%\\\\ÄBé"\nalTE[0] = 1',
        "### ASCCONV BEGIN ###\nsKSpace.lBaseResolution = 64\nsKSpace.lBaseResolution = abc\nsKSpace.lPhaseEncodingLines = 3",
        "### ASCCONV BEGIN ###\n### ASCCONV END ###\nalTE[0] = 1",
    ]
    for t in texts:
        build_vb(p, t)
        assert same(p)[0] == "ok", repr(t)
        build_vd(p, [{"protocol": t, "acqs": [(3, 4)]}])
        assert same(p)[0] == "ok", repr(t)


def test_fuzzed_protocol_text_matches_python(tmp_path):
    rng = random.Random(1234)
    base = ascconv(te_us=(1000, 2000))
    alphabet = [
        "#",
        "=",
        "\n",
        "\r",
        "[",
        "]",
        '"',
        " ",
        "\t",
        "_",
        ".",
        "0",
        "9",
        "e",
        "-",
        "ASCCONV",
        "BEGIN",
        "END",
        "###",
        "alTE",
        "alTR",
        "{",
        ">",
        'iMaxNoOfRxChannels"',
        "\x85",
        "\x1c",
        "é",
        " ",
        "\x00",
    ]
    p = tmp_path / "z.dat"
    for i in range(400):
        t = list(base)
        for _ in range(rng.randrange(1, 6)):
            pos = rng.randrange(len(t))
            op = rng.randrange(3)
            if op == 0:
                t.insert(pos, rng.choice(alphabet))
            elif op == 1 and len(t) > 10:
                del t[pos : pos + rng.randrange(1, 12)]
            else:
                t[pos] = rng.choice(alphabet)
        text = "".join(t)
        if i % 2:
            build_vb(p, text)
        else:
            build_vd(p, [{"protocol": text, "acqs": [(3, 4)] if i % 4 == 0 else []}])
        same(p)


def test_sequence_and_detect_agree_with_the_owner(tmp_path):
    p = tmp_path / "d.dat"
    for ids in [(0, None), (9999, None), (10000, None), (0, 64), (0, 65), (0, 0)]:
        build_vd(p, [{"protocol": ascconv(), "acqs": []}], ids=ids)
        with open(p, "rb") as fh:
            assert native.detect_twix_version(str(p)) == twix.detect_twix_version(fh)
        same(p)


def test_synthetic_reader_files(tmp_path):
    import _twix_synth as synth
    from _twix_synth import Line, imaging

    for vd in (True, False):
        p = tmp_path / f"r{vd}.dat"
        lines = [imaging(4, 16, seed=s) for s in range(3)] + [Line(flags=("acqend",))]
        synth.write_twix(p, [lines, lines] if vd else [lines], vd=vd)
        same(p)


def real_files():
    return sorted(glob.glob(REAL))


def buffers(*named):
    """A header section's table of named buffers, as a latin-1 string (`count`, `name\\0 len text`)."""
    out = struct.pack("<I", len(named))
    for name, text in named:
        raw = text.encode("latin-1")
        out += name.encode() + b"\0" + struct.pack("<I", len(raw)) + raw
    return out.decode("latin-1")


# A real VB header section is far over 10000 bytes; a smaller one reads as VD (detect's rule).
VB_PAD = ("Pad", " " * 10000)
OTHER = "### ASCCONV BEGIN object=MrCardioViewLabelSuffixListImpl@MrProtocolData ###\nx = 1\n### ASCCONV END ###\n"
PROTOCOL_FIELDS = [
    "field_strength_t",
    "sequence",
    "matrix",
    "n_contrasts",
    "te_ms",
    "tr_ms",
    "flip_deg",
]


@pytest.mark.parametrize("vd", [True, False])
def test_measyaps_buffer_is_read_where_the_owner_reads_the_first_block(tmp_path, vd):
    """Pinned difference: on a file of named buffers the first ASCCONV block is not MeasYaps'."""
    p = tmp_path / "named.dat"
    pad = () if vd else (VB_PAD,)
    text = buffers(
        *pad,
        ("Config", "no block here"),
        ("Meas", OTHER),
        ("MeasYaps", ascconv(te_us=(1500, 2500))),
    )
    if vd:
        build_vd(p, [{"protocol": text, "acqs": [(4, 8)]}])
    else:
        build_vb(p, text)
    got, want = native.read_twix_header(str(p)), dataclasses.asdict(twix.parse_twix_header(p))
    assert all(want[k] is None for k in PROTOCOL_FIELDS)
    assert got["field_strength_t"] == pytest.approx(2.89362) and got["sequence"] == "trufi"
    assert got["matrix"] == [128, 128] and got["te_ms"] == pytest.approx([1.5, 2.5])
    for k in set(got) - set(PROTOCOL_FIELDS):
        assert norm(got[k]) == norm(want[k]), k


def test_named_buffers_without_a_usable_measyaps_parse_whole(tmp_path):
    p = tmp_path / "fallback.dat"
    for text in [
        buffers(VB_PAD, ("Meas", ascconv()), ("Phoenix", OTHER)),
        buffers(VB_PAD, ("MeasYaps", "no block"), ("Meas", ascconv())),
        buffers(VB_PAD, ("MeasYaps", ascconv())) + "trailing junk",
        buffers(VB_PAD, ("MeasYaps", ascconv()))[:-5],
    ]:
        build_vb(p, text)
        assert same(p)[0] == "ok"


@pytest.mark.skipif(not real_files(), reason="no real TWIX files present")
@pytest.mark.parametrize("path", real_files())
def test_real_files(path):
    t0 = time.perf_counter()
    h = native.read_twix_header(path)
    dt_native = time.perf_counter() - t0
    t0 = time.perf_counter()
    want = dataclasses.asdict(twix.parse_twix_header(path))
    dt_python = time.perf_counter() - t0
    # Pinned difference: the owner's first ASCCONV block is the Meas buffer's, with none of the keys.
    assert all(want[k] is None for k in PROTOCOL_FIELDS)
    assert all(h[k] is not None for k in PROTOCOL_FIELDS)
    for k in set(h) - set(PROTOCOL_FIELDS):
        assert norm(h[k]) == norm(want[k]), k
    assert 0.4 < h["field_strength_t"] < 8 and 0 < h["flip_deg"][0] <= 180
    assert 0 < h["te_ms"][0] < h["tr_ms"][0] < 60_000 and h["matrix"][0] > 0
    assert dt_native < 1.0, dt_native
    name = os.path.basename(path)
    line = (
        f"{name}\t{os.path.getsize(path)}\tnative_s={dt_native:.6f}\tpython_s={dt_python:.6f}\t{h}"
    )
    print(line)
    if os.environ.get("TWIX_TIMING_OUT"):
        with open(os.environ["TWIX_TIMING_OUT"], "a") as fh:
            fh.write(line + "\n")
