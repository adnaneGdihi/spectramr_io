"""No module picks a device or fetches a CUDA stream outside the dispatch layer.

``dispatch.py`` owns the device switch and the stream fetch; ``gpu.py`` and ``gpu_stage.py`` are
the CUDA backend. Any other ``python/spectramr_io/**/*.py`` that reads a ``.type`` (``device.type``,
``torch.device(d).type``) or fetches a stream is listed in ``device_switch_allowlist.txt`` with
a reason, and the list only shrinks: an entry whose module no longer matches fails the scan.
"""

from __future__ import annotations

import io
import re
import tokenize
from pathlib import Path

import spectramr_io

PKG = Path(spectramr_io.__file__).parent
ALLOWLIST = Path(__file__).parent / "device_switch_allowlist.txt"
OWNERS = {"dispatch.py", "gpu.py", "gpu_stage.py"}
PATTERNS = (
    re.compile(r"\.\s*type\b(?!\s*\()"),  # any read of a device's .type, however it is bound
    re.compile(r"\bcurrent_stream\b|\b_cuda_getCurrentRawStream\b"),
)


def _code(path: Path) -> str:
    """The module's tokens without comments and strings, so prose never matches."""
    src = path.read_text()
    skip = (tokenize.COMMENT, tokenize.STRING, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
            tokenize.DEDENT, tokenize.ENCODING)  # fmt: skip
    toks = tokenize.generate_tokens(io.StringIO(src).readline)
    return " ".join(t.string for t in toks if t.type not in skip)


def switches(root: Path) -> set[str]:
    """Names of the modules under ``root`` that hold a device switch or a stream fetch."""
    return {
        p.relative_to(root).as_posix()
        for p in root.rglob("*.py")
        if p.name not in OWNERS and any(r.search(_code(p)) for r in PATTERNS)
    }


def read_allowlist(path: Path = ALLOWLIST) -> dict[str, str]:
    rows = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    out = {}
    for ln in rows:
        name, _, why = ln.partition(":")
        out[name.strip()] = why.strip()
    return out


def problems(root: Path, allow: dict[str, str]) -> list[str]:
    found = switches(root)
    bad = [f"{m}: device switch or stream fetch outside dispatch; use dispatch.op" for m in
           sorted(found - allow.keys())]  # fmt: skip
    bad += [f"{m}: allowlisted but no longer has a switch; delete the entry" for m in
            sorted(allow.keys() - found)]  # fmt: skip
    bad += [f"{m}: allowlist entry without a reason" for m, why in allow.items() if not why]
    return bad


def test_no_device_switch_outside_the_dispatch_layer():
    assert problems(PKG, read_allowlist()) == []


def test_the_scan_reads_this_package():
    assert {"transfer.py", "masks/__init__.py"} <= switches(PKG)
    assert not switches(PKG) & {"reorient.py", "noise_fit.py", "nex.py"}
    assert not switches(PKG) & {"csm.py", "csm_calibrated.py", "window.py", "coil_entries.py"}


def test_a_switch_re_added_to_csm_turns_the_scan_red(tmp_path):
    for name in ("csm.py", "csm_calibrated.py", "window.py"):
        src = (PKG / name).read_text()
        (tmp_path / name).write_text(src + "\n\ndef _planted(k):\n    return k.device.type\n")
    got = problems(tmp_path, {})
    assert {g.split(":")[0] for g in got} == {"csm.py", "csm_calibrated.py", "window.py"}
    (tmp_path / "csm.py").write_text(
        (PKG / "csm.py").read_text() + "\nimport torch\nS = torch.cuda.current_stream\n"
    )
    assert any(p.startswith("csm.py") for p in problems(tmp_path, {}))


def test_a_planted_switch_turns_the_scan_red(tmp_path):
    for src in (
        "def f(x):\n    return x.device.type == 'cuda'\n",
        "def f(x):\n    return x.device.type\n",
        "def f(k):\n    return k.type in ('a', 'b')\n",
        "import torch\ndef f(d):\n    return torch.cuda.current_stream(d)\n",
        "def f(d):\n    return torch._C._cuda_getCurrentRawStream(d)\n",
    ):
        (tmp_path / "planted.py").write_text(src)
        assert any(p.startswith("planted.py") for p in problems(tmp_path, {})), src


def test_prose_and_the_owners_do_not_trip_the_scan(tmp_path):
    (tmp_path / "quiet.py").write_text('"""x.device.type == cuda"""\n# current_stream\nx = 1\n')
    (tmp_path / "dispatch.py").write_text("def f(x):\n    return x.device.type == 'cuda'\n")
    assert problems(tmp_path, {}) == []


def test_a_stale_allowlist_entry_turns_the_scan_red(tmp_path):
    (tmp_path / "clean.py").write_text("x = 1\n")
    assert problems(tmp_path, {"clean.py": "why"}) == [
        "clean.py: allowlisted but no longer has a switch; delete the entry"
    ]
    assert problems(tmp_path, {"gone.py": "why"}) != []
    (tmp_path / "bare.py").write_text("def f(x):\n    return x.device.type\n")
    assert any("without a reason" in p for p in problems(tmp_path, {"bare.py": ""}))
