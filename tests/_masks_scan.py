"""The detector behind ``test_masks_builders_outside.py``: which functions outside ``masks/`` decide
which k-space bins are sampled, read from the Rust source with no build.

A function of a non-test file outside ``src/masks/`` is a mask builder when either rule holds
(comments, string literals and ``#[cfg(test)] mod`` items are removed first; a function is the text
from ``fn`` to its matching brace):

* B1, inline store: it holds a mask-like buffer -- a local ``let mut X = vec![0..; ..]``,
  ``vec![false; ..]`` or the fallible ``alloc::try_vec(n, 0.. | false, ..)``, or a parameter ``X: &mut [..]`` / ``&mut Vec<..>`` -- and stores a sampled
  literal (``1``, ``1u8``, ``1.0``, ``1.0f32``, ``true``) into it by ``X[..] = one``,
  ``X[..].fill(one)``, ``X.fill(one)`` or through an alias ``*a = one``. Mask-like names:
  ``mask m keep rows lines band covered cover sampled allowed``.
* B2, named producer: its name has the token ``mask``, ``lines``, ``band``, ``cover``, ``spoke``
  or ``poisson`` and it returns an owned buffer (``Vec<``), a ``Built``, or a ``Range<``.

Bindings (``py/``) return ``PyResult`` and pass ``&mut`` buffers through, so neither rule sees them;
they are the M3 deletions and are not part of this list.
"""

from __future__ import annotations

import re
from pathlib import Path

MASKISH = r"(?:mask|m|keep|rows|lines|band|covered|cover|sampled|allowed)"
ONE = r"(?:1u8|1\.0f32|1\.0|1f32|1|true)"
TOKEN = re.compile(r"(?:^|_)(?:mask|lines|band|cover|spoke|poisson)(?:_|$)")
FN = re.compile(r"\bfn\s+(\w+)")
RETURNS_BUFFER = re.compile(r"->\s*[^{;]*(?:Vec<|\bBuilt\b|Range<)")
SKIP_FILE = re.compile(r"(?:^|/)(?:tests?[^/]*|[^/]*_tests?)\.rs$")


def clean(text: str) -> str:
    """``text`` without comments, string literals and ``#[cfg(test)] mod`` items."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
    while m := re.search(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*(?:pub\s+)?mod\s+\w+\s*", text):
        end = m.end()
        if text[end] == "{":
            end = _close(text, end) + 1
        else:
            end = text.index(";", end) + 1
        text = text[: m.start()] + text[end:]
    return text


def _close(text: str, open_at: int) -> int:
    depth = 0
    for j in range(open_at, len(text)):
        depth += (text[j] == "{") - (text[j] == "}")
        if depth == 0:
            return j
    return len(text) - 1


def functions(text: str):
    """``(name, signature, body)`` of every function with a body."""
    for m in FN.finditer(text):
        brace, semi = text.find("{", m.end()), text.find(";", m.end())
        if brace < 0 or 0 <= semi < brace:
            continue
        yield m.group(1), text[m.start() : brace], text[brace : _close(text, brace) + 1]


def stores_into_buffer(sig: str, body: str) -> bool:
    """Rule B1."""
    held = re.findall(
        rf"let\s+mut\s+({MASKISH})\s*(?::[^=]+)?=\s*"
        rf"(?:vec!\[\s*(?:0\w*|false)\s*;|(?:alloc::)?try_vec\([^,]+,\s*(?:0\w*|false)\s*,)",
        body,
    )
    held += re.findall(rf"\b({MASKISH})\s*:\s*&mut\s+(?:\[|Vec<)", sig)
    for x in set(held):
        store = rf"\b{x}\s*(?:\[[^\]]*\]\s*)+=\s*{ONE}\b(?!\.)|\b{x}(?:\s*\[[^\]]*\])?\.fill\(\s*{ONE}\s*\)"
        if re.search(store, body) or re.search(rf"\*\w+\s*=\s*{ONE}\b(?!\.)", body):
            return True
    return False


def names_a_producer(name: str, sig: str) -> bool:
    """Rule B2."""
    return bool(TOKEN.search(name) and RETURNS_BUFFER.search(sig))


def scan(src: Path) -> dict[str, str]:
    """``{"path::fn": rule}`` for every builder under ``src`` outside ``masks/``."""
    found: dict[str, str] = {}
    for path in sorted(src.rglob("*.rs")):
        rel = path.relative_to(src).as_posix()
        if rel.startswith("masks/") or SKIP_FILE.search(rel):
            continue
        for name, sig, body in functions(clean(path.read_text())):
            rules = [
                r
                for r, hit in (
                    ("B1", stores_into_buffer(sig, body)),
                    ("B2", names_a_producer(name, sig)),
                )
                if hit
            ]
            if rules:
                found[f"{rel}::{name}"] = "+".join(rules)
    return found
