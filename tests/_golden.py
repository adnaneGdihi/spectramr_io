"""Golden files frozen from the retired Python readers: the oracle the Rust readers are held to.

One ``.npz`` per format under ``native/tests/goldens/`` holds, per case, the input files' bytes
(``in__<case>__<file>``) and the Python reader's output (``out__<variant>__<case>``), with the
library versions that produced it (``meta__versions``). Inputs are stored as bytes so a test
reads exactly the file the golden was frozen from, whatever the writers do later.
Regenerate with the ``make_*_golden.py`` scripts beside the goldens (they run the Python path).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

GOLDENS = Path(__file__).parent / "goldens"
SEP = "__"


def save(
    name: str,
    files: dict[str, dict[str, bytes]],
    outs: dict[str, dict[str, np.ndarray]],
    versions: str,
    extra: dict[str, np.ndarray] | None = None,
) -> Path:
    """``files[case][file] = bytes``; ``outs[variant][case] = array``."""
    arrays: dict[str, np.ndarray] = {"meta__versions": np.array(versions)}
    for case, members in files.items():
        for fname, raw in members.items():
            arrays[SEP.join(("in", case, fname))] = np.frombuffer(raw, np.uint8)
    for variant, cases in outs.items():
        for case, arr in cases.items():
            arrays[SEP.join(("out", variant, case))] = np.ascontiguousarray(arr)
    for key, arr in (extra or {}).items():
        arrays[SEP.join(("x", key))] = arr
    path = GOLDENS / f"{name}.npz"
    np.savez_compressed(path, **arrays)
    return path


class Golden:
    """A loaded golden: ``cases``, ``out(variant, case)``, ``materialize(case, dir)``."""

    def __init__(self, name: str):
        with np.load(GOLDENS / f"{name}.npz") as z:
            self._z = {k: z[k] for k in z.files}
        self.versions = str(self._z["meta__versions"])
        self._files: dict[str, dict[str, bytes]] = defaultdict(dict)
        self._outs: dict[tuple[str, str], np.ndarray] = {}
        for key, arr in self._z.items():
            kind, *rest = key.split(SEP)
            if kind == "in":
                self._files[rest[0]][rest[1]] = arr.tobytes()
            elif kind == "out":
                self._outs[(rest[0], rest[1])] = arr
        self.cases = sorted(self._files)

    def variants(self) -> list[str]:
        return sorted({v for v, _ in self._outs})

    def out_cases(self, variant: str) -> list[str]:
        return sorted(c for v, c in self._outs if v == variant)

    def out(self, variant: str, case: str) -> np.ndarray:
        return self._outs[(variant, case)]

    def extra(self, key: str) -> np.ndarray:
        return self._z[SEP.join(("x", key))]

    def materialize(self, case: str, directory: Path) -> Path:
        """The case's file, or a folder of its files when it has several."""
        members = self._files[case]
        if len(members) == 1 and "/" not in next(iter(members)):
            ((fname, raw),) = members.items()
            path = directory / fname
            path.write_bytes(raw)
            return path
        folder = directory / case
        folder.mkdir()
        for fname, raw in members.items():
            (folder / fname).write_bytes(raw)
        return folder


def same_bits(got: np.ndarray, want: np.ndarray) -> bool:
    """dtype, shape and bytes equal (NaN payloads and signed zeros included)."""
    got, want = np.ascontiguousarray(got), np.ascontiguousarray(want)
    return (
        got.dtype == want.dtype
        and got.shape == want.shape
        and got.view(np.uint8).tobytes() == want.view(np.uint8).tobytes()
    )
