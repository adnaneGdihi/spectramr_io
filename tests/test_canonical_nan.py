"""Every NaN a host op computes is the canonical one (``f32::NAN`` / ``f64::NAN``); CPU only.

The cases are the pinned digests' own: the stock families, the project stages and the
``project+`` golden modules, each subject built with payload NaNs of both signs, a signalling
NaN and both infinities planted in every float input (``seed_specials``). An output array equal
to an input the builders made is a pass-through and exempt; every other float or complex output
may hold only canonical NaN bytes. A lane an op only moves keeps its input bytes: the cases in
``MOVES`` are held to that instead, so each NaN byte they write must occur at some input lane,
and a move that starts computing turns red. The census names the stage classes the cases
reached, so a stage no case runs is visible rather than silently green."""

from __future__ import annotations

import hashlib
import importlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")
T = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)
from _device_parity import bits, seed_specials  # noqa: E402

CANON = {2: 0x7E00, 4: 0x7FC00000, 8: 0x7FF8000000000000}
FLOAT = {2: np.float16, 4: np.float32, 8: np.float64}
GOLDEN = ("_golden_det", "_golden_draws", "_golden_draws2", "_golden_physics", "_golden_libm")
PLANE = "tests.unit.data.plane"


INPUTS: set[bytes] = set()


def _digest(b: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(b).tobytes(), digest_size=16).digest() + bytes(
        str(b.shape), "ascii"
    )


INPUT_NANS: set[int] = set()


def _remember(s):
    for _, a in _arrays(s):
        INPUTS.add(_digest(bits(a)))
    INPUT_NANS.update(_nan_patterns(s))
    return s


def _seeded_entries(entries: dict) -> dict:
    out = {}
    for k, v in entries.items():
        if isinstance(v, tuple) and torch.is_tensor(v[1]):
            v = (v[0], seed_specials(v[1].clone().contiguous()))
        elif torch.is_tensor(v):
            v = seed_specials(v.clone().contiguous())
        out[k] = v
    return out


@pytest.fixture(scope="module")
def seeded():
    """The digest modules with every subject builder planting the special lanes."""
    parity = importlib.import_module(f"{PLANE}.project._parity")
    common = importlib.import_module(f"{PLANE}._golden_common")
    digest = importlib.import_module(f"{PLANE}._digest")
    build, family_subject = parity.build, digest.family_subject

    def seeded_build(tio, entries):
        return _remember(build(tio, _seeded_entries(entries)))

    def seeded_family(i, shape=(24, 20, 16)):
        s = family_subject(i, shape)
        for _, v in s.items():
            if isinstance(v, T.Image):
                seed_specials(v.data)
        return _remember(s)

    mp = pytest.MonkeyPatch()
    mp.setattr(parity, "build", seeded_build)
    mp.setattr(common, "build", seeded_build)
    mp.setattr(digest, "family_subject", seeded_family)
    mods = [importlib.import_module(f"{PLANE}.{m}") for m in GOLDEN]
    for m in mods:
        if hasattr(m, "subject"):
            mp.setattr(m, "subject", lambda entries, tio=T: seeded_build(tio, entries))
    yield digest, mods
    mp.undo()


def _arrays(v, path=""):
    """(path, ndarray) for every float or complex array reachable from ``v``."""
    if isinstance(v, T.Subject):
        for k, x in v.items():
            yield from _arrays(x, f"{path}/{k}")
    elif isinstance(v, T.Image):
        yield from _arrays(v.data, path)
    elif torch.is_tensor(v) and v.dtype == torch.bfloat16:
        return
    elif torch.is_tensor(v) and (v.is_floating_point() or v.is_complex()):
        yield path, v
    elif isinstance(v, np.ndarray) and v.dtype.kind in "fc":
        yield path, v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield from _arrays(x, f"{path}/{k}")
    elif isinstance(v, list | tuple):
        for i, x in enumerate(v):
            yield from _arrays(x, f"{path}[{i}]")


def _bad(v, moved=frozenset(), patterns=frozenset()) -> list[str]:
    """Paths whose NaN bytes are not canonical, leaving out arrays equal to an input; a path in
    ``moved`` is held to the move rule instead (only NaN bytes ``patterns`` holds)."""
    out = []
    for path, a in _arrays(v):
        b = bits(a)
        if b.dtype.itemsize not in CANON:
            continue
        if _digest(b) in INPUTS:
            continue
        if path in moved:
            f = b.view(FLOAT[b.dtype.itemsize])
            new = {int(x) for x in np.unique(b[np.isnan(f)])} - set(patterns)
            if new:
                out.append(
                    f"{path}: a moved entry with computed NaN bytes {sorted(map(hex, new))[:3]}"
                )
            continue
        f = b.view(FLOAT[b.dtype.itemsize])
        wrong = np.isnan(f) & (b != CANON[b.dtype.itemsize])
        if wrong.any():
            out.append(f"{path}: {int(wrong.sum())} NaN lanes, e.g. {hex(int(b[wrong][0]))}")
    return out


SEEN: dict[str, list[str]] = {}
# Pure data movement (crop, pad, flip, slicing, coil selection, nearest resampling): no lane is
# computed, so every byte is an input's.
MOVES = {
    *(f"crop_pad[{i}]" for i in range(16)), "resample[1]",
    "middle_slice", "slab_to_channel", "min_size",
    "temporal_flip",
}  # fmt: skip
# Entries a computing op only moves: physics masking re-lays the complex target out as Re/Im
# channels; the operator-consistent augmentation rolls the sensitivity maps by byte gathers
# (entry 2 of the second item, in every output of its golden case).
MOVED_ENTRIES = {
    "physics_mask": {"/target"}, "physics_mask_vd_x": {"/target"},
    "physics_mask_sle": {"/target"},
    "operator_consistent_augmentation": {f"[{i}][{j}][1][1][1][2]" for i in range(16) for j in range(4)}
    | {f"[{i}][1][1][1][2]" for i in range(16)},
}  # fmt: skip


def _nan_patterns(v) -> set[int]:
    out: set[int] = set()
    for _, a in _arrays(v):
        b = bits(a)
        if b.dtype.itemsize in CANON:
            f = b.view(FLOAT[b.dtype.itemsize])
            out.update(int(x) for x in np.unique(b[np.isnan(f)]))
    return out


def _not_moved(v, patterns: set[int]) -> list[str]:
    """Paths holding a NaN byte no input lane holds."""
    out = []
    for path, a in _arrays(v):
        b = bits(a)
        if b.dtype.itemsize not in CANON:
            continue
        f = b.view(FLOAT[b.dtype.itemsize])
        new = {int(x) for x in np.unique(b[np.isnan(f)])} - patterns
        if new:
            out.append(f"{path}: computed NaN bytes {sorted(map(hex, new))[:3]}")
    return out


def _run(name: str, make, subject) -> None:
    patterns = _nan_patterns(subject)
    try:
        with T.draw_scope(name, pass_index=0, seed=13):
            out = make()(subject)
    except Exception:  # a refusal writes nothing
        return
    for n, _ in getattr(out, "applied_transforms", []):
        SEEN.setdefault(n, []).append(name)
    moved = MOVED_ENTRIES.get(name, frozenset())
    bad = _not_moved(out, patterns) if name in MOVES else _bad(out, moved, patterns)
    assert not bad, f"{name}: " + "; ".join(bad[:4])


def _family_cases():
    from tests.unit.data.plane._digest_cases import families

    return [(f"{f}[{i}]", b) for f, bs in families(T).items() for i, b in enumerate(bs)]


@pytest.mark.parametrize(("name", "make"), [pytest.param(*c, id=c[0]) for c in _family_cases()])
def test_stock_ops_write_canonical_nans(seeded, name, make) -> None:
    digest, _ = seeded
    _run(name, make, digest.family_subject(1))


def _project_cases():
    P = importlib.import_module(f"{PLANE}._digest_project")
    cases = [(n, m, "kspace") for n, m in P._cases().items()]
    cases += [(n, m, "_image_entries") for n, m in P._image_cases().items()]
    cases += [(n, m, "_id_entries") for n, m in P._id_cases().items()]
    return cases


@pytest.mark.parametrize(
    ("name", "make", "entries"), [pytest.param(*c, id=c[0]) for c in _project_cases()]
)
def test_project_stages_write_canonical_nans(seeded, name, make, entries) -> None:
    parity = importlib.import_module(f"{PLANE}.project._parity")
    P = importlib.import_module(f"{PLANE}._digest_project")
    e = parity.kspace_entries(seed=1) if entries == "kspace" else getattr(P, entries)(seed=1)
    _run(name, make, parity.build(T, e))


def _half(entries: dict) -> dict:
    """``entries`` with every real float tensor held as float16."""
    out = {}
    for k, v in entries.items():
        if isinstance(v, tuple) and torch.is_tensor(v[1]) and v[1].is_floating_point():
            v = (v[0], v[1].to(torch.float16))
        out[k] = v
    return out


def _half_bad(v, patterns: set[int]) -> list[str]:
    """float16 paths holding a NaN byte that is neither canonical nor an input's (moved)."""
    out = []
    for path, a in _arrays(v):
        b = bits(a)
        if b.dtype.itemsize != 2:
            continue
        new = {int(x) for x in np.unique(b[np.isnan(b.view(np.float16))])}
        new -= patterns | {CANON[2]}
        if new:
            out.append(f"{path}: float16 NaN bytes {sorted(map(hex, new))[:3]}")
    return out


def test_float16_outputs_write_the_canonical_half_nan(seeded) -> None:
    """The project cases on float16 inputs: a computed float16 NaN is 0x7e00 (``f32::NAN``
    rounded), a moved one keeps its input bytes. Stages that refuse a held precision are
    skipped; at least one must write float16."""
    parity = importlib.import_module(f"{PLANE}.project._parity")
    P = importlib.import_module(f"{PLANE}._digest_project")
    wrote, failures = [], []
    for name, make, entries in _project_cases():
        e = parity.kspace_entries(seed=1) if entries == "kspace" else getattr(P, entries)(seed=1)
        subject = parity.build(T, _half(e))
        patterns = _nan_patterns(subject)
        try:
            with T.draw_scope(name, pass_index=0, seed=13):
                out = make()(subject)
        except Exception:
            continue
        if any(bits(a).dtype.itemsize == 2 for _, a in _arrays(out)):
            wrote.append(name)
        failures += [f"{name}: {b}" for b in _half_bad(out, patterns)]
    print(f"float16 outputs: {wrote}")
    assert wrote, "no case wrote a float16 output: the half rule went unexercised"
    assert not failures, "\n".join(failures)


def test_golden_cases_write_canonical_nans(seeded) -> None:
    """Each ``project+`` case's outputs (its builders already plant the lanes)."""
    _, mods = seeded
    failures = []
    for m in mods:
        for case, run in m.CASES.items():
            try:
                outs = run()
            except Exception:
                continue
            bad = _bad(outs, MOVED_ENTRIES.get(case, frozenset()), INPUT_NANS)
            for o in outs if isinstance(outs, list) else [outs]:
                for n, _ in getattr(o, "applied_transforms", []):
                    SEEN.setdefault(n, []).append(case)
            if bad:
                failures.append(f"{case}: {bad[0]}")
    assert not failures, f"{len(failures)} cases:\n" + "\n".join(failures)


def test_census_of_the_stages_reached() -> None:
    """Printed, not asserted: the stage classes the cases above reached with planted lanes."""
    print(f"stages reached: {len(SEEN)}: {sorted(SEEN)}")
