"""Pictures of every simulated patient, to be looked at, and the small ones that ``test_patient_sheets.py`` compares.

    python ci/patient_sheets.py OUT [ANATOMY ...]    one PNG per anatomy, a row per disease
    python ci/patient_sheets.py --bless              record tests/data/patient_views.npz; LOOK at the sheets first

A row shows the tissues in an axial, a coronal and a sagittal section through the lesion, and a T1- and a T2-weighted spin
echo of the axial one. SIMULATED.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402
from _twin_helpers import image, sequence  # noqa: E402
from _validation import NO_VOLUME, PEOPLE, finest  # noqa: E402
from scipy import ndimage  # noqa: E402
from spectramr_io import patient_twin as pt  # noqa: E402
from spectramr_io.scanner_twin import ScannerCondition, scan  # noqa: E402

VIEWS = ROOT / "tests" / "data" / "patient_views.npz"
SMALL, LARGE = 48, 224
WEIGHTED = {"T1": (500.0, 20.0), "T2": (4000.0, 90.0)}


def sections(layers: tuple, size: int) -> np.ndarray:
    """The labels ``(3, size, size)`` in an axial, a coronal and a sagittal section, head up, through the middle of the lesion or
    of the volume; 255 outside the volume. Nearest cells of equal size in mm."""
    labels = torch.stack([m.labels for m in layers]).numpy()
    lesion = torch.stack([m.lesion for m in layers]).numpy() > 0
    middle = [n // 2 for n in labels.shape]
    if lesion.any():
        # The slice with most of it, and the middle of it there.
        z = int(lesion.sum((1, 2)).argmax())
        middle = [z, *(round(float(v)) for v in ndimage.center_of_mass(lesion[z]))]
    cell = (
        layers[0].slice_mm,
        layers[0].fov_mm[0] / labels.shape[1],
        layers[0].fov_mm[1] / labels.shape[2],
    )
    side = max(n * c for n, c in zip(labels.shape, cell, strict=True))
    at = (np.arange(size) + 0.5) / size * side - side / 2
    out = np.full((3, size, size), 255, np.uint8)
    for k, (fixed, (up, across)) in enumerate(((0, (1, 2)), (1, (0, 2)), (2, (0, 1)))):
        plane = labels.take(middle[fixed], fixed)
        steps = [np.floor(at / cell[a] + labels.shape[a] / 2).astype(int) for a in (up, across)]
        inside = [
            (s >= 0) & (s < labels.shape[a]) for s, a in zip(steps, (up, across), strict=True)
        ]
        rows, cols = (
            s.clip(0, labels.shape[a] - 1) for s, a in zip(steps, (up, across), strict=True)
        )
        view = plane[np.ix_(rows, cols)]
        view = np.where(inside[0][:, None] & inside[1][None], view, 255)
        out[k] = view[::-1] if up == 0 else view
    return out


def every() -> list[tuple]:
    """``(key, person, pathology, stage)`` of all patients with a volume."""
    return [
        ("/".join((p.name, d, s or "")), p, d, s)
        for p in PEOPLE for a, d, s in pt.list_patients() if a == p.anatomy and d not in NO_VOLUME
    ]  # fmt: skip


def views() -> dict[str, np.ndarray]:
    """The small sections of every patient, as numbers of ``names``."""
    out = {key: sections(finest(p, d, s), SMALL) for key, p, d, s in every()}
    return {"names": np.array(finest(PEOPLE[0], "healthy", None)[0].label_names), **out}


def weighted(maps: object, tr: float, te: float) -> np.ndarray:
    """The magnitude of a spin echo with a little noise, 0 to 1."""
    n = maps.labels.shape[0]
    seq = sequence(
        ny=n, nx=n, te_ms=te, tr_ms=tr, fov_mm=maps.fov_mm, slice_mm=maps.slice_mm, dwell_us=6.0
    )
    out = scan(seq, maps, ScannerCondition(3.0, 4, coil_seed=0, snr0=40.0), noise_seed=0)
    k = torch.zeros_like(out.kspace).index_copy_(1, out.line_index, out.kspace)
    seen = abs((out.coil_maps.numpy().conj() * image(k.numpy())).sum(0))
    return (seen / max(np.percentile(seen, 99.5), 1e-9)).clip(0, 1)


def colours(n: int = 256) -> np.ndarray:
    """A colour for each label, far from that of its neighbours; the background is black, outside is dark grey."""
    hue = np.arange(n) * 0.61803398875 % 1.0
    value = 0.55 + 0.45 * (np.arange(n) * 0.38 % 1.0)
    rgb = value[:, None] * (
        0.45 + 0.55 * np.cos(2 * np.pi * (hue[:, None] + np.array([0, 1 / 3, 2 / 3]))) ** 2
    )
    rgb = (255 * rgb).astype(np.uint8)
    rgb[0], rgb[255] = 0, 40
    return rgb


def sheet(person: object, to: Path) -> None:
    """One PNG of all patients of ``person``."""
    from PIL import Image, ImageDraw

    table, rows = colours(), []
    for _, p, disease, stage in (e for e in every() if e[1] is person):
        layers = finest(p, disease, stage)
        cut = [table[v] for v in sections(layers, LARGE)]
        maps = max(layers, key=lambda m: float(m.lesion.sum()))
        if not maps.lesion.any():
            maps = layers[len(layers) // 2]
        for tr, te in WEIGHTED.values():
            seen = Image.fromarray((255 * weighted(maps, tr, te)).astype(np.uint8)).resize(
                (LARGE, LARGE)
            )
            cut.append(np.repeat(np.asarray(seen)[..., None], 3, 2))
        row = Image.fromarray(np.concatenate(cut, 1))
        text = f"{p.name}: {disease} {stage or ''}  axial | coronal | sagittal | T1 | T2  SIMULATED"
        ImageDraw.Draw(row).text((4, 2), text, fill=(255, 255, 0))
        rows.append(np.asarray(row))
    to.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows)).save(to / f"{person.name}.png")


def main(args: list[str]) -> int:
    if args == ["--bless"]:
        VIEWS.parent.mkdir(exist_ok=True)
        np.savez_compressed(VIEWS, **views())
        return 0
    if not args or args[0].startswith("-"):
        print(__doc__)
        return 2
    chosen = [p for p in PEOPLE if len(args) == 1 or p.anatomy in args[1:]]
    for person in chosen:
        sheet(person, Path(args[0]))
    return 0 if chosen else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
