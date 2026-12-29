"""Pictures of every simulated patient, to be looked at, and the small ones that ``test_patient_sheets.py`` compares.

    python ci/patient_sheets.py OUT [ANATOMY ...]    one PNG per anatomy, a row per disease
    python ci/patient_sheets.py --bless              record tests/data/patient_views.npz; LOOK at the sheets first

A row shows the tissues in the slice with most of the lesion and in two cuts across the slices through it, and a T1- and a T2-weighted spin
echo of that slice. SIMULATED.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from _twin_helpers import combined, sequence  # noqa: E402
from _validation import PEOPLE, drawn, patients  # noqa: E402
from _views import VIEWS, sections, shown_slice, views  # noqa: E402
from spectramr_io.scanner_twin import ScannerCondition, scan  # noqa: E402

LARGE = 224
WEIGHTED = {"T1": (500.0, 20.0), "T2": (4000.0, 90.0)}


def weighted(maps: object, tr: float, te: float) -> np.ndarray:
    """The magnitude of a spin echo with a little noise, 0 to 1."""
    n = maps.labels.shape[0]
    seq = sequence(
        ny=n, nx=n, te_ms=te, tr_ms=tr, fov_mm=maps.fov_mm, slice_mm=maps.slice_mm, dwell_us=6.0
    )
    out = scan(seq, maps, ScannerCondition(3.0, 4, coil_seed=0, snr0=40.0), noise_seed=0)
    seen = combined(out)
    return (seen / max(np.percentile(seen, 99.5), 1e-9)).clip(0, 1)


def colours() -> np.ndarray:
    """A colour for each label, far from that of its neighbours; the background is black, outside is dark grey."""
    n = 256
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
    for p, disease, stage in (e for e in patients() if e[0] is person):
        layers = drawn(p, disease, stage)
        cut = [table[v] for v in sections(layers, LARGE)]
        maps = layers[shown_slice(layers)]
        for tr, te in WEIGHTED.values():
            seen = Image.fromarray((255 * weighted(maps, tr, te)).astype(np.uint8)).resize(
                (LARGE, LARGE)
            )
            cut.append(np.repeat(np.asarray(seen)[..., None], 3, 2))
        row = Image.fromarray(np.concatenate(cut, 1))
        text = f"{p.name}: {disease} {stage or ''}  slice | two cuts across the slices | T1 | T2  SIMULATED"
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
