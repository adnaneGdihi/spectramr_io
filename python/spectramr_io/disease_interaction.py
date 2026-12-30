"""Several diseases of one brain that act on each other, in place of the later one hiding the earlier.

A rule of :data:`INTERACTIONS` is chosen by ``PatientSpec.interaction``. ``"combined"``: the mass effect of a
tumour or a haemorrhage moves the lesions of the other diseases with the tissue they lie in; its core and rim replace what is
under them; anywhere else the changes of T1, T2, PD and ADC multiply, so oedema adds to the T2 of a lesion.
ASSUMPTIONS throughout. SIMULATED. The scenes are sampled by the sampler of the twin, on the CPU or in its
CUDA kernel.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from spectramr_io.blood_products import HAEMOSIDERIN, STAGES
from spectramr_io.late_lesions import PUSHING, REPLACING

__all__ = ["INTERACTIONS", "SOLID", "check_interaction", "combined", "multiplied", "named_rank"]

#: The material table (``patient/values.rs``): its width and the columns of T1, T2, PD and ADC, ppm, the label and
#: the lesion.
_COLS, _T2, _SCALED, _PPM, _LABEL, _LESION = 7, 1, slice(0, 4), 4, 5, 6
#: A row of a scene (``patient/shape.rs``): its width and the columns of the tissue and the lesion state it paints
#: and of the two words of 32 bits that hold the tissues it paints over.
_ROW, _TISSUE, _STATE, _OVER = 60, 0, 1, (2, 3)
#: Added to a lesion state that is written as a label.
_MARK = 100
#: The labels of a lesion that replaces the tissue and any other lesion.
_BLOOD = (*(name for _, name in STAGES), HAEMOSIDERIN)
SOLID = ("tumour_rim", "tumour_core", *_BLOOD, *REPLACING)
#: Diseases that push tissue aside; a patient has one of them.
_PUSHING = ("tumour", "haemorrhage", *PUSHING)
#: Which lesion names a cell that has several: the later one.
_NAMED = ("white_matter_disease", "hippocampal_sclerosis", "oedema", "ms_lesion", "ms_enhancing", "stroke", *SOLID)


def named_rank(label: str) -> int:
    """Which of several lesions of a cell names it: the one with the highest rank, 0 for a label that is none."""
    return _NAMED.index(label) + 1 if label in _NAMED else 0


def multiplied(base: Any, ratios: Any, fluid: Any, strongest: Any, dim: int) -> Any:
    """``base`` with the changes ``ratios`` of several lesions along ``dim``: their product, which gives no more free water than
    ``fluid``, unless one lesion alone gives ``strongest``."""
    import torch

    return torch.minimum(base * ratios.prod(dim), torch.maximum(fluid, strongest))


def _scenes(one: dict, groups: list[list[int]]) -> list[dict]:
    """The scene ``one`` without a lesion, and with the lesion states of each group alone, its labels the number
    of the tissue or :data:`_MARK` and that of the state. ``groups[0]``, of the disease that pushes, stays where it is; the
    states of the others are painted as tissues, which the mass effect moves."""
    import numpy as np

    rows, table = one["rows"].reshape(-1, _ROW), one["table"].reshape(-1, _COLS).copy()
    tissues = int((table[:, _LESION] == 0).sum())
    codes = np.arange(len(table)) // tissues + _MARK
    table[:, _LABEL] = np.where(codes == _MARK, np.arange(len(table)), codes)
    # State 0 is a healthy tissue that no mass effect moves.
    healthy = rows[rows[:, _STATE] <= 0]
    moving = [state for states in groups[1:] for state in states]
    # Tissues that this scene does not paint stand for the lesions that move.
    spare = np.setdiff1d(np.arange(1, tissues), healthy[:, _TISSUE].astype(int))[: len(moving)]
    table[spare, _LABEL] = [_MARK + state for state in moving]
    out = [healthy]
    for k, states in enumerate(groups):
        own = rows[np.isin(rows[:, _STATE], states)].copy()
        if k and len(own):
            free = {state: int(spare[moving.index(state)]) for state in states}
            # A later lesion of a disease still paints over an earlier one.
            for word, column in enumerate(_OVER):
                own[:, column] += sum(1 << t % 32 for t in free.values() if t // 32 == word)
            own[:, _TISSUE] = [free[int(s)] for s in own[:, _STATE]]
            own[:, _STATE] = -1.0
        out.append(np.concatenate([healthy, own]))
    flat = table.reshape(-1)
    return [{**one, "rows": r.reshape(-1), "table": flat} for r in out]


def combined(
    built: list[dict], sample: Callable[[list[dict]], tuple], names: tuple[str, ...], diseases: dict
) -> tuple[Any, Any]:
    """``(maps (P, 6, h, w), labels (P, h, w))`` of the scenes ``built`` of one patient. ``sample`` samples scenes
    and returns the same two; ``diseases`` has the labels of the lesions of each disease."""
    import torch

    material = built[0]["table"].reshape(-1, _COLS)
    tissues = int((material[:, _LESION] == 0).sum())
    label_of = [names[int(v)] for v in material[::tissues, _LABEL]]
    numbers = {
        name: [s for s, n in enumerate(label_of) if s and n in own]
        for name, own in diseases.items()
    }
    first = next((name for name in _PUSHING if name in numbers), "")
    groups = [numbers.pop(first, []), *numbers.values()]
    each = [scene for one in built for scene in _scenes(one, groups)]
    # A volume has hundreds of scenes, whose maps are not needed.
    marks = torch.cat([sample(each[i : i + 32])[1] for i in range(0, len(each), 32)]).long()
    marks = marks.reshape(len(built), 1 + len(groups), *marks.shape[-2:])
    host, states = marks[:, 0], (marks[:, 1:] - _MARK).clamp_min(0)

    table = torch.from_numpy(material.copy()).to(marks.device)
    table = table.reshape(-1, tissues, _COLS)
    values = table[0][host][..., _SCALED]
    rank = torch.tensor(
        [named_rank(n) for n in label_of], device=marks.device
    )
    solid = torch.tensor([n in SOLID for n in label_of], device=marks.device)
    top = torch.gather(states, 1, rank[states].argmax(1, keepdim=True))[:, 0]
    alone = table[top, host]
    several = ((states > 0).sum(1) > 1) & ~solid[top]
    ratio = table[states, host[:, None]][..., _SCALED] / values[:, None].clamp_min(1e-9)
    csf = [names[int(v)] for v in material[:tissues, _LABEL]].index("csf")
    most = table[states, host[:, None]][..., _SCALED].amax(1)
    mixed = multiplied(values, ratio, table[0, csf, _SCALED], most, 1)
    scaled = torch.where(several[..., None], mixed, alone[..., _SCALED])
    maps = torch.cat([scaled, alone[..., _PPM : _PPM + 1], alone[..., _LESION:]], -1)
    return maps.movedim(-1, 1).contiguous(), alone[..., _LABEL].to(torch.uint8)


def herniated(
    built: list[dict], sample: Callable[[list[dict]], tuple], names: tuple[str, ...], diseases: dict
) -> tuple[Any, Any]:
    """As :func:`combined` for a spine: disc tissue that has left a degenerated disc has lost T2 as its nucleus has."""
    import torch

    maps, labels = sample(built)
    of = {d["pathology"]: d for d in built[0]["record"]["diseases"]}
    # A slice beside the discs has no row of theirs.
    painted = {int(s) for one in built for s in one["rows"].reshape(-1, _ROW)[:, _STATE] if s > 0}
    if of["disc_herniation"]["disc"] in of["disc_degeneration"]["discs"]:
        table = built[0]["table"].reshape(-1, _COLS)
        tissues = int((table[:, _LESION] == 0).sum())
        nucleus = names.index("nucleus_pulposus")
        host = next(t for t in range(tissues) if int(table[t, _LABEL]) == nucleus)
        lost = names.index("disc_degenerated")
        for state in (s for s in painted if int(table[s * tissues, _LABEL]) == lost):
            ratio = float(table[state * tissues + host, _T2] / table[host, _T2])
            out = labels == names.index("disc_herniation")
            maps[:, _T2] = torch.where(out, maps[:, _T2] * ratio, maps[:, _T2])
    return maps, labels


def _two_lesions(diseases: Mapping[str, tuple[str, ...]]) -> str:
    """What :func:`combined` needs and these diseases lack; "" if nothing. Two that share the label of a lesion are refused with the patient."""
    return "" if sum(map(bool, diseases.values())) > 1 else "two diseases with lesions"


def _one_disc(diseases: Mapping[str, tuple[str, ...]]) -> str:
    """As :func:`_two_lesions`, of :func:`herniated`."""
    both = {"disc_degeneration", "disc_herniation"}
    return "" if both <= set(diseases) else " and ".join(sorted(both))


#: rule and anatomy to ``(function, what the record says of it, what it needs that these diseases lack)``.
INTERACTIONS: dict[str, dict[str, tuple[Callable, str, Callable[[Mapping[str, tuple[str, ...]]], str]]]] = {
    "combined": {
        "brain": (
            combined,
            "the tumour displaces the other lesions, its core and rim replace them, and elsewhere the changes of "
            "several lesions multiply, up to the values of CSF (assumption)",
            _two_lesions,
        ),
        "lumbar_spine": (
            herniated,
            "the herniation of a degenerated disc has lost as much T2 as its nucleus; of other lesions that overlap, "
            "the disease listed later wins (assumption)",
            _one_disc,
        ),
    }
}


def check_interaction(rule: str, anatomy: str, diseases: Mapping[str, tuple[str, ...]]) -> tuple[Callable, str]:
    """The function of ``rule`` and what the record says of it. ``diseases`` of one patient have the labels of their lesions;
    refuses by name what the rule does not serve."""
    if rule not in INTERACTIONS:
        raise ValueError(
            f"patient_twin: unknown interaction '{rule}'; known {sorted(INTERACTIONS)}, or None"
        )
    rows = INTERACTIONS[rule]
    if anatomy not in rows:
        raise ValueError(
            f"patient_twin: interaction {rule!r} serves diseases of {sorted(rows)}, not of '{anatomy}'"
        )
    if len(diseases) < 2:
        raise ValueError("patient_twin: interaction needs a further disease; give it in also")
    run, says, lacks = rows[anatomy]
    if need := lacks(diseases):
        raise ValueError(
            f"patient_twin: interaction {rule!r} of a '{anatomy}' needs {need}, got {sorted(diseases)}; "
            "leave interaction out and the disease listed later wins"
        )
    return run, says
