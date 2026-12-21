"""The Python owner of a record's split identity, as the split runs it, plus the M4Raw rung.

`record_split_identity` (dev) has no M4Raw rung; `with_declared_subjects` (gan_mri #4997) adds
it by stamping `subject_id` first. `owner_identity` is that composition, transcribed here
because the draft is not on dev: it is the reference the native resolver is held to. The
native resolver returns the key stripped and casefolded (gan_mri #5135), so the reference does too.
"""

import re
from pathlib import PurePath

import pytest

split_utils = pytest.importorskip(
    "spectramr.data.splits.split_utils", reason="needs the owner tree"
)

RELEASE = re.compile(r"(\d{10})_(?:FLAIR|GRE|T1|T2)\d{2}", re.ASCII)


SUBJECT_KEYS = split_utils.SUBJECT_KEYS
FILE_KEYS = split_utils.FILE_KEYS


def as_columns(records, keys=(*SUBJECT_KEYS, *FILE_KEYS)):
    """The column table of `records` (dicts), by default over the identity keys."""
    return {k: [r.get(k) for r in records] for k in keys}


def owner_identity(record):
    """(identity, source), or ('raises', message); source in the native resolver's spelling."""
    name = record.get("file_id") or next(
        (record[k] for k in split_utils.FILE_KEYS if record.get(k)), ""
    )
    stem = PurePath(str(name)).name.split(".")[0]
    m = RELEASE.fullmatch(stem)
    base = split_utils.record_split_identity(record)
    if m and base is not None and base[1] != "subject_label":
        patient = m.group(1)
        declared = next((str(record[k]) for k in split_utils.SUBJECT_KEYS if record.get(k)), None)
        if declared is not None and declared not in (patient, stem, str(name)):
            return ("raises", f"declares {declared!r} but its file name names patient {patient!r}")
        if declared == patient:
            return patient, "subject_field"
        return patient, "m4raw_name"
    if base is None:
        return ("raises", "no identity")
    return base[0].strip().casefold(), base[1]
