"""``_KSpaceToInputTransform`` (Rust ``transforms::project::bookkeeping``)."""

from __future__ import annotations

from spectramr_io import _native as native
from spectramr_io.subjects.subject import Subject
from spectramr_io.subjects.transform import Transform

__all__ = ["_KSpaceToInputTransform"]


class _KSpaceToInputTransform(Transform):
    """Serve the subject's k-space as its ``input``, and as its ``target`` when it has none.

    The k-space is ``measured_kspace``, else ``kspace_raw``, else ``kspace``. An item's own
    measurement is never its target. A subject without k-space is left as it is.
    """

    # New images share the source's tensor, so a copying call takes the deep copy, not the
    # copy-on-write one (no _plane_native_apply).
    _plane_stage = "_KSpaceToInputTransform"

    def apply_transform(self, subject: Subject) -> Subject:
        return native.plane_stage_apply(self, subject)
