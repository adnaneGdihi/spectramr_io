"""``MetaTaskUndersample``: the input and the target of one meta-learning task."""

from __future__ import annotations

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform


class MetaTaskUndersample(NativeStage, Transform):
    """Writes ``task_target``, a copy of the first of ``hr``, ``target`` and ``kspace``, and ``task_input``.

    ``task_input`` is the zero-filled magnitude of that image at ``acceleration``, or a copy of it
    when ``acceleration`` is None. The mask covers the ``(H, W)`` axes and is fixed per shape.
    """

    _plane_stage = "MetaTaskUndersample"

    def __init__(self, acceleration: float | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(self._plane_stage, {"acceleration": acceleration})
        self.acceleration = None if acceleration is None else float(acceleration)
