"""The MRI stages ``spectramr_io.<name>`` serves, by module under :mod:`spectramr_io.subjects.mri`.

Apart from that package so that ``import spectramr_io`` reads the names without importing torch.
"""

from __future__ import annotations

STAGES: dict[str, tuple[str, ...]] = {
    "acquired_measurement": ("AcquiredMeasurement",),
    "complementary_rep_masking": ("ComplementaryRepMasking",),
    "image_undersampling": ("RetrospectiveImageUndersampling",),
    "kept_measurement": ("KeptMeasurementCheck",),
    "meta_task": ("MetaTaskUndersample",),
    "non_cartesian": ("NonCartesianSimulationTransform",),
    "phase_residual": ("PhaseResidualTransform",),
    "physics_sync": ("PhysicsSynchronization",),
    "scout_acquisition": ("ScoutAcquisitionTransform",),
    "spiral_trajectory_sim": ("MRFSpiralTrajectorySimulation",),
    "tio_physics": ("PhysicsInformedMasking",),
}
