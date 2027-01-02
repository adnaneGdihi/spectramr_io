"""The subject keys the MRI stages read and write."""

from __future__ import annotations

#: Images that are not coil-carrying and pass through the coil stages untouched.
NON_COIL_KEYS: tuple[str, ...] = ("mask", "loss_mask", "support_mask")

#: The masked multi-coil measurement ``y``.
MEASURED_KSPACE_KEY: str = "measured_kspace"

#: The complex per-coil maps.
COIL_MAPS_KEY: str = "sensitivity_complex"

#: ``[C]`` bool: the physical coils this sample kept.
COIL_KEEP_KEY: str = "coil_keep"

#: The unmasked target of every coil, normalised with the target and never whitened (the whitener
#: of a subset zeroes dropped coils).
FULL_COIL_REFERENCE_KEY: str = "target_full_coil"

#: ``[C, C]`` complex ``Sigma^{1/2}`` of this sample, which maps whitened data back to raw units.
UNWHITENER_KEY: str = "coil_unwhitener"

#: ``(H, W)`` of the acquisition grid; present only on a sample that kept its measurement.
MEASUREMENT_GRID_KEY: str = "measurement_grid"
