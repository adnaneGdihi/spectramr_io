"""Freeze ``FlowSyntheticDataset``: the oracle of ``datasets/tests_flow.rs``.

Per case (a phantom spec, ``spec`` as 17 float64 values in the order the test reads them): the
owner's draws of subject 1 of the ``train`` split replayed from its generators (phantom uniforms
and normals in the Rust family's order, the mask's uniforms before the clamp, the noise of each
slice as real then imaginary parts), the drawn phantom, and the owner's item for three readout
slices (the inlet plane, an inner slice, the outlet plane). ``dist__*`` holds one statistic per
subject over 64 subjects for the two-sample KS check of the Rust draws. Run from the repository
root while the Python path exists:

    python native/tests/goldens/gen_flow_golden.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.config.schemas.flow_synthetic import FlowSyntheticConfigSchema
from spectramr.core.seeding import SeedPlan
from spectramr.data.datasets.flow_synthetic_dataset import FlowSyntheticDataset
from spectramr.infrastructure.physics.signal_models.flow_phantom import draw_flow_phantom

OUT = Path(__file__).parent / "flow_golden.npz"
SUBJECT = 1
CASES = {
    "a": {
        "grid": (8, 12, 10),
        "voxel_size_mm": (2.0, 2.5, 2.0),
        "frames": 3,
        "coils": 2,
        "vessels": 2,
        "background_order": 1,
        "acceleration": 3.0,
    },
    "b": {
        "grid": (8, 10, 12),
        "voxel_size_mm": (1.5, 2.0, 2.5),
        "frames": 2,
        "coils": 3,
        "vessels": 3,
        "background_order": 2,
        "acceleration": 2.0,
        "peak_velocity": 1.4,
        "noise_std": 0.05,
        "background_amplitude": 0.5,
        "center_fraction": 0.1,
        "sampling_sigma": 0.4,
    },
}
VENC = {"a": 1.5, "b": 1.0}
KEYS = (
    "input",
    "target",
    "mask",
    "coil_maps",
    "velocity",
    "image_ref",
    "vessel_mask",
    "static_mask",
    "inlet_mask",
    "outlet_mask",
    "venc",
    "voxel_size_mm",
)


def spec_vector(b: FlowSyntheticConfigSchema, venc: float) -> np.ndarray:
    return np.array(
        [
            *b.grid,
            *b.voxel_size_mm,
            b.frames,
            b.coils,
            b.vessels,
            b.background_order,
            b.acceleration,
            venc,
            b.peak_velocity,
            b.noise_std,
            b.background_amplitude,
            b.center_fraction,
            b.sampling_sigma,
        ],
        dtype=np.float64,
    )


def replay(ds: FlowSyntheticDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s, g = ds.spec, ds._generator("train", SUBJECT)
    v, c, m = s.vessels, s.coils, (len(ds._grid_basis[0, 0, 0]))
    u = [torch.rand(v, generator=g) for _ in range(5)]
    u += [torch.rand((4, 3), generator=g).flatten(), torch.rand((4, 1), generator=g).flatten()]
    z = [torch.randn((3, m), generator=g).flatten(), torch.randn(m, generator=g)]
    u += [torch.rand(c, generator=g), torch.rand(c, generator=g)]
    _, h, w = s.grid
    mask_u = torch.rand((4 * s.frames, h * w), generator=g)
    return torch.cat(u).numpy(), torch.cat(z).numpy(), mask_u.numpy()


def main() -> None:
    plan = SeedPlan(master=7)
    out: dict[str, np.ndarray] = {}
    for case, kw in CASES.items():
        block = FlowSyntheticConfigSchema(enabled=True, train_subjects=2, **kw)
        ds = FlowSyntheticDataset(block, VENC[case], "four_point_reference", "train", plan)
        u, z, mask_u = replay(ds)
        ph = draw_flow_phantom(ds.spec, ds._generator("train", SUBJECT))
        out |= {
            f"flow__{case}__spec": spec_vector(block, VENC[case]),
            f"flow__{case}__u": u,
            f"flow__{case}__z": z,
            f"flow__{case}__mask_u": mask_u,
        }
        for name in (
            "centres",
            "directions",
            "radii",
            "peaks",
            "waveform",
            "texture",
            "background",
            "common_phase",
            "coil_centres",
            "coil_phase",
        ):
            out[f"flow__{case}__ph_{name}"] = getattr(ph, name).numpy().astype(np.float32)
        nx = block.grid[0]
        for x in (nx // 4, nx // 2 + 1, (3 * nx) // 4):
            item = ds[SUBJECT * nx + x]
            ng = ds._generator("train.noise", SUBJECT * nx + x)
            shape = item["target"].shape
            noise = torch.cat(
                [
                    torch.randn(shape, generator=ng).flatten(),
                    torch.randn(shape, generator=ng).flatten(),
                ]
            )
            out[f"flow__{case}__x{x}__noise"] = noise.numpy()
            for k in KEYS:
                out[f"flow__{case}__x{x}__{k}"] = np.ascontiguousarray(item[k].numpy())
            assert item["subject_id"] == f"train-{SUBJECT:03d}" and item["slice_index"] == x
    block = FlowSyntheticConfigSchema(enabled=True, train_subjects=64, **CASES["a"])
    ds = FlowSyntheticDataset(block, VENC["a"], "four_point_reference", "train", plan)
    out["dist__flow_a_mean_abs_target"] = np.array(
        [float(ds[s * 8 + 4]["target"].abs().mean()) for s in range(64)]
    )
    out["meta__versions"] = np.array(f"torch {torch.__version__}")
    np.savez_compressed(OUT, **out)
    print(OUT, len(out))


if __name__ == "__main__":
    main()
