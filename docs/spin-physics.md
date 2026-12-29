# Pools, tensors, blood and motion in any sequence: `play(physics=)`

`play(seq, maps, scanner, physics=SpinPhysics(...))` and `play_volume(...)` follow more of the tissue than relaxation
through every pulse and gradient of a file, on the device of the maps. Without the option, or with an empty
`SpinPhysics()`, every play keeps its bits. The data are SIMULATED and support no statement about a real scanner or patient.

```python
from spectramr_io.spin_physics import FlowHistory, LabelledBlood, MotionPath, SpinPhysics
from spectramr_io.spin_compartments import exchanging_pools, fibre_compartments, perfused_pools

play(seq, maps, scanner, physics=SpinPhysics(pools=exchanging_pools(maps, tissue_pools)))
play(seq, maps, scanner, physics=SpinPhysics(pools=fibre_compartments(maps, residence_ms=300.0, dispersion=0.1)))
play(seq, maps, scanner, physics=SpinPhysics(path=MotionPath(times_s, translation_mm, rotation_deg)))
play(seq, flowing_maps, scanner, physics=SpinPhysics(flow=FlowHistory()))
```

| Option | What it adds |
|---|---|
| `pools=` | a `CellPools`: the pools of a cell with T1, T2, shift, diffusion tensor and exchange of their own, and a `BoundPool` that pulses saturate. In a volume a tuple, one per layer |
| `label=` | a `LabelledBlood`: arterial blood labelled at `starts_s`, delivered by the general kinetic model |
| `path=` | a `MotionPath`: the pose of the object over the time of the sequence, within a readout too |
| `flow=` | a `FlowHistory`: the blood of `maps.flow` followed through every pulse, in place of the factors of [`blood_flow`](patient-twin.md#flowing-blood-blood_flow) |

`pools`, `label` and one of `path` or `flow` go together.

## Pools

* `exchanging_pools(maps, pools)` takes water, the bound pool and the solutes of a [`TissuePools`](saturation-twin.md): magnetisation
  transfer and CEST by the pulses of the file. The T1 of `maps` stays the observed one.
* `fibre_compartments(maps, micro)` takes the axons and the water between them of `tissue_fibres`, with exchange (`residence_ms`),
  a Watson dispersion of the directions (`dispersion`, an index from 0 to 1) and T1 and T2 inside and outside.
* `perfused_pools(maps)` takes tissue and capillary blood (IVIM), and `tensor_pool(maps, tensor)` one tensor per cell.
  Maps with `diffusion` are played with their tensor without an option.

Labelled blood goes to every pool but the bound one, by its share, and exchange takes it on to the bound pool.

The residence time, dispersion and relaxation times you pass are yours: the library has no published values for them.

## Blood and motion

A `MotionPath` is linear between its times, held outside them, and turns by a few degrees at most
(`spin_physics.MAX_TURN_DEG`). The object goes on along z beyond a slice with the tissue of its cells, so what enters a slice has seen the
pulses of the place it comes from. Coils and `b0_hz` stay with the scanner.
The object takes the mean of `b0_hz` along its way over each period, and what the coils see in the middle of each readout. Both are linear between cells:
a field that bends by 20 Hz over 25 mm left 4 % at TE 25 ms on cells of 5 mm and 0.3 % on cells of 1.25 mm (`oversample`).

A `Heartbeat` with `gate_ms` counts the excitations that are read. The other pulses keep their distance to the last of these.

`FlowHistory` serves spin echoes, trains, balanced sequences, preparation pulses and slice profiles. The vessel goes on
straight along z; `bins` cut a uniform slice, and blood is followed for `reach_ms` out of it.

## Limits

* Refused by name: `method="tissues"`, concomitant fields, gradient nonlinearity, a `FatPulse`, a `TransmitArray`, `ScannerErrors(motion=)`
  beside `physics`, `path` with `flow`; on moving spins full pulses, `b0_spread_hz`, gradient delays and eddy currents; beside
  exchange gradient delays and eddy currents.
* Not in it: turbulence, turns of a vessel, a velocity that changes between two pulses, exchange between solutes, a dipolar
  reservoir, and an object that deforms.

## Checks

| Check | Difference |
|---|---|
| saturated gradient echo against `saturation_scan` (bound pool, amide) | below 3e-3 |
| two pools that exchange against the stepped Bloch-Torrey equations, b = 2000 s/mm² | below 1e-3 |
| tensors, fibre pools and IVIM against `scan` | below 2e-3 |
| labelled blood against `Labelling.share`, both kinds | below 2e-3 |
| label in a bound pool, an empty pool and water, with and without exchange, against its stepped equations | below 1e-4 |
| moving object against 200 000 points followed one by one; gradient echo, fast spin echo, balanced | below 1 %; 1.5 % with a tilt |
| blood along z: gradient echo, balanced, 4 echoes at 5 cm/s, against points followed one by one | below 1 %, 1 %, 2 % |
| moving object under a bent `b0_hz`, and under an uneven coil, TE 25 ms, cells of 1.25 mm, against a grid of points that see each place | below 0.5 % |
| blood that beats (`BloodFlow`, frames of a `VelocityField`), gradient echo and balanced, against points with the speed of each period | below 1 % |
| the same in a gated train of 2 shots a beat | below 3 % |
| blood along z against a `MotionPath` at the same speed, with and without an inversion, 90 bins | below 2e-3 |

The checks of blood need many points or bins. In a train of 4 echoes the points themselves leave a random sum of 11, 6, 1.3 and 0.3 % for 24, 96, 384 and
1536 thousand of them. At 20 cm/s the whole train agrees to 0.5 % with 1.5 million points, but its 4th echo, nearly empty by then,
is still 27 % from them: **that echo is not shown to be right**.

## Cost

Seconds for one slice of 128 x 128 with 8 coils (median, the first run left out), on a V100 and on 8 cores of a CPU:

| Option | gradient echo, V100 | fast spin echo of 8 echoes, V100 | gradient echo, CPU | fast spin echo, CPU |
|---|---|---|---|---|
| none | 0.02 | 0.02 | 1.3 | 2.4 |
| bound pool | 0.86 | 0.87 | 1.0 | 1.1 |
| two pools that exchange | 0.76 | 0.83 | 1.0 | 1.0 |
| labelled blood | 0.75 | 0.74 | 0.7 | 0.7 |
| `path`, in the plane, through it and with a turn | 1.8 | 6.7 | 12 | 155 |
| `flow`, a vessel of 12 x 12 cells at 20 cm/s | 1.7 | 1.7 | 1.3 | 21 |
