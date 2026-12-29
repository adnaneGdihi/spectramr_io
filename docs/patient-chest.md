# The chest and the aorta of the patient twin

SIMULATED. No diagnostic use. This page is about the anatomy `thorax`, the nets of the aorta and of the arteries of the lungs that go into it, and their
diseases. The rest of the twin is in [patient-twin.md](patient-twin.md), its nets of vessels in
[Vessels that branch and join](patient-twin.md#vessels-that-branch-and-join-vessel_net-net_volume-vessel_anatomy).

## `thorax`

Axial, 0.006 to 3 T, 8 mm apart; a volume reaches 160 mm to either side of the reference slice, which lies at the height of the heart, 190 mm above that of the
`abdomen`. The patient lies on the back with the arms up. It is right as a volume: twelve pairs of ribs as oblique rings with their cartilages, sternum, collar bones and
shoulder blades, vertebrae with discs, cord and spinous processes, two lungs that narrow to an apex over domed diaphragms, trachea and main bronchi, gullet,
a heart of four chambers with closed valves in its oblique place, the aorta with the three branches of its arch, the arteries and veins of the lungs, both
venae cavae, liver, stomach and spleen under the diaphragm.

* Breathing lowers the diaphragm by 6 to 15 mm and the heart by a share of that; `lungs=LungBreath()` thins the lungs as they fill.
* The heartbeat empties the ventricles as that of the anatomy `heart` does, with a wall that keeps its volume, while the atria fill; the plane of the valves moves 12 mm to the apex.
* The volumes of the atria are those of the `heart`. All other shapes, sizes and courses are assumptions.
* Not drawn: arms, breasts, thymus, lymph nodes, fissures of the lungs, coronary and bronchial arteries. The leaflets do not open. `connected_body` still takes its chest from `heart`.

| Pathology | Features | `severity` sets |
|---|---|---|
| `lung_nodule` | one lobulated ball in one lung; above 30 mm the record calls it a mass | diameter, 11 to 60 mm |
| `pleural_effusion` | fluid behind a level surface on one side: the patient lies on the back | the level |
| `pneumonia` | consolidation in one lower lobe; vessels stay | its size |
| `emphysema` | lung of half the density, from the upper lobes downwards, both sides | how far it goes |
| `lung_fibrosis` | a dense rind under the pleura, higher the more severe, at the base first | thickness and height |
| `pulmonary_embolism` | a clot in the artery of one lung down to its lower lobe | share of the lumen, 0.38 to 0.9 |
| `pericardial_effusion` | fluid in the sac around the heart | the size of the sac |

All values of these lesions are assumptions, as ratios to muscle, fluid, blood or lung. The pixel is at most 3.5 mm for nodule, embolism and pericardial effusion. An
embolism takes no perfusion from the lung behind it: that is what the net below does.

## The thoracic aorta and the arteries of the lungs (`aorta_anatomy`)

```python
layers = render_volume(PatientSpec("thorax", "healthy", 1), matrix=168, fov_mm=420.0, slices=121, slice_mm=2.5, field_t=3.0, oversample=1)
layers = add_thoracic_aorta(layers, seed=7, sex="female", age=60, rr_ms=900.0)
net = layers[0].record["vessel_nets"]["thoracic_aorta"]
flow = vessel_flow(layers, profile="plug", speeds={"thoracic_aorta": aortic_speeds(net, output_l_min=5.0)}, heartbeat=Heartbeat(900.0))
```

`thoracic_net` is the net alone, `whole_aorta_net` goes on to the iliac arteries with the net of the abdomen, and `pulmonary_net` with
`add_pulmonary_arteries` does the arteries of the lungs. The slab must hold the arch, or it is refused: blood would leave and come back.

* **Calibres** taper (`Path.scale`) from ring and sinuses to the abdominal aorta: means and spreads of 447 adults by sex, with growth per decade
  (doi:10.1186/1532-429X-16-9). The paper has its means over all ages; that they hold at 45 years, and that one draw scales the whole aorta, are assumptions. So are the calibres of the
  branches and of the arteries of the lungs.
* **Shares**: 16, 7.6 and 8.7 % to the branches of the arch and 67 % down (six people of 28 years, doi:10.1186/1532-429X-15-S1-P239).
* **Beat**: a peak at an eighth of the beat, the end of systole at a third, a short reversal. The shape is an assumption. Its peak is 94 cm/s in the ascending aorta at 5.6 l/min.
* **Pulse wave** (`PulseWave`, with `rr_ms`): the beat arrives later along the aorta, at 5.4, 7.2 or 9.4 m/s by age (doi:10.1002/jmri.28045). The mean flow is conserved; at one moment two
  sections differ by what the walls between them hold. No reflection, no damping. Not together with moving walls (`Walls`).
* **Below the arch** no artery leaves the net, so all 67 % reach the diaphragm: up to 1.7 m/s in its narrow last part, more than in most people.
* **Helix**: `with_exchange(flow, layers, net, ArchHelix("aorta", 40, 180))` turns the blood in the arch (assumed size).
* Inside a bend a `plug` flow without inertia is fastest at the inner curve: up to 1.8 times the speed on the axis in the arch. A real one is so only early in systole.

### A clot in the arteries of the lungs (`pulmonary_embolism`)

```python
sick = embolised(pulmonary_net(layers[0].record), "right", severity=0.7)
painted = paint_embolism(layers, sick)  # the clot is a filling defect, marked in `lesion`
regions = perfusion_behind(sick)  # for lung_xenon: less blood in this lung, more in the other
```

The clot fills 40 to 85 % of the artery over 60 mm. That a lung conducts blood as the open share of its artery, and that the output of the heart stays, are assumptions; the
flow of the net and the regions hold the same shares. No branches behind the lobes, so no clot at a segment and no wedge of dark lung.

### What a scan gives back

`acquire_volume_phase_contrast` of the whole chest at the peak of systole, 3 mm cells, `venc_cm_s=220`, TR 12 and TE 5 ms, one coil, no noise; volume flow over that of the net:

| | ascending | arch | descending |
|---|---|---|---|
| blood alone, all other tissue dark, flip 12 | 1.03 | 1.02 | 1.02 |
| blood with contrast agent (T1 200 ms), flip 20 | 0.98 | 0.98 | 1.01 |
| blood as it is, flip 12 | 0.94 | 0.89 | 0.79 |

In the last row the fat of the mediastinum is brighter than the blood and wins the voxels at the edge of the lumen; cells of 2 mm do not cure it. Give the blood
the T1 of an agent, or correct for it, before you call a flow of this chest right within 5 %.

## Diseases of the aorta (`aorta_disease`)

```python
sick = diseased_aorta(thoracic_net(layers[0].record), "dissection_b", severity=0.7)
painted = paint_aorta(layers, sick)
flow = aorta_flow(painted, sick, aortic_speeds(sick.net))
```

| Disease | In the anatomy | In the flow | Peak speed at severity 0 and 1 |
|---|---|---|---|
| `ascending_aneurysm` | a spindle of 40 to 65 mm to the front and right | slower | 0.9 m/s before it |
| `abdominal_aneurysm` | 30 to 70 mm below the kidneys with clot on the wall; needs `aortic_net` or `whole_aorta_net` | slower | - |
| `dissection_a`, `dissection_b` | a flap from the ascending aorta or behind the left subclavian artery to the diaphragm, a tear at both ends | both lumens share the flow, as their widths and the tears let them | 0.7 to 1.5 m/s in the lumens, 1.8 m/s at the edges of a tear |
| `coarctation` | the isthmus narrowed by 25 to 50 %; two collateral arteries above 0.5 | a jet; the collaterals carry a part | 2.0 and 3.9 m/s |
| `valve_stenosis` | - | a jet in the ascending aorta (`ValveJet`) from 55 to 24 % of the ring | 2.1 and 4.9 m/s |
| `bicuspid_valve` | - | a jet to the outer wall, 70 to 36 % of the ring | 1.7 and 3.3 m/s |

No disease loses blood: the net flow is solved for the changed lumen, and a jet adds none to any section. `4 v^2` gives the drop in mmHg.
A plaque goes into the net by [`vessel_disease`](patient-structure.md#aneurysm-and-plaque-vessel_disease): give it a `Jet`, make room with `cleared_chest(layers, {"thoracic_aorta": net})`,
and paint both with `paint_diseased_net(layers, "thoracic_aorta", net, plaques={"aorta": Plaque()})`.

Limits: the ranges of severity are assumptions, and the ends of the net keep their shares, so neither heart nor organs answer to a disease. The flow has no inertia: both lumens of a
dissection run at about the same speed, where 16 people had 91 cm/s in the true and 55 in the false one (doi:10.1038/s41598-018-27249-9), and there is no vortex in an aneurysm. The flap does not move. The
history of the excitation follows the flow without the jet. Vessels and chambers beside a wide aorta are cut, not pushed away.
