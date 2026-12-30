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
* Not drawn: arms, breasts, thymus, lymph nodes, fissures of the lungs, coronary and bronchial arteries. The leaflets do not open.
* It is the chest of a [connected body](patient-twin.md#one-body-connected_body), which takes these nets too (`body_chest.chest_layers`, and `trunk_layers` for the whole aorta).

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
`add_pulmonary_arteries` does the arteries of the lungs. Both circulations flow in one chest, painted in one call or one after the other:

```python
nets = {"thoracic_aorta": thoracic_net(record, 7), "pulmonary_arteries": pulmonary_net(record, 7)}
painted = paint_in_chest(layers, nets)
flow = vessel_flow(painted, profile="plug", speeds={n: aortic_speeds(net) for n, net in nets.items()})
```

Each flows as it does alone, and with one `output_l_min` both hearts carry the same over a beat. More than 4 mm lie between the two in a healthy chest, over breath and beat; with an ascending aneurysm
of 65 mm in the smallest chest with the widest vessels, more than 0.5 mm. Nets that do meet are refused by their names. `aorta_flow(..., speeds={"pulmonary_arteries": ...})` does it beside a sick aorta. The slab must hold the arch, or it is refused: blood would leave and come back.

* **Calibres** taper (`Path.scale`) from the ring to the infrarenal aorta: means by sex and age of 191 healthy adults (doi:10.1016/j.jocmr.2024.101083); ring and
  sinotubular junction of 447 adults (doi:10.1186/1532-429X-16-9). That one draw scales the whole aorta, and that the suprarenal calibre holds at the diaphragm, are assumptions. So are the
  calibres of the branches.
* **Shares**: 16, 7.6 and 8.7 % to the branches of the arch and 67 % down (six people of 28 years, doi:10.1186/1532-429X-15-S1-P239). In `whole_aorta_net` the legs take 31 % of what runs down at 24 years
  and 39 % from 60 on: 0.9 of 2.9 l/min in eleven young people (doi:10.1114/1.1476016) and 0.9 of 2.3 at 50 to 70 years (doi:10.1016/s0021-9150(03)00099-6). `aortic_net(legs=)` is the share; alone it keeps its assumed 20 %, as at the smaller flow of that net more blood to the legs would leave the coeliac and the mesenteric artery slower than in Doppler.
* **Whole aorta**: every end keeps the beat of its own organ, and the walls of the aorta hold what the ends do not take: `VesselNet(reservoir=("aorta",))`. They take blood up in systole and give all of it
  back in diastole, alike in every ml of the aorta (one stiffness, Bramwell and Hill), so the divergence of the flow is minus the uptake there and 0 in the branches. For a man of 45 years, 5.6 l/min and 67 beats a
  minute they hold 31 ml at most, 36 % of the stroke; with the stiffness of the pulse wave this is a pulse pressure of 47 mmHg. `record["nets"][name]["reservoir"]` gives these numbers.
  The flow in diastole runs forward in the carotid and the brachiocephalic artery; that of the left subclavian artery only reverses briefly as the valve closes, and in the arteries of the legs 13.8 % of what ran forward
  runs back after systole (nine people, doi:10.1002/jmri.1880030411), over a quarter of the beat (assumed).
  The mean speed over the sections of the aorta is within 2 standard deviations of published 4-D flow at 23 of 24 levels; the descending aorta is 9 to 23 % slow. The one level outside is that of women of 19 to
  28 years, 62 against 81 +- 6 cm/s. Speed times section of the same table asks there that 76 % of the peak of the ascending aorta runs down (men of that age 70 %, men and women of 65 years 68 %, women of 45 years 75 %); measured were 66 % in 19 people of 25 years
  (doi:10.1002/jmri.70405) and 62 % in 15 of 51 (doi:10.1007/s10554-016-0938-5), and the net has 62 to 66 %. Below the kidneys the blood is 24 to 35 % slow, 1.2 to 2.3 standard deviations. What the legs take the organs lack: at 45 years the renal arteries bring 527 ml/min each (659 with 20 % to the legs; measured 413 +- 122), and coeliac and mesenteric artery peak at 123 and 144 cm/s, inside the ranges of Doppler.
  ASSUMPTIONS: the branches store nothing; the arteries of an arm have the beat of the heart; the carotid artery has that of `VESSELS`, the brachiocephalic one a mixture of both. Not in it: the lumen is not drawn
  wider, and no wave is reflected. `thoracic_net` has no reservoir and gives all its ends the beat of the heart, so its carotid and brachiocephalic arteries peak higher.
* **Beat**: a peak at an eighth of the beat, the end of systole at a third, a short reversal. The shape is an assumption. Its peak is 422 ml/s at 5.6 l/min; calibre times speed gives 430 ml/s
  in the men of the same 191 adults. Women had 310 to 340 ml/s: give them `output_l_min` of 4.2 to 4.5.
* **Pulse wave** (`PulseWave`, with `rr_ms`): the beat arrives later along the aorta, at 5.4, 7.2 or 9.4 m/s by age (doi:10.1002/jmri.28045). The mean flow is conserved; at one moment two
  sections differ by what the walls between them hold. No reflection, no damping. Not together with moving walls (`Walls`).
* **Below the arch** no artery leaves the net, so all 67 % reach the diaphragm.
* **Helix**: `with_exchange(flow, layers, net, ArchHelix("aorta", 40, 180))` turns the blood in the arch (assumed size).
* Inside a bend a `plug` flow without inertia is fastest at the inner curve: up to 1.8 times the speed on the axis in the arch. A real one is so only early in systole.

The mean speed of each segment at the peak of the beat, cm/s, beside that of the 191 adults (mean and standard deviation; `tests/test_aorta_published.py` holds each within two):

| | ascending | arch | descending | diaphragm (theirs suprarenal) |
|---|---|---|---|---|
| men, 24 years | 63 (64 +- 11) | 60 (57 +- 8) | 82 (86 +- 10) | 106 (94 +- 13) |
| men, 44 years | 53 (54 +- 10) | 56 (47 +- 9) | 69 (69 +- 8) | 82 (72 +- 9) |
| men, 65 years | 46 (47 +- 8) | 45 (38 +- 8) | 56 (56 +- 10) | 65 (60 +- 11) |
| women, 24 years | 57 (56 +- 7) | 51 (52 +- 8) | 72 (81 +- 6) | 97 (87 +- 13) |
| women, 44 years | 51 (50 +- 9) | 45 (46 +- 10) | 62 (68 +- 10) | 79 (71 +- 10) |
| women, 65 years | 39 (38 +- 7) | 36 (32 +- 6) | 46 (46 +- 6) | 60 (54 +- 7) |

The sections are right in the mean only: with a flat profile the fastest cell of the ascending aorta has less than the 1.5 m/s that a jet of the valve gives in a scan.

### The arteries of the lungs (`pulmonary_net`)

The trunk divides into the right and the left artery, which give off the arteries of the upper and the middle lobe, and of the upper lobe and the lingula, and end in the lower lobes. At no division does
the section get smaller, so the blood hardly speeds up on its way: by a seventh in the right artery, which narrows by 7 % behind the aorta. Beyond the ends the drawn vessels go on without flow.

* **Shares**: 54 % to the right (126 adults, doi:10.1186/s12968-016-0252-3); by lobe 24.2 upper, 6.7 middle, 23.1 lower, and 15.7 upper, 7.8 lingula, 22.5 lower. Upper lobes 47.7 and lower
  45.6 % of the whole are measured (11 people, J. Nucl. Med. 2013;54(suppl. 2):625); how each side divides is an assumption.
* **Calibres**: 25, 19 and 18.5 mm, between diastole and systole of 120 adults (doi:10.1186/s12968-016-0230-9). Those of the lobes, their courses and the beat, which is that of the aorta, are assumptions.

With the output of each group, the highest speed (95th percentile of the cells, cm/s) beside the published one, about 1 cm from the fork (`tests/test_net_speeds.py`):

| | trunk | right | left |
|---|---|---|---|
| 43 adults of 20-39 years | 89 (88 +- 17) | 87 (91 +- 18) | 90 (85 +- 26) |
| 44 of 40-59 | 86 (88 +- 16) | 85 (79 +- 15) | 87 (70 +- 16) |
| 39 of 60-80 | 83 (95 +- 29) | 81 (78 +- 23) | 83 (65 +- 23) |
| 19 of 39 (doi:10.1002/mrm.25326) | 85 (84 +- 12) | 83 (88 +- 17) | 85 (78 +- 16) |

Only the output and the shares of the lungs are taken from these people; no speed is fitted.

### A clot in the arteries of the lungs (`pulmonary_embolism`)

```python
sick = embolised(pulmonary_net(layers[0].record), "right", severity=0.7)
painted = paint_embolism(layers, sick)  # the clot is a filling defect, marked in `lesion`
regions = perfusion_behind(sick)  # for lung_xenon: less blood in this lung, more in the other
```

The clot fills 40 to 85 % of the artery over 60 mm, past the first branch, and takes the same share from every lobe of that lung. That a lung conducts blood as the open share of its artery, and that the output of the heart stays, are assumptions; the
flow of the net and the regions hold the same shares. Read the loss from `gas_exchange`: the dissolved image itself may get darker or brighter ([why](patient-branches.md)). No branches behind the lobes, so no clot at a segment and no wedge of dark lung.

### What a scan gives back

`acquire_volume_phase_contrast` of the whole chest at the peak of systole, 3 mm cells, `venc_cm_s=220`, TR 12 and TE 5 ms, one coil, no noise; volume flow over that of the net:

| | ascending | arch | descending |
|---|---|---|---|
| blood alone, all other tissue dark, flip 12 | 1.03 | 1.01 | 1.00 |
| blood with contrast agent (T1 200 ms), flip 20 | 0.99 | 0.96 | 0.99 |
| blood as it is, flip 12 | 0.93 | 0.89 | 0.94 |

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
| `ascending_aneurysm` | a spindle of 40 to 65 mm to the front and right | slower | - |
| `abdominal_aneurysm` | 30 to 70 mm below the kidneys with clot on the wall; needs `aortic_net` or `whole_aorta_net` | slower | - |
| `dissection_a`, `dissection_b` | a flap from the ascending aorta or behind the left subclavian artery to the diaphragm, a tear at both ends | a fast true lumen; a slow false one with a fifth to two fifths of the flow, of which 26 to 32 % runs back | see below |
| `coarctation` | the isthmus narrowed by 35 to 58 %; two collateral arteries above 0.5 | a jet; the collaterals carry a part | 1.6 and 3.1 m/s |
| `valve_stenosis` | - | a jet in the ascending aorta (`ValveJet`) from 45 to 20 % of the ring | 2.0 and 4.1 m/s |
| `bicuspid_valve` | - | a jet to the outer wall, 60 to 30 % of the ring | 1.6 and 2.9 m/s |

No disease loses blood: the net flow is solved for the changed lumen, and a jet adds none to any section. `4 v^2` gives the drop in mmHg.
A plaque goes into the net by [`vessel_disease`](patient-structure.md#aneurysm-and-plaque-vessel_disease): give it a `Jet`, make room with `cleared_chest(layers, {"thoracic_aorta": net})`,
and paint both with `paint_diseased_net(layers, "thoracic_aorta", net, plaques={"aorta": Plaque()})`.

The lumens of a dissection at 60 % of the flap, 5.6 l/min, severity 0, 0.5 and 1, beside 16 people at the coeliac artery (doi:10.1038/s41598-018-27249-9, table 3):

| | type A | type B | 16 people |
|---|---|---|---|
| peak speed, true lumen, cm/s | 103, 91, 77 | 114, 100, 102 | 112 +- 56 |
| peak speed, false lumen, cm/s | 50, 37, 30 | 61, 44, 33 | 51 +- 12 |
| false lumen, share of the net flow | 0.21, 0.23, 0.34 | 0.23, 0.29, 0.37 | 0.28 |
| false lumen, share of its flow that runs back | 0.26, 0.32, 0.27 | 0.28, 0.29, 0.28 | 0.23 +- 0.25 |
| true lumen, the same | 0, 0, 0 | 0, 0, 0 | 0.04 +- 0.13 |

A tear costs the pressure of 400 mm of open lumen (`Flap.tear_loss_mm`), and the shares of the lumens change over the beat (`Flap.swing`). Both numbers are chosen on that table, so it is a fit, not a prediction.
With cells of 1.6 to 3 mm the net share of the false lumen moves by up to 0.05 and no cell is faster than 1.5 m/s. An artery of the arch leaves from the lumen that holds more of its mouth;
in a mild type A the net share of the false lumen is 0.05 to 0.06 lower where the brachiocephalic artery leaves from it.

Limits: the ranges of severity are assumptions, and the ends of the net keep their shares, so neither heart nor organs answer to a disease. The flow has no inertia, so there is no vortex in an aneurysm. The flap does not move. The
history of the excitation follows the flow without the jet. Vessels and chambers beside a wide aorta are cut, not pushed away.
