# G1 + Dex3 shoe packing on the Fast Twin: working notes (g1-shoepicker)

Owner decisions (2026-11-29): thumb-index pinch preset; retail goal (both shoes on their sides, soles against the two
long walls, heel-to-toe); R2S2R room; base_mode wbc; Sudhir's shoe/box physics; camera-only, AR5-like tools.

## Layout
- `configs/g1_dex3_shoe.yaml` -> `scenes/shoe_table_env.yaml` (R2S2R new_table_env, fruit removed, Sudhir's shoe pair v1 and
  umi_box_v2 attached from `assets/shoe/shoe_objects.xml`, made by `shoe/extract_assets.py`).
- Pinch preset: `configs/grippers/dex3_pinch.yaml` (fit: `dev/pinch_fit.py`).
- Tools: `python -m shoe.tools <session> '<json>'`; scripted run: `dev/scripted.py SEED`; contact sheet: `dev/sheet.py`.
- Venv: own `.venv` (fast_twin lock + mink 1.3.0). Run with `PYTHONPATH=$PWD MUJOCO_GL=egl .venv/bin/python ...`.
  The EGL error printed at interpreter exit is harmless (renderer teardown).

## Findings
- Reach: G1 pinch TCP covers ~0.15-0.40 m forward of the pelvis; free rotation about the closing axis is what makes the
  far points reachable.
- Perception (head stereo + wrist depth, ICP): box <= 2 mm; shoes 1-15 mm (median ~5 mm) after pairing L/R models and
  dropping wrist points < 0.32 m (own hand).
- Pinch on the box-facing collar wall: holds the shoe (8.5 N/pad; 0.267 kg).
- A single pinch is one point of support: the lifted shoe hangs with its centre of mass under the pinch (pitched ~30 deg
  toe down at the grasp pose); only its heading (about the vertical) can be controlled in the air. An in-air roll left the
  shoe 27 deg off lying. Orientation changes have to be floor-supported, or the grasp needs a second contact.

## 2026-11-30 status
- Pinch (thumb-index): grasp 4/8 tries over 4 layouts; floor-supported place blocked by reach for the toe-away shoe (hand
  needed 4-10 cm beyond reach at the far end of the box).
- Tripod (thumb vs index+middle, `configs/g1_dex3_shoe_tripod.yaml`, select with G1SHOE_CONFIG): holds orientation better
  but the shoe still pitches in the grip (finger contacts only ~2.6-4 cm apart). Single-shoe place: 0/3 layouts; the lowering
  is stopped by contact at 34-55% of its path and the shoe is released propped/tilted. Camera fit of the held shoe is
  poor (62-69% inliers), so the grasp transform cannot be corrected reliably.
- Heel-away shoes: collar wall ~0.36 m ahead of the pelvis, at the edge of G1 reach for every grip.

## 2026-11-30 later: pinch, upright task (G1SHOE_TASK=upright)
- New: WBC torso lean (FastTwin.wbc_rpy; pitch 0.45 -> ~19 deg torso, +4 cm reach), diagonal lift, 1-D swing-angle camera fit
  of the hanging shoe (perception.fit_swing; ~2 cm / 3 deg of truth), toe-contact swing.
- Across-box layout: every hand pose for the levelling swing is ~9-23 cm out of reach (90 deg hand turn). Dropped.
- Along-box layout: lift/carry/toe-down/level all reachable now, but the pinched shoe hangs rolled ~20 deg (wider than
  standing); two upright shoes leave 1.9 cm lateral slack in the box, so the hanging shoe meets a wall and shoves the box
  5-8 cm. Debug with G1SHOE_DEBUG=1 (ground truth per stage in the place result).

## 2026-11-30 afternoon: pinch upright sweeps
- dff49cc: first full success (seed 1). Sweep 1 (seeds 2-11): 0/10. Sweep 2 (seeds 1-11, upright prior in perception,
  solver errors caught, re-look before the 2nd grasp): 0/11 (seed 1 now fails: 2nd grasp off by ~5 cm after the re-look).
- Nearly all failures involve the shoe whose heel ends at the far end of the box: its collar wall (grasp) and the end of
  the levelling swing are at x ~0.36-0.40 from the frame origin, the edge of G1 reach; toe-toward shoes are also seen
  ~2 cm too far forward (camera crops their near end).
- Found: the pelvis steps ~5 cm forward during the tool reset (arms start at the ready pose; WBC re-settles), so the
  robot already stood ~7.5 cm (pelvis) from the table edge. Standing 2.5/5 cm closer (configs/g1_dex3_shoe_close.yaml,
  G1SHOE_CLOSER) moves the box 12/30 mm during reset; cause not found yet.
