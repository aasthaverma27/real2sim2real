# Fast Twin build report

**Date:** 2026-11-20.

**Machine:** dev PC — i7-12700K (8 P-cores + 4 E-cores, 20 threads), RTX PRO 6000
Blackwell, 62 GiB RAM. The machine is shared, with load average 5-60 during work.

**Software:** Python 3.12.13, MuJoCo 3.12.0 (the same version as Real2Sim2Real).

**Sources:**
- Real2Sim2Real @ 1cf3f54b;
- unitree_ros @ 157ff950 (Dex1-1, BSD-3);
- GR00T-WholeBodyControl @ b042411 (ONNX nets for base_mode: wbc and the P4 reference).

The acceptance runs (spec §11) are for the owner's RTX 5090 machine.

## What was verified
| Area | Result |
|---|---|
| Tests | 66 pass (`pytest`), plus parity P4 under `pytest -m slow` |
| API | reset/command/command_stream/render/evaluate/get_state/set_state/inject/fk/jacobian/check_collision/reachable_workspace; server + pool return the same results as in-process, bit-identical |
| Determinism | same seed + task + options gives a bit-identical state, in a fresh process or after any history; restored branches are bit-exact (incl. randomised parameters, WBC history, RNGs) |
| Grippers | Dex1-1 (default), Dex3, mixed (Dex1-1 L / Dex3 R), generic parallel, switched by config only; the scripted T1 example succeeds with each |
| Tasks | T1–T7 (T7 = simple pick and place, the first real-lab task); predicates have positive and negative tests |
| Rendering | EGL headless; K/T/depth consistency 0.3 mm (table-plane unprojection); principal-point sign verified |

## Parity with Real2Sim2Real (`docs/parity_report.md`)
| Test | Result | Criterion |
|---|---|---|
| P1 kinematics, 200 configs, 15 links + 5 cameras | 0.000 mm, 5e-6° | ≤ 1 mm, 0.1° ✅ |
| P2 layouts, 50 seeds, `r2s2r_matched` (R2S2R's own randomiser) | 50/50 identical | identical ✅ |
| P3 cameras, `r2s2r_fovy` intrinsics | 6e-7 px | ≤ 1 px ✅ |
| P4, `base_mode: wbc` (GR00T balance net) | TCP RMSE 1.2–3.8 mm free space, 1.2–4.5 mm in table contact; grasp outcomes 10/10 | ≤ 1 cm; ≥ 9/10 ✅ |
| P4, `base_mode: fixed` (default) | 5–19 mm free space, 9–57 mm in contact; grasp outcomes 8/10 | ❌ (the welded torso cannot sway or yield) |
| P5 native layouts | 16-D Dex1-1 and 28-D Dex3: names match, exact round trip | exact ✅ |

**About the P4 reference.** It is Real2Sim2Real's own in-process WBC loop
(`scripts/realsim/run_wbc.py` `Wbc`, NVIDIA's ONNX nets), imported unmodified, on
R2S2R's scene. I did not record logs with the full DDS + container stack; the
streams are 10 scripted reaches plus 10 scripted grasps.

## Benchmarks (`bench.py`; quiet machine, load average 5)
| Metric | Result | Target |
|---|---|---|
| Physics, 1 core (rest / arms moving) | 122x / 76x real time | ≥ 20x ✅ |
| Physics, `base_mode: wbc` | 30x | (≥ 20x) ✅ |
| 3 s motion + 4-camera RGB/depth/seg at 640×480 | 0.062 s | ≤ 0.25 s ✅ |
| Reset (T1); T6 p95 / worst | 0.045 s; 0.12 / 0.15 s | ≤ 0.2 s ✅ |
| get_state / set_state | 0.28 / 0.46 ms | ≤ 10 ms ✅ |
| RAM per instance (pool) | 0.73–1.1 GiB | ≤ 2 GiB ✅ |
| VRAM, 8 instances | 2.58 GB (322 MiB each) | ≤ 4 GB ✅ |
| Pool scaling 1 → 8: physics / full rounds incl. 4-camera renders | 6.1x / 4.7x | near-linear ⚠ (8 P-cores + 4 E-cores; one GPU) |
| Soak, 8 instances, 60 min | 79,792 episodes; 0 errors; deterministic; RSS −2.7 % mean / +4.3 % worst | 1 h, ≤ 5 % growth ✅ |

**Soak** (`scripts/soak.py --n 8 --minutes 60`; mixed T1–T7 with nominal/train/r2s2r_matched presets; `docs/soak_report.json`):

| Metric | Result |
|---|---|
| Episodes | 79,792 |
| Errors / crashes | 0 / 0 |
| Fixed-seed reset checks | every one bit-identical |
| RSS from the 6-min warm-up baseline | −2.7 % mean, +4.3 % worst instance |
| Second-half slope | ≤ 0.45 MiB/min |
| Pass? | **PASS** |

Two fixes got it there:
- an unbounded per-object-subset layout cache, now an LRU of 24 entries;
- server allocator settings: a fixed 1 MB glibc mmap threshold and `malloc_trim`
  every 50 requests.

## Deviations from the spec / decisions
1. **Arm tracking.** No gravity compensation (owner: "match real conditions").
   GR00T-WBC sends zero feed-forward torque, which is confirmed in NVIDIA's source
   and by R2S2R's recorded rest pose (elbow −0.417 for a −0.5 target).
   - The default profile is linear, like GR00T's upper-body interpolation.
   - `fit_tracking.py` confirms: no lag, gravity compensation 0, kp ×1.0 are optimal
     (joint RMSE 0.0096 rad).
   - `compensate_sag=True` is available.
2. **Base pose.** The default base is the measured WBC stance: pelvis 0.746 m, 8 cm
   behind spawn, waist pitched 4°. Before this it was the scene spawn pose at 0.793 m.
3. **Optional `base_mode: wbc`.** Added beyond the spec's fixed base, because P4
   cannot pass with a welded torso.
4. **Friction cone = R2S2R's** (pyramidal, impratio 1). Elliptic is opt-in
   (more robust grasps, but not R2S2R-faithful).
5. **Speed choices.** Island sleeping (tolerance 0.01), contact excludes for
   convex-hull artifacts, and adaptive settle at reset.
6. **Not done.**
   - Object scale randomisation (meshes are fixed after compile).
   - Lens-distortion rendering.
   - Gaussian-splat background.
   - A working AR5 config: a stub is provided.
7. **Dex1-1.** Converted from Unitree's official URDF (no official MJCF exists).
   - The native command is binary, 1 = open.
   - The wrist camera is R2S2R's mounted camera (owner decision).
8. **Camera intrinsics.** The default is the measured calibration; R2S2R's fovy
   model is a config option.

## Open issues
- Re-run `bench.py` and `scripts/soak.py --minutes 60` on the 5090 machine (pool
  scaling depends on the CPU).
- The base mode (fixed vs wbc) is left to the owner, to configure downstream.
- Confirm the Dex1-1 force limit and pad friction on hardware; record real-robot
  logs for P4 against the real arm (`command_stream` replays them).
- The paired-seed T1 outcome agreement (acceptance 6) needs the consumer's tool layer.
