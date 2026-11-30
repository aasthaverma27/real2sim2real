# Known limitations

## Fidelity
- **Fixed base (default) does not sway or yield.** The balancing robot moves its
  torso by up to about 1 cm as the arms move, and leans several cm when the hand
  pushes on the table. With the welded base, P4 TCP error is 5-19 mm in free space
  and up to 57 mm in contact; grasp-outcome agreement is 8/10. Use `base_mode: wbc`
  (configs `*_wbc.yaml`) for R2S2R/real-robot-faithful dynamics: 1-4 mm, 10/10,
  ~30x real time instead of ~75x.
- **Arms sag under gravity, as on the real G1.** GR00T-WBC sends no feed-forward
  torque, so raw joint targets are not reached; the elbow settles about 0.08 rad
  low. Use `compensate_sag=True` or `sag_offset()`. The weight of a held object is
  not included in the offset.
- **Friction cone = R2S2R's (pyramidal, impratio 1).** Elliptic/impratio 10 grasps
  more robustly in scripted tests (78 % vs 58 %) but moves contact trajectories by
  up to 5 cm against R2S2R. It is available via `physics: {cone: elliptic, impratio: 10}`.
- **Rigid objects.** Plush toys (octopus, unicorn) are rigid convex hulls: they
  squirt out of a squeeze and rocking ones settle slowly. Real fruit is slightly
  compliant.
- **Dex1-1 has no official MJCF.** It is converted from Unitree's official URDF
  (`g1_29dof_mode_15_with_dex1_1`). The 120 N force limit and pad contact
  parameters are not measured. The wrist camera is R2S2R's CAD mount (owner decision).
- **Measured WBC stance.** The pelvis is measured from R2S2R's in-process controller
  (0.746 m high, 8 cm behind the scene spawn), not from the real robot. Its
  descriptor (`g1_cad.yaml`) uses `ang_vel_scale` 0.5, while NVIDIA's deployed
  config uses 0.25; the two may stand slightly differently.
- **Object scale is not randomised**, because MuJoCo meshes are fixed after compile.
  Mass, friction, gains, latency, lights, materials, cameras and noise are.

## Cameras
- **Default intrinsics are the measured calibrations** (calib/*.yaml, including the
  principal-point offsets). They differ from R2S2R's fovy-only model by 2-23 px;
  `render.intrinsics: r2s2r_fovy` reproduces R2S2R's model exactly (P3).
- **Lens distortion is not applied** (D coefficients are stored but unused). R2S2R
  measured the published head stream as effectively pinhole. The wrist fisheye remap
  is still TODO.
- **No Gaussian-splat background** (off by default in the spec). The hook is a
  separate renderer; not implemented.

## Sleeping and contacts
- **Island sleeping, sleep_tolerance 0.01.** Objects slower than about 1 cm/s freeze
  until touched. Contacts of sleeping bodies are reported through a geometric
  fallback (<= 3 mm). `get_state()` wakes all bodies, so the live and restored
  continuations stay bit-identical.
- **Contact excludes.** Contacts are excluded between torso and shoulder links, and
  between wrist roll and wrist yaw. These are convex-hull artifacts that also exist
  in R2S2R, but R2S2R does not abort on them.

## Tasks
- **Scripted baselines are not policies.**
  - T1 succeeds about 58 % (Dex1-1, pyramidal cone).
  - T7 to the plate is low because the plate is always on the robot's left
    (R2S2R swap_prob 1.0), so right-side fruit needs a cross-body reach or a handover.
  - T5 has no scripted handover.
- **T6:** when 3-5 distractors don't fit on the plate, the overflow goes to the
  table; if there is still no room it is parked (logged). Reset p95 is 0.12 s.
- **T4 (new_env)** uses the new_table_env WBC rest pose for the arms; new_env ships
  no spawn_pose.json.

## Performance
- **Pool scaling** on the dev PC (i7-12700K, 8 P-cores + 4 E-cores, shared):
  - physics 6.1x for 8 instances;
  - 4-camera renders 3.5x (one GPU, plus about 108 MB of images per round over ZeroMQ).
  - Pinning is topology-aware: one P-core per instance first.
- **Compiled-model cache** at `~/.cache/fast_twin`: about 0.4 GB per config, LRU, 6 kept.
