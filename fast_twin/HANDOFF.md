# Fast Twin — handoff to the consuming agent

The simulator is complete. Everything below was run on the dev PC (i7-12700K,
RTX PRO 6000). Please re-run it on the RTX 5090 machine; that is acceptance
step 1 (spec §11). Results and deviations: `docs/BUILD_REPORT.md`.

## 1. Install and check (acceptance 1)
See README.md → "Getting started" for copying the folders to your machine.
```bash
cd fast_twin
bash install.sh --with-wbc      # uv venv (Py 3.12) + requirements.lock + Real2Sim2Real @1cf3f54b + GR00T ONNX nets
bash doctor.sh                  # must end with "0 check(s) failed"
MUJOCO_GL=egl .venv/bin/python -m pytest -q            # 66 tests
MUJOCO_GL=egl .venv/bin/python -m pytest -q -m slow    # parity P4 (WBC mode)
```
- No CUDA compilation is needed. Rendering is EGL; if there is no GPU, use
  `MUJOCO_GL=osmesa`.
- The compiled models are cached in `~/.cache/fast_twin`: about 0.4 GB each,
  6 kept, LRU. `$FAST_TWIN_CACHE` / `$FAST_TWIN_CACHE_MAX` override that.

## 2. Benchmarks (acceptance 2)
`MUJOCO_GL=egl .venv/bin/python bench.py` prints every section-8 metric, including
the 1- and 8-instance pool. Numbers from the dev PC are in BUILD_REPORT.
Pool scaling depends on the CPU: instances are pinned one per physical core,
fastest cores first.

## 3. Parity (acceptance 3)
`python scripts/parity_report.py` writes `docs/parity_report.md`.
- **P1, P2, P3, P5:** pass with the default config.
- **P4:** passes with `base_mode: wbc`, the `*_wbc.yaml` configs (1–4.5 mm, grasp
  outcomes 10/10). With the fixed base it does not pass (5–57 mm, 8/10), because the
  welded torso cannot sway or yield.

## 4. Gripper swap by config only (acceptance 4)
| config | grippers | native vector |
|---|---|---|
| `g1_dex1.yaml` (default) | Dex1-1 / Dex1-1 | 16-D `G1_DEX1_CONFIG` |
| `g1_dex3.yaml` | Dex3 / Dex3 | 28-D `[L arm, L hand, R arm, R hand]` |
| `g1_mixed.yaml` | Dex1-1 / Dex3 | 22-D interleaved |
| `g1_parallel.yaml` | generic parallel template | 16-D |

`examples/t1_pick_place.py --config <cfg>` is a scripted T1 example that uses only
`command` and `fk`/`jacobian` (via the reference IK). It succeeds with every config;
the success rate is that of a scripted baseline (≈ 50–80 %).

## 5. Soak (acceptance 5)
`MUJOCO_GL=egl .venv/bin/python scripts/soak.py --n 8 --minutes 60`
- It writes `docs/soak_report.json`.
- It passes when RSS growth after warm-up is ≤ 5 %, with no crashes and every
  fixed-seed reset bit-identical.

## 6. Choices left to you (configure downstream)
| Choice | Options |
|---|---|
| Base | `base_mode: fixed` (default, ≈75x real time) or `wbc` (GR00T balance net in the loop, ≈30x, R2S2R/real-faithful incl. contact yielding): `robot: {base_mode: wbc}` or the `*_wbc.yaml` configs |
| Arm targets | raw (sag like the real G1) or `command(..., compensate_sag=True)`; config `tracking.compensate_sag` |
| Interpolation | `tracking.profile`: `linear` (= GR00T-WBC), `minjerk`, `step`; or stream your own targets at 50 Hz with `command_stream` |
| Friction | `physics.cone: pyramidal` (= R2S2R, default) or `elliptic` + `impratio: 10` (more robust grasps, not R2S2R-faithful) |
| Camera model | `render.intrinsics: calib` (measured, default) or `r2s2r_fovy` (= R2S2R) |
| Randomisation | `reset(options={"preset": "nominal" / "r2s2r_matched" / "train"})`, per-episode `options["randomize"]` overrides; ranges in `configs/randomization.yaml` |

## 7. What the tool layer needs
- **API:** `docs/api.md`. Conventions: 14-D arm in real-robot order; gripper `u ∈ [0,1]`
  (0 = closed); TCP +x = approach and y = closing axis; base frame = pelvis;
  camera frame = OpenCV.
- **Kinematics:** `fk`, `jacobian` (6×14 or 6×7), `joint_limits`, `check_collision`,
  `reachable_workspace`, `sag_offset`, and `fast_twin.ik.solve_ik` (reference DLS IK).
- **Predicates for checking `done` claims:** `evaluate(...)` and `task_success()`.
  Faults for recovery data: `inject("drop_grasped" | "displace" | "fail_next_close" |
  "perturb_object_pose", ...)`.
- **Parallelism:** `FastTwinPool(n, config)`, or `fast_twin.server` +
  `fast_twin.client.FastTwinClient`. The client imports only pyzmq/msgpack/numpy and
  returns arrays as read-only views (`copy_arrays=True` for copies).
- **Tasks:** T1–T7. T7 = simple pick and place, the first real-lab task.

## 8. Not done / open
See `docs/known_limitations.md`. In short:
- not done: lens distortion, the splat background, object-scale randomisation, a
  working AR5 config (stub only);
- the Dex1-1 force/pad parameters are not measured on hardware;
- paired-seed T1 agreement with R2S2R (acceptance 6) needs your tool layer.
