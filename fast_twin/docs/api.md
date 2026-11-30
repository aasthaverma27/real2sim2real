# API reference

`from fast_twin import FastTwin` (in-process) · `from fast_twin.client import FastTwinClient, spawn_server` ·
`from fast_twin.pool import FastTwinPool`. Server/pool expose the same methods (`until` = predicate list).

## Construction
`FastTwin(config="g1_dex1.yaml", render=True, cache=True)`. The config is a path under
`configs/` or a dict. Shipped configs:

| config | description |
|---|---|
| `g1_dex1.yaml` | default: Dex1-1 on both arms |
| `g1_dex3.yaml` | Dex3 on both arms |
| `g1_mixed.yaml` | Dex1-1 left, Dex3 right |
| `g1_parallel.yaml` | generic parallel gripper on both arms |
| `g1_dex1_new_env.yaml` | default robot in the `new_env` scene |
| `g1_dex1_wbc.yaml`, `g1_dex3_wbc.yaml` | GR00T balance net in the loop |
| `g1_dex1_r2s2r_cameras.yaml` | R2S2R's fovy camera model |

## Episode
| call | returns / notes |
|---|---|
| `reset(seed, task, options)` | Returns obs: `{images, state, objects, instruction, task_meta, time}`. Same seed + task + options gives a bit-identical state. |
| reset `options` | `preset` (`nominal`, `r2s2r_matched`, `train`); `randomize` (override dict); `target`, `dest`, `distractors` (task variables); `lateral_jitter_m`; `gripper_u0`; `arm_q0`; `layout` (bool); `settle_s`; `instruction_index` |
| `observe(cameras, modes)` | Current obs. |
| `task_success()` | `{success, all, results, details, timed_out}`. Also fills the episode log. |
| `evaluate(preds)` | `{all, results: {pred: bool}, details}`. Predicates are tuples or strings. |
| `track(pred)` | Records event times for `before`/`ever`. |
| `episode_log()`, `save_episode_log(path)` | JSON: seed, task, layout, randomisation draws, commands, faults, events, outcome. |

## Control (real-robot order: left 7 then right 7, rad)
| call | notes |
|---|---|
| `command(arm_q, gripper_u, duration_s, until, profile, waypoints, gripper_native, abort_on_collision, compensate_sag)` | Returns `{reached, final_error, contacts, grasp, aborted_reason ∈ {None, collision, joint_limit, timeout}, sim_time, ticks, wall_s}`. `arm_q`: 14-D, `{arm: 7-D}`, or None (hold). `profile`: linear (default), minjerk or step. |
| `command_stream(Q[N,14], gripper_native_stream, gripper_u_stream)` | One target per 50 Hz tick, no interpolation; replays real-robot logs. |
| `command_native(vec)` | Real-robot vector: 16-D Dex1-1 or 28-D Dex3. Also `native_layout()`, `get_native_state()`, `split_native()`, `join_native()`. |
| `step(n_ticks)` | Hold the current targets. |
| `sag_offset(q14)` | Target offset that holds `q14` statically against gravity. |

Gripper: `u ∈ [0,1]` (0 closed, 1 open). Dex1-1 native = binary 0/1 (1 = open).
Dex3 native = 7 joint positions in MJCF thumb-first order.

## State
| call | notes |
|---|---|
| `get_robot_state()` | `q`, `dq`, `q_setpoint`, `q_target`, `tau`, `joint_names`, `tcp` (world/base), `grippers` (u, width, native, grasping, object, finger_forces) |
| `get_object_states()` | Keyed by object name: `{id, pos, quat, com, lin_vel, ang_vel, in_contact_with, grasped_by, category, parked}` |
| `is_grasping(arm)` | `(bool, object_id)` |
| `get_state()` / `set_state(blob)` | Bytes (~17 KiB). The restored continuation is bit-exact. |
| `inject(fault, ...)` | `drop_grasped(arm)`, `displace(obj, dx, dy, dyaw)`, `fail_next_close(arm)`, `perturb_object_pose(obj, sigma[, sigma_yaw])` |

## Kinematics
| call | notes |
|---|---|
| `fk(q, frame, ref, arm)` | `{pos, quat, mat}`. Frames: `tcp_left`/`tcp_right`, bodies, sites, cameras. `ref`: world or base (pelvis). |
| `jacobian(q, frame, ref, arm)` | 6×14 (or 6×7 with `arm`), [linear; angular]. |
| `joint_limits()` | |
| `check_collision(q, arm, margin)` | |
| `reachable_workspace(arm, n)` | |
| `fast_twin.ik.solve_ik(sim, arm, pos, quat=None, axis=None)` | Reference DLS IK. |

## Rendering
`render(cameras, modes)` returns `{cam: {rgb uint8, depth float32 (m), seg int32, K, T_world_cam}}`.
- **Cameras:** `head_left`, `head_right`, `head_pinhole`, `wrist_left`, `wrist_right`, rendered at 640×480.
- **seg values:** registry ids; -1 background, -2 robot, -3 left gripper, -4 right gripper.
- **T_world_cam:** OpenCV camera frame.
