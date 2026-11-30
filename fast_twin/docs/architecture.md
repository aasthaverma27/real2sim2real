# Architecture

```
configs/*.yaml ──> util.load_config ──> builder.build_model ──(.mjb cache)──> MjModel
   robot / scene / grippers / cameras / physics       │
                                                      ▼
                                               sim.FastTwin
  ┌───────────── per instance (one process) ──────────────────────────────────┐
  │ reset(): domain randomisation (randomize.py) → layout (layout.py, R2S2R    │
  │          ports) → spawn/home → adaptive settle → task vars, predicates     │
  │ command()/command_stream(): 50 Hz setpoint interpolator → PD actuators    │
  │          (GR00T arm gains, no gravity comp) → mj_step x10 (2 ms)          │
  │          [base_mode: wbc → GR00T balance net drives legs+waist, wbc.py]   │
  │ render(): EGL, measured intrinsics, rgb/depth/seg + K, T_world_cam        │
  │ predicates.py (in/on/lifted/.../before/ever), events per tick             │
  │ get_state/set_state: mjSTATE_INTEGRATION + randomised model params        │
  │          + controller/WBC/RNG/task state (msgpack)                       │
  └───────────────────────────────────────────────────────────────────────────┘
        ▲ server.py (ZeroMQ REP, msgpack + raw numpy frames)
        │
  client.py (pyzmq/msgpack/numpy only)  ◄── pool.py (N processes, topology-aware pinning)
```

## Key design decisions
- **Single source of truth = Real2Sim2Real.** The robot, its CAD camera rig, the
  objects and the scenes come from R2S2R's `scene_wbc.xml`, read through MjSpec and
  never modified. P1 kinematic parity is exact by construction.
- **Grippers are plug-ins** (`fast_twin/grippers/`): `strip()` the default hand, then
  `build()` bodies/actuators/pads/TCP into the spec, `bind()` ids. Selected per arm by
  config.
- **Arm control = what the real robot gets.** GR00T-WBC passes upper-body targets
  through linear interpolation to motor PD (kp 100/100/40/40/20/20/20, kd 5/5/2/2/2/2/2)
  with zero feed-forward. So the arms sag under gravity. `compensate_sag=True` adds the
  static gravity torque as a target offset, which is also possible on the real robot.
- **Base:** `fixed` (default, fast) welds pelvis, legs and waist at the measured WBC
  stance. `wbc` runs NVIDIA's balance net in the loop, which matches R2S2R's torso
  sway and yielding to a few mm.
- **Speed:**
  - Island sleeping for resting objects, with sleep_tolerance 0.01. Edits use a
    hard wake: getState → resetData → setState.
  - Compiled models are cached as .mjb (LRU, 6 files).
  - Offscreen framebuffer sized to the cameras.
  - Zero-copy array transport.
- **Determinism:**
  - Every random draw comes from seed-derived generators: layout = R2S2R's stream,
    task, spawn, physics, visual, render noise, episode.
  - Static body poses are set before mj_resetData, because the sleep pipeline
    caches them.
