# Add a gripper

1. **Parallel jaw:** copy `configs/grippers/parallel_generic.yaml` and edit stroke,
   force, finger geometry, mount and TCP. No code is needed.
2. **Anything else:** add a module in `fast_twin/grippers/` that subclasses
   `Gripper`, decorated with `@register("my_type")`, and import it in
   `grippers/__init__.py`. Implement:
   - `build(spec)`: add bodies, joints and actuators under
     `spec.body(self.arm_cfg["attach_link"])`, plus pad geoms and the
     `tcp_<arm>` site (+x = approach axis, y = closing axis). Optionally add a
     `wrist_<arm>` camera, or use `wrist_camera: {source: robot}`.
   - `bind(model)`: fill `self.ids` (bodies, geoms, `pad_geoms` per finger
     group, `qpos_adr`, actuators, `tcp_site`).
   - `u_to_ctrl(u)`, `ctrl_speed()`, `measured_u(data)`, `width(data)`,
     `native_to_u()`, `u_to_native()`. `n_native` > 1 means a multi-DoF native
     command (also implement `native_to_ctrl` and `native_names()`).
   - Override `strip(spec)` only if the robot's default hand must stay (see `dex3.py`).
3. Select it per arm in a top-level config:
   `grippers: {left: grippers/my.yaml, right: grippers/dex1_1.yaml}`.
   `tests/test_grippers.py` shows the checks a new gripper should pass.
