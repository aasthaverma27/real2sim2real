# Add a robot

Fast Twin's core reads everything robot-specific from `configs/robots/<robot>.yaml`:
- root/free joint, base pose, frozen joints;
- per-arm joint chains, attach links and default hand;
- real-robot arm order, PD gains, gravity compensation;
- home pose, camera renames, contact excludes.

The robot's body tree comes from the scene MJCF. See
`configs/robots/ar5_bimanual_stub.yaml` for an annotated stub for the ROKAE AR5
bimanual setup. Steps:
1. Put the robot into a scene MJCF, e.g. by converting the vendor URDF and merging
   it with Real2Sim2Real's `scripts/add_robot.py`.
2. Write the robot YAML.
3. Pick grippers: `parallel_generic.yaml` is the template.
4. Fit tracking gains with `scripts/fit_tracking.py` against logs from the real arm.
5. Run the generic tests (API, determinism, grippers) with the new config.
