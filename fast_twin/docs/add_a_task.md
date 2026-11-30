# Add a task

Drop a YAML file into `tasks/` (see the `T*.yaml` files):

```yaml
id: T8_my_task
scene: new_table_env                 # must match the sim's scene
variables:                           # drawn in order from the task RNG; options override
  target: {choice: [mango, apple]}
  dest:   {choice: [basket, plate]}
distractors: {from: [kiwi, grapes], count: [1, 2]}   # optional
present: ["{target}"]                # on the plate (plate/basket scenes); rest parked
table_items: []                      # start on the table instead (robot-frame region below)
table_region: {fwd: [0.22, 0.38], left: [-0.30, 0.30]}
layout: {preset: r2s2r_matched}      # default randomisation preset
instructions: ["put the {target} in the {dest}"]
success: ["in({target}, {dest})", "not_grasped({target})"]
max_sim_time_s: 60
arms: [left, right]
```

Predicates:
- in, on, lifted, upright, grasped, not_grasped, gripper_empty, near,
  left_of, right_of, not, before, ever.
- Tolerances are in `configs/predicates.yaml`.
- Order constraints use `before(P1, P2)`.
