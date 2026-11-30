# Add an object or a scene

**Object in an existing scene.**
1. Add it to the scene MJCF the same way Real2Sim2Real does: a body with a free
   joint, a visual mesh and convex collision meshes. The usual route is
   R2S2R's object pipeline, which also estimates density and friction.
2. Register it in `configs/scenes/<scene>.yaml` under `objects:` with:
   - `id` (stable; it is the segmentation value),
   - `body`, `name`, `category`, `color`, `aliases` (used in instructions and lookups),
   - `role`: `object`, `container` (in() uses its interior box) or `support` (on()).
3. To shuffle it on the plate in plate/basket scenes, add it to `fruits` in a
   layout override (`randomization.yaml → layout`). Otherwise place it with a
   task's `table_items`.

**New scene.**
1. Build it with Real2Sim2Real: it produces `scenes/<name>/mujoco/wbc/scene_wbc.xml`
   with the robot in it.
2. Write `configs/scenes/<name>.yaml` containing `r2s2r_scene`, `mjcf`, `objects`,
   and either `layout` (layout_random.json semantics) or `table_layout`
   (TableRandomizer semantics), plus `spawn_pose`.
3. Measure the WBC stance with `scripts/measure_wbc_stance.py <name>`.
4. Add a top-level config with `extends: g1_dex1.yaml` and `scene: scenes/<name>.yaml`.
