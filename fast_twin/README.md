# Fast Twin

Headless MuJoCo twin of the Real2Sim2Real G1 setup that runs much faster than real
time and in parallel. It is built for training a tool-calling G1 agent.

It uses the same room, robot, cameras and objects as Real2Sim2Real, which it reads
from a local checkout and never modifies. On top of that it adds:
- tasks and success predicates;
- domain randomisation;
- deterministic resets and bit-exact save/restore;
- fault injection;
- swappable grippers: Dex1-1 (default), Dex3, mixed, and a generic parallel template;
- a ZeroMQ server and a multi-process pool.

## Getting started on your machine

The folder you received contains two directories. Keep them **side by side**:
`fast_twin` finds its dependencies in `../third_party`.

```
praveen_ws/
├── fast_twin/      # this repo (source, configs, tasks, tests, docs)
└── third_party/    # pinned checkouts, already downloaded (incl. Git LFS files):
    ├── real2sim2real/   @ 1cf3f54b  scenes, robot, cameras (read-only)
    ├── gr00t_wbc_src/   @ b042411   GR00T-WBC ONNX nets (base_mode: wbc)
    └── unitree_ros/     @ 157ff950  Dex1-1 source URDF
```

**Requirements:**
- Ubuntu 22.04 or later, x86_64;
- an NVIDIA GPU with its driver installed (headless EGL rendering; without a GPU,
  set `MUJOCO_GL=osmesa`);
- `git` and `git-lfs`;
- internet access the first time, to fetch `uv`, Python 3.12 and the pinned packages;
- about 6 GB free disk: 1.7 GB of sources, a 0.4 GB venv and a 2.4 GB model cache in
  `~/.cache/fast_twin`.

**Steps:**
1. Copy both folders to a local disk:
   ```bash
   mkdir -p ~/praveen_ws
   rsync -a /mnt/nas/praveen_ws/fast_twin /mnt/nas/praveen_ws/third_party ~/praveen_ws/
   cd ~/praveen_ws/fast_twin
   ```
2. Install. This creates `./.venv` with the locked packages and reuses the checkouts
   in `../third_party`; nothing is re-cloned. It then builds the model caches and
   runs `doctor.sh`.
   ```bash
   bash install.sh --with-wbc
   ```
   `--with-wbc` enables `base_mode: wbc` and parity test P4.
3. Load the WBC model path in every new shell, then run the tests:
   ```bash
   source .env.wbc
   MUJOCO_GL=egl .venv/bin/python -m pytest -q             # 66 tests, ~1 min
   MUJOCO_GL=egl .venv/bin/python -m pytest -q -m slow     # parity P4, ~1.5 min
   ```
4. Optional: run `MUJOCO_GL=egl .venv/bin/python bench.py` for the benchmarks and
   `MUJOCO_GL=egl .venv/bin/python scripts/soak.py --n 8 --minutes 60` for the soak test.

**Note:** the NAS stores every file with mode 0777 and without symlinks, so
`git status` in the `third_party` checkouts may report mode changes after copying.
The file contents are unchanged. To silence it:
`git -C ../third_party/<repo> config core.fileMode false`.

## Install / check
```bash
bash install.sh                # uv venv (Python 3.12) + requirements.lock + R2S2R checkout + doctor
bash install.sh --with-wbc     # + NVIDIA GR00T-WBC ONNX nets (base_mode: wbc, parity test P4)
bash doctor.sh                 # environment check (exit code = failures)
```

## Use
```python
from fast_twin import FastTwin
sim = FastTwin("g1_dex1.yaml")                      # ~0.4 s from the compiled-model cache
obs = sim.reset(seed=123, task="T1_fruit_to_basket", options={"preset": "train"})
res = sim.command(arm_q=q14, gripper_u={"left": 1.0, "right": 0.0}, duration_s=1.5)
sim.evaluate(["in(mango, basket)", ("gripper_empty", "right")])
blob = sim.get_state(); sim.set_state(blob)         # bit-exact branching
```
```python
from fast_twin.pool import FastTwinPool            # imports pyzmq/msgpack/numpy only
with FastTwinPool(n=8, config="g1_dex1.yaml") as pool:
    obs = pool.reset(seeds=range(8), task="T7_simple_pick_place")
```
See `docs/api.md` for the API reference. Scripted examples:
`python examples/t1_pick_place.py --config g1_dex3.yaml --task T7_simple_pick_place --seeds 0 1 2`.

## Tasks
| Task | Description |
|---|---|
| T1 | fruit → basket |
| T2 | table fruit → plate |
| T3 | two fruits, in order |
| T4 | apple → basket (`new_env`) |
| T5 | handover |
| T6 | T1 + 3–5 distractors |
| T7 | simple pick and place (first real-lab task): table object → basket or plate |

## Conventions
- **Arm vector:** 14-D in the real-robot order, left 7 then right 7, in radians.
- **Native vectors:** 16-D for Dex1-1 (`G1_DEX1_CONFIG`) and 28-D for Dex3
  `[L arm, L hand, R arm, R hand]`; see `native_layout()`.
- **Gripper:** `u ∈ [0, 1]` (0 = closed). The Dex1-1 native command is binary (1 = open).
- **Arm control:** like the real robot under GR00T-WBC — linear interpolation and PD,
  no gravity compensation, so the arms sag. `compensate_sag=True` reaches the targets.
- **TCP frame:** +x is the approach axis and y is the closing axis.
- **Base frame:** the pelvis.
- **Camera frame:** OpenCV.

## Tests, parity, benchmarks
```bash
MUJOCO_GL=egl python -m pytest -q          # 66 tests
MUJOCO_GL=egl python -m pytest -q -m slow  # parity P4 (needs --with-wbc)
python scripts/parity_report.py            # -> docs/parity_report.md
python bench.py                            # spec section 8 metrics incl. 1/8-instance pool
python scripts/soak.py --n 8 --minutes 60  # acceptance 5
```
Docs:
- `docs/BUILD_REPORT.md`
- `docs/architecture.md`
- `docs/known_limitations.md`
- `docs/add_a_{gripper,task,robot}.md`
- `docs/add_an_object_or_scene.md`
