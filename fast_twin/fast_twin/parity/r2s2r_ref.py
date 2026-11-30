"""Real2Sim2Real reference simulator for parity tests (P1, P2, P4).

Runs Real2Sim2Real's own in-process whole-body-controller loop
(scripts/realsim/run_wbc.py: its `Wbc` class = NVIDIA GR00T balance/walk ONNX
nets driven from MuJoCo state) on Real2Sim2Real's own scene_wbc.xml, imported
unmodified. Arm/hand targets are fed per 50 Hz control tick; every 2 ms physics
step applies tau = kp (target - q) - kd qdot (no gravity compensation), exactly
as run_wbc.py and the DDS bridge do.

Needs onnxruntime and the two ONNX nets (NVIDIA Open Model License, fetched with
`git lfs pull` from NVlabs/GR00T-WholeBodyControl); set $RS_WBC_MODELS to their dir.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

from ..util import PKG_ROOT, r2s2r_root


def default_wbc_models():
    for c in [os.environ.get("RS_WBC_MODELS", ""),
              PKG_ROOT.parent / "third_party/gr00t_wbc_src/decoupled_wbc/sim2mujoco/resources/robots/g1/policy",
              PKG_ROOT / "third_party/gr00t_wbc_src/decoupled_wbc/sim2mujoco/resources/robots/g1/policy"]:
        if c and (Path(c) / "GR00T-WholeBodyControl-Balance.onnx").is_file():
            return str(c)
    raise FileNotFoundError("GR00T WBC ONNX nets not found; set RS_WBC_MODELS")


class R2S2RReference:
    def __init__(self, scene="new_table_env", robot="g1_cad", wbc=True):
        root = r2s2r_root()
        os.environ["RS_WBC_MODELS"] = default_wbc_models()
        for p in (str(root), str(root / "scripts"), str(root / "scripts" / "realsim")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from robosnap.realsim import load_robot
        self.spec = spec = load_robot(robot)
        self.scene_dir = root / "scenes" / scene
        self.model = m = mujoco.MjModel.from_xml_path(str(self.scene_dir / "mujoco/wbc/scene_wbc.xml"))
        self.data = mujoco.MjData(m)
        self.adr = spec.joint_addr(m)
        self.kp, self.kd = spec.gains()
        self.default = spec.default_pose()
        sp = self.scene_dir / "spawn_pose.json"
        if sp.exists():
            elbow = json.loads(sp.read_text()).get("wbc_default_elbow")
            if elbow is not None:
                for side in ("left", "right"):
                    i = next(k for k, n in enumerate(spec.body_joints) if n.startswith(f"{side}_elbow"))
                    self.default[i] = float(elbow)
        self.lo, self.hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        self.decim = int(round(0.02 / m.opt.timestep))
        self.use_wbc = wbc
        self.height = float(spec.wbc.get("default_height", 0.74))
        self.arm_idx = np.r_[15:22, 22:29]          # body_joints indices of L/R arm
        self.wbc = None
        self.stand()

    def stand(self):
        """run_wbc.py stand(): default stance, feet on the floor."""
        m, d, a = self.model, self.data, self.adr
        mujoco.mj_resetData(m, d)
        d.qpos[a["body_q"]] = self.default
        d.qpos[a["hand_q"]] = 0.0
        mujoco.mj_forward(m, d)
        robot = {int(m.jnt_bodyid[j]) for j in range(m.njnt)}
        low = np.inf
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) not in robot or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = int(m.geom_dataid[g])
            V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            low = min(low, float((V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min()))
        d.qpos[a["base_q"] + 2] += 0.002 - low
        mujoco.mj_forward(m, d)
        from run_wbc import Wbc
        self.wbc = Wbc(self.spec) if self.use_wbc else None
        if self.wbc is not None:
            self.wbc.default = self.default.copy()
        self.target = self.default.copy()
        self.hand_target = np.zeros(self.spec.n_hand)

    def tick(self, arm_q14=None, hand_q14=None):
        """One 50 Hz control tick (10 physics steps)."""
        m, d, a = self.model, self.data, self.adr
        if arm_q14 is not None:
            self.target[self.arm_idx] = arm_q14
        if hand_q14 is not None:
            self.hand_target[:] = hand_q14
        if self.wbc is not None:
            self.target[:self.spec.n_act] = self.wbc.step(
                d.qpos[a["body_q"]].astype(np.float32), d.qvel[a["body_v"]].astype(np.float32),
                d.qpos[a["base_q"] + 3:a["base_q"] + 7].astype(np.float32),
                d.qvel[a["base_v"] + 3:a["base_v"] + 6].astype(np.float32),
                np.zeros(3, np.float32), self.height, np.zeros(3, np.float32))
        hk, hd = float(self.spec.wbc["hand_kp"]), float(self.spec.wbc["hand_kd"])
        for _ in range(self.decim):
            tau = self.kp * (self.target - d.qpos[a["body_q"]]) - self.kd * d.qvel[a["body_v"]]
            d.ctrl[a["body_a"]] = np.clip(tau, self.lo[a["body_a"]], self.hi[a["body_a"]])
            ht = hk * (self.hand_target - d.qpos[a["hand_q"]]) - hd * d.qvel[a["hand_v"]]
            d.ctrl[a["hand_a"]] = np.clip(ht, self.lo[a["hand_a"]], self.hi[a["hand_a"]])
            mujoco.mj_step(m, d)

    # -- readouts -----------------------------------------------------------
    def arm_q(self):
        return self.data.qpos[self.adr["body_q"][self.arm_idx]].copy()

    def body_pose(self, name):
        b = self.model.body(name).id
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def pose_in_pelvis(self, name):
        p, R = self.body_pose("pelvis")
        x, Rx = self.body_pose(name)
        return R.T @ (x - p), R.T @ Rx
