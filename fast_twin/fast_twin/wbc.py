"""GR00T whole-body balance controller in the loop (optional `base_mode: wbc`).

A port of Real2Sim2Real's in-process driver (scripts/realsim/run_wbc.py `Wbc`,
Apache-2.0), itself a re-implementation of NVIDIA GR00T-WholeBodyControl's
G1GearWbcPolicy observation: the balance/walk ONNX nets emit leg + waist targets
at 50 Hz from MuJoCo state; PD (kp, kd from the robot descriptor) tracks them.
The arm targets stay Fast Twin's. Parameters are read from Real2Sim2Real's
configs/robots/g1_cad.yaml so they never drift from the reference.

The ONNX weights are under the NVIDIA Open Model License and are not shipped:
set $RS_WBC_MODELS (or run install.sh --with-wbc).
"""
from __future__ import annotations

import collections
import os
from pathlib import Path

import numpy as np

from .util import PKG_ROOT, load_yaml, r2s2r_root


def gravity_orientation(q):
    w, x, y, z = q
    return np.array([2 * (-x * z + w * y), -2 * (y * z + w * x),
                     -(w * w - x * x - y * y + z * z)], np.float32)


def find_wbc_models():
    for c in [os.environ.get("RS_WBC_MODELS", ""),
              PKG_ROOT / "third_party/gr00t_wbc_src/decoupled_wbc/sim2mujoco/resources/robots/g1/policy",
              PKG_ROOT.parent / "third_party/gr00t_wbc_src/decoupled_wbc/sim2mujoco/resources/robots/g1/policy"]:
        if c and (Path(c) / "GR00T-WholeBodyControl-Balance.onnx").is_file():
            return Path(c)
    raise FileNotFoundError("base_mode: wbc needs the GR00T WBC ONNX nets; set RS_WBC_MODELS "
                            "or run install.sh --with-wbc")


def descriptor(robot_cfg):
    """R2S2R robot descriptor (wbc block, body joint order)."""
    d = load_yaml(r2s2r_root() / "configs" / "robots" / robot_cfg.get("wbc_descriptor", "g1_cad.yaml"))
    return d


class GrootBalance:
    def __init__(self, robot_cfg, default_elbow=None):
        import onnxruntime as ort
        d = descriptor(robot_cfg)
        self.w = d["wbc"]
        self.body_joints = [n + "_joint" for n in d["body_joints"]]
        self.n_act = int(self.w["n_act"])
        n = len(self.body_joints)
        default = np.asarray(self.w["default_pose"], np.float32)
        self.default = np.concatenate([default, np.zeros(n - len(default), np.float32)]) \
            if len(default) < n else default
        if default_elbow is not None:
            for i, j in enumerate(self.body_joints):
                if "_elbow" in j:
                    self.default[i] = float(default_elbow)
        self.kp = np.asarray(self.w["kp"], float)
        self.kd = np.asarray(self.w["kd"], float)
        mdir = find_wbc_models()
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        prov = ["CPUExecutionProvider"]
        self.balance = ort.InferenceSession(str(mdir / "GR00T-WholeBodyControl-Balance.onnx"), o, providers=prov)
        self.walk = ort.InferenceSession(str(mdir / "GR00T-WholeBodyControl-Walk.onnx"), o, providers=prov)
        self.inp = self.balance.get_inputs()[0].name
        self.single = 13 + 2 * n + self.n_act
        self.hist_len = int(self.w["obs_history"])
        self.height = float(self.w.get("default_height", 0.74))
        self.reset()

    def reset(self):
        self.hist = collections.deque(maxlen=self.hist_len)
        self.action = np.zeros(self.n_act, np.float32)

    def step(self, qj, dqj, quat, omega, cmd=None, rpy=None):
        w, n = self.w, len(self.body_joints)
        cmd = np.zeros(3, np.float32) if cmd is None else np.asarray(cmd, np.float32)
        obs = np.zeros(self.single, np.float32)
        obs[0:3] = cmd * np.asarray(w["cmd_scale"], np.float32)
        obs[3] = self.height
        obs[4:7] = np.zeros(3) if rpy is None else rpy
        obs[7:10] = omega * float(w["ang_vel_scale"])
        obs[10:13] = gravity_orientation(quat)
        obs[13:13 + n] = (qj - self.default) * float(w["dof_pos_scale"])
        obs[13 + n:13 + 2 * n] = dqj * float(w["dof_vel_scale"])
        obs[13 + 2 * n:] = self.action
        self.hist.append(obs)
        while len(self.hist) < self.hist.maxlen:
            self.hist.appendleft(np.zeros_like(obs))
        net = self.balance if np.linalg.norm(cmd) < 0.05 else self.walk
        self.action = net.run(None, {self.inp: np.concatenate(self.hist)[None, :]})[0].squeeze()
        return self.action * float(w["action_scale"]) + self.default[:self.n_act]

    def get_state(self):
        return {"hist": [h.tobytes() for h in self.hist], "action": self.action.tobytes()}

    def set_state(self, st):
        self.hist = collections.deque([np.frombuffer(h, np.float32).copy() for h in st["hist"]],
                                      maxlen=self.hist_len)
        self.action = np.frombuffer(st["action"], np.float32).copy()
