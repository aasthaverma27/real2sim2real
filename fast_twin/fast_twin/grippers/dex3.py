"""Unitree Dex3-1 (the hand already in the Real2Sim2Real G1 model).

Kept as-is from the scene MJCF (nothing stripped). Adds position actuators on the
7 hand joints (gains = Real2Sim2Real hand_kp/hand_kd), a TCP site, and maps the
normalised opening u to a blend of preset open/closed joint vectors. The native
command is the raw 7-vector in MJCF (thumb-first) order.
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..util import mat_to_quat
from .base import Gripper, register


@register("dex3")
class Dex3Gripper(Gripper):
    def __init__(self, cfg, arm, robot_cfg):
        super().__init__(cfg, arm, robot_cfg)
        h = cfg["hands"][arm]
        self.joint_names = [f"{arm}_hand_{n}_joint" for n in h["joints"]]
        self.n_native = len(self.joint_names)
        self.q_open = np.array(h["open"], float)
        self.q_closed = np.array(h["closed"], float)

    def native_names(self):
        return [n.replace(f"{self.arm}_hand_", "").replace("_joint", "") for n in self.joint_names]

    def strip(self, spec):
        """Dex3 is the model's own hand: keep it; only rename the wrist camera."""
        dh = self.arm_cfg.get("default_hand", {})
        cam = spec.camera(dh.get("wrist_camera", ""))
        if cam is not None:
            cam.name = f"{self.cfg.get('wrist_camera', {}).get('name', 'wrist')}_{self.arm}"

    def build(self, spec, mesh_root=None):
        c, arm = self.cfg, self.arm
        a = c["actuator"]
        for jn in self.joint_names:
            j = spec.joint(jn)
            act = spec.add_actuator(name=f"ft_{jn}", target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            act.set_to_position(kp=float(a["kp"]), kv=float(a["kv"]))
            act.ctrlrange = list(j.range)
            act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            if j.actfrcrange[1] > j.actfrcrange[0]:
                act.forcerange = list(j.actfrcrange)
                act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        pc = c.get("pad_contact")
        if pc:                                     # fingertip pad contact model (pinch preset)
            for n in sum(c.get("pads", []), []):
                b = spec.body(f"{arm}_hand_{n}_link")
                for g in b.geoms:
                    if g.contype or g.conaffinity:
                        if "condim" in pc:
                            g.condim = int(pc["condim"])
                        if "friction" in pc:
                            g.friction = list(pc["friction"])
        t = c["tcp"][arm]
        R = np.stack([t["x"], t["y"], np.cross(t["x"], t["y"])], axis=1).astype(float)
        spec.body(self.arm_cfg["attach_link"]).add_site(
            name=f"tcp_{arm}", pos=t["pos"], quat=mat_to_quat(R), size=[0.006, 0, 0],
            rgba=[1, 0, 0, 0.5], group=4)

    def bind(self, model):
        ids = self.ids
        root = model.body(f"{self.arm}_hand_thumb_0_link").id
        hand_roots = [model.body(f"{self.arm}_hand_{n}_0_link").id for n in ("thumb", "middle", "index")]
        bodies = set()
        for b in range(model.nbody):
            x = b
            while x > 0:
                if x in hand_roots:
                    bodies.add(b)
                    break
                x = model.body_parentid[x]
        ids.root_body = root
        ids.bodies = sorted(bodies)
        ids.geoms = np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies], int)

        def geoms_of(names):
            bs = {model.body(f"{self.arm}_hand_{n}_link").id for n in names}
            return [g for g in range(model.ngeom) if model.geom_bodyid[g] in bs
                    and (model.geom_contype[g] or model.geom_conaffinity[g])]
        # opposing groups for grasp detection: thumb vs the two fingers
        groups = self.cfg.get("pads") or [["thumb_1", "thumb_2"], ["middle_0", "middle_1", "index_0", "index_1"]]
        ids.pad_geoms = [geoms_of(g) for g in groups]
        ids.qpos_adr = [int(model.joint(n).qposadr[0]) for n in self.joint_names]
        ids.dof_adr = [int(model.joint(n).dofadr[0]) for n in self.joint_names]
        ids.actuators = [model.actuator(f"ft_{n}").id for n in self.joint_names]
        ids.tcp_site = model.site(f"tcp_{self.arm}").id

    def u_to_ctrl(self, u):
        u = float(np.clip(u, 0.0, 1.0))
        return self.q_closed + u * (self.q_open - self.q_closed)

    def ctrl_speed(self):
        return np.full(len(self.joint_names), float(self.cfg["actuator"].get("speed", 6.0)))

    def measured_u(self, data):
        q = data.qpos[self.ids.qpos_adr]
        d = self.q_open - self.q_closed
        return float(np.clip(((q - self.q_closed) @ d) / (d @ d), 0.0, 1.0))

    def native_to_u(self, native):
        q = np.asarray(native, float).reshape(-1)
        d = self.q_open - self.q_closed
        return float(np.clip(((q - self.q_closed) @ d) / (d @ d), 0.0, 1.0))

    def u_to_native(self, u):
        return self.u_to_ctrl(u)

    def native_state(self, data):
        return data.qpos[self.ids.qpos_adr].copy()

    def native_to_ctrl(self, native):
        """Raw 7-D joint command (MJCF thumb-first order)."""
        return np.asarray(native, float).reshape(-1)
