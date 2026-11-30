"""Generic parallel-jaw gripper template (for e.g. the future ROKAE AR5 gripper).

Built from primitives: a base box, two prismatic fingers with box pads, coupled
symmetrically and driven by one position actuator. Parameterised by stroke,
force, speed, finger geometry and mount; see configs/grippers/parallel_generic.yaml.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .base import Gripper, register


@register("parallel")
class ParallelGripper(Gripper):
    n_native = 1

    def __init__(self, cfg, arm, robot_cfg):
        super().__init__(cfg, arm, robot_cfg)
        self.stroke = float(cfg["stroke"])               # total opening range (m)
        self.min_gap = float(cfg.get("min_gap", 0.0))    # pad gap when fully closed
        self.lo, self.hi = 0.0, self.stroke / 2          # per-finger travel, + = open
        self.joint_names = [f"{arm}_pg_finger_{i}" for i in (1, 2)]

    def build(self, spec, mesh_root=None):
        c, arm, p = self.cfg, self.arm, self.prefix
        link = spec.body(self.arm_cfg["attach_link"])
        base = link.add_body(name=f"{arm}_pg_base", pos=c["mount"]["pos"], quat=c["mount"]["quat"])
        b = c["base"]
        base.add_geom(name=f"{p}base", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[b["size"][0], 0, 0],
                      size=b["size"], mass=b["mass"], rgba=[0.3, 0.3, 0.35, 1])
        f = c["finger"]
        L, T, W = f["length"], f["thickness"], f["width"]
        x0 = 2 * b["size"][0]                            # fingers start at the base front face
        for i, sgn in ((1, -1.0), (2, 1.0)):
            y = sgn * (self.min_gap / 2 + T / 2)
            fb = base.add_body(name=f"{arm}_pg_finger_link_{i}", pos=[x0, y, 0])
            fb.add_joint(name=self.joint_names[i - 1], type=mujoco.mjtJoint.mjJNT_SLIDE,
                         axis=[0, sgn, 0], range=[self.lo, self.hi],
                         limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                         armature=c["joint"]["armature"], damping=c["joint"]["damping"])
            fb.add_geom(name=f"{p}pad{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[L / 2, 0, 0], size=[L / 2, T / 2, W / 2], mass=f["mass"],
                        friction=c["pads"]["friction"], condim=c["pads"]["condim"],
                        solref=c["pads"]["solref"], solimp=c["pads"]["solimp"],
                        rgba=[0.15, 0.15, 0.15, 1])
        spec.add_equality(name=f"{p}couple", type=mujoco.mjtEq.mjEQ_JOINT,
                          name1=self.joint_names[1], name2=self.joint_names[0],
                          data=[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], solref=[0.005, 1.0])
        a = c["actuator"]
        act = spec.add_actuator(name=f"{arm}_pg", target=self.joint_names[0],
                                trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=a["kp"], kv=a["kv"])
        act.ctrlrange = [self.lo, self.hi]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-a["force_limit"], a["force_limit"]]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        base.add_site(name=f"tcp_{arm}", pos=[x0 + L * c.get("tcp_along_finger", 0.6), 0, 0],
                      size=[0.006, 0, 0], rgba=[1, 0, 0, 0.5], group=4)

    def bind(self, model):
        ids = self.ids
        ids.root_body = model.body(f"{self.arm}_pg_base").id
        ids.bodies = [ids.root_body] + [model.body(f"{self.arm}_pg_finger_link_{i}").id for i in (1, 2)]
        ids.geoms = np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] in ids.bodies], int)
        ids.pad_geoms = [[model.geom(f"{self.prefix}pad{i}").id] for i in (1, 2)]
        ids.qpos_adr = [int(model.joint(n).qposadr[0]) for n in self.joint_names]
        ids.dof_adr = [int(model.joint(n).dofadr[0]) for n in self.joint_names]
        ids.actuators = [model.actuator(f"{self.arm}_pg").id]
        ids.tcp_site = model.site(f"tcp_{self.arm}").id

    def u_to_ctrl(self, u):
        return np.array([self.lo + float(np.clip(u, 0, 1)) * (self.hi - self.lo)])

    def ctrl_speed(self):
        return np.array([self.cfg["actuator"]["speed"]])

    def measured_u(self, data):
        return float((data.qpos[self.ids.qpos_adr].mean() - self.lo) / (self.hi - self.lo))

    def width(self, data):
        return float(self.min_gap + data.qpos[self.ids.qpos_adr].sum())

    def native_to_u(self, native):
        n = self.cfg.get("native", {"open": 1.0, "closed": 0.0})
        v = float(np.asarray(native).reshape(-1)[0])
        return float(np.clip((v - n["closed"]) / (n["open"] - n["closed"]), 0, 1))

    def u_to_native(self, u):
        n = self.cfg.get("native", {"open": 1.0, "closed": 0.0})
        return float(n["closed"] + float(u) * (n["open"] - n["closed"]))
