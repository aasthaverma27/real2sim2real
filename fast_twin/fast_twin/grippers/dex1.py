"""Unitree Dex1-1: two independent prismatic fingers, coupled symmetrically.

Geometry/inertia/limits from Unitree's official g1_29dof_mode_15_with_dex1_1.urdf.
The two finger joints are coupled by a joint equality (finger_2 = finger_1) and
driven by one position actuator on finger_1 (like the single real motor).
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ..util import PKG_ROOT, mat_to_quat, rpy_to_mat
from .base import Gripper, register


def _inertial(body, d):
    body.explicitinertial = True
    body.ipos = d["pos"]
    body.mass = d["mass"]
    body.fullinertia = d["fullinertia"]


@register("dex1_1")
class Dex1Gripper(Gripper):
    n_native = 1

    def __init__(self, cfg, arm, robot_cfg):
        super().__init__(cfg, arm, robot_cfg)
        self.lo, self.hi = cfg["range"]
        self.gap0 = cfg["gap_at_zero"]
        self.joint_names = [f"{arm}_dex1_{f['joint']}" for f in cfg["fingers"]]

    def build(self, spec: mujoco.MjSpec, mesh_root=None):
        c, arm, p = self.cfg, self.arm, self.prefix
        mesh_dir = Path(PKG_ROOT / c["mesh_dir"])
        # meshes are shared by both arms: add once
        def mesh(fname):
            name = "ft_dex1_" + Path(fname).stem
            if spec.mesh(name) is None:
                spec.add_mesh(name=name, file=str(mesh_dir / fname))
            return name

        link = spec.body(self.arm_cfg["attach_link"])
        base = link.add_body(name=f"{arm}_dex1_base_link", pos=c["mount"]["pos"],
                             quat=c["mount"]["quat"])
        _inertial(base, c["base"]["inertial"])
        base.add_geom(name=f"{p}base_vis", type=mujoco.mjtGeom.mjGEOM_MESH,
                      meshname=mesh(c["base"]["visual_mesh"]), contype=0, conaffinity=0,
                      group=2, rgba=[0.79, 0.82, 0.93, 1], density=0)
        cb = c["base"]["collision_box"]
        base.add_geom(name=f"{p}base_col", type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=cb["pos"], size=cb["size"], group=3, rgba=[0.5, 0.5, 0.9, 0.3])
        lo, hi = c["range"]
        pads = c["pads"]
        for i, f in enumerate(c["fingers"], start=1):
            fb = base.add_body(name=f"{arm}_dex1_finger_link_{i}")
            _inertial(fb, f["inertial"])
            jn = self.joint_names[i - 1]
            fb.add_joint(name=jn, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=f["axis"],
                         range=[lo, hi], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                         armature=c["joint"]["armature"], damping=c["joint"]["damping"],
                         frictionloss=c["joint"]["frictionloss"])
            fb.add_geom(name=f"{p}finger{i}_vis", type=mujoco.mjtGeom.mjGEOM_MESH,
                        meshname=mesh(f["mesh"]), contype=0, conaffinity=0, group=2,
                        rgba=[0.41, 0.41, 0.41, 1] if i == 1 else [0.9, 0.92, 0.93, 1],
                        density=0)
            fb.add_geom(name=f"{p}pad{i}", type=mujoco.mjtGeom.mjGEOM_MESH,
                        meshname=mesh(f["pad_mesh"]), group=3, condim=pads["condim"],
                        friction=pads["friction"], solref=pads["solref"],
                        solimp=pads["solimp"], rgba=[0.9, 0.3, 0.3, 0.4])
        # symmetric coupling: finger_2 = finger_1
        spec.add_equality(name=f"{p}couple", type=mujoco.mjtEq.mjEQ_JOINT,
                          name1=self.joint_names[1], name2=self.joint_names[0],
                          data=[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                          solref=[0.005, 1.0])
        a = c["actuator"]
        act = spec.add_actuator(name=f"{arm}_dex1", target=self.joint_names[0],
                                trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=a["kp"], kv=a["kv"])
        act.ctrlrange = [lo, hi]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-a["force_limit"], a["force_limit"]]
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        # TCP
        t = c["tcp"]
        base.add_site(name=f"tcp_{arm}", pos=t["pos"], quat=t["quat"], size=[0.006, 0, 0],
                      rgba=[1, 0, 0, 0.5], group=4)
        # wrist camera (URDF camera link -> MuJoCo camera: looks along -z, y up)
        wc = c.get("wrist_camera")
        if wc and wc.get("source", "gripper") == "gripper":
            R = rpy_to_mat(*wc["link_rpy"])
            y_cam = R[:, 1]
            z_cam = -R[:, 0]
            x_cam = np.cross(y_cam, z_cam)
            Rc = np.stack([x_cam, y_cam, z_cam], axis=1)
            base.add_camera(name=f"{wc['name']}_{arm}", pos=wc["link_pos"],
                            quat=mat_to_quat(Rc))
            if wc.get("visual_mesh"):
                base.add_geom(name=f"{p}cam_vis", type=mujoco.mjtGeom.mjGEOM_MESH,
                              meshname=mesh(wc["visual_mesh"]), pos=wc["link_pos"],
                              quat=mat_to_quat(R), contype=0, conaffinity=0, group=2,
                              rgba=[0.1, 0.1, 0.1, 1], density=0)

    def bind(self, model):
        ids = self.ids
        ids.root_body = model.body(f"{self.arm}_dex1_base_link").id
        ids.bodies = [b for b in range(model.nbody)
                      if self._descends(model, b, ids.root_body)]
        ids.geoms = np.array([g for g in range(model.ngeom)
                              if model.geom_bodyid[g] in ids.bodies], int)
        ids.pad_geoms = [[model.geom(f"{self.prefix}pad{i}").id] for i in (1, 2)]
        js = [model.joint(n) for n in self.joint_names]
        ids.qpos_adr = [int(j.qposadr[0]) for j in js]
        ids.dof_adr = [int(j.dofadr[0]) for j in js]
        ids.actuators = [model.actuator(f"{self.arm}_dex1").id]
        ids.tcp_site = model.site(f"tcp_{self.arm}").id

    @staticmethod
    def _descends(model, b, root):
        while b > 0:
            if b == root:
                return True
            b = model.body_parentid[b]
        return False

    # -- command mapping ---------------------------------------------------------
    def u_to_ctrl(self, u):
        u = float(np.clip(u, 0.0, 1.0))
        return np.array([self.lo + u * (self.hi - self.lo)])

    def ctrl_speed(self):
        return np.array([self.cfg["actuator"]["speed"]])

    def measured_u(self, data):
        q = data.qpos[self.ids.qpos_adr].mean()
        return float((q - self.lo) / (self.hi - self.lo))

    def width(self, data):
        q = data.qpos[self.ids.qpos_adr]
        return float(self.gap0 + q.sum())

    def native_to_u(self, native):
        n = self.cfg["native"]
        v = float(np.asarray(native).reshape(-1)[0])
        if n.get("binary"):
            mid = 0.5 * (n["open"] + n["closed"])
            v = n["open"] if (v - mid) * (n["open"] - n["closed"]) > 0 else n["closed"]
        return float(np.clip((v - n["closed"]) / (n["open"] - n["closed"]), 0, 1))

    def u_to_native(self, u):
        n = self.cfg["native"]
        return float(n["closed"] + float(u) * (n["open"] - n["closed"]))
