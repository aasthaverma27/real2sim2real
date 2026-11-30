"""Gripper plug-in interface.

A gripper module is selected per arm by config (`grippers: {left: ..., right: ...}`)
and is responsible for:
  * strip(): removing the robot model's default end-effector from the attach link
  * build(): adding its bodies/joints/actuators/pads/TCP site/wrist camera to the spec
  * bind(): resolving ids in the compiled model
  * u <-> joint targets, native <-> u, measured width, grasp detection
Register new types with @register("name"); see docs/add_a_gripper.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

REGISTRY: dict[str, type] = {}


def register(name):
    def deco(cls):
        REGISTRY[name] = cls
        cls.type_name = name
        return cls
    return deco


def make_gripper(cfg: dict, arm: str, robot_cfg: dict):
    t = cfg["type"]
    if t not in REGISTRY:
        raise KeyError(f"unknown gripper type {t!r}; have {sorted(REGISTRY)}")
    return REGISTRY[t](cfg, arm, robot_cfg)


@dataclass
class GripperIds:
    root_body: int = -1
    bodies: list = field(default_factory=list)
    geoms: np.ndarray = None           # all collision geoms of the gripper
    pad_geoms: list = field(default_factory=list)   # per finger: list of geom ids
    qpos_adr: list = field(default_factory=list)
    dof_adr: list = field(default_factory=list)
    actuators: list = field(default_factory=list)
    tcp_site: int = -1


class Gripper:
    type_name = "base"
    n_native = 1                       # length of the native command vector

    def __init__(self, cfg: dict, arm: str, robot_cfg: dict):
        self.cfg = cfg
        self.arm = arm
        self.robot_cfg = robot_cfg
        self.arm_cfg = robot_cfg["arms"][arm]
        self.ids = GripperIds()
        self.prefix = f"{arm}_{cfg['type']}_"

    # -- model construction ------------------------------------------------
    def strip(self, spec: mujoco.MjSpec):
        """Remove the robot model's default hand from the attach link."""
        dh = self.arm_cfg.get("default_hand", {})
        link = spec.body(self.arm_cfg["attach_link"])
        for name in dh.get("bodies", []):
            b = spec.body(name)
            if b is not None:
                spec.delete(b)
        robot_cam = self.cfg.get("wrist_camera", {}).get("source") == "robot"
        for name in dh.get("cameras", []):
            c = spec.camera(name)
            if c is None:
                continue
            if robot_cam and name == dh.get("wrist_camera"):
                c.name = f"{self.cfg['wrist_camera'].get('name', 'wrist')}_{self.arm}"
            else:
                spec.delete(c)
        keep = set(dh.get("geom_meshes_keep", []))
        rig = dh.get("wrist_rig_mesh_prefix")
        for g in list(link.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_MESH and (
                    g.meshname in keep or (robot_cam and rig and g.meshname.startswith(rig))):
                continue
            spec.delete(g)
        bi = dh.get("bare_inertial")
        if bi:
            link.explicitinertial = True
            link.ipos = bi["pos"]
            link.mass = bi["mass"]
            link.fullinertia = bi["fullinertia"]
            link.iquat = [1, 0, 0, 0]
            link.inertia = [0, 0, 0]

    def build(self, spec: mujoco.MjSpec, mesh_root):
        raise NotImplementedError

    def bind(self, model: mujoco.MjModel):
        raise NotImplementedError

    # -- commands ------------------------------------------------------------
    def u_to_ctrl(self, u: float) -> np.ndarray:
        """Normalised opening u in [0,1] (0 closed, 1 open) -> actuator ctrl."""
        raise NotImplementedError

    def native_to_u(self, native) -> float:
        raise NotImplementedError

    def u_to_native(self, u: float):
        raise NotImplementedError

    def measured_u(self, data) -> float:
        raise NotImplementedError

    def width(self, data) -> float:
        """Measured opening (m) where meaningful, else nan."""
        return float("nan")

    def native_state(self, data):
        return self.u_to_native(self.measured_u(data))

    # -- grasp detection -----------------------------------------------------
    def finger_contacts(self, model, data, body_owner: np.ndarray):
        """Per finger: {owner_id: total normal force} over the finger's pad geoms."""
        out = [dict() for _ in self.ids.pad_geoms]
        pad_index = {}
        for i, gs in enumerate(self.ids.pad_geoms):
            for g in gs:
                pad_index[g] = i
        if data.ncon == 0:
            return out
        geom = data.contact.geom
        f6 = np.zeros(6)
        for c in range(data.ncon):
            g1, g2 = int(geom[c, 0]), int(geom[c, 1])
            if g1 in pad_index:
                fi, other = pad_index[g1], g2
            elif g2 in pad_index:
                fi, other = pad_index[g2], g1
            else:
                continue
            owner = int(body_owner[model.geom_bodyid[other]])
            if owner < 0:
                continue
            mujoco.mj_contactForce(model, data, c, f6)
            out[fi][owner] = out[fi].get(owner, 0.0) + abs(f6[0])
        return out

    def is_grasping(self, model, data, body_owner, min_force=0.05):
        """(bool, object_id): all fingers touch the same object and the opening is
        above the configured minimum."""
        fc = self.finger_contacts(model, data, body_owner)
        if not fc or any(not f for f in fc):
            return False, None
        common = set(fc[0])
        for f in fc[1:]:
            common &= set(f)
        common = [o for o in common if all(f[o] >= min_force for f in fc)]
        if not common:
            return False, None
        w = self.width(data)
        if np.isfinite(w) and w < self.cfg.get("grasp", {}).get("min_width", 0.0):
            return False, None
        best = max(common, key=lambda o: min(f[o] for f in fc))
        return True, int(best)
