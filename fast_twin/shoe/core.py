"""G1 + Dex3 (thumb-index pinch) shoe packing on the Fast Twin: session world, layout, product models, robot I/O.

What the agent-facing tools may use (see tools.py): camera images (RGB + depth), the robot's own sensors (joint
angles, motor torques, finger joint angles) and the product models (shoe and box shapes, as from a catalogue).
The simulator's object poses / contacts are read only by `layout` (reset), `check` (the verdict at `done`) and
the recorder; never by a tool.

Task frame (what the agent sees): the robot frame at reset. Origin on the floor under the pelvis, x forward,
y to the robot's left, z up, metres. Table top z = 0.755.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("G1SHOE_RUNS", ROOT / "runs"))
CONFIG = os.environ.get("G1SHOE_CONFIG", "g1_dex3_shoe.yaml")
TABLE_Z = 0.755
ARMS = ("left", "right")
OBJ = {"box": "box", "shoe_1": "left_shoe", "shoe_2": "right_shoe"}   # agent name -> registry name
CTRL_DT = 0.02
TASK = os.environ.get("G1SHOE_TASK", "retail")          # retail (on their sides) | upright (Sudhir's collect5 check)
LAYOUT = os.environ.get("G1SHOE_LAYOUT", "along")
CLOSER = float(os.environ.get("G1SHOE_CLOSER", "0"))       # robot stands this much closer to the table (config *_close.yaml)       # along: box long axis pointing away | across: long axis left-right


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def r3(v, n=3):
    return [round(float(x), n) for x in np.asarray(v).ravel()]


def quat_of(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def mat_of(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def frame_R(approach, closing):
    """TCP rotation from approach (x) and closing (y, thumb -> index) axes."""
    x = unit(approach)
    y = unit(np.asarray(closing, float) - x * (x @ closing))
    return np.stack([x, y, np.cross(x, y)], 1)


# ----------------------------------------------------------------------------------------------- layout
def make_spec(seed: int, overrides: dict | None = None) -> dict:
    """A retail-packing layout in the task frame. The box stands in front of the robot with its long axis
    pointing away; one shoe stands upright on each side of it, toes in opposite directions (as a pair is
    presented heel-to-toe), each beside the box wall it is NOT going to: the arm on that side lays it against the
    far long wall."""
    rng = np.random.default_rng([int(seed), 77])
    u = lambda a, b: float(rng.uniform(a, b))
    box = {"xy": [0.300 + u(-0.010, 0.010), u(-0.020, 0.020)], "yaw_deg": u(-4, 4)}
    half_w = 0.116
    if LAYOUT == "across":                                   # long axis left-right, near edge 2 cm in from the table edge
        box = {"xy": [0.272 + u(-0.008, 0.008), u(-0.020, 0.020)], "yaw_deg": 90.0 + u(-4, 4)}
        half_w = 0.158
    toe_fwd_left = bool(rng.integers(2))                     # which side's shoe points its toe away from the robot
    shoes = {}
    for side, sg in (("left", 1.0), ("right", -1.0)):
        toe_fwd = toe_fwd_left if side == "left" else not toe_fwd_left
        y = box["xy"][1] + sg * (half_w + u(0.045, 0.065) + 0.052)
        x = 0.285 + u(-0.025, 0.025)
        yaw = (0.0 if toe_fwd else 180.0) + u(-10, 10)
        shoes[side] = {"xy": [x, y], "yaw_deg": yaw}
    for e in (box, shoes["left"], shoes["right"]):           # same place on the table when the robot stands closer
        e["xy"][0] -= CLOSER
    spec = {"seed": int(seed), "box": box, "shoe_on_left_side": shoes["left"], "shoe_on_right_side": shoes["right"],
            "lateral_jitter_m": 0.0, "closer": CLOSER}
    for k, v in (overrides or {}).items():
        spec[k] = v
    return spec


# ----------------------------------------------------------------------------------------------- world
class World:
    """One episode session: the Fast Twin, the task frame, the belief, the motion log. Persisted in runs/<session>."""

    def __init__(self, session: str, render: bool = True):
        from fast_twin import FastTwin
        self.dir = Path(session) if os.path.isabs(session) else RUNS / session
        self.dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        self.s = FastTwin(CONFIG, render=render)
        self.sim_wall = time.perf_counter() - t0
        self.m, self.d = self.s.model, self.s.data
        self.belief = {"objects": {}, "held": {}}
        self.meta = {}
        self.icall = 0
        self.frames = []                     # (t, qpos float32) at 30 fps for the recorder
        self.nframes = 0
        self.mlog = []
        self._geo = {}
        self.sl = self.s.arm_slice
        self.tcp_site = {a: self.m.site(f"tcp_{a}").id for a in ARMS}
        self.grip = self.s.grippers

    # ---------------- frames
    @property
    def t(self):
        return float(self.d.time)

    def set_frame(self, pb, yaw):
        self.meta["frame"] = {"p": r3(pb, 6), "yaw": float(yaw)}
        self._load_frame()

    def _load_frame(self):
        f = self.meta["frame"]
        self.Rf = Rz(f["yaw"])
        self.pf = np.array([f["p"][0], f["p"][1], 0.0])

    def to_task(self, p):
        return self.Rf.T @ (np.asarray(p, float) - self.pf)

    def to_world(self, p):
        return self.Rf @ np.asarray(p, float) + self.pf

    def R_to_task(self, R):
        return self.Rf.T @ R

    def R_to_world(self, R):
        return self.Rf @ R

    # ---------------- reset / persistence
    def reset(self, spec: dict, ready_fn=None):
        s = self.s
        s.reset(spec["seed"], task=None, options={"lateral_jitter_m": spec.get("lateral_jitter_m", 0.0)})
        R = self.d.xmat[s.root_body].reshape(3, 3)
        self.set_frame(self.d.xpos[s.root_body].copy(), float(np.arctan2(R[1, 0], R[0, 0])))

        def pose(e):
            p = self.to_world([e["xy"][0], e["xy"][1], TABLE_Z + 0.002])
            Rw = self.R_to_world(Rz(np.radians(e["yaw_deg"])))
            return list(p) + list(quat_of(Rw))
        poses = {"box": pose(spec["box"]), "left_shoe": pose(spec["shoe_on_left_side"]),
                 "right_shoe": pose(spec["shoe_on_right_side"])}
        opts = {"lateral_jitter_m": spec.get("lateral_jitter_m", 0.0), "object_poses": poses, "settle_s": 0.5, "settle_max_s": 2.0}
        if ready_fn is not None:                  # arms start at the ready pose (hands out of the way of the objects)
            q0 = s.get_robot_state()["q"].copy()
            for arm, q7 in ready_fn(self).items():
                q0[self.sl[arm]] = q7
            opts["arm_q0"] = q0
        s.reset(spec["seed"], task=None, options=opts)
        self.meta.update({"spec": spec, "box_start": r3(self.obj_pose("box")[0], 5)})
        self.q_ready = s.get_robot_state()["q"].copy()        # the arms' start pose
        self.meta["q_ready"] = r3(self.q_ready, 5)
        self.belief = {"objects": {}, "held": {}}
        self.icall = 0
        self.frames, self.nframes = [], 0
        self._record()

    def save(self):
        (self.dir / "state.bin").write_bytes(self.s.get_state())
        self.meta.update({"icall": self.icall, "nframes": self.nframes})
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1))
        (self.dir / "belief.json").write_text(json.dumps(self.belief, indent=1))
        if self.frames:
            np.savez_compressed(self.dir / f"frames_{self.icall:05d}.npz", t=np.array([f[0] for f in self.frames]),
                                qpos=np.array([f[1] for f in self.frames], np.float32))
            self.frames = []
        if self.mlog:
            with open(self.dir / "motion.jsonl", "a") as f:
                for e in self.mlog:
                    f.write(json.dumps(e) + "\n")
            self.mlog = []

    def load(self):
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.s.set_state((self.dir / "state.bin").read_bytes())
        self.belief = json.loads((self.dir / "belief.json").read_text())
        self.icall, self.nframes = self.meta["icall"], self.meta["nframes"]
        self.q_ready = np.array(self.meta["q_ready"])
        self._load_frame()
        if self.meta.get("lean"):
            self.s.wbc_rpy = np.array([0.0, self.meta["lean"], 0.0], np.float32)

    # ---------------- stepping (the controller) and recording
    def _record(self):
        while self.nframes <= self.t * 30.0 + 1e-9:
            self.frames.append((self.t, self.d.qpos.astype(np.float32).copy()))
            self.nframes += 1

    def tick(self, q14=None, sag=True):
        """one 50 Hz control tick with arm target q14 (sag-compensated: the static gravity offset is added)."""
        s = self.s
        if q14 is not None:
            q14 = np.asarray(q14, float)
            qc = s._ctrl_target(q14, sag)
            s._req = q14.copy()
            s._seg = {"q0": qc, "q1": qc, "t0": self.t, "T": 0.0, "profile": "step", "way": None}
        tw = time.perf_counter()
        s._tick()
        self.sim_wall += time.perf_counter() - tw
        self._record()

    def q_cmd(self):
        return np.asarray(self.s._req, float).copy()

    def q_meas(self):
        return self.d.qpos[self.s.q_adr].copy()

    def set_lean(self, pitch, settle=1.5):
        """torso lean through the whole-body controller's torso-orientation command (rad, + = forward)"""
        self.s.wbc_rpy = np.array([0.0, float(pitch), 0.0], np.float32)
        self.meta["lean"] = float(pitch)
        if settle:
            self.wait(settle)

    def wait(self, sec):
        for _ in range(max(1, int(round(sec / CTRL_DT)))):
            self.tick()

    def set_grip(self, arm, u):
        g = self.grip[arm]
        self.s._grip_target[arm] = np.clip(g.u_to_ctrl(float(u)), *self.s._grip_ctrl_range(arm))

    # ---------------- proprioception
    def fk(self, arm, q7=None):
        q = self.q_meas()[self.sl[arm]] if q7 is None else q7
        f = self.s.fk(np.r_[q, self.q_meas()[self.sl["right"]]] if arm == "left" else np.r_[self.q_meas()[self.sl["left"]], q],
                      frame=f"tcp_{arm}")
        return f["pos"], f["mat"]

    def finger_state(self, arm):
        """finger opening from the finger joint encoders, squeeze from the finger motor torques (robot sensors)"""
        g = self.grip[arm]
        u = g.measured_u(self.d)
        tau = self.d.actuator_force[g.ids.actuators]
        sq = float(np.abs(tau[[1, 2]]).sum() + (np.abs(tau[3:7]).sum() if "tripod" in CONFIG else
                                                 np.abs(tau[[3, 4]] if arm == "right" else tau[[5, 6]]).sum()))
        cmd_u = float(g.native_to_u(self.s._grip_target[arm]))
        return {"opening": round(u, 3), "commanded": round(cmd_u, 3), "squeeze_Nm": round(sq, 2)}

    def pad_gap(self, arm):
        """thumb-index pad gap (m) from the finger joint encoders and the hand's own model (proprioception)"""
        m, kd = self.m, self.s._kd
        if not hasattr(self, "_padg"):
            self._padg = {}
            for a in ARMS:
                gT = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] == m.body(f"{a}_hand_thumb_2_link").id][0]
                gI = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] == m.body(f"{a}_hand_index_1_link").id][0]
                gM = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] == m.body(f"{a}_hand_middle_1_link").id][0]
                self._padg[a] = (gT, gI, gM)
        kd.qpos[:] = self.d.qpos
        mujoco.mj_kinematics(m, kd)
        ft = np.zeros(6)
        gT, gI, gM = self._padg[arm]
        dI = float(mujoco.mj_geomDistance(m, kd, gT, gI, 0.2, ft))
        if "tripod" not in CONFIG:
            return dI
        return min(dI, float(mujoco.mj_geomDistance(m, kd, gT, gM, 0.2, ft)))

    def holding(self, arm):
        """from the robot's own sensors: the pinch was commanded closed, the pads stopped apart (something between
        them, by the finger encoders) and the finger motors are pressing"""
        f = self.finger_state(arm)
        thr = 0.0065 if "tripod" in CONFIG else 0.004
        return bool(f["commanded"] < 0.05 and self.pad_gap(arm) > thr and f["squeeze_Nm"] > 0.5)

    def ext_torque(self, arm):
        """joint torques the arm motors spend beyond the model of the arm's own weight (proprioception)"""
        s, m = self.s, self.m
        kd = s._kd
        kd.qpos[:] = self.d.qpos
        kd.qvel[:] = 0
        mujoco.mj_kinematics(m, kd); mujoco.mj_comPos(m, kd); mujoco.mj_comVel(m, kd)
        bias = np.zeros(m.nv)
        mujoco.mj_rne(m, kd, 0, bias)
        va = s.v_adr[self.sl[arm]]
        tau = self.d.actuator_force[s.a_ids[self.sl[arm]]]
        return tau - bias[va]

    def ext_force(self, arm):
        """TCP force estimate (N, world) from the joint torques: f = pinv(J^T) tau_ext"""
        J = self.s.jacobian(self.q_meas()[self.sl[arm]], frame=f"tcp_{arm}", arm=arm)[:3]
        return np.linalg.pinv(J.T) @ self.ext_torque(arm)

    # ---------------- product models (catalogue): geometry in the object's own frame
    def _local_pts(self, name):
        """collider vertices of an object (incl. hinged pieces) in its own frame at rest pose, per geom suffix"""
        if name in self._geo:
            return self._geo[name]
        m = self.m
        b = m.body(name).id
        sub = {b}
        for _ in range(4):
            sub |= {c for c in range(m.nbody) if m.body_parentid[c] in sub}
        d0 = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d0)
        pb, Rb = d0.xpos[b].copy(), d0.xmat[b].reshape(3, 3).copy()
        out = {}
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in sub or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mi = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
            W = V @ d0.geom_xmat[g].reshape(3, 3).T + d0.geom_xpos[g]
            out[m.geom(g).name[len(name) + 1:]] = (W - pb) @ Rb
        self._geo[name] = out
        return out

    def shoe_model(self, which="left_shoe"):
        """shoe product model: points, insole height, collar walls (+y / -y), extents. +x heel->toe, +z up, origin under
        the sole centre."""
        key = ("shoe", which)
        if key in self._geo:
            return self._geo[key]
        body = self.m.body(self.s.registry.get(which)["body"]).name
        P = self._local_pts(body)
        allp = np.concatenate(list(P.values()))
        insole = max(v[:, 2].max() for k, v in P.items() if k.startswith("c") and k[1:].isdigit())
        walls = {}
        for sg, tag in ((1, "+y"), (-1, "-y")):
            ws = [v for k, v in P.items() if k.startswith("w") and k.endswith("pm" if sg > 0 else "nm")]
            ws = sorted(ws, key=lambda v: v[:, 0].mean())
            seg = [{"x": float(v[:, 0].mean()), "x_range": r3([v[:, 0].min(), v[:, 0].max()]), "y_in": float(v[:, 1].min() if sg > 0 else v[:, 1].max()),
                    "y_out": float(v[:, 1].max() if sg > 0 else v[:, 1].min()), "top_z": float(v[:, 2].max())} for v in ws]
            walls[tag] = seg
        self._geo[key] = {"pts": allp, "insole": float(insole), "walls": walls, "lo": allp.min(0), "hi": allp.max(0),
                          "com": None}
        return self._geo[key]

    def box_model(self):
        if ("box",) in self._geo:
            return self._geo[("box",)]
        body = self.m.body(self.s.registry.get("box")["body"]).name
        P = self._local_pts(body)
        walls = {k: v for k, v in P.items() if k in ("w1", "w2", "w3", "w4")}
        xin = [max(v[:, 0].max() for v in walls.values() if v[:, 0].mean() < -0.05),
               min(v[:, 0].min() for v in walls.values() if v[:, 0].mean() > 0.05)]
        yin = [max(v[:, 1].max() for v in walls.values() if v[:, 1].mean() < -0.05),
               min(v[:, 1].min() for v in walls.values() if v[:, 1].mean() > 0.05)]
        floor = float(P["w0"][:, 2].max())
        rim = float(max(v[:, 2].max() for v in walls.values()))
        allp = np.concatenate(list(P.values()))
        self._geo[("box",)] = {"xin": xin, "yin": yin, "floor": floor, "rim": rim, "pts": allp,
                               "outer": r3(allp.max(0) - allp.min(0)),
                               "inner": {"length": round(xin[1] - xin[0], 3), "width": round(yin[1] - yin[0], 3),
                                         "depth": round(rim - floor, 3)}}
        return self._geo[("box",)]

    # ---------------- privileged (harness / verdict / recorder only)
    def obj_pose(self, reg_name):
        b = self.s.registry.get(reg_name)["body"]
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    # ---------------- belief helpers (agent-side state)
    def bel(self, name):
        o = self.belief["objects"].get(name)
        if o is None:
            raise ValueError(f"no estimate of '{name}' yet: call look")
        return np.array(o["pos"]), mat_of(o["quat"])          # task frame


# ----------------------------------------------------------------------------------------------- the verdict
def verdict(w: World) -> dict:
    return verdict_upright(w) if TASK == "upright" else verdict_retail(w)


def verdict_upright(w: World) -> dict:
    """Sudhir's collect5 check (episode_v2.py ~L1090): each shoe flat (sole down) in the box: origin inside the inner
    footprint (1 cm slack), less than 12 mm above the floor, tilt under 6 deg; the pair heel-to-toe (x axes opposite,
    dot < -0.8); box not lifted > 4 mm or shifted > 20 mm; hands released."""
    m, d = w.m, w.d
    mujoco.mj_forward(m, d)
    bm = w.box_model()
    pb, Rb = w.obj_pose("box")
    res = {"shoes": {}}
    ok_all, xs = True, []
    for reg in ("left_shoe", "right_shoe"):
        p, R = w.obj_pose(reg)
        L = Rb.T @ (p - pb)
        inside = bool(bm["xin"][0] - 0.01 < L[0] < bm["xin"][1] + 0.01 and bm["yin"][0] - 0.01 < L[1] < bm["yin"][1] + 0.01)
        height = float(L[2] - bm["floor"])
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        ok = inside and height < 0.012 and tilt < 6.0
        res["shoes"][reg] = {"ok": bool(ok), "inside_box": inside, "height_above_floor_mm": round(height * 1000, 1),
                             "tilt_deg": round(tilt, 1)}
        ok_all &= ok
        xs.append(R[:, 0])
    res["heel_to_toe"] = bool(xs[0] @ xs[1] < -0.8)
    res["box_moved_mm"] = round(float(np.linalg.norm(pb[:2] - np.array(w.meta["box_start"][:2]))) * 1000, 1)
    res["box_lifted_mm"] = round(float(pb[2] - w.meta["box_start"][2]) * 1000, 1)
    res["box_tilt_deg"] = round(float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1)))), 1)
    held = [a for a in ARMS if w.s.is_grasping(a)[0]]
    res["hands_released"] = not held
    res["success"] = bool(ok_all and res["heel_to_toe"] and not held and res["box_moved_mm"] < 20 and res["box_lifted_mm"] < 4)
    return res


def verdict_retail(w: World) -> dict:
    """Retail packing (owner's choice, 2026-11-29, same as the AR5 task): both shoes inside the box, each lying on its
    side with the sole against one long wall (opposite walls), heel-to-toe, at rest, released; box not tipped.
    Privileged simulator state: used only at `done` (scoring)."""
    m, d = w.m, w.d
    mujoco.mj_forward(m, d)
    bm = w.box_model()
    pb, Rb = w.obj_pose("box")
    res = {"shoes": {}}
    ok_all, walls, toes = True, {}, []
    for reg in ("left_shoe", "right_shoe"):
        G = w.shoe_model(reg)
        p, R = w.obj_pose(reg)
        Pw = G["pts"] @ R.T + p
        L = (Pw - pb) @ Rb
        tol = 0.004
        inside = bool(L[:, 0].min() > bm["xin"][0] - tol and L[:, 0].max() < bm["xin"][1] + tol
                      and L[:, 1].min() > bm["yin"][0] - tol and L[:, 1].max() < bm["yin"][1] + tol)
        below_rim = bool(L[:, 2].max() < bm["rim"] + 0.015)
        sole = -(Rb.T @ R[:, 2])
        toe = Rb.T @ R[:, 0]
        lean = float(np.degrees(np.arcsin(np.clip(abs(sole[2]), 0, 1))))
        wall = "+y" if sole[1] > 0 else "-y"
        faces = float(abs(sole[1]))
        sole_y = L[:, 1].max() if sole[1] > 0 else L[:, 1].min()
        gap = float((bm["yin"][1] - sole_y) if sole[1] > 0 else (sole_y - bm["yin"][0]))
        b = w.s.registry.get(reg)["body"]
        v = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
        on_side = lean < 25 and faces > 0.85
        ok = inside and below_rim and on_side and float(np.linalg.norm(v[3:])) < 0.02
        res["shoes"][reg] = {"ok": bool(ok), "inside_box": inside, "below_rim": below_rim, "on_its_side": bool(on_side),
                             "sole_lean_from_vertical_deg": round(lean, 1), "sole_faces_box_wall": wall,
                             "sole_to_wall_gap_mm": round(gap * 1000, 1), "toe_along_box_x": round(float(toe[0]), 2),
                             "speed_m_s": round(float(np.linalg.norm(v[3:])), 3)}
        ok_all &= ok
        walls[reg] = wall
        toes.append(toe[0])
    res["soles_on_opposite_walls"] = walls["left_shoe"] != walls["right_shoe"]
    res["heel_to_toe"] = bool(toes[0] * toes[1] < -0.7)
    res["box_moved_mm"] = round(float(np.linalg.norm(pb[:2] - np.array(w.meta["box_start"][:2]))) * 1000, 1)
    res["box_tilt_deg"] = round(float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1)))), 1)
    held = [a for a in ARMS if w.s.is_grasping(a)[0]]
    res["hands_released"] = not held
    res["success"] = bool(ok_all and res["soles_on_opposite_walls"] and res["heel_to_toe"] and not held
                          and res["box_tilt_deg"] < 3)
    return res
