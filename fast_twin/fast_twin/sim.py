"""FastTwin: headless, faster-than-real-time MuJoCo twin of the Real2Sim2Real G1 setup.

    sim = FastTwin(config="g1_dex1.yaml")
    obs = sim.reset(seed=123, task="T1_fruit_to_basket")
    res = sim.command(arm_q=q14, gripper_u={"left": 1.0, "right": 0.0}, duration_s=1.5)

Conventions
  * arm vectors are 14-D in the real robot's order (left 7, then right 7, each
    shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw), radians.
  * gripper opening u in [0, 1]: 0 = closed, 1 = fully open.
  * poses are (pos[3], quat[4] w-x-y-z); "base" frame = pelvis (fixed).
  * camera extrinsics T_world_cam are 4x4, camera frame = OpenCV (x right, y down, z forward).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from . import predicates as P
from .builder import build_model
from .layout import PlateBasketLayout, TableLayout, place_on_table
from .tasks import load_task, sample_vars, substitute
from .util import load_config, load_yaml, r2s2r_root

# geom classes
STATIC, OBJECT, ROBOT_STATIC, ARM, GRIPPER = 0, 1, 2, 3, 4
SEG_BACKGROUND, SEG_ROBOT = -1, -2
SEG_GRIPPER = {"left": -3, "right": -4}

STATE_VERSION = 1


class Registry:
    """Object registry: stable ids, names, aliases, semantics."""

    def __init__(self, entries, model):
        self.entries = []
        self.by_id, self._lookup = {}, {}
        for e in entries:
            e = dict(e)
            e["body"] = model.body(e["body"]).id
            e.setdefault("role", "object")
            e.setdefault("aliases", [])
            jid = model.body_jntadr[e["body"]]
            e["movable"] = jid >= 0
            if e["movable"]:
                e["qpos_adr"] = int(model.jnt_qposadr[jid])
                e["dof_adr"] = int(model.jnt_dofadr[jid])
            self.entries.append(e)
            self.by_id[e["id"]] = e
            for k in [e["name"], model.body(e["body"]).name, *e["aliases"]]:
                self._lookup[self._norm(k)] = e

    @staticmethod
    def _norm(s):
        s = str(s).lower().strip().replace("-", " ").replace("_", " ")
        for art in ("the ", "a ", "an "):
            if s.startswith(art):
                s = s[len(art):]
        return " ".join(s.split())

    def get(self, key):
        if isinstance(key, dict):
            return key
        if isinstance(key, (int, np.integer)) and int(key) in self.by_id:
            return self.by_id[int(key)]
        e = self._lookup.get(self._norm(key))
        if e is None:
            raise KeyError(f"unknown object {key!r}")
        return e

    def name_of(self, oid):
        return None if oid is None else self.by_id[oid]["name"]

    def public(self):
        return [{k: e[k] for k in ("id", "name", "category", "color", "aliases", "role")
                 if k in e} for e in self.entries]


class FastTwin:
    def __init__(self, config="g1_dex1.yaml", render: bool = True, verbose: bool = False,
                 cache: bool = True):
        t0 = time.perf_counter()
        self.cfg = load_config(config)
        self.verbose = verbose
        self.model, self.grippers, self.K = build_model(self.cfg, cache=cache)
        m = self.model
        _trim_heap()                         # return compile-time scratch memory to the OS
        self.data = mujoco.MjData(m)
        self._kd = mujoco.MjData(m)          # scratch data for kinematics queries
        rc = self.cfg["robot"]
        self.scene_dir = r2s2r_root() / self.cfg["scene"]["r2s2r_scene"]
        self.arms = list(rc["arm_order"])
        ph = self.cfg.get("physics", {})
        self.dt = m.opt.timestep
        self.n_sub = max(1, int(round(1.0 / (ph.get("control_hz", 50) * self.dt))))
        self.ctrl_dt = self.n_sub * self.dt
        self.trk = self.cfg.get("tracking", {})

        # ---- arm joints / actuators (real-robot order)
        self.arm_jnames = {a: rc["arms"][a]["joints"] for a in self.arms}
        self.jnames = sum((self.arm_jnames[a] for a in self.arms), [])
        js = [m.joint(n) for n in self.jnames]
        self.q_adr = np.array([j.qposadr[0] for j in js])
        self.v_adr = np.array([j.dofadr[0] for j in js])
        self.a_ids = np.array([m.actuator(f"ft_{n}").id for n in self.jnames])
        self.q_lo = np.array([j.range[0] for j in js])
        self.q_hi = np.array([j.range[1] for j in js])
        self.arm_slice = {a: slice(7 * i, 7 * i + 7) for i, a in enumerate(self.arms)}
        for g in self.grippers.values():
            g.bind(m)

        # ---- base frame
        self.base_body = m.body(rc.get("base_frame_body", rc["root_body"])).id
        self.root_body = m.body(rc["root_body"]).id
        self._nominal = {"pelvis_pos": m.body_pos[self.root_body].copy()}
        Rb = np.zeros(9)
        mujoco.mju_quat2Mat(Rb, m.body_quat[self.root_body])
        left = Rb.reshape(3, 3)[:, 1].copy()
        left[2] = 0.0
        self._base_left = left / np.linalg.norm(left)       # lateral jitter direction

        # ---- registry + geom classes
        self.registry = Registry(self.cfg["scene"]["objects"], m)
        self._classify()
        self._container_boxes()
        coll = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        self._owner_geoms = {}
        for g in coll:
            self._owner_geoms.setdefault(int(self.body_owner[m.geom_bodyid[g]]), []).append(g)
        self._obj_geoms = {e["id"]: self._owner_geoms.get(e["id"], []) for e in self.registry.entries}

        # ---- home pose
        self.spawn = load_yaml(self.scene_dir / self.cfg["scene"]["spawn_pose"]) \
            if self.cfg["scene"].get("spawn_pose") else {"joints": {}, "lateral_jitter_m": 0.0}
        self.q_home = np.array([self.spawn["joints"].get(n, 0.0) for n in self.jnames])

        # ---- layout
        self.layout_cfg = load_yaml(self.scene_dir / self.cfg["scene"]["layout"]) \
            if self.cfg["scene"].get("layout") else None
        self._layouts = {}
        self.spawn_ref = self._scene_spawn_ref()
        self.base_mode = rc.get("base_mode", "fixed")
        self.wbc = None
        if self.base_mode == "wbc":
            from .wbc import GrootBalance
            self.wbc = GrootBalance(rc, default_elbow=self.spawn.get("wbc_default_elbow"))
            js = [m.joint(n) for n in self.wbc.body_joints]
            self._wbc_q = np.array([j.qposadr[0] for j in js])
            self._wbc_v = np.array([j.dofadr[0] for j in js])
            self._wbc_act = np.array([m.actuator(f"ft_wbc_{n}").id
                                      for n in self.wbc.body_joints[:self.wbc.n_act]])
            fj = m.joint(rc["free_joint"])
            self._base_q, self._base_v = int(fj.qposadr[0]), int(fj.dofadr[0])
        self._geom_group0 = m.geom_group.copy()
        self._hidden = []
        self._d0 = mujoco.MjData(m)
        mujoco.mj_forward(m, self._d0)

        self.table_layout_cfg = self.cfg["scene"].get("table_layout")
        self.pred = P.PredicateEvaluator(self, self.cfg.get("predicates", {}))
        from .randomize import Randomizer
        self.rand = Randomizer(self)
        self._pending_grip = []                 # (t_apply, arm, ctrl) - command latency
        self._rng_render = np.random.default_rng(0)
        self._render_enabled = render
        self._renderers = {}
        self.task = None
        self.task_vars = {}
        self._faults = {a: {"fail_next_close": False} for a in self.arms}
        self._rest_z = {}
        self.log = None
        self._reset_controller()
        self.build_time_s = time.perf_counter() - t0

    # ================================================================== setup helpers
    def _subtree(self, root):
        m = self.model
        out = set()
        for b in range(m.nbody):
            x = b
            while x > 0:
                if x == root:
                    out.add(b)
                    break
                x = m.body_parentid[x]
        return out

    def _classify(self):
        m = self.model
        robot = self._subtree(self.root_body)
        arm_bodies = {}
        for a in self.arms:
            first = m.jnt_bodyid[m.joint(self.arm_jnames[a][0]).id]
            arm_bodies[a] = self._subtree(first)
        grip_bodies = {a: set(g.ids.bodies) for a, g in self.grippers.items()}
        self.body_owner = np.full(m.nbody, -1, int)       # object id, or <0 robot codes
        self.body_side = np.full(m.nbody, "", object)
        for b in robot:
            self.body_owner[b] = SEG_ROBOT
        for a in self.arms:
            for b in arm_bodies[a]:
                self.body_side[b] = a
            for b in grip_bodies[a]:
                self.body_owner[b] = SEG_GRIPPER[a]
        for e in self.registry.entries:
            for b in self._subtree(e["body"]) | {e["body"]}:
                self.body_owner[b] = e["id"]
        self.geom_class = np.zeros(m.ngeom, int)
        self.geom_seg = np.full(m.ngeom, SEG_BACKGROUND, np.int32)
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            own = self.body_owner[b]
            self.geom_seg[g] = own
            if own >= 0:
                self.geom_class[g] = OBJECT if self.registry.by_id[own]["movable"] else STATIC
            elif own in (SEG_GRIPPER["left"], SEG_GRIPPER["right"]):
                self.geom_class[g] = GRIPPER
            elif own == SEG_ROBOT:
                self.geom_class[g] = ARM if self.body_side[b] else ROBOT_STATIC
            else:
                self.geom_class[g] = STATIC
        self.geom_side = np.array([self.body_side[m.geom_bodyid[g]] for g in range(m.ngeom)], object)
        self.robot_geoms = np.where(np.isin(self.geom_class, [ARM, GRIPPER]))[0]

    def _container_boxes(self):
        """Body-frame AABB of each object's collision geometry (predicates)."""
        m, d = self.model, mujoco.MjData(self.model)
        mujoco.mj_forward(m, d)
        for e in self.registry.entries:
            b = e["body"]
            R, x = d.xmat[b].reshape(3, 3), d.xpos[b]
            pts = []
            for g in range(m.ngeom):
                if m.geom_bodyid[g] != b or not m.geom_contype[g] and not m.geom_conaffinity[g]:
                    continue
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mi = m.geom_dataid[g]
                    V = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
                    W = V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                    pts.append((W - x) @ R)
            if pts:
                P_ = np.vstack(pts)
                e["aabb"] = (P_.min(0), P_.max(0))
            else:
                e["aabb"] = (np.zeros(3), np.zeros(3))

    # ================================================================== controller
    def _reset_controller(self):
        q = self.data.qpos[self.q_adr].copy()
        self._seg = {"q0": q.copy(), "q1": q.copy(), "t0": 0.0, "T": 0.0,
                     "profile": "step", "way": None}
        self._req = q.copy()
        self._q_sp = q.copy()                 # filtered setpoint sent to PD
        self._grip_target = {a: self.grippers[a].u_to_ctrl(1.0) for a in self.arms}
        self._grip_sp = {a: self._grip_target[a].copy() for a in self.arms}

    def _grip_ctrl_range(self, a):
        ids = self.grippers[a].ids.actuators
        r = self.model.actuator_ctrlrange[ids]
        return r[:, 0], r[:, 1]

    def _desired(self, t):
        s = self._seg
        if s["T"] <= 0 or t >= s["t0"] + s["T"]:
            return s["q1"].copy()
        x = max(0.0, (t - s["t0"]) / s["T"])
        if s["way"] is not None:                       # piecewise-linear through waypoints
            W = s["way"]
            fx = x * (len(W) - 1)
            i = min(int(fx), len(W) - 2)
            return W[i] + (fx - i) * (W[i + 1] - W[i])
        prof = s["profile"]
        if prof == "minjerk":
            x = x ** 3 * (10 - 15 * x + 6 * x * x)
        elif prof == "step":
            x = 1.0
        return s["q0"] + x * (s["q1"] - s["q0"])

    def _apply_ctrl(self):
        d = self.data
        if self._pending_grip:
            keep = []
            for (ta, a, c) in self._pending_grip:
                if ta <= d.time + 1e-9:
                    self._grip_target[a] = c
                else:
                    keep.append((ta, a, c))
            self._pending_grip = keep
        if self.wbc is not None:
            b = self._base_q
            d.ctrl[self._wbc_act] = self.wbc.step(
                d.qpos[self._wbc_q].astype(np.float32), d.qvel[self._wbc_v].astype(np.float32),
                d.qpos[b + 3:b + 7].astype(np.float32),
                d.qvel[self._base_v + 3:self._base_v + 6].astype(np.float32),
                rpy=getattr(self, "wbc_rpy", None))           # torso orientation command (GR00T-WBC input; default 0)
        q_des = self._desired(d.time)
        rate = self.trk.get("max_rate_rad_s")
        if rate:
            q_des = self._q_sp + np.clip(q_des - self._q_sp, -rate * self.ctrl_dt, rate * self.ctrl_dt)
        tau = self.trk.get("lag_tau_s", 0.0)
        if tau and tau > 0:
            a = 1.0 - math.exp(-self.ctrl_dt / tau)
            q_des = self._q_sp + a * (q_des - self._q_sp)
        self._q_sp = q_des
        d.ctrl[self.a_ids] = q_des
        for a, g in self.grippers.items():
            tgt, sp = self._grip_target[a], self._grip_sp[a]
            step = g.ctrl_speed() * self.ctrl_dt
            sp = sp + np.clip(tgt - sp, -step, step)
            self._grip_sp[a] = sp
            d.ctrl[g.ids.actuators] = sp

    def _wake(self):
        """Wake every sleeping tree, keeping MuJoCo's sleep bookkeeping consistent.

        Editing qpos of a sleeping body, or a static body's model pose, is not seen
        by the sleep-enabled pipeline. mj_resetData recomputes everything (all trees
        awake, static poses refreshed); the physics state is carried across it, so
        this is a no-op for the dynamics apart from waking."""
        m, d = self.model, self.data
        n = mujoco.mj_stateSize(m, self._SPEC)
        buf = np.zeros(n)
        mujoco.mj_getState(m, d, buf, self._SPEC)
        mujoco.mj_resetData(m, d)
        mujoco.mj_setState(m, d, buf, self._SPEC)
        mujoco.mj_forward(m, d)

    def _set_hidden(self, names):
        """Hide parked objects from all renders (Real2Sim2Real tells its renderers
        the same): move their geoms to group 5, which no camera draws."""
        m = self.model
        m.geom_group[:] = self._geom_group0
        self._hidden = list(names)
        for n in names:
            b = self.registry.get(n)["body"]
            m.geom_group[m.geom_bodyid == b] = 5

    def _tick(self):
        self._apply_ctrl()
        mujoco.mj_step(self.model, self.data, nstep=self.n_sub)
        self.pred.tick(self.data.time)

    # ================================================================== reset
    def _stance_joints(self):
        """Measured WBC stance (legs + waist) for this scene."""
        rc = self.cfg["robot"]
        bp = rc.get("base_pose", {})
        if bp.get("source") == "measured":
            from .util import resolve
            return json.loads(resolve(bp["file"]).read_text())[self.cfg["scene"].get("stance_from", self.cfg["scene"]["name"])]["joints"]
        return dict(rc.get("frozen_joints", {}))

    def _frozen_angles(self):
        """Angles at which the legs/waist are welded (config + measured WBC stance)."""
        if self.wbc is not None:
            return {}
        rc = self.cfg["robot"]
        out = dict(rc.get("frozen_joints", {}))
        bp = rc.get("base_pose", {})
        if bp.get("source") == "measured":
            from .util import resolve
            out.update(json.loads(resolve(bp["file"]).read_text())[self.cfg["scene"].get("stance_from", self.cfg["scene"]["name"])]["joints"])
        return out

    def _scene_spawn_ref(self):
        """(xy, yaw) of the robot base in the scene MJCF: the pose R2S2R samples
        layouts against (before its WBC settles the robot)."""
        import xml.etree.ElementTree as ET
        rc = self.cfg["robot"]
        xml = self.scene_dir / self.cfg["scene"]["mjcf"]
        for b in ET.parse(xml).getroot().iter("body"):
            if b.get("name") == rc["root_body"]:
                pos = np.array([float(v) for v in b.get("pos", "0 0 0").split()])
                q = np.array([float(v) for v in b.get("quat", "1 0 0 0").split()])
                w, x, y, z = q / np.linalg.norm(q)
                yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                return pos[:2], float(yaw)
        return None

    def command_stream(self, arm_q_stream, gripper_native_stream=None, gripper_u_stream=None):
        """Replay a 50 Hz target stream: row k is the arm target (14-D, real order)
        for control tick k, applied as-is (no interpolation) - what the real
        controller and R2S2R's WBC loop do with a streamed lowcmd. Returns the
        measured 14-D q per tick."""
        Q = np.asarray(arm_q_stream, float)
        out = np.zeros_like(Q)
        for k, q in enumerate(Q):
            self._req = q.copy()
            self._seg = {"q0": q, "q1": q, "t0": float(self.data.time), "T": 0.0,
                         "profile": "step", "way": None}       # lag / rate limit still apply
            if gripper_native_stream is not None:
                for a, v in gripper_native_stream[k].items():
                    g = self.grippers[a]
                    self._grip_target[a] = g.native_to_ctrl(v) if g.n_native > 1 else g.u_to_ctrl(g.native_to_u(v))
                    self._grip_sp[a] = self._grip_target[a].copy()
            if gripper_u_stream is not None:
                for a, u in gripper_u_stream[k].items():
                    self._grip_target[a] = self.grippers[a].u_to_ctrl(u)
            self._tick()
            out[k] = self.data.qpos[self.q_adr]
        return out

    def _layout_for(self, present, overrides=None):
        ov = json.dumps(overrides or {}, sort_keys=True)
        key = (tuple(sorted(present)) if present is not None else None, ov)
        if key in self._layouts:                    # LRU: T6 has many object subsets
            self._layouts[key] = self._layouts.pop(key)
        else:
            while len(self._layouts) >= 24:
                self._layouts.pop(next(iter(self._layouts)))
            if self.layout_cfg is not None:
                cfg = {**self.layout_cfg, **(overrides or {})}
                self._layouts[key] = PlateBasketLayout(self.model, self._d0, cfg, self.root_body,
                                                       present=list(key[0]) if key[0] is not None else None,
                                                       ref_pose=self.spawn_ref)
            else:
                cfg = {**self.table_layout_cfg, **(overrides or {})}
                self._layouts[key] = TableLayout(self.model, self._d0, cfg, self.root_body,
                                                 ref_pose=self.spawn_ref)
        return self._layouts[key]

    def reset(self, seed: int = 0, task="T1_fruit_to_basket", options: dict | None = None):
        options = dict(options or {})
        m, d = self.model, self.data
        seed = int(seed)
        rng_task = np.random.default_rng([seed, 1])
        rng_spawn = np.random.default_rng([seed, 2])
        rng_layout = np.random.default_rng(seed)       # == Real2Sim2Real's randomizer stream
        self._rng_episode = np.random.default_rng([seed, 9])

        self.task = load_task(task) if task is not None else None
        t = self.task or {}
        if t.get("scene") and t["scene"] != self.cfg["scene"]["name"]:
            raise ValueError(f"task {t.get('id')} needs scene {t['scene']!r}; this sim is "
                             f"{self.cfg['scene']['name']!r} (use e.g. configs/g1_dex1_{t['scene']}.yaml)")
        # spawn: lateral base jitter. The base is a static body, so its pose must
        # be set BEFORE mj_resetData (static poses are cached by the sleep pipeline).
        jit = float(options.get("lateral_jitter_m", self.cfg["scene"].get(
            "spawn_lateral_jitter_m", self.spawn.get("lateral_jitter_m", 0.0))))
        off = float(rng_spawn.uniform(-jit, jit)) if jit > 0 else 0.0
        if self.wbc is None:
            m.body_pos[self.root_body] = self._nominal["pelvis_pos"] + self._base_left * off
        mujoco.mj_resetData(m, d)
        mujoco.mj_resetData(m, self._kd)          # scratch data caches static poses too
        if self.wbc is not None:                  # floating base: measured WBC stance
            d.qpos[self._base_q:self._base_q + 2] += self._base_left[:2] * off
            for jn, ang in self._stance_joints().items():
                d.qpos[m.joint(jn).qposadr[0]] = ang
            self.wbc.reset()
        self._faults = {a: {"fail_next_close": False} for a in self.arms}
        self._pending_grip = []
        self._rng_render = np.random.default_rng([seed, 5])

        # domain randomisation (model parameters restored to nominal first)
        preset = options.get("preset", (t.get("layout") or {}).get("preset", "nominal"))
        rspec = self.rand.resolve(preset, options.get("randomize"))
        draws = self.rand.apply(rspec, {"physics": np.random.default_rng([seed, 3]),
                                        "visual": np.random.default_rng([seed, 4])})

        # task variables
        self.task_vars = sample_vars(t, rng_task, options) if t else {}
        present, table_items = None, []
        if t.get("present") is not None:
            present_names = substitute(t["present"], self.task_vars)
            present_names = list(present_names) + list(self.task_vars.get("distractors", []))
            present = [self._layout_needle(n) for n in present_names]
        if t.get("table_items"):
            table_items = list(substitute(t["table_items"], self.task_vars))
            present = (present or []) + [self._layout_needle(n) for n in table_items
                                         if self.layout_cfg is not None]

        # spawn: home pose
        q_home = np.array(options.get("arm_q0", self.q_home), float)
        d.qpos[self.q_adr] = q_home
        mujoco.mj_forward(m, d)

        # grippers
        u0 = options.get("gripper_u0", 1.0)
        for a, g in self.grippers.items():
            ua = u0[a] if isinstance(u0, dict) else u0
            c = g.u_to_ctrl(ua)
            for adr in g.ids.qpos_adr:
                d.qpos[adr] = c[0] if len(c) == 1 else c[g.ids.qpos_adr.index(adr)]

        # layout
        layout_info = None
        if (self.layout_cfg is not None or self.table_layout_cfg) and options.get("layout", True):
            distract = [n for n in self.task_vars.get("distractors", [])
                        if self.layout_cfg is not None and self._layout_needle(n) in (present or [])]
            if distract:
                full = self._layout_for(None, rspec.get("layout"))     # knows every item
                on_plate = [x for x in present if x not in full.fixed]
                while distract and not full.plate_fits(on_plate):
                    n = distract.pop()                    # deterministic: last drawn first
                    present = [x for x in present if x != self._layout_needle(n)]
                    on_plate = [x for x in on_plate if x != self._layout_needle(n)]
                    table_items.append(n)
            while True:
                lay = self._layout_for(present, rspec.get("layout"))
                mujoco.mj_forward(m, d)
                layout_info = lay.apply(d, rng_layout)
                if not (layout_info or {}).get("fallback") or not distract:
                    break
                # the plate cannot hold them all: move one distractor to the table
                n = distract.pop()
                present = [x for x in present if x != self._layout_needle(n)]
                table_items.append(n)
            hidden = [self.registry.name_of(self.body_owner[m.body(n).id]) for (_, _, n, _) in lay.parked]
            if table_items:
                # items that start on the table, off the plate (e.g. T2): placed in a
                # robot-frame region clear of everything already on the table
                region = t.get("table_region", {"fwd": [0.22, 0.38], "left": [-0.30, 0.30]})
                avoid = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
                         and self.geom_class[g] in (1, 3, 4)
                         and self._owner_label(self.body_owner[m.geom_bodyid[g]]) not in hidden + table_items]
                bodies = [self.registry.get(n)["body"] for n in table_items]
                tf = (lay.t_xy, lay.ax, lay.ay) if hasattr(lay, "ax") else None
                placed = place_on_table(m, d, bodies, None, region, rng_layout, avoid, self.root_body,
                                        clearance=t.get("table_clearance", 0.03), top_z=lay.top_z,
                                        half=getattr(lay, "half", None), table_frame=tf)
                layout_info = dict(layout_info or {}, table_items=placed)
                # nowhere left on the table: park it with the other unused objects
                for n, b in zip(list(table_items), bodies):
                    if placed.get(m.body(b).name) is None:
                        e = self.registry.get(n)
                        a = e["qpos_adr"]
                        d.qpos[a:a + 3] = [lay.t_xy[0] + lay.ax[0] * 6.0, lay.t_xy[1] + lay.ax[1] * 6.0, 0.2]
                        table_items.remove(n)
                        if n in self.task_vars.get("distractors", []):
                            self.task_vars["distractors"].remove(n)
                        hidden.append(n)
            self._set_hidden([h for h in hidden if h not in table_items])
        else:
            self._set_hidden([])
        # explicit object poses (world frame: x y z qw qx qy qz), e.g. from a task layout
        for name, pose in (options.get("object_poses") or {}).items():
            e = self.registry.get(name)
            a, v = e["qpos_adr"], e["dof_adr"]
            d.qpos[a:a + 7] = pose
            d.qvel[v:v + 6] = 0.0
        if options.get("object_poses"):
            mujoco.mj_forward(m, d)
        self._wake()
        self._reset_controller()
        # R2S2R's spawn_pose.json is the arms' measured REST pose under the WBC
        # (sagging under gravity); hold it exactly with the matching PD targets.
        home_ctrl = self._ctrl_target(q_home, True)
        self._req = q_home.copy()
        self._q_sp = home_ctrl.copy()
        self._seg["q0"] = self._seg["q1"] = home_ctrl.copy()
        for a, g in self.grippers.items():
            ua = u0[a] if isinstance(u0, dict) else u0
            self._grip_target[a] = g.u_to_ctrl(ua)
            self._grip_sp[a] = self._grip_target[a].copy()

        # settle
        settle = float(options.get("settle_s", self.cfg.get("physics", {}).get("settle_s", 0.3)))
        self.pred.reset([])
        settle_max = float(options.get("settle_max_s", self.cfg.get("physics", {}).get("settle_max_s", 2.0)))
        for _ in range(int(round(settle / self.ctrl_dt))):
            self._tick()
        # keep settling (in 0.1 s chunks) until every visible object is at rest:
        # rounded objects dropped onto the table can rock for a while
        movable = [e for e in self.registry.entries if e["movable"] and e["name"] not in self._hidden]
        while d.time < settle_max - 1e-9 and any(
                np.linalg.norm(d.qvel[e["dof_adr"]:e["dof_adr"] + 3]) > 0.01
                or np.linalg.norm(d.qvel[e["dof_adr"] + 3:e["dof_adr"] + 6]) > 0.3 for e in movable):
            for _ in range(5):
                self._tick()
        settled_s = float(d.time)
        d.time = 0.0
        self._rest_z = {e["id"]: float(d.xipos[e["body"]][2]) for e in self.registry.entries}

        # task predicates / instruction
        self.success_preds = [P.parse(substitute(p, self.task_vars)) for p in t.get("success", [])]
        self.pred.reset(self.success_preds)
        instr = t.get("instructions", [""])
        k = int(options.get("instruction_index", rng_task.integers(len(instr)))) if instr else 0
        self.instruction = substitute(instr[k], {**self.task_vars,
                                                 **{kk: self._spoken(v) for kk, v in self.task_vars.items()
                                                    if isinstance(v, str)}}) if instr else ""
        self.max_sim_time_s = float(t.get("max_sim_time_s", 1e9))
        self.log = {"seed": seed, "task": t.get("id"), "options": _jsonable(options),
                    "task_vars": _jsonable(self.task_vars), "instruction": self.instruction,
                    "layout": _jsonable(layout_info), "preset": preset if isinstance(preset, str) else "custom",
                    "randomisation": _jsonable({"lateral_jitter_m": off, **draws}),
                    "settle_s": settled_s,
                    "commands": [], "events": {}, "outcome": None}
        return self.observe()

    def _layout_needle(self, name):
        body = self.model.body(self.registry.get(name)["body"]).name
        pool = (self.layout_cfg or {}).get("fruits", [])
        needle = next((f for f in pool if f in body), None)
        if needle is None:
            raise ValueError(f"{name!r} is not a layout item of this scene")
        return needle

    def _spoken(self, name):
        try:
            e = self.registry.get(name)
        except KeyError:
            return name
        return e["aliases"][0].replace("the ", "") if e["aliases"] else e["name"]

    def observe(self, cameras=None, modes=None):
        obs = {"state": self.get_robot_state(), "objects": self.get_object_states(),
               "instruction": getattr(self, "instruction", ""),
               "task_meta": {"task": (self.task or {}).get("id"), "vars": self.task_vars,
                             "success": [P.to_str(p) for p in getattr(self, "success_preds", [])],
                             "arms": (self.task or {}).get("arms", self.arms),
                             "max_sim_time_s": getattr(self, "max_sim_time_s", None)},
               "time": float(self.data.time)}
        if self._render_enabled:
            obs["images"] = self.render(cameras, modes)
        return obs

    # ================================================================== command
    def sag_offset(self, q14):
        """Static gravity torque of the arms at q14 divided by the PD stiffness:
        adding it to a joint target makes the (gravity-free) PD hold exactly q14.
        Uses only the kinematic tree (a held object's weight is not included)."""
        m, kd = self.model, self._kd
        kd.qpos[:] = self.data.qpos
        kd.qpos[self.q_adr] = q14
        kd.qvel[:] = 0
        mujoco.mj_kinematics(m, kd)
        mujoco.mj_comPos(m, kd)
        mujoco.mj_comVel(m, kd)
        bias = np.zeros(m.nv)
        mujoco.mj_rne(m, kd, 0, bias)
        kp = m.actuator_gainprm[self.a_ids, 0]
        return bias[self.v_adr] / kp

    def _ctrl_target(self, q_req, compensate):
        if not compensate:
            return q_req.copy()
        lo, hi = self.model.actuator_ctrlrange[self.a_ids].T
        return np.clip(q_req + self.sag_offset(q_req), lo, hi)

    def _to_arm_vector(self, arm_q):
        q = self._req.copy()
        if arm_q is None:
            return q
        if isinstance(arm_q, dict):
            for a, v in arm_q.items():
                if v is not None:
                    q[self.arm_slice[a]] = np.asarray(v, float)
            return q
        v = np.asarray(arm_q, float).reshape(-1)
        if v.size != 14:
            raise ValueError("arm_q must be 14-D (left 7 + right 7) or {arm: 7-D}")
        return v

    def command(self, arm_q=None, gripper_u=None, duration_s: float = 1.0, until=None,
                profile: str | None = None, waypoints=None, gripper_native=None,
                abort_on_collision: bool = True, compensate_sag: bool | None = None):
        """Move to joint targets (real-robot order/units) over `duration_s` of sim time.

        arm_q: 14-D, {arm: 7-D}, or None (hold). waypoints: optional list of 14-D
        joint vectors traversed piecewise-linearly (arm_q = last one).
        gripper_u: float (both) or {arm: u}. gripper_native: {arm: native} (real units).
        until: callable(sim) -> bool, checked every control tick.
        compensate_sag: add the static gravity offset to the targets (default from
        config tracking.compensate_sag; the real controller sends raw targets).
        """
        if compensate_sag is None:
            compensate_sag = bool(self.trk.get("compensate_sag", False))
        d = self.data
        t_wall = time.perf_counter()
        if waypoints is not None:
            W = [self._to_arm_vector(w) for w in waypoints]
            target = W[-1]
        else:
            W = None
            target = self._to_arm_vector(arm_q)
        margin = self.trk.get("limit_margin_rad", 0.0)
        bad = np.where((target < self.q_lo - 1e-9 + margin) | (target > self.q_hi + 1e-9 - margin))[0]
        if W is not None:
            for w in W:
                bad = np.union1d(bad, np.where((w < self.q_lo) | (w > self.q_hi))[0])
        entry = {"t": float(d.time), "arm_q": target.tolist(), "duration_s": duration_s,
                 "gripper_u": _jsonable(gripper_u), "gripper_native": _jsonable(gripper_native)}
        if len(bad):
            res = self._result(target, "joint_limit", t_wall, 0)
            res["limit_violations"] = [self.jnames[i] for i in bad]
            entry["result"] = "joint_limit"
            self.log["commands"].append(entry) if self.log else None
            return res
        # gripper targets
        gu, graw = {}, {}
        if gripper_native is not None:
            for a, v in gripper_native.items():
                g = self.grippers[a]
                if g.n_native > 1 and hasattr(g, "native_to_ctrl"):
                    graw[a] = g.native_to_ctrl(v)          # raw joint command (Dex3 7-D)
                else:
                    gu[a] = g.native_to_u(v)
        if gripper_u is not None:
            gu.update(gripper_u if isinstance(gripper_u, dict) else {a: gripper_u for a in self.arms})
        for a, u in gu.items():
            u = float(u)
            if self._faults[a]["fail_next_close"] and u < self.grippers[a].measured_u(d) - 1e-3:
                self._faults[a]["fail_next_close"] = False
                u = self.grippers[a].measured_u(d)                 # ignore the close
                entry["fault"] = f"fail_next_close({a})"
            graw[a] = self.grippers[a].u_to_ctrl(u)
        lat = self.rand.latency_ticks * self.ctrl_dt          # command latency (randomised)
        for a, c in graw.items():
            self._pending_grip.append((float(d.time) + lat, a, np.clip(c, *self._grip_ctrl_range(a))))
        # trajectory segment starts from the current setpoint (after the latency)
        self._req = target.copy()
        ctrl_target = self._ctrl_target(target, compensate_sag)
        if W is not None:
            W = [self._ctrl_target(w, compensate_sag) for w in W]
        entry["compensate_sag"] = bool(compensate_sag)
        self._seg = {"q0": self._q_sp.copy(), "q1": ctrl_target, "t0": float(d.time) + lat,
                     "T": float(duration_s), "profile": profile or self.trk.get("profile", "minjerk"),
                     "way": None if W is None else np.array([self._q_sp.copy()] + W)}
        n = max(1, int(math.ceil(duration_s / self.ctrl_dt - 1e-9)))
        reason, ticks = None, 0
        thr = self.trk.get("collision_abort_force_n", 30.0)
        for ticks in range(1, n + 1):
            self._tick()
            if abort_on_collision and thr and self._collision_force() > thr:
                reason = "collision"
                q = d.qpos[self.q_adr].copy()          # stop: hold where we are
                self._req = q.copy()
                qc = self._ctrl_target(q, compensate_sag)
                self._seg = {"q0": qc, "q1": qc, "t0": float(d.time), "T": 0.0,
                             "profile": "step", "way": None}
                self._q_sp = qc.copy()
                break
            if until is not None and until(self):
                break
        else:
            if until is not None:
                reason = "timeout"
        res = self._result(target, reason, t_wall, ticks)
        entry["result"] = reason or ("reached" if res["reached"] else "not_reached")
        if self.log is not None:
            self.log["commands"].append(entry)
        return res

    # ---------------------------------------------------------------- native layout
    def _layout_kind(self):
        k = self.cfg.get("native_layout")
        if k:
            return k
        return "grouped" if all(g.n_native == 1 for g in self.grippers.values()) else "interleaved"

    def _arm_native_names(self, a):
        return [f"k{''.join(w.capitalize() for w in n.replace('_joint', '').split('_'))}"
                for n in self.arm_jnames[a]]

    def _grip_native_names(self, a):
        g = self.grippers[a]
        if g.n_native == 1:
            return [f"k{a.capitalize()}Gripper"]
        return [f"{a}_hand_{n}" for n in g.native_names()]

    def _native_blocks(self):
        """[(kind, arm)] in the real robot's vector order.
        grouped     (Dex1-1, G1_DEX1_CONFIG): L arm, R arm, L gripper, R gripper
        interleaved (Dex3, R2S2R 28-D):       L arm, L hand, R arm, R hand"""
        if self._layout_kind() == "grouped":
            return [("arm", a) for a in self.arms] + [("grip", a) for a in self.arms]
        return [x for a in self.arms for x in (("arm", a), ("grip", a))]

    def native_layout(self):
        names = []
        for kind, a in self._native_blocks():
            names += self._arm_native_names(a) if kind == "arm" else self._grip_native_names(a)
        return names

    def get_native_state(self):
        """Current state as the real robot's vector (arm rad + gripper native units)."""
        d = self.data
        v = []
        for kind, a in self._native_blocks():
            if kind == "arm":
                v += list(d.qpos[self.q_adr[self.arm_slice[a]]])
            else:
                v += list(np.atleast_1d(self.grippers[a].native_state(d)))
        return np.array(v)

    def split_native(self, vec):
        """Native vector -> (arm_q 14-D, {arm: native gripper command})."""
        vec = np.asarray(vec, float)
        q = np.zeros(14)
        g, i = {}, 0
        for kind, a in self._native_blocks():
            if kind == "arm":
                q[self.arm_slice[a]] = vec[i:i + 7]
                i += 7
            else:
                n = self.grippers[a].n_native
                g[a] = vec[i:i + n].copy() if n > 1 else float(vec[i])
                i += n
        if i != len(vec):
            raise ValueError(f"native vector has {len(vec)} entries, layout needs {i}")
        return q, g

    def join_native(self, arm_q, gripper_native):
        arm_q = np.asarray(arm_q, float)
        v = []
        for kind, a in self._native_blocks():
            v += list(arm_q[self.arm_slice[a]]) if kind == "arm" else \
                list(np.atleast_1d(gripper_native[a]))
        return np.array(v)

    def command_native(self, vec, duration_s=1.0, **kw):
        """command() with the real robot's vector (16-D Dex1-1, 28-D Dex3, ...)."""
        q, g = self.split_native(vec)
        return self.command(arm_q=q, gripper_native=g, duration_s=duration_s, **kw)

    def step(self, n_ticks: int = 1):
        """Advance n control ticks holding the current targets."""
        for _ in range(int(n_ticks)):
            self._tick()

    def _result(self, target, reason, t_wall, ticks):
        q = self.data.qpos[self.q_adr]
        err = target - q
        tol = self.trk.get("reached_tol_rad", 0.03)
        return {"reached": bool(np.max(np.abs(err)) < tol and reason is None),
                "final_error": {"max_abs_rad": float(np.max(np.abs(err))),
                                "per_joint": err.tolist(),
                                **{a: float(np.max(np.abs(err[self.arm_slice[a]]))) for a in self.arms}},
                "contacts": self.robot_contacts(),
                "grasp": {a: self.registry.name_of(self.is_grasping(a)[1]) for a in self.arms},
                "aborted_reason": reason, "sim_time": float(self.data.time),
                "ticks": int(ticks), "wall_s": time.perf_counter() - t_wall}

    def _collision_force(self):
        """Largest normal force on an aborting robot contact (env / self)."""
        d, m = self.data, self.model
        if d.ncon == 0:
            return 0.0
        g = d.contact.geom[:d.ncon]
        c1, c2 = self.geom_class[g[:, 0]], self.geom_class[g[:, 1]]
        rob1, rob2 = np.isin(c1, (ARM, GRIPPER)), np.isin(c2, (ARM, GRIPPER))
        envish = (STATIC, ROBOT_STATIC)
        bad = (rob1 & np.isin(c2, envish)) | (rob2 & np.isin(c1, envish))
        both = rob1 & rob2
        if both.any():
            s1, s2 = self.geom_side[g[:, 0]], self.geom_side[g[:, 1]]
            gs1 = np.array([self.body_owner[m.geom_bodyid[x]] for x in g[:, 0]])
            gs2 = np.array([self.body_owner[m.geom_bodyid[x]] for x in g[:, 1]])
            side1 = np.where(gs1 == SEG_GRIPPER["left"], "left", np.where(gs1 == SEG_GRIPPER["right"], "right", s1))
            side2 = np.where(gs2 == SEG_GRIPPER["left"], "left", np.where(gs2 == SEG_GRIPPER["right"], "right", s2))
            bad |= both & (side1 != side2)
        idx = np.where(bad)[0]
        if not len(idx):
            return 0.0
        f6 = np.zeros(6)
        fmax = 0.0
        for c in idx:
            mujoco.mj_contactForce(m, d, int(c), f6)
            fmax = max(fmax, abs(f6[0]))
        return fmax

    # ================================================================== state queries
    def _owner_name(self, g):
        o = self.body_owner[self.model.geom_bodyid[g]]
        if o >= 0:
            return self.registry.by_id[o]["name"]
        if o == SEG_ROBOT:
            return "robot:" + self.model.body(self.model.geom_bodyid[g]).name
        if o in (SEG_GRIPPER["left"], SEG_GRIPPER["right"]):
            return f"gripper:{'left' if o == SEG_GRIPPER['left'] else 'right'}"
        return "env:" + (self.model.geom(g).name or self.model.body(self.model.geom_bodyid[g]).name)

    def robot_contacts(self):
        """Contacts involving arm/gripper geoms, aggregated per (robot part, other)."""
        d, m = self.data, self.model
        out = {}
        f6 = np.zeros(6)
        for c in range(d.ncon):
            g1, g2 = int(d.contact.geom[c, 0]), int(d.contact.geom[c, 1])
            r1 = self.geom_class[g1] in (ARM, GRIPPER)
            r2 = self.geom_class[g2] in (ARM, GRIPPER)
            if not (r1 or r2):
                continue
            if not r1:
                g1, g2 = g2, g1
            mujoco.mj_contactForce(m, d, c, f6)
            k = (self._owner_name(g1), self._owner_name(g2))
            out[k] = out.get(k, 0.0) + abs(f6[0])
        return [{"robot": k[0], "other": k[1], "force_n": round(v, 3)} for k, v in out.items()]

    def _pose(self, pos, mat):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.asarray(mat, float).reshape(9))
        return {"pos": np.asarray(pos, float).copy(), "quat": q}

    def _to_base(self, p, data=None):
        d = data or self.data
        R, x = d.xmat[self.base_body].reshape(3, 3), d.xpos[self.base_body]
        return R.T @ (np.asarray(p) - x)

    def _pose_in_base(self, pos, mat, data=None):
        d = data or self.data
        R, x = d.xmat[self.base_body].reshape(3, 3), d.xpos[self.base_body]
        return self._pose(R.T @ (pos - x), R.T @ np.asarray(mat).reshape(3, 3))

    def is_grasping(self, arm):
        return self.grippers[arm].is_grasping(self.model, self.data, self.body_owner)

    def _grasped_by(self, oid):
        for a in self.arms:
            ok, o = self.is_grasping(a)
            if ok and o == oid:
                return a
        return None

    def _contacts_of(self, oid):
        d, m = self.data, self.model
        out = set()
        for c in range(d.ncon):
            o1 = self.body_owner[m.geom_bodyid[d.contact.geom[c, 0]]]
            o2 = self.body_owner[m.geom_bodyid[d.contact.geom[c, 1]]]
            if o1 == oid:
                out.add(int(o2))
            elif o2 == oid:
                out.add(int(o1))
        # MuJoCo generates no contacts for a sleeping body resting on a static or
        # sleeping one: fall back to geometry (surfaces within contact_tol_m)
        e = self.registry.by_id.get(oid)
        if e is not None and e["movable"] and d.tree_asleep[m.body_treeid[e["body"]]] >= 0:
            from .layout import any_closer
            tol = self.cfg.get("predicates", {}).get("contact_tol_m", 0.003)
            mine = self._obj_geoms[oid]
            for o2, gs in self._owner_geoms.items():
                if o2 == oid or o2 in out:
                    continue
                if any_closer(m, d, mine, gs, tol):
                    out.add(int(o2))
        return out

    def _in_frame(self, obj, ref):
        d = self.data
        R, x = d.xmat[ref["body"]].reshape(3, 3), d.xpos[ref["body"]]
        return R.T @ (d.xipos[obj["body"]] - x)

    def get_robot_state(self):
        d = self.data
        st = {"q": d.qpos[self.q_adr].copy(), "dq": d.qvel[self.v_adr].copy(),
              "q_setpoint": self._q_sp.copy(), "q_target": self._req.copy(),
              "joint_names": list(self.jnames), "time": float(d.time),
              "tau": d.actuator_force[self.a_ids].copy(), "grippers": {}, "tcp": {}}
        for a, g in self.grippers.items():
            ok, oid = self.is_grasping(a)
            fc = g.finger_contacts(self.model, d, self.body_owner)
            st["grippers"][a] = {"type": g.type_name, "u": g.measured_u(d), "width": g.width(d),
                                 "native": g.native_state(d), "u_target": None,
                                 "grasping": ok, "object": self.registry.name_of(oid),
                                 "finger_forces": [float(sum(f.values())) for f in fc]}
            sid = g.ids.tcp_site
            pos, mat = d.site_xpos[sid], d.site_xmat[sid]
            st["tcp"][a] = {"world": self._pose(pos, mat), "base": self._pose_in_base(pos, mat)}
        return st

    def get_object_states(self):
        d = self.data
        out = {}
        grasp = {a: self.is_grasping(a) for a in self.arms}
        v6 = np.zeros(6)
        for e in self.registry.entries:
            b = e["body"]
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
            out[e["name"]] = {"id": e["id"], "pos": d.xpos[b].copy(),
                              "quat": d.xquat[b].copy(), "com": d.xipos[b].copy(),
                              "lin_vel": v6[3:].copy(), "ang_vel": v6[:3].copy(),
                              "in_contact_with": sorted(self._owner_label(o) for o in self._contacts_of(e["id"])),
                              "grasped_by": next((a for a, (ok, o) in grasp.items() if ok and o == e["id"]), None),
                              "category": e.get("category"), "parked": e["name"] in self._hidden}
        return out

    def _owner_label(self, o):
        if o >= 0:
            return self.registry.by_id[o]["name"]
        return {SEG_ROBOT: "robot", SEG_GRIPPER["left"]: "gripper_left",
                SEG_GRIPPER["right"]: "gripper_right"}.get(o, "env")

    # ================================================================== predicates
    def evaluate(self, predicates):
        return self.pred.evaluate(predicates)

    def task_success(self):
        r = self.pred.evaluate(self.success_preds)
        r["timed_out"] = bool(self.data.time > self.max_sim_time_s)
        r["success"] = bool(r["all"]) and not r["timed_out"]
        if self.log is not None:
            self.log["outcome"] = {"success": r["success"], "results": r["results"],
                                   "sim_time": float(self.data.time)}
            self.log["events"] = dict(self.pred.events)
        return r

    def track(self, predicate):
        """Track first-true times of a predicate's atoms (for before())."""
        self.pred.track(P.parse(predicate))

    # ================================================================== kinematics
    def _kin(self, q, arm=None, with_com=False):
        kd = self._kd
        kd.qpos[:] = self.data.qpos
        if q is not None:
            q = np.asarray(q, float)
            if arm is not None:
                kd.qpos[self.q_adr[self.arm_slice[arm]]] = q
            elif isinstance(q, dict):
                for a, v in q.items():
                    kd.qpos[self.q_adr[self.arm_slice[a]]] = v
            else:
                kd.qpos[self.q_adr] = q
        mujoco.mj_kinematics(self.model, kd)
        mujoco.mj_camlight(self.model, kd)        # camera frames (fk on cameras)
        if with_com:
            mujoco.mj_comPos(self.model, kd)
        return kd

    def _frame(self, frame):
        m = self.model
        if frame in ("tcp_left", "tcp_right"):
            return "site", m.site(frame).id
        for kind, fn in (("site", m.site), ("body", m.body), ("camera", m.camera)):
            try:
                return kind, fn(frame).id
            except KeyError:
                continue
        raise KeyError(f"unknown frame {frame!r}")

    def fk(self, q=None, frame="tcp_left", ref="world", arm=None):
        """Pose of `frame` (site/body/camera name or tcp_left/right) for arm joints q
        (14-D, or 7-D with arm=...). None = current q. Returns {pos, quat, mat}."""
        kd = self._kin(q, arm)
        kind, i = self._frame(frame)
        if kind == "site":
            pos, mat = kd.site_xpos[i], kd.site_xmat[i]
        elif kind == "body":
            pos, mat = kd.xpos[i], kd.xmat[i]
        else:
            pos, mat = kd.cam_xpos[i], kd.cam_xmat[i]
        mat = np.asarray(mat).reshape(3, 3)
        if ref == "base":
            out = self._pose_in_base(pos, mat, kd)
        else:
            out = self._pose(pos, mat)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, out["quat"])
        out["mat"] = R.reshape(3, 3)
        return out

    def jacobian(self, q=None, frame="tcp_left", ref="world", arm=None):
        """6 x N geometric Jacobian [linear; angular] of `frame` w.r.t. the arm joints
        (N = 14, or 7 when arm is given), expressed in world or base frame."""
        kd = self._kin(q, arm, with_com=True)
        kind, i = self._frame(frame)
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        if kind == "site":
            mujoco.mj_jacSite(self.model, kd, jp, jr, i)
        elif kind == "body":
            mujoco.mj_jacBody(self.model, kd, jp, jr, i)
        else:
            mujoco.mj_jac(self.model, kd, jp, jr, kd.cam_xpos[i], self.model.cam_bodyid[i])
        cols = self.v_adr[self.arm_slice[arm]] if arm else self.v_adr
        J = np.vstack([jp[:, cols], jr[:, cols]])
        if ref == "base":
            R = kd.xmat[self.base_body].reshape(3, 3)
            J = np.vstack([R.T @ J[:3], R.T @ J[3:]])
        return J

    def reachable_workspace(self, arm, n=4000, seed=0, collision_free=True, frame="base"):
        """Sampled TCP envelope of one arm: uniform joint samples within limits (the
        other arm at home), optionally dropping self/environment collisions.
        Returns {points (N x 3), aabb (2 x 3), approach (N x 3 TCP +x axes), frame}.
        Cached per (arm, n, seed, collision_free, frame)."""
        key = (arm, n, seed, collision_free, frame)
        cache = self.__dict__.setdefault("_ws_cache", {})
        if key in cache:
            return cache[key]
        rng = np.random.default_rng(seed)
        sl = self.arm_slice[arm]
        pts, axes = [], []
        q = self.q_home.copy()
        for _ in range(n):
            q[sl] = self.q_lo[sl] + (self.q_hi[sl] - self.q_lo[sl]) * rng.uniform(size=7)
            if collision_free and self.check_collision(q):
                continue
            f = self.fk(q, f"tcp_{arm}", ref=frame)
            pts.append(f["pos"])
            axes.append(f["mat"][:, 0])
        P = np.array(pts)
        out = {"points": P, "approach": np.array(axes), "frame": frame,
               "aabb": np.stack([P.min(0), P.max(0)]) if len(P) else np.zeros((2, 3)),
               "n_samples": n, "n_valid": len(P)}
        cache[key] = out
        return out

    def joint_limits(self):
        return {"names": list(self.jnames), "lower": self.q_lo.copy(), "upper": self.q_hi.copy()}

    def check_collision(self, q=None, arm=None, margin: float = 0.0):
        """Contacts (penetration <= margin) involving arm/gripper geoms at joint
        config q, with objects at their current poses. List of (a, b, dist)."""
        kd = self._kin(q, arm)
        mujoco.mj_collision(self.model, kd)
        out = []
        for c in range(kd.ncon):
            g1, g2 = int(kd.contact.geom[c, 0]), int(kd.contact.geom[c, 1])
            if not (self.geom_class[g1] in (ARM, GRIPPER) or self.geom_class[g2] in (ARM, GRIPPER)):
                continue
            if kd.contact.dist[c] > margin:
                continue
            if self.geom_class[g2] in (ARM, GRIPPER) and self.geom_class[g1] not in (ARM, GRIPPER):
                g1, g2 = g2, g1
            out.append((self._owner_name(g1) + "/" + (self.model.geom(g1).name or str(g1)),
                        self._owner_name(g2) + "/" + (self.model.geom(g2).name or str(g2)),
                        float(kd.contact.dist[c])))
        return out

    # ================================================================== state save / restore
    _SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

    def get_state(self) -> bytes:
        import msgpack
        m, d = self.model, self.data
        self._wake()       # restored and live continuations then start identically
        n = mujoco.mj_stateSize(m, self._SPEC)
        buf = np.zeros(n)
        mujoco.mj_getState(m, d, buf, self._SPEC)
        py = {"v": STATE_VERSION,
              "mj": buf.tobytes(),
              "pelvis_pos": m.body_pos[self.root_body].tobytes(),
              "hidden": list(self._hidden),
              "seg": {k: (v.tobytes() if isinstance(v, np.ndarray) else v)
                      for k, v in self._seg.items() if k != "way"},
              "way": None if self._seg["way"] is None else
              [self._seg["way"].shape, self._seg["way"].tobytes()],
              "q_sp": self._q_sp.tobytes(),
              "q_req": self._req.tobytes(),
              "grip_target": {a: v.tobytes() for a, v in self._grip_target.items()},
              "grip_sp": {a: v.tobytes() for a, v in self._grip_sp.items()},
              "faults": self._faults,
              "rand": self.rand.snapshot(),
              "wbc": self.wbc.get_state() if self.wbc is not None else None,
              "pending_grip": [[ta, a, c.tobytes()] for ta, a, c in self._pending_grip],
              "rng_render": json.dumps(self._rng_render.bit_generator.state),
              "events": self.pred.events, "streak": self.pred._streak,
              "tracked": [P.to_str(t) for t in self.pred.tracked],
              "rest_z": {str(k): v for k, v in self._rest_z.items()},
              "rng": json.dumps(self._rng_episode.bit_generator.state) if hasattr(self, "_rng_episode") else None,
              "task": json.dumps({"task": self.task, "vars": self.task_vars,
                                  "success": [P.to_str(p) for p in getattr(self, "success_preds", [])],
                                  "instruction": getattr(self, "instruction", ""),
                                  "max_t": getattr(self, "max_sim_time_s", 1e9)}, default=_jsonable)}
        return msgpack.packb(py, use_bin_type=True)

    def set_state(self, blob: bytes):
        import msgpack
        m, d = self.model, self.data
        py = msgpack.unpackb(blob, raw=False, strict_map_key=False)
        if py["v"] != STATE_VERSION:
            raise ValueError("state version mismatch")
        m.body_pos[self.root_body] = np.frombuffer(py["pelvis_pos"])
        self.rand.load(py["rand"])
        if self.wbc is not None and py.get("wbc"):
            self.wbc.set_state(py["wbc"])
        self._pending_grip = [(ta, a, np.frombuffer(c).copy()) for ta, a, c in py["pending_grip"]]
        self._rng_render = np.random.default_rng()
        self._rng_render.bit_generator.state = json.loads(py["rng_render"])
        mujoco.mj_resetData(m, d)                 # refresh static poses, all awake
        mujoco.mj_resetData(m, self._kd)
        mujoco.mj_setState(m, d, np.frombuffer(py["mj"]), self._SPEC)
        self._set_hidden(py["hidden"])
        mujoco.mj_forward(m, d)
        seg = {k: (np.frombuffer(v).copy() if isinstance(v, bytes) else v) for k, v in py["seg"].items()}
        seg["way"] = None if py["way"] is None else \
            np.frombuffer(py["way"][1]).reshape(py["way"][0]).copy()
        self._seg = seg
        self._q_sp = np.frombuffer(py["q_sp"]).copy()
        self._req = np.frombuffer(py["q_req"]).copy()
        self._grip_target = {a: np.frombuffer(v).copy() for a, v in py["grip_target"].items()}
        self._grip_sp = {a: np.frombuffer(v).copy() for a, v in py["grip_sp"].items()}
        self._faults = py["faults"]
        self.pred.events = dict(py["events"])
        self.pred._streak = dict(py["streak"])
        self.pred.tracked = [P.parse(t) for t in py["tracked"]]
        self._rest_z = {int(k): v for k, v in py["rest_z"].items()}
        if py["rng"]:
            self._rng_episode = np.random.default_rng()
            self._rng_episode.bit_generator.state = json.loads(py["rng"])
        t = json.loads(py["task"])
        self.task, self.task_vars = t["task"], t["vars"]
        self.success_preds = [P.parse(s) for s in t["success"]]
        self.instruction, self.max_sim_time_s = t["instruction"], t["max_t"]

    # ================================================================== fault injection
    def inject(self, fault: str, **kw):
        """drop_grasped(arm) | displace(obj, dx, dy, dyaw) | fail_next_close(arm) |
        perturb_object_pose(obj, sigma[, sigma_yaw])"""
        m, d = self.model, self.data
        info = {"fault": fault, **_jsonable(kw), "t": float(d.time)}
        if fault == "drop_grasped":
            a = kw["arm"]
            ok, oid = self.is_grasping(a)
            info["object"] = self.registry.name_of(oid)
            g = self.grippers[a]
            # snap the gripper open so the object falls
            self._grip_target[a] = g.u_to_ctrl(1.0)
            self._grip_sp[a] = g.u_to_ctrl(1.0)
            for adr in g.ids.qpos_adr:
                d.qpos[adr] = g.u_to_ctrl(1.0)[0]
            mujoco.mj_forward(m, d)
        elif fault == "fail_next_close":
            self._faults[kw["arm"]]["fail_next_close"] = True
        elif fault in ("displace", "perturb_object_pose"):
            e = self.registry.get(kw["obj"])
            if not e["movable"]:
                raise ValueError(f"{e['name']} is static")
            a = e["qpos_adr"]
            if fault == "displace":
                dx, dy, dyaw = kw.get("dx", 0.0), kw.get("dy", 0.0), kw.get("dyaw", 0.0)
            else:
                s = kw.get("sigma", 0.01)
                dx, dy = self._rng_episode.normal(0, s, 2)
                dyaw = self._rng_episode.normal(0, kw.get("sigma_yaw", 0.0)) if kw.get("sigma_yaw") else 0.0
            d.qpos[a] += dx
            d.qpos[a + 1] += dy
            from .util import quat_mul, yaw_quat
            qq = quat_mul(yaw_quat(dyaw), d.qpos[a + 3:a + 7])
            d.qpos[a + 3:a + 7] = qq / np.linalg.norm(qq)
            d.qvel[e["dof_adr"]:e["dof_adr"] + 6] = 0
            mujoco.mj_forward(m, d)
            info.update(dx=float(dx), dy=float(dy), dyaw=float(dyaw))
        else:
            raise ValueError(f"unknown fault {fault!r}")
        self._wake()
        if self.log is not None:
            self.log.setdefault("faults", []).append(info)
        return info

    # ================================================================== rendering
    def _renderer(self, W, H):
        key = (W, H)
        if key not in self._renderers:
            first = not self._renderers
            self._renderers[key] = mujoco.Renderer(self.model, H, W)
            if first:     # registered after mujoco.egl's own hook -> runs before it (LIFO)
                import atexit
                atexit.register(self.close)
        return self._renderers[key]

    def camera_names(self):
        return [self.model.cam(i).name for i in range(self.model.ncam)
                if self.model.cam(i).name in self.K]

    def render(self, cameras=None, modes=None):
        """{cam: {rgb uint8 HxWx3, depth float32 m, seg int32 ids, K, T_world_cam}}."""
        rc = self.cfg.get("render", {})
        cameras = cameras or rc.get("default_cameras") or self.camera_names()
        modes = modes or rc.get("default_modes", ["rgb"])
        m, d = self.model, self.data
        out = {}
        for cam in cameras:
            cid = m.camera(cam).id
            W, H = (int(x) for x in m.cam_resolution[cid])
            r = self._renderer(W, H)
            r.update_scene(d, camera=cid)
            img = {}
            if "rgb" in modes:
                img["rgb"] = self.rand.add_image_noise(r.render().copy(), self._rng_render)
            if "depth" in modes:
                r.enable_depth_rendering()
                img["depth"] = r.render().astype(np.float32)
                r.disable_depth_rendering()
            if "seg" in modes:
                r.enable_segmentation_rendering()
                s = r.render()
                r.disable_segmentation_rendering()
                ids, types = s[..., 0], s[..., 1]
                seg = np.full(ids.shape, SEG_BACKGROUND, np.int32)
                gm = (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
                seg[gm] = self.geom_seg[ids[gm]]
                img["seg"] = seg
            img["K"] = self.K[cam].copy()
            img["T_world_cam"] = self.camera_extrinsics(cam)
            out[cam] = img
        return out

    def camera_extrinsics(self, cam, data=None):
        d = data or self.data
        cid = self.model.camera(cam).id
        T = np.eye(4)
        T[:3, :3] = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = d.cam_xpos[cid]
        return T

    # ================================================================== logging
    def episode_log(self):
        return _jsonable(self.log)

    def save_episode_log(self, path):
        Path(path).write_text(json.dumps(self.episode_log(), indent=1))

    def close(self):
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._renderers = {}

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _trim_heap():
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x
