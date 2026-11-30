"""Constrained QP differential IK (mink) for one 7-DoF arm of the simulated G1 (copied from llm-post-train/robot_agent/qp_ik.py;
collision pairs adapted to the Dex3 hand and the shoe box).

Design
- A `mink.Configuration` on the LIVE MuJoCo model with its own private MjData (qpos synced from the live sim, so the live
  sim is never stepped or written). Only the commanded arm's 7 joints move: every other DoF (floating base, legs, waist,
  other arm, gripper fingers, objects) is frozen with `DofFreezingTask` as an equality constraint.
- Tasks: FrameTask on the TCP site (position + orientation cost), PostureTask toward a natural reference with per-joint
  weights, optional small DampingTask.
- Limits: ConfigurationLimit with a margin inside the joint limits, VelocityLimit (rad/s), CollisionAvoidanceLimit for
  the geom pairs in `collision_pairs` (the single place listing them).
- `solve_pose`: converge to one pose (iterated QP; the virtual speed limit is large). `track_path`: integrate along a
  Cartesian path at a real speed limit: the joint trajectory is continuous by construction.
Frames: pos/quat are WORLD frame (wxyz), like `be.ik`. The base is frozen at its live pose while solving.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mink
import mujoco
import numpy as np

ARMS = ("left", "right")
WRIST = slice(4, 7)                     # wrist roll, pitch, yaw within the 7-vector

# ---- tunables (all overridable through QPParams) ------------------------------------------------------------------
# posture weights per joint [sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw]: wrist and shoulder yaw stay
# near neutral (stiff), shoulder pitch/elbow are free to do the reaching work (soft).
POSTURE_W = np.array([0.02, 0.50, 0.10, 0.02, 0.20, 0.15, 0.15])


@dataclass
class QPParams:
    pos_cost: float = 20.0
    rot_cost: float = 6.0
    posture_w: np.ndarray = field(default_factory=lambda: POSTURE_W.copy())
    posture_scale: float = 1.0           # global multiplier (annealed down inside solve_pose if the pose is not reached)
    damping_cost: float = 0.002          # small DampingTask on the arm joints (keeps velocities calm near singularities)
    limit_margin: float = 0.10           # rad kept inside the joint limits
    v_max: float = 0.6                   # rad/s per joint for track_path (conservative: real robot is slower)
    a_max: float = 1.5                   # rad/s^2 per joint for track_path (the same limit as single-target joint moves)
    v_max_solve: float = 2.5             # virtual rad/s used while converging solve_pose (not a motion)
    dt_solve: float = 0.05
    frame_gain_dt: float = 0.7           # FrameTask gain * dt: fraction of the error removed per step
    coll_min_env: float = 0.004          # m kept to table / basket / plate
    coll_min_self: float = 0.015         # m kept between arm parts / torso / other arm
    coll_detect: float = 0.06            # m: pairs closer than this get a constraint
    coll_gain: float = 0.8               # collision velocity-damper gain (lower = brakes earlier and more gently)
    solver: str = "daqp"
    use_collision: bool = True


def collision_pairs(model, arm, box=True):
    """Collision pairs (geom id groups) for `arm` of the G1 + Dex3 in the shoe scene.
    env: hand (Dex3 links + wrist) and elbow/forearm vs the table and (optionally) the shoe box.
    self: hand vs torso/pelvis, hand+forearm vs the other arm. Shoes are not listed (grasps need contact)."""
    other = "right" if arm == "left" else "left"

    def body_geoms(pred):
        return [g for g in range(model.ngeom) if (model.geom_contype[g] or model.geom_conaffinity[g])
                and pred(model.body(model.geom_bodyid[g]).name)]

    hand = body_geoms(lambda n: n.startswith(f"{arm}_hand_") or n in (f"{arm}_wrist_yaw_link", f"{arm}_wrist_pitch_link",
                                                                      f"{arm}_wrist_roll_link"))
    elbow = body_geoms(lambda n: n == f"{arm}_elbow_link")
    table = body_geoms(lambda n: n == "rs_obj0_white_table")
    boxg = body_geoms(lambda n: n.startswith("umi_box_")) if box else []
    torso = body_geoms(lambda n: n in ("torso_link", "waist_yaw_link", "waist_roll_link", "pelvis"))
    other_arm = body_geoms(lambda n: n.startswith(f"{other}_") and ("hand" in n or "elbow" in n or "wrist" in n))
    env = [(hand + elbow, table), (hand + elbow, boxg)]
    selfp = [(hand, torso), (hand + elbow, other_arm)]
    return [(a, b) for a, b in env if a and b], [(a, b) for a, b in selfp if a and b]


class AccelerationLimit(mink.Limit):
    """Per-joint acceleration limit as a velocity box around the previous step's velocity:
    (v_prev - a_max dt) dt <= dq <= (v_prev + a_max dt) dt on the arm's joints. Without it the QP could change a joint's
    velocity in one 20 ms step (measured peaks 4-5 rad/s^2, mostly the shoulder roll leaving the READY pose when the
    posture task starts pulling toward the elbow-down home)."""

    def __init__(self, model, v_adr, a_max, q_adr=None, q_lo=None, q_hi=None):
        self.P = np.eye(model.nv)[np.asarray(v_adr, int)]
        self.a_max = float(a_max)
        self.v_prev = np.zeros(len(v_adr))
        self.fallbacks = 0      # solver retries with a relaxed box (a quicker stop was needed)
        # braking toward the joint-limit margin: |v| toward a limit <= sqrt(2 a d) (d = distance to the margin), so a
        # joint decelerates into the margin instead of being stopped in one step by the configuration limit
        self.q_adr = None if q_adr is None else np.asarray(q_adr, int)
        self.q_lo, self.q_hi = q_lo, q_hi
        self.v_max = np.inf     # the joint speed cap is folded into this box (set by QPIK.step): one box per joint, no
                                # parallel duplicate rows (with a separate VelocityLimit the solver reported infeasibility
                                # whenever a joint ran at the cap and the two boxes left a sliver)

    def compute_qp_inequalities(self, configuration, dt):
        lo = np.maximum((self.v_prev - self.a_max * dt), -self.v_max) * dt
        hi = np.minimum((self.v_prev + self.a_max * dt), self.v_max) * dt
        if self.q_adr is not None:
            q = configuration.q[self.q_adr]
            hi = np.minimum(hi, np.sqrt(2.0 * self.a_max * np.maximum(self.q_hi - q, 0.0)) * dt)
            lo = np.maximum(lo, -np.sqrt(2.0 * self.a_max * np.maximum(q - self.q_lo, 0.0)) * dt)
        lo = np.minimum(lo, hi)                     # never an empty box (braking wins: slow down)
        return mink.limits.Constraint(G=np.vstack([self.P, -self.P]), h=np.hstack([hi, -lo]))


class QPIK:
    """One solver instance per (backend, arm); cheap to keep around, call `sync` before every use."""

    def __init__(self, be, arm, params: QPParams | None = None, reference=None, box=True):
        self.be, self.arm = be, arm
        self.P = params or QPParams()
        sim = be.sim
        self.model = sim.model
        m = self.model
        self.sl = sim.arm_slice[arm]
        self.q_adr = np.asarray(sim.q_adr[self.sl], int)
        self.v_adr = np.asarray(sim.v_adr[self.sl], int)
        self.site = f"tcp_{arm}"
        self.reference = np.asarray(be.ready_q(arm) if reference is None else reference, float)
        self.lo = np.asarray(sim.q_lo[self.sl], float)
        self.hi = np.asarray(sim.q_hi[self.sl], float)
        self.jnames = [sim.jnames[i] for i in range(7 * ARMS.index(arm), 7 * ARMS.index(arm) + 7)]
        self.cfg = mink.Configuration(m)
        # freeze everything but this arm
        free = set(int(v) for v in self.v_adr)
        self.frozen = [i for i in range(m.nv) if i not in free]
        self.freeze = mink.DofFreezingTask(m, self.frozen)
        # limits: configuration limit only on this arm (others have nothing to enforce: they are frozen), via a model copy
        # in which only the arm joints are 'limited'
        import copy
        mc = copy.copy(m)
        lim = np.zeros(m.njnt, dtype=mc.jnt_limited.dtype)
        for n in self.jnames:
            lim[m.joint(n).id] = 1
        mc.jnt_limited = lim
        self._conf_limit = mink.ConfigurationLimit(mc, min_distance_from_limits=self.P.limit_margin)
        self.set_velocity_limit(self.P.v_max)
        self.env_pairs, self.self_pairs = collision_pairs(m, arm, box=box)
        self._coll = None
        if self.P.use_collision:
            self._coll = [
                mink.CollisionAvoidanceLimit(m, self.env_pairs, gain=self.P.coll_gain, minimum_distance_from_collisions=self.P.coll_min_env,
                                             collision_detection_distance=self.P.coll_detect),
                mink.CollisionAvoidanceLimit(m, self.self_pairs, gain=self.P.coll_gain, minimum_distance_from_collisions=self.P.coll_min_self,
                                             collision_detection_distance=self.P.coll_detect)]
        self.frame = mink.FrameTask(self.site, "site", position_cost=self.P.pos_cost, orientation_cost=self.P.rot_cost,
                                    gain=self.P.frame_gain_dt, lm_damping=1e-3)
        pc = np.zeros(m.nv)
        pc[self.v_adr] = self.P.posture_w * self.P.posture_scale
        self.posture = mink.PostureTask(m, cost=pc, gain=0.5)
        dc = np.zeros(m.nv)
        dc[self.v_adr] = self.P.damping_cost
        self.damp = mink.DampingTask(m, cost=dc)
        self._pair_data = mujoco.MjData(m)

    # ------------------------------------------------------------------ setup
    def set_velocity_limit(self, v):
        v = np.broadcast_to(np.asarray(v, float), (7,))
        self._vel_limit = mink.VelocityLimit(self.model, {n: float(x) for n, x in zip(self.jnames, v)})

    def set_reference(self, q7):
        self.reference = np.asarray(q7, float)

    def sync(self, q0=None):
        """Copy the live sim pose into the private data (arm joints optionally overridden by q0)."""
        q = np.asarray(self.be.sim.data.qpos, float).copy()
        if q0 is not None:
            q[self.q_adr] = np.asarray(q0, float)
        self.cfg.update(q)
        full = q.copy(); full[self.q_adr] = self.reference
        ref = np.asarray(self.be.sim.data.qpos, float).copy(); ref[self.q_adr] = self.reference
        self.posture.set_target(ref)

    def q7(self):
        return self.cfg.q[self.q_adr].copy()

    def _limits(self, v_max=None):
        lims = [self._conf_limit, self._vel_limit if v_max is None else self._vel_for(v_max)]
        if self._coll:
            lims += self._coll
        return lims

    def _vel_for(self, v):
        key = round(float(v), 6)
        cache = self.__dict__.setdefault("_vel_cache", {})
        if key not in cache:
            vv = np.broadcast_to(np.asarray(v, float), (7,))
            cache[key] = mink.VelocityLimit(self.model, {n: float(x) for n, x in zip(self.jnames, vv)})
        return cache[key]

    def _set_posture_scale(self, s):
        pc = np.zeros(self.model.nv)
        pc[self.v_adr] = self.P.posture_w * s
        self.posture.set_cost(pc) if hasattr(self.posture, "set_cost") else setattr(self.posture, "cost", pc)

    # ------------------------------------------------------------------ one step
    def step(self, pos, quat, dt, v_max, posture_scale=None, tasks_extra=(), accel: AccelerationLimit | None = None):
        T = mink.SE3.from_rotation_and_translation(mink.SO3(np.asarray(quat, float)), np.asarray(pos, float))
        self.frame.set_target(T)
        if posture_scale is not None:
            self._set_posture_scale(posture_scale)
        tasks = [self.frame, self.posture, self.damp, *tasks_extra]
        lims = self._limits(v_max)
        if accel is None:
            v = mink.solve_ik(self.cfg, tasks, dt, self.P.solver, limits=lims, constraints=[self.freeze])
        else:
            # the acceleration box can conflict with a collision / joint-limit constraint that needs a quicker stop:
            # relax it in stages (x4, x16) and drop it only as a last resort - safety constraints always win
            a0, v = accel.a_max, None
            accel.v_max = float(np.max(v_max)) if v_max is not None else float(self.P.v_max)
            lims_a = [l for l in lims if not isinstance(l, mink.VelocityLimit)]    # the speed cap lives in the box
            try:
                for f in (1.0, 4.0, 16.0):
                    accel.a_max = a0 * f
                    try:
                        v = mink.solve_ik(self.cfg, tasks, dt, self.P.solver, limits=lims_a + [accel],
                                          constraints=[self.freeze])
                        break
                    except mink.exceptions.NoSolutionFound:
                        accel.fallbacks += 1
            finally:
                accel.a_max = a0
            if v is None:
                v = mink.solve_ik(self.cfg, tasks, dt, self.P.solver, limits=lims, constraints=[self.freeze])
        self.cfg.integrate_inplace(v, dt)
        if accel is not None:
            accel.v_prev = v[self.v_adr].copy()
        return v[self.v_adr]

    # ------------------------------------------------------------------ metrics
    def pose_err(self, pos, quat):
        T = mink.SE3.from_rotation_and_translation(mink.SO3(np.asarray(quat, float)), np.asarray(pos, float))
        e = self.cfg.get_transform_frame_to_world(self.site, "site").inverse() @ T
        v = e.log()
        return float(np.linalg.norm(v[:3])), float(np.linalg.norm(v[3:]))

    def min_coll_dist(self, q7=None, cap=0.2):
        return min_pair_distance(self.model, self._pair_data, self.be.sim.data.qpos, self.q_adr, q7,
                                 self.env_pairs + self.self_pairs, cap)


def min_pair_distance(model, data, qpos_live, q_adr, q7, pairs, cap=0.2):
    """Smallest signed geom distance over `pairs` (negative = penetration) with the arm at q7 (live pose otherwise)."""
    data.qpos[:] = qpos_live
    if q7 is not None:
        data.qpos[q_adr] = np.asarray(q7, float)
    mujoco.mj_kinematics(model, data)
    fromto = np.zeros(6)
    best = cap
    for ga, gb in pairs:
        for a in ga:
            for b in gb:
                if model.geom_bodyid[a] == model.geom_bodyid[b]:
                    continue
                d = mujoco.mj_geomDistance(model, data, a, b, cap, fromto)
                best = min(best, d)
    return float(best)


_CACHE: dict = {}


def get_solver(be, arm, params=None, reference=None, fresh=False, box=True) -> QPIK:
    key = (id(be), arm, box)
    if fresh or key not in _CACHE or params is not None:
        _CACHE[key] = QPIK(be, arm, params, reference, box=box)
    s = _CACHE[key]
    if reference is not None:
        s.set_reference(reference)
    return s


def limit_margin(q7, lo, hi):
    q7 = np.asarray(q7, float)
    return float(np.minimum(q7 - lo, hi - q7).min())


# ------------------------------------------------------------------------------------------------ public API
STALL_WINDOW = 40        # iterations (> one posture-annealing stage, so a stall survives at least one relaxation step)
STALL_MIN_ERR = 0.008    # m: only stop early when clearly outside the 5 mm acceptance band
STALL_GAIN = 5e-4        # m: "no progress" = best position error improved by less than this over the window


def solve_pose(be, arm, pos_world, quat_world, q0=None, iters=300, tol_pos=1e-3, tol_rot=0.01, params=None,
               reference=None, solver=None, early_exit=True, box=True):
    """Converge to a TCP pose with limits (joint+margin, collision) active. Returns (q7, info) with info = {pos_err, rot_err,
    ok, min_limit_margin, min_collision_distance, iters, posture_scale}. The virtual speed limit is `v_max_solve`; if the pose
    is not reached the posture weight is annealed down (x0.3 per stage) so reaching wins over comfort.
    Early exit: an unreachable pose (blocked by a limit or a collision constraint) stalls; stop once the error is above
    STALL_MIN_ERR and has not improved by STALL_GAIN for STALL_WINDOW iterations. On 406 grasp-planning solves every
    successful solve was inside the acceptance band by iteration 38 and none would have been cut; the failing ones used to
    run all iterations (72% of the QP planning work)."""
    S = solver or get_solver(be, arm, params, reference, box=box)
    S.sync(q0)
    P = S.P
    scale, it, stage_len = 1.0, 0, max(30, iters // 4)
    pe = re = 1e9
    best = []
    for it in range(iters):
        S.step(pos_world, quat_world, P.dt_solve, P.v_max_solve, posture_scale=scale)
        pe, re = S.pose_err(pos_world, quat_world)
        if pe < tol_pos and re < tol_rot:
            break
        best.append(min(pe, best[-1]) if best else pe)
        if (early_exit and it >= STALL_WINDOW and pe > STALL_MIN_ERR
                and best[it - STALL_WINDOW] - best[it] < STALL_GAIN):
            break
        if (it + 1) % stage_len == 0:
            scale *= 0.3
    q7 = S.q7()
    S._set_posture_scale(1.0)
    return q7, {"pos_err": pe, "rot_err": re, "ok": bool(pe < 5e-3 and re < 0.05), "iters": it + 1,
                "min_limit_margin": limit_margin(q7, S.lo, S.hi), "min_collision_distance": S.min_coll_dist(q7),
                "posture_scale": scale}


def _slerp(q0, q1, s):
    a, b = mink.SO3(np.asarray(q0, float)), mink.SO3(np.asarray(q1, float))
    return (a @ mink.SO3.exp(s * (a.inverse() @ b).log())).wxyz


def _minjerk(x):
    x = min(max(float(x), 0.0), 1.0)
    return x ** 3 * (10 - 15 * x + 6 * x * x)


SETTLE_TOL_POS = 1e-3        # m: end-of-path convergence target (was 0.5 mm)
SETTLE_TOL_ROT = 0.01        # rad (was 0.005)
SETTLE_STALL = 35            # steps (> one 30-step posture relaxation)
SETTLE_STALL_GAIN = 1e-4     # m


def track_path(be, arm, waypoints_world, dt=0.02, q0=None, v_tcp=0.10, w_rot=0.5, v_max=None, settle_steps=400,
               params=None, reference=None, profile="minjerk", a_max=None, box=True):
    """Integrate the QP along the Cartesian path through `waypoints_world` = [(pos, quat_wxyz), ...] (positions linear,
    orientations SLERP; the first waypoint is only a hint, the path starts from the TCP pose at q0 / the live pose).
    Timing: min-jerk (or constant) speed with peak TCP speed v_tcp and peak angular speed w_rot. Returns (list of q7 per
    dt incl. the settle steps at the end, info) with info = {continuous, max_joint_step, max_joint_speed, pos_err, rot_err,
    ok, min_limit_margin, min_collision_distance, duration, lag_max}."""
    S = get_solver(be, arm, params, reference, box=box)
    S.sync(q0)
    P = S.P
    vmax = P.v_max if v_max is None else v_max
    Tcur = S.cfg.get_transform_frame_to_world(S.site, "site")
    p0, qt0 = Tcur.translation().copy(), Tcur.rotation().wxyz.copy()
    pts = [(p0, qt0)] + [(np.asarray(p, float), np.asarray(q, float)) for p, q in waypoints_world]
    # cumulative arc parameter by position length (+ rotation, weighted)
    seg_len = []
    for (pa, qa), (pb, qb) in zip(pts[:-1], pts[1:]):
        ang = float(np.linalg.norm((mink.SO3(qa).inverse() @ mink.SO3(qb)).log()))
        seg_len.append((float(np.linalg.norm(pb - pa)), ang))
    Lp = sum(a for a, _ in seg_len); La = sum(b for _, b in seg_len)
    k = 1.875 if profile == "minjerk" else 1.0
    T = max(k * Lp / max(v_tcp, 1e-6), k * La / max(w_rot, 1e-6), 0.2)
    n = max(2, int(math.ceil(T / dt)))
    # cumulative normalised progress per segment
    w = np.array([a / max(Lp, 1e-9) * Lp / max(v_tcp, 1e-6) + b / max(w_rot, 1e-6) for a, b in seg_len]) + 1e-9
    cum = np.r_[0.0, np.cumsum(w) / w.sum()]

    def target(s):
        i = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg_len) - 1))
        f = (s - cum[i]) / max(cum[i + 1] - cum[i], 1e-12)
        f = min(max(f, 0.0), 1.0)
        (pa, qa), (pb, qb) = pts[i], pts[i + 1]
        return pa + f * (pb - pa), _slerp(qa, qb, f)

    S._set_posture_scale(1.0)
    amax = P.a_max if a_max is None else a_max
    acc = (AccelerationLimit(S.model, S.v_adr, amax, S.q_adr, S.lo + P.limit_margin, S.hi - P.limit_margin)
           if amax and np.isfinite(amax) else None)                                       # arm starts at rest
    qs, lag, vs = [], 0.0, []
    for kk in range(1, n + 1):
        s = _minjerk(kk / n) if profile == "minjerk" else kk / n
        pt, qt = target(s)
        v = S.step(pt, qt, dt, vmax, accel=acc)
        vs.append(float(np.abs(v).max()))
        qs.append(S.q7())
        lag = max(lag, S.pose_err(pt, qt)[0])
    pf, qf = pts[-1]
    pe, re = S.pose_err(pf, qf)
    # final convergence: every step here is streamed to the robot, so creeping costs real time. Stop at 1 mm / 0.01 rad
    # (the tools accept 5-6 mm) or when the error stops improving; it used to chase 0.5 mm / 0.005 rad for up to 8 s of
    # nearly-still arm (seed 4's grasp approach: 8.4 s).
    best_pe = [pe]
    for kk in range(settle_steps):
        if pe < SETTLE_TOL_POS and re < SETTLE_TOL_ROT:
            break
        if kk >= SETTLE_STALL and best_pe[kk - SETTLE_STALL] - best_pe[kk] < SETTLE_STALL_GAIN and pe < 5e-3:
            break                                         # inside the acceptance band and no longer improving
        if kk and kk % 30 == 0:
            S._set_posture_scale(0.3 ** (kk // 30))      # reaching wins over comfort in the final convergence
        v = S.step(pf, qf, dt, vmax, accel=acc)
        vs.append(float(np.abs(v).max()))
        qs.append(S.q7())
        pe, re = S.pose_err(pf, qf)
        best_pe.append(min(pe, best_pe[-1]))
    S._set_posture_scale(1.0)
    Q = np.array(qs)
    steps = np.abs(np.diff(np.vstack([S.q7() * 0 + (q0 if q0 is not None else be.arm_q(arm)), Q]), axis=0)).max(axis=1)
    cd = min(S.min_coll_dist(q) for q in Q[:: max(1, len(Q) // 25)])
    info = {"continuous": bool(steps.max() <= vmax * dt * 1.05 + 1e-9), "max_joint_step": float(steps.max()),
            "max_joint_speed": float(steps.max() / dt), "pos_err": pe, "rot_err": re, "ok": bool(pe < 5e-3 and re < 0.05),
            "min_limit_margin": float(min(limit_margin(q, S.lo, S.hi) for q in Q)), "min_collision_distance": cd,
            "duration": len(qs) * dt, "lag_max": lag, "accel_fallbacks": acc.fallbacks if acc else 0}
    return [q for q in Q], info
