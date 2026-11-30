"""Motion for the G1 arms: QP-IK Cartesian paths (mink, from llm-post-train), joint moves, guarded execution.

Everything here uses the robot's own model and sensors (joint encoders, motor torques). Paths are planned in the
task frame and streamed at 50 Hz with static sag compensation; after a path the TCP error measured from the encoders
is corrected with a short second path (closed loop on proprioception)."""
from __future__ import annotations

import numpy as np

from . import core as C
from . import qp_ik as QP

V_TCP = 0.12          # m/s peak TCP speed of planned paths
W_ROT = 0.8           # rad/s peak angular speed
A_MAX = 3.0           # rad/s^2 joint acceleration limit inside the QP
V_MAX = 1.0           # rad/s joint speed limit


class Backend:
    """the adapter qp_ik expects: .sim, ready_q(arm), arm_q(arm)"""

    def __init__(self, w):
        self.w = w
        self.sim = w.s

    def ready_q(self, arm):
        return np.asarray(self.w.meta.get("ready", {}).get(arm, self.w.q_ready[self.w.sl[arm]]), float)

    def arm_q(self, arm):
        return self.w.q_cmd()[self.w.sl[arm]]


def params(**kw):
    P = QP.QPParams(v_max=V_MAX, a_max=A_MAX)
    for k, v in kw.items():
        setattr(P, k, v)
    return P


def solve(w, arm, p_task, R_task, q0=None, box=True, iters=300):
    be = Backend(w)
    q0 = q0 if q0 is not None else be.arm_q(arm)
    try:
        q, info = QP.solve_pose(be, arm, w.to_world(p_task), C.quat_of(w.R_to_world(R_task)), q0=q0, iters=iters,
                                params=params(), box=box)
    except Exception as e:                                       # solver failure = no solution here
        return np.asarray(q0, float), {"ok": False, "pos_err": 1.0, "rot_err": 1.0, "min_collision_distance": -1.0,
                                       "min_limit_margin": 0.0, "error": str(e)}
    return q, info


def plan(w, arm, waypoints, q0=None, v_tcp=V_TCP, w_rot=W_ROT, box=True):
    """waypoints [(p_task, R_task)] -> (list of 7-D q at 50 Hz, info)"""
    be = Backend(w)
    wps = [(w.to_world(p), C.quat_of(w.R_to_world(R))) for p, R in waypoints]
    try:
        Q, info = QP.track_path(be, arm, wps, dt=C.CTRL_DT, q0=q0 if q0 is not None else be.arm_q(arm), v_tcp=v_tcp,
                                w_rot=w_rot, params=params(), box=box)
    except Exception as e:
        return [], {"ok": False, "pos_err": 1.0, "rot_err": 1.0, "min_collision_distance": -1.0, "duration": 0.0, "error": str(e)}
    return Q, info


def joint_path(q_from, q_to, v_max=0.8, a_max=2.0, t_min=0.6):
    """min-jerk joint-space stream between two 7-D poses"""
    dq = np.abs(np.asarray(q_to) - np.asarray(q_from)).max()
    T = max(t_min, 1.875 * dq / v_max, np.sqrt(5.77 * dq / a_max))
    n = max(2, int(np.ceil(T / C.CTRL_DT)))
    s = np.linspace(0, 1, n + 1)[1:]
    s = s ** 3 * (10 - 15 * s + 6 * s * s)
    return [np.asarray(q_from) + x * (np.asarray(q_to) - np.asarray(q_from)) for x in s]


def run(w, streams: dict, guard: dict | None = None, settle=10, grips: dict | None = None):
    """Play 7-D joint streams per arm together (the other arm holds its command). guard {arm: N}: that arm stops if its
    TCP force estimate rises by more than N above its value at the start. Returns {arm: {force_N, at_fraction}} hits."""
    guard = guard or {}
    f0 = {a: w.ext_force(a) for a in guard}
    hist = {a: [] for a in guard}
    hits = {}
    n = max((len(s) for s in streams.values()), default=0)
    q = w.q_cmd()
    for a, u in (grips or {}).items():
        w.set_grip(a, u)
    for i in range(n):
        for a, st in streams.items():
            if a in hits or i >= len(st):
                continue
            q[w.sl[a]] = st[i]
        w.tick(q)
        for a in guard:
            if a in hits or i >= len(streams.get(a, [])) or i < 5:
                continue
            f = w.ext_force(a) - f0[a]
            hist[a] = (hist[a] + [float(np.linalg.norm(f))])[-4:]
            if len(hist[a]) == 4 and min(hist[a]) > guard[a]:
                hits[a] = {"force_N": round(float(np.median(hist[a])), 1), "at_fraction": round((i + 1) / len(streams[a]), 2)}
                q[w.sl[a]] = w.q_meas()[w.sl[a]]                         # stop where the arm is
    for _ in range(settle):
        w.tick(q)
    return hits


def move_path(w, arm, waypoints, v_tcp=V_TCP, w_rot=W_ROT, box=True, guard=None, correct=True, tol=0.004, what="", accept=0.005):
    """plan + run a Cartesian path; then correct the residual measured from the encoders"""
    Q, info = plan(w, arm, waypoints, v_tcp=v_tcp, w_rot=w_rot, box=box)
    out = {"planned_ok": bool(info["ok"]), "plan_err_mm": round(info["pos_err"] * 1000, 1),
           "min_collision_mm": round(info["min_collision_distance"] * 1000, 1), "duration_s": round(info["duration"], 2)}
    if not (info["ok"] or (info["pos_err"] < accept and info["rot_err"] < 0.08)):
        out["error"] = f"no path{(' for ' + what) if what else ''}: IK error {info['pos_err']*1000:.0f} mm at the end"
        return False, out
    hits = run(w, {arm: Q}, guard={arm: guard} if guard else None)
    w.mlog.append({"arm": arm, "what": what, "t_end": round(w.t, 2), "n": len(Q), "info": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()}})
    if hits:
        out["guard_stopped"] = hits[arm]
        return True, out
    p_goal, R_goal = waypoints[-1]
    for _ in range(2 if correct else 0):
        p, R = w.fk(arm)
        e = w.to_world(p_goal) - p
        if np.linalg.norm(e) < tol:
            break
        # command the goal shifted by the measured error (the arm sags by about the same amount nearby)
        p_cmd = np.asarray(p_goal) + w.Rf.T @ e
        q_now = w.q_cmd()[w.sl[arm]]
        Q2, i2 = plan(w, arm, [(p_cmd, R_goal)], q0=q_now, v_tcp=0.05, box=box)
        if not i2["ok"]:
            break
        run(w, {arm: Q2}, settle=8)
    p, R = w.fk(arm)
    out["tcp_err_mm"] = round(float(np.linalg.norm(w.to_world(p_goal) - p)) * 1000, 1)
    return True, out


def move_joints(w, arm, q_to, v_max=0.8):
    Q = joint_path(w.q_cmd()[w.sl[arm]], q_to, v_max=v_max)
    run(w, {arm: Q})
    return len(Q) * C.CTRL_DT
