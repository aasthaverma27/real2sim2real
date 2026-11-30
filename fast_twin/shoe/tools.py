#!/usr/bin/env python
"""Tool-call interface to the G1 + Dex3 (thumb-index pinch) shoe-packing simulation. No privileged simulator state in
any agent tool: perception is from the head and wrist cameras (depth), holding from the finger joint encoders and
finger motor torques, contact from the arm joint torques. `reset` and the verdict inside `done` belong to the harness.

  python -m shoe.tools <session> '<json>' | -      one call {"tool": ...} or a list (run in order, stops at the first failure)

Frame (task frame = robot frame at reset): metres, x forward from the robot, y to the robot's left, z up from the
floor. Table top z = 0.755. Robot pelvis at the origin (x = 0, y = 0).

Perception
  look     {}                     pictures from the head and wrist cameras -> estimates of the box and the shoes (belief)
  observe  {}                     robot state + current belief, no new pictures
Skills
  grasp    {"object": "shoe_1", "arm": "left"}   pinch the shoe's collar wall that faces the box (thumb + index) and lift it
  place    {"arm": "left"}        lay the held shoe on its side in the box, sole against the long wall on the far side
                                  from this arm (left arm -> right wall), toe direction kept; release; hand back up
  push     {"object": "shoe_1", "arm": "right"}  fingertips on the box floor beside the lying shoe, push it sole-first
                                  against its wall
Primitives
  move     {"arm", "pos": [x,y,z], "approach": [..], "closing": [..], "frame": "task"|"box"|"shoe_1"|"shoe_2",
            "speed": 0.12, "guard_N": null, "box_collision": true}
  grip     {"arm", "action": "open"|"close"}  or {"arm", "u": 0..1}
Both
  ready {"arm"}   wait {"sec"}   catalog {}   done {}
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np

from . import core as C
from . import motion as M
from .core import frame_R, r3, unit

Z = np.array([0.0, 0, 1])
GRASP_WALL_X = -0.064 if "tripod" not in C.CONFIG else -0.076   # pinch: near the COM; tripod: centre of the collar wall
GRIP = "tripod" if "tripod" in C.CONFIG else "pinch"
PRE_U = 0.6 if GRIP == "pinch" else 0.45   # pre-shape for the approach: ~45 mm pad gap
PAD_BELOW_TOP = 0.020        # pads this far below the wall's top edge
LIFT = 0.03                  # grasp lifts the shoe this much
RIM_CLEAR = 0.035            # carry: shoe's lowest point this far above the box rim
RELEASE_Z = 0.008            # place: shoe's lowest point this far above the box floor at release
WALL_GAP = 0.004             # place: sole this far from the wall at release
READY_TCP = {"left": (0.12 - 0.6 * C.CLOSER, 0.27, 0.92), "right": (0.12 - 0.6 * C.CLOSER, -0.27, 0.92)}


# ------------------------------------------------------------------ harness
def tool_reset(sess, a):
    w = C.World(sess)
    for f in os.listdir(w.dir):
        if f.startswith(("frames_", "state", "cam_", "calls", "belief", "motion", "meta")):
            os.remove(w.dir / f)
    spec = C.make_spec(int(a.get("seed", 0)), a.get("overrides"))
    from fast_twin.ik import solve_ik

    def ready_fn(w_):
        q = w_.s.get_robot_state()["q"].copy()
        out = {}
        for arm in C.ARMS:          # the ready pose: hands by the hips, out of the head camera's view
            q7, info = solve_ik(w_.s, arm, w_.to_world(READY_TCP[arm]), q0=q[w_.sl[arm]], iters=300)
            out[arm] = q7
        w_.meta["ready"] = {k: r3(v, 5) for k, v in out.items()}
        return out
    w.reset(spec, ready_fn=ready_fn)
    w.wait(0.5)
    w.meta["t0"] = w.t
    return w, {"ok": True, "note": "new episode: arms at the ready pose, fingers open. Call look first."}


# ------------------------------------------------------------------ perception
def describe(w):
    B = w.belief["objects"]
    out = {}
    bm = w.box_model()
    if "box" in B:
        pb, Rb = w.bel("box")
        out["box"] = {"centre": r3(pb[:2]), "long_axis_dir": r3(Rb[:2, 0], 2), "inner_size": bm["inner"],
                      "rim_z": round(float(pb[2] + bm["rim"]), 3), "floor_z": round(float(pb[2] + bm["floor"]), 3),
                      "walls": "left wall = long wall on the +y side (robot's left), right wall = long wall on the -y side",
                      "seen_s_ago": round(w.t - B["box"]["t"], 1)}
    for k in ("shoe_1", "shoe_2"):
        if k not in B:
            continue
        o = B[k]
        p, R = w.bel(k)
        e = {"centre": r3(p + R @ np.array([0, 0, 0.045])), "state": o["state"], "foot": o.get("foot"),
             "where": "in the box" if o.get("in_box") else "on the table", "toe_dir": r3(R[:, 0], 2),
             "seen_s_ago": round(w.t - o["t"], 1)}
        held = [a for a, h in w.belief["held"].items() if h and h["object"] == k]
        if held:
            e["where"] = f"held by the {held[0]} hand"
            e.pop("seen_s_ago")
        if o.get("predicted"):
            e["note"] = "pose predicted from the last action, not confirmed by a look"
        if o.get("in_box") and o.get("wall"):
            e.update({"sole_faces": o["wall"] + " wall", "sole_to_wall_gap_cm": o.get("gap_cm"), "toe_points": o.get("toe_points")})
        out[k] = e
    return out


def tool_look(w, a):
    from . import perception as PC
    from PIL import Image
    t0 = time.perf_counter()
    sc = PC.Scene(w)
    est = sc.look()
    w.sim_wall += 0.0
    B = w.belief["objects"]
    paths = {}
    for cn in ("head_left", "wrist_left", "wrist_right"):
        p = w.dir / f"cam_{w.icall:05d}_{cn}.png"
        Image.fromarray(sc.images[cn]["rgb"]).save(p)
        paths[cn] = str(p)
    notes = []
    if est["box"] is not None:
        e = est["box"]
        B["box"] = {"pos": r3(e["pos"], 4), "quat": r3(C.quat_of(e["R"]), 5), "t": w.t, "fit": round(e["fit"], 2)}
    else:
        notes.append("box not found in this look")
    held = {h["object"] for h in w.belief["held"].values() if h}
    tcps = [w.to_task(w.fk(arm)[0]) for arm in C.ARMS if w.belief["held"].get(arm)]
    dets = [s for s in est["shoes"] if not any(np.linalg.norm(s["pos"] - t) < 0.15 for t in tcps)]
    names = [k for k in ("shoe_1", "shoe_2") if k not in held]
    known = [k for k in names if k in B]
    assign = {}
    for k in known:
        if not dets:
            break
        j = int(np.argmin([np.linalg.norm(np.array(B[k]["pos"]) - s["pos"]) for s in dets]))
        assign[k] = dets.pop(j)
    for k, s_ in zip([k for k in names if k not in known], sorted(dets, key=lambda s_: -s_["pos"][1])):
        assign[k] = s_                                              # new: shoe_1 = the one further to the robot's left
    for k in names:
        if k not in assign:
            if k in B:
                notes.append(f"{k} not seen in this look (keeping the old estimate)")
            continue
        s_ = assign[k]
        o = {"pos": r3(s_["pos"], 4), "quat": r3(C.quat_of(s_["R"]), 5), "state": s_["state"], "in_box": bool(s_["in_box"]),
             "foot": "left" if s_["model"] == "shoe_L" else "right", "t": w.t, "fit": round(s_["fit"], 2)}
        if s_["in_box"] and "box" in B:
            pb, Rb = w.bel("box")
            bm = w.box_model()
            G = w.shoe_model("left_shoe" if o["foot"] == "left" else "right_shoe")
            Lp = (G["pts"] @ s_["R"].T + s_["pos"] - pb) @ Rb
            sole = Rb.T @ (-s_["R"][:, 2])
            if abs(sole[2]) < 0.5:
                wall = "left" if sole[1] > 0 else "right"
                gap = (bm["yin"][1] - Lp[:, 1].max()) if sole[1] > 0 else (Lp[:, 1].min() - bm["yin"][0])
                o.update({"wall": wall, "gap_cm": round(float(gap) * 100, 1),
                          "toe_points": "away from the robot" if s_["R"][0, 0] > 0 else "toward the robot"})
        B[k] = o
    out = {"ok": True, "objects": describe(w), "images": paths, "look_s": round(time.perf_counter() - t0, 2)}
    if notes:
        out["notes"] = notes
    return out


def robot_state(w):
    out = {}
    for arm in C.ARMS:
        p, R = w.fk(arm)
        f = w.finger_state(arm)
        h = w.belief["held"].get(arm)
        out[arm] = {"tcp": r3(w.to_task(p)), "approach": r3(w.R_to_task(R)[:, 0], 2), "closing": r3(w.R_to_task(R)[:, 1], 2),
                    "finger_opening": f["opening"], "squeeze_Nm": f["squeeze_Nm"],
                    "holding": (h["object"] if h and w.holding(arm) else "something" if w.holding(arm) else None)}
    return out


def tool_observe(w, a):
    return {"ok": True, "t": round(w.t - w.meta.get("t0", 0.0), 1), "arms": robot_state(w), "objects": describe(w)}


def tool_catalog(w, a):
    G = w.shoe_model("left_shoe")
    bm = w.box_model()
    walls = {tag: [{"x_range": s_["x_range"], "top_z": round(s_["top_z"], 3), "thickness_mm": round(abs(s_["y_out"] - s_["y_in"]) * 1000, 1)} for s_ in segs]
             for tag, segs in G["walls"].items()}
    return {"ok": True,
            "frames": "shoe: origin under the middle of the sole, +x heel->toe, +y to the shoe's left, +z up out of the opening. "
                      "box: origin at the centre of its base, +x along its long axis, +z up.",
            "shoe": {"x_heel_to_toe": r3([G["lo"][0], G["hi"][0]]), "y": r3([G["lo"][1], G["hi"][1]]), "height": round(float(G["hi"][2]), 3),
                     "mass_kg": 0.267, "collar_walls": walls, "note": "left and right shoes are mirror images"},
            "box": {"inner": bm["inner"], "outer": bm["outer"], "mass_kg": 0.116, "walls": "thin cardboard on spring hinges"},
            "hand": {"type": "Unitree Dex3-1, thumb-index pinch preset (middle finger curled)", "max_pad_gap_mm": 94,
                     "tcp": "the point where the thumb and index pads meet", "closing_axis": "thumb -> index",
                     "squeeze": "finger motors max 1.4 Nm; about 8 N at the pads"}}


# ------------------------------------------------------------------ helpers
def _arm_check(a):
    arm = a.get("arm")
    if arm not in C.ARMS:
        raise ValueError("arm must be 'left' or 'right'")
    return arm


def frame_of(w, fr):
    if fr in (None, "task", "world"):
        return np.zeros(3), np.eye(3)
    return w.bel(fr)


def _held_pose_pred(w, arm):
    """predicted pose of the held shoe from the hand pose (encoders) and the grasp transform"""
    h = w.belief["held"][arm]
    p, R = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(R)
    return pt + Rt @ np.array(h["rel_p"]), Rt @ np.array(h["rel_R"])


def tool_ready(w, a):
    arm = _arm_check(a)
    q = np.array(w.meta["ready"][arm])
    p, R = w.fk(arm)
    pt = w.to_task(p)
    T = 0.0
    if pt[2] < C.TABLE_Z + 0.20:                      # first straight up, out of the box / off the table
        ok, info = M.move_path(w, arm, [(pt + np.array([0, 0, C.TABLE_Z + 0.22 - pt[2]]), w.R_to_task(R))], correct=False, what="lift before ready")
    T = M.move_joints(w, arm, q)
    if w.meta.get("lean") and not any(w.belief["held"].get(x) for x in C.ARMS):
        w.set_lean(0.0)
    return {"ok": True}


def tool_grip(w, a):
    arm = _arm_check(a)
    u = a.get("u", {"open": 1.0, "close": 0.0}.get(a.get("action"), None))
    if u is None:
        raise ValueError("grip needs action open|close or u")
    w.set_grip(arm, float(u))
    w.wait(0.8)
    if float(u) > 0.5:
        w.belief["held"][arm] = None
    return {"ok": True, "fingers": w.finger_state(arm), "holding_by_sensors": w.holding(arm)}


def tool_move(w, a):
    arm = _arm_check(a)
    pf, Rf = frame_of(w, a.get("frame"))
    p = pf + Rf @ np.array(a["pos"], float)
    p_now, R_now = w.fk(arm)
    if a.get("approach") is not None:
        R = frame_R(Rf @ np.array(a["approach"], float), Rf @ np.array(a.get("closing", [0, 1, 0]), float))
    else:
        R = w.R_to_task(R_now)
    ok, info = M.move_path(w, arm, [(p, R)], v_tcp=float(a.get("speed", M.V_TCP)), box=bool(a.get("box_collision", True)),
                           guard=a.get("guard_N"), what="move")
    return {"ok": ok, **info, "arms": robot_state(w)}


def tool_wait(w, a):
    w.wait(float(a.get("sec", 0.5)))
    return {"ok": True}


# ------------------------------------------------------------------ grasp
def grasp_candidates(w, obj, arm):
    """pinch poses on the collar wall of `obj` that faces the box: [(score, p_grasp, R_grasp, info)]"""
    p_s, R_s = w.bel(obj)
    o = w.belief["objects"][obj]
    if o["state"] != "upright":
        raise ValueError(f"{obj} is {o['state']}: grasp handles upright shoes only (use move/grip)")
    pb, _ = w.bel("box")
    G = w.shoe_model("left_shoe" if o.get("foot") == "left" else "right_shoe")
    tag = "+y" if (R_s[:, 1] @ (pb - p_s)) > 0 else "-y"
    seg = min(G["walls"][tag], key=lambda s_: abs(s_["x"] - GRASP_WALL_X))
    local = np.array([GRASP_WALL_X, 0.5 * (seg["y_in"] + seg["y_out"]), seg["top_z"] - PAD_BELOW_TOP])
    P = p_s + R_s @ local
    h = R_s[:, 0] * (1.0 if R_s[0, 0] >= 0 else -1.0)          # tilt the approach away from the robot
    cands = []
    q_ref = np.array(w.meta["ready"][arm])
    for b in ((20, 40, 0, 55, 70) if GRIP == "pinch" else (0, 15, 30)):
        appr = -np.cos(np.radians(b)) * Z + np.sin(np.radians(b)) * h
        for sg in (1, -1):
            R = frame_R(appr, sg * R_s[:, 1])
            qg, ig = M.solve(w, arm, P, R, q0=q_ref)
            if not ig["ok"] or ig["min_collision_distance"] < -0.001:
                continue
            qp, ip = M.solve(w, arm, P - 0.06 * appr, R, q0=qg)
            if not ip["ok"]:
                continue
            Qa, ia = M.plan(w, arm, [(P, R)], q0=qp, v_tcp=0.05)       # the approach line itself
            if not ia["ok"]:
                continue
            cost = float(np.abs(qg - q_ref).sum()) + 0.5 * b / 70
            cands.append((cost, P, R, {"tilt_deg": b, "wall": tag, "closing_sign": sg, "q_pre": qp, "q_grasp": qg}))
        if len(cands) >= 4:
            break
    return sorted(cands, key=lambda c: c[0]), (p_s, R_s, tag)


def skill_grasp(w, a):
    arm = _arm_check(a)
    obj = a.get("object")
    if obj not in ("shoe_1", "shoe_2"):
        raise ValueError("object must be shoe_1 or shoe_2")
    if w.belief["held"].get(arm):
        return {"ok": False, "error": f"the {arm} hand already holds {w.belief['held'][arm]['object']}"}
    w.set_grip(arm, PRE_U)
    w.wait(0.3)
    cands, (p_s, R_s, tag) = grasp_candidates(w, obj, arm)
    if not cands:
        return {"ok": False, "error": f"no reachable pinch on {obj}'s box-side collar wall for the {arm} arm"}
    tries = []
    for _, P, R, info in cands[:4]:
        appr = R[:, 0]
        ok, i1 = M.move_path(w, arm, [(P - 0.12 * appr + np.array([0, 0, 0.04]), R), (P - 0.06 * appr, R)], what="pre-grasp")
        if not ok:                                                  # joint moves: a hover pose above (same IK branch), then the pre-grasp
            for hz in (0.12, 0.08, 0.04, None):
                if hz is None:
                    M.move_joints(w, arm, info["q_pre"], v_max=0.5)
                    ok, i1 = True, {"via": "joint move"}
                    break
                qh, ih = M.solve(w, arm, P - 0.06 * appr + np.array([0, 0, hz]), R, q0=info["q_pre"])
                if ih["ok"]:
                    M.move_joints(w, arm, qh, v_max=0.8)
                    M.move_joints(w, arm, info["q_pre"], v_max=0.5)
                    ok, i1 = True, {"via": f"joint moves, hover {hz} m"}
                    break
        if not ok:
            tries.append({"tilt": info["tilt_deg"], "failed": "pre-grasp"})
            continue
        ok, i2 = M.move_path(w, arm, [(P, R)], v_tcp=0.05, guard=12.0, what="approach")
        if not ok:                                                  # short joint-space approach to the solved grasp pose
            Qa = M.joint_path(w.q_cmd()[w.sl[arm]], info["q_grasp"], v_max=0.25)
            hits = M.run(w, {arm: Qa}, guard={arm: 12.0})
            p_, R_ = w.fk(arm)
            ok, i2 = True, {"via": "joint approach", "tcp_err_mm": round(float(np.linalg.norm(w.to_task(p_) - P)) * 1000, 1)}
            if hits:
                i2["guard_stopped"] = hits[arm]
        if not ok:
            tries.append({"tilt": info["tilt_deg"], "failed": "approach"})
            continue
        err = i2.get("tcp_err_mm") or 0.0
        if i2.get("guard_stopped") or err > 15.0:                # touched something, or the arm cannot get there: next pose
            tries.append({"tilt": info["tilt_deg"], "failed": "contact" if i2.get("guard_stopped") else f"reach {err:.0f} mm"})
            M.move_path(w, arm, [(P - 0.08 * appr, R)], correct=False, what="back off")
            continue
        break
    else:
        return {"ok": False, "error": f"no pinch pose on {obj} worked", "tries": tries}
    w.set_grip(arm, 0.0)
    w.wait(0.8)
    fs = w.finger_state(arm)
    if not w.holding(arm):
        w.set_grip(arm, 1.0)
        w.wait(0.4)
        M.move_path(w, arm, [(P - 0.08 * appr, R)], what="back off")
        return {"ok": False, "error": "pinch closed on nothing (finger sensors)", "fingers": fs, "approach": i2, "pre": i1, "cand": {k: v for k, v in info.items() if not k.startswith("q_")}}
    p, Rm = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(Rm)
    w.belief["held"][arm] = {"object": obj, "rel_p": r3(Rt.T @ (p_s - pt), 5), "rel_R": np.round(Rt.T @ R_s, 6).tolist(), "wall": tag}
    ok, i3 = M.move_path(w, arm, [(pt + np.array([0, 0, LIFT]), Rt)], v_tcp=0.05, what="lift")
    fs = w.finger_state(arm)
    held = w.holding(arm)
    if not held:
        w.belief["held"][arm] = None
        return {"ok": False, "error": "shoe slipped out during the lift (finger sensors)", "fingers": fs, "tcp_err_mm": i2.get("tcp_err_mm"), "tilt": info["tilt_deg"]}
    return {"ok": True, "holding": obj, "pinched_wall": f"collar wall on the shoe's {tag} side (facing the box)", "fingers": fs,
            "approach_tilt_deg": info["tilt_deg"], "tcp_err_mm": i2.get("tcp_err_mm")}


# ------------------------------------------------------------------ place
LEAN_PITCH = float(os.environ.get("G1SHOE_LEAN", "0"))   # torso lean for far reaches (0.45 -> ~19 deg); off by owner's call
STAND_GAP = 0.016            # shoe stood this far from its wall (room for the outer finger), then tipped, then slid
TIP_DEG = (0, 15, 30, 45, 60, 75, 88)


def rot_about(u, ang):
    u = unit(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def stand_target(w, arm):
    """where the held shoe is stood in the box before it is tipped against its wall (task frame) and the tip geometry"""
    pb, Rb = w.bel("box")
    bm = w.box_model()
    h = w.belief["held"][arm]
    foot = w.belief["objects"][h["object"]].get("foot", "left")
    G = w.shoe_model("left_shoe" if foot == "left" else "right_shoe")
    sgn = -1.0 if arm == "left" else 1.0                        # left arm -> box -y (right) wall
    n = sgn * Rb[:, 1]                                          # outward normal of the target wall
    ps, Rs = _held_pose_pred(w, arm)
    x_up = Rb[:, 0] * (1.0 if Rs[:, 0] @ Rb[:, 0] >= 0 else -1.0)
    R_up = np.stack([x_up, np.cross(Z, x_up), Z], 1)
    Lp = G["pts"] @ R_up.T
    Lb = Lp @ Rb
    o = np.zeros(3)
    yin = bm["yin"][1] if sgn > 0 else bm["yin"][0]
    o[1] = (yin - STAND_GAP - Lb[:, 1].max()) if sgn > 0 else (yin + STAND_GAP - Lb[:, 1].min())
    o[0] = -0.5 * (Lb[:, 0].max() + Lb[:, 0].min())
    o[2] = bm["floor"] + 0.002
    p_up = pb + Rb @ o
    sole = Lp[G["pts"][:, 2] < 0.01]
    c = p_up + n * float((sole @ n).max())                      # pivot: the sole edge on the wall side
    c[2] = p_up[2]
    return p_up, R_up, n, c, G, pb[2] + bm["rim"]


def lying_target(w, arm, x_dir):
    """target pose of a shoe lying in the box, sole against the long wall on the far side from `arm`, toe along x_dir"""
    pb, Rb = w.bel("box")
    bm = w.box_model()
    h = w.belief["held"][arm]
    foot = w.belief["objects"][h["object"]].get("foot", "left")
    G = w.shoe_model("left_shoe" if foot == "left" else "right_shoe")
    sgn = -1.0 if arm == "left" else 1.0
    n = sgn * Rb[:, 1]
    x_t = Rb[:, 0] * (1.0 if x_dir @ Rb[:, 0] >= 0 else -1.0)
    z_t = -n
    R_t = np.stack([x_t, np.cross(z_t, x_t), z_t], 1)
    Lb = (G["pts"] @ R_t.T) @ Rb
    o = np.zeros(3)
    yin = bm["yin"][1] if sgn > 0 else bm["yin"][0]
    o[1] = (yin - STAND_GAP - Lb[:, 1].max()) if sgn > 0 else (yin + STAND_GAP - Lb[:, 1].min())
    o[0] = -0.5 * (Lb[:, 0].max() + Lb[:, 0].min())
    o[2] = bm["floor"] + RELEASE_Z - Lb[:, 2].min()
    return pb + Rb @ o, R_t, n, G, pb[2] + bm["rim"]


def measure_held(w, arm, R_pred):
    """camera estimate of the held shoe's pose; updates the grasp transform"""
    from . import perception as PC
    h = w.belief["held"][arm]
    foot = w.belief["objects"][h["object"]].get("foot", "left")
    sc = PC.Scene(w)
    p, R = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(R)
    f = PC.fit_held(sc, pt, "shoe_L" if foot == "left" else "shoe_R", R_pred)
    if f is None or f[3] < 0.5:
        return None
    Rs, ts, res, frac, n = f
    rel_p_new, rel_R_new = Rt.T @ (ts - pt), Rt.T @ Rs
    dp = float(np.linalg.norm(rel_p_new - np.array(h["rel_p"])))
    da = float(np.degrees(np.arccos(np.clip((np.trace(np.array(h["rel_R"]).T @ rel_R_new) - 1) / 2, -1, 1))))
    out = {"residual_mm": round(res * 1000, 1), "fit": round(frac, 2), "points": n, "shift_mm": round(dp * 1000), "turn_deg": round(da)}
    pin_old = -(np.array(h["rel_R"]).T @ np.array(h["rel_p"]))  # pinch point on the shoe (shoe frame) from the grasp
    pin_new = Rs.T @ (pt - ts)                                  # where the measured shoe has the fingers
    out["pinch_offset_mm"] = round(float(np.linalg.norm(pin_new - pin_old)) * 1000)
    if np.linalg.norm(pin_new - pin_old) < 0.03 and res < 0.004:  # the fingers are on the collar wall of the measured shoe
        h["rel_p"] = r3(rel_p_new, 5)
        h["rel_R"] = np.round(rel_R_new, 6).tolist()
        out["used"] = True
    else:
        out["used"] = False
    return out


def _dbg_truth(w, h, tag, stages):
    """DEV ONLY (G1SHOE_DEBUG=1): ground-truth pose of the held shoe, for comparing with the prediction"""
    if os.environ.get("G1SHOE_DEBUG") != "1":
        return
    reg = C.OBJ[h["object"]]
    p, R = w.obj_pose(reg)
    stages.setdefault("truth", {})[tag] = {"pos": r3(w.to_task(p)), "x": r3(w.R_to_task(R)[:, 0], 2), "z": r3(w.R_to_task(R)[:, 2], 2),
                                           "tcp": r3(w.to_task(w.fk(h.get("_arm", "left"))[0])),
                                           "box": r3(w.to_task(w.obj_pose("box")[0]))}


def angle_about(u, a, b):
    """signed angle about axis u from vector a to vector b (both projected on the plane normal to u)"""
    u = unit(u)
    a = a - u * (a @ u)
    b = b - u * (b @ u)
    return float(np.arctan2(np.cross(a, b) @ u, a @ b))


def skill_place_floor(w, a):
    """floor-supported reorientation (the pinch holds the shoe at one point, so it hangs with its centre of mass under
    the pinch): lift over the rim, measure the hanging shoe, turn its toe along the box, set the toe down where the toe
    of the standing shoe belongs, swing the hand about the toe until the shoe stands level, tip it over about the sole
    edge on the wall side, slide it sole-first to the wall, let go."""
    arm = _arm_check(a)
    h = w.belief["held"].get(arm)
    if not h:
        return {"ok": False, "error": f"the {arm} hand holds nothing"}
    if not w.holding(arm):
        return {"ok": False, "error": "finger sensors say the shoe is no longer held"}
    pb, Rb = w.bel("box")
    bm = w.box_model()
    rim_z = pb[2] + bm["rim"]
    foot = w.belief["objects"][h["object"]].get("foot", "left")
    G = w.shoe_model("left_shoe" if foot == "left" else "right_shoe")
    rel_p, rel_R = np.array(h["rel_p"]), np.array(h["rel_R"])
    pin_local = -(rel_R.T @ rel_p)                             # pinch point in the shoe frame (fixed on the shoe)
    hang = float(np.linalg.norm(G["pts"] - pin_local, axis=1).max())
    stages = {}
    p, R = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(R)
    z_carry = max(pt[2], rim_z + 0.03 + hang)
    # lift diagonally toward the box (the arm reaches higher there); the pinch is free about its closing axis, so any
    # hand rotation about it is allowed
    toward = pb - pt
    toward[2] = 0.0
    Rt_grasp = Rt.copy()                                        # the shoe's orientation is tied to this, not to later hand turns
    best = None
    for frac in (0.0, 0.35, 0.6):
        tgt = np.array([pt[0], pt[1], z_carry]) + frac * toward
        for phi in (0, 25, -25, 50, -50):
            Rr = rot_about(Rt[:, 1], np.radians(phi)) @ Rt
            q_, i_ = M.solve(w, arm, tgt, Rr, box=False, iters=150)
            if i_["ok"]:
                best = (tgt, Rr)
                break
        if best:
            break
    if best is None:
        return {"ok": False, "error": f"cannot lift the hanging shoe to {z_carry:.2f} m to clear the rim", "stage": "lift"}
    ok, i1 = M.move_path(w, arm, [(np.array([pt[0], pt[1], pt[2] + 0.04]), Rt), best], v_tcp=0.08, correct=False, what="lift over rim")
    Rt = best[1]
    if not ok:
        return {"ok": False, "error": i1.get("error"), "stage": "lift", "carry_z": round(z_carry, 3)}
    w.wait(0.8)
    if not w.holding(arm):
        w.belief["held"][arm] = None
        return {"ok": False, "error": "shoe slipped out while lifting it over the rim (finger sensors)", "stage": "lift"}
    # measure the hanging shoe (prediction: rotated about the closing axis until its centre of mass is under the pinch)
    p, R = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(R)
    c = Rt[:, 1]
    Rs0 = Rt_grasp @ rel_R                                      # shoe as grasped (the hand turned about c since; the shoe did not)
    com_l = np.array([0.0045, -0.002, 0.03])
    v = Rs0 @ (com_l - pin_local)
    R_pred = rot_about(c, angle_about(c, v, -Z)) @ Rs0
    from . import perception as PC
    fs_ = PC.fit_swing(PC.Scene(w), pt, c, Rs0, pin_local, "shoe_L" if foot == "left" else "shoe_R", z_min=rim_z + 0.008)
    meas = None if fs_ is None else {"swing_fit_raw": round(fs_[3], 2), "mean_dist_mm": round(fs_[2] * 1000, 1), "n": fs_[4],
                                     "pitch_deg": round(float(np.degrees(np.arcsin(np.clip(-fs_[0][2, 0], -1, 1)))), 1)}
    if fs_ is not None and fs_[3] > 0.6:                         # camera: the swing about the pinch axis
        R_pred = fs_[0]
        meas = {"swing_fit": round(fs_[3], 2), "mean_dist_mm": round(fs_[2] * 1000, 1), "points": fs_[4], "used": False}
    if True:                                                    # grasp transform from the (measured or predicted) hanging pose
        h["rel_p"] = r3(Rt.T @ (pt + R_pred @ (-pin_local) - pt), 5)
        h["rel_R"] = np.round(Rt.T @ R_pred, 6).tolist()
    rel_p, rel_R = np.array(h["rel_p"]), np.array(h["rel_R"])
    Rs = Rt @ rel_R
    pin_local = -(rel_R.T @ rel_p)
    h["_arm"] = arm
    _dbg_truth(w, h, "hanging", stages)
    stages["pred_hanging"] = {"x": r3(Rs[:, 0], 2), "z": r3(Rs[:, 2], 2), "pos": r3(pt + Rs @ (-pin_local))}
    stages["hanging"] = {"seen": meas, "pitch_deg": round(float(np.degrees(np.arcsin(np.clip(-Rs[2, 0], -1, 1)))), 1)}
    # standing target (level, toe along the box, sole edge STAND_GAP from the wall)
    sgn = -1.0 if arm == "left" else 1.0
    hx = Rs[:, 0] - Z * Rs[2, 0]
    x_up = Rb[:, 0] * (1.0 if hx @ Rb[:, 0] >= 0 else -1.0)
    if C.TASK == "upright":
        # which half of the box (by the long wall it stands against): left arm far half, right arm near half
        half = a.get("half", "far" if arm == "left" else "near")
        sgn = 1.0 if (Rb[:, 1] @ np.array([1.0, 0, 0]) > 0) == (half == "far") else -1.0
        if C.LAYOUT == "across":                                # toe at the box end on this arm's own side (default)
            own = np.array([0, 1.0 if arm == "left" else -1.0, 0])
            if a.get("toe") == "other":
                own = -own
            x_up = Rb[:, 0] * (1.0 if own @ Rb[:, 0] >= 0 else -1.0)
        for k_, o2 in w.belief["objects"].items():               # heel-to-toe with a shoe already standing in the box
            if k_ != h["object"] and o2.get("in_box") and o2.get("state") == "upright":
                x_other = C.mat_of(o2["quat"])[:, 0]
                x_up = Rb[:, 0] * (-1.0 if x_other @ Rb[:, 0] >= 0 else 1.0)
    n = sgn * Rb[:, 1]
    R_up = np.stack([x_up, np.cross(Z, x_up), Z], 1)
    Lb = (G["pts"] @ R_up.T) @ Rb
    o = np.zeros(3)
    yin = bm["yin"][1] if sgn > 0 else bm["yin"][0]
    o[1] = (yin - STAND_GAP - Lb[:, 1].max()) if sgn > 0 else (yin + STAND_GAP - Lb[:, 1].min())
    o[0] = -0.5 * (Lb[:, 0].max() + Lb[:, 0].min())
    o[2] = bm["floor"]
    p_up = pb + Rb @ o
    # turn about the vertical so the hanging shoe's toe points along x_up
    yaw = angle_about(Z, hx, x_up)
    Ry = rot_about(Z, yaw)
    R_h = Ry @ Rt                                               # hand orientation from here on (kept: the pinch is free about c)
    Rs_h = Ry @ Rs
    c = R_h[:, 1]
    if abs(c @ Z) > 0.5:
        return {"ok": False, "error": "closing axis not horizontal: cannot level the shoe about it", "stage": "align"}
    p_tcp_up = p_up + R_up @ pin_local                          # TCP when the shoe stands level at p_up (same hand orientation)
    # toe contact point of the standing shoe
    toe_pts = G["pts"][G["pts"][:, 0] > G["hi"][0] - 0.03]
    tl = toe_pts[np.argmin(toe_pts[:, 2])]
    T = p_up + R_up @ tl
    P_h = T - Rs_h @ (tl - pin_local)                           # TCP with the hanging shoe's toe tip at T
    if C.TASK == "upright":
        # nose-first: the hanging shoe (toe down, rolled in the pinch) must fit inside the box on the way down; shift it
        # sideways into the free part of the box, stand it there, then slide it to its wall
        lo_, hi_ = bm["yin"][0] + 0.008, bm["yin"][1] - 0.008
        for k_, o2 in w.belief["objects"].items():               # a shoe already standing in the box takes its side
            if k_ != h["object"] and o2.get("in_box"):
                G2 = w.shoe_model("left_shoe" if o2.get("foot") == "left" else "right_shoe")
                L2 = ((G2["pts"] @ C.mat_of(o2["quat"]).T + np.array(o2["pos"])) - pb) @ Rb
                if L2[:, 1].mean() > 0:
                    hi_ = min(hi_, L2[:, 1].min() - 0.008)
                else:
                    lo_ = max(lo_, L2[:, 1].max() + 0.008)
        Ph_pts = G["pts"] @ Rs_h.T + (P_h + Rs_h @ (-pin_local))
        Lh = (Ph_pts - pb) @ Rb
        Lu = ((G["pts"] @ R_up.T + p_up) - pb) @ Rb
        need_lo = max(0.0, lo_ - min(Lh[:, 1].min(), Lu[:, 1].min()))
        need_hi = max(0.0, max(Lh[:, 1].max(), Lu[:, 1].max()) - hi_)
        dy = need_lo - need_hi
        if need_lo > 0 and need_hi > 0:
            return {"ok": False, "error": "the hanging shoe does not fit in the free part of the box", "stage": "align",
                    "free_width_mm": round((hi_ - lo_) * 1000), **stages}
        shift_b = Rb[:, 1] * dy
        T, P_h, p_tcp_up, p_up = T + shift_b, P_h + shift_b, p_tcp_up + shift_b, p_up + shift_b
        stages["sideways_shift_mm"] = round(dy * 1000)
        stages["slide_to_wall_mm"] = round(abs(dy) * 1000) if dy * (n @ Rb[:, 1]) < 0 else 0
    d0, d1 = P_h - T, p_tcp_up - T

    def swing(f):
        """TCP on the swing about the toe: angle and radius interpolated in the vertical plane through the toe"""
        a0, a1 = np.arctan2(d0[2], np.linalg.norm(d0[:2])), np.arctan2(d1[2], np.linalg.norm(d1[:2]))
        h0, h1 = unit(np.r_[d0[:2], 0]) if np.linalg.norm(d0[:2]) > 1e-3 else unit(np.r_[d1[:2], 0]), unit(np.r_[d1[:2], 0])
        hh = unit((1 - f) * h0 + f * h1)
        r = (1 - f) * np.linalg.norm(d0) + f * np.linalg.norm(d1)
        an = (1 - f) * a0 + f * a1
        return T + r * (np.cos(an) * hh + np.sin(an) * Z)
    alpha = np.arctan2(d0[2], np.linalg.norm(d0[:2])) - np.arctan2(d1[2], np.linalg.norm(d1[:2]))
    # the pinch is free about c: pick the hand's rotation about c that reaches both ends of the levelling swing
    if LEAN_PITCH and not w.meta.get("lean"):
        w.set_lean(LEAN_PITCH)                                  # lean the torso forward: ~4 cm more reach
        stages["leaned_deg"] = round(float(np.degrees(LEAN_PITCH)), 0)
    best = None
    for phi in (0, 20, -20, 40, -40, 60, -60, 80, -80):
        Rr = rot_about(c, np.radians(phi)) @ R_h
        q1, i_1 = M.solve(w, arm, P_h, Rr, box=False)
        i_1["ok"] = i_1["pos_err"] < 0.02 and i_1["rot_err"] < 0.08    # in-air start point: the toe touch-down adapts
        stages.setdefault("reach_dbg", []).append([phi, round(i_1["pos_err"] * 1000), r3(P_h, 3), r3(p_tcp_up, 3)])
        if not i_1["ok"]:
            continue
        q2, i_2 = M.solve(w, arm, swing(1.0), Rr, q0=q1, box=False)
        stages["reach_dbg"][-1].append(round(i_2["pos_err"] * 1000))
        if i_2["ok"]:
            best = (phi, Rr, q1)
            break
    if best is None:
        if C.TASK == "upright" and not a.get("_fixed"):          # try the other half / the other toe direction
            tried = a.get("_tried", [])
            first_half = "far" if arm == "left" else "near"
            for cand in ((first_half, "other"), ("near" if first_half == "far" else "far", "own"),
                         ("near" if first_half == "far" else "far", "other")):
                if list(cand) not in tried:
                    return skill_place_floor(w, dict(a, half=cand[0], toe=cand[1], _tried=tried + [list(cand)]))
        return {"ok": False, "error": "no hand orientation reaches the levelling swing", "stage": "align", **stages}
    stages["hand_turn_about_pinch_deg"] = best[0]
    R_h = best[1]
    P_c = np.array([P_h[0], P_h[1], P_h[2] + 0.03])
    z_now = w.to_task(w.fk(arm)[0])[2]
    depth = float(-(G["pts"] @ Rs_h.T + Rs_h @ (-pin_local))[:, 2].min())   # measured hanging shoe: lowest point below the TCP
    z_clear = rim_z + 0.02 + depth
    P_hi = np.array([P_h[0], P_h[1], max(P_c[2], min(z_now, z_clear))])   # level just high enough to clear the rim, then down
    stages["carry_z"] = round(float(P_hi[2]), 3)
    ok, i2 = M.move_path(w, arm, [(P_hi, R_h), (P_c, R_h)], v_tcp=0.08, w_rot=0.6, correct=False, what="carry and turn", accept=0.03)
    if not ok:                                                  # joint move to the carry pose on the solved IK branch
        qc, ic = M.solve(w, arm, P_c, R_h, q0=best[2], box=False)
        if ic["ok"]:
            M.move_joints(w, arm, qc, v_max=0.5)
            ok, i2 = True, {"via": "joint move"}
    if not ok:
        return {"ok": False, "error": i2.get("error"), "stage": "carry", **stages}
    w.wait(0.6)
    _dbg_truth(w, h, "after_carry", stages)
    ok, i3 = M.move_path(w, arm, [(P_h + np.array([0, 0, 0.004]), R_h)], v_tcp=0.04, guard=6.0, box=False, what="toe down", accept=0.02)
    if not ok:
        return {"ok": False, "error": i3.get("error"), "stage": "toe down", **stages}
    _dbg_truth(w, h, "after_toe_down", stages)
    stages["plan"] = {"T": r3(T), "P_h": r3(P_h), "p_tcp_up": r3(p_tcp_up), "x_up": r3(x_up, 2), "Rs_h_x": r3(Rs_h[:, 0], 2)}
    # swing about the toe until level; the toe is where it actually touched down (hand position + measured hanging pose)
    p0 = w.to_task(w.fk(arm)[0])
    shift = p0 - P_h
    shift[2] = 0.0
    T = T + shift
    p_tcp_up = p_tcp_up + shift
    p_up = p_up + shift
    d0, d1 = p0 - T, p_tcp_up - T
    stages["toe_landed_offset_mm"] = r3(shift[:2] * 1000, 0)
    wps = [(swing(f) + np.array([0, 0, 0.003]), R_h) for f in np.linspace(0, 1, 7)[1:]]
    ok, i4 = M.move_path(w, arm, wps, v_tcp=0.04, box=False, correct=True, what="level about the toe")
    if not ok:
        return {"ok": False, "error": i4.get("error"), "stage": "level", **stages}
    _dbg_truth(w, h, "after_level", stages)
    if not w.holding(arm):
        w.belief["held"][arm] = None
        return {"ok": False, "error": "lost the shoe while levelling it (finger sensors)", "stage": "level", **stages}
    if C.TASK == "upright":                                     # standing level: slide it to its wall, let go
        if stages.get("slide_to_wall_mm"):
            p, R = w.fk(arm)
            pt_, Rt_ = w.to_task(p), w.R_to_task(R)
            ok6, i6 = M.move_path(w, arm, [(pt_ + n * (stages["slide_to_wall_mm"] / 1000.0 + 0.004), Rt_)], v_tcp=0.03, guard=6.0,
                                  box=False, correct=False, what="slide to wall")
            stages["slide_stopped_by_force"] = i6.get("guard_stopped")
            p_up = p_up + n * (stages["slide_to_wall_mm"] / 1000.0)
        w.set_grip(arm, PRE_U)
        w.wait(0.5)
        w.belief["held"][arm] = None
        o_ = w.belief["objects"][h["object"]]
        o_.update({"pos": r3(p_up, 4), "quat": r3(C.quat_of(R_up), 5), "state": "upright", "in_box": True, "t": w.t, "predicted": True})
        p, R = w.fk(arm)
        pt, Rt = w.to_task(p), w.R_to_task(R)
        M.move_path(w, arm, [(pt - 0.04 * Rt[:, 0] + np.array([0, 0, 0.03]), Rt), (pt - 0.05 * Rt[:, 0] + np.array([0, 0, 0.14]), Rt)],
                    v_tcp=0.08, correct=False, box=False, what="retreat")
        return {"ok": True, "released": True, **stages, "toe_down_stopped_by_force": i3.get("guard_stopped"),
                "note": "shoe stood level in the box and let go; call look to confirm"}
    # tip over about the sole edge on the wall side; the top goes toward the box centre
    sole = G["pts"][G["pts"][:, 2] < 0.01] @ R_up.T
    cpiv = p_up + n * float((sole @ n).max())
    u = np.cross(n, Z)
    p0 = w.to_task(w.fk(arm)[0])
    R0 = w.R_to_task(w.fk(arm)[1])
    wps = [(cpiv + rot_about(u, np.radians(d)) @ (p0 - cpiv), rot_about(u, np.radians(d)) @ R0) for d in TIP_DEG[1:]]
    ok, i5 = M.move_path(w, arm, wps, v_tcp=0.05, w_rot=0.6, box=False, correct=False, what="tip over")
    if not ok:
        return {"ok": False, "error": i5.get("error"), "stage": "tip", **stages}
    p, R = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(R)
    ok, i6 = M.move_path(w, arm, [(pt + n * 0.05, Rt)], v_tcp=0.03, guard=5.0, box=False, correct=False, what="slide to wall")
    w.set_grip(arm, PRE_U)
    w.wait(0.5)
    w.belief["held"][arm] = None
    R_lay = rot_about(u, np.pi / 2) @ R_up
    o_ = w.belief["objects"][h["object"]]
    o_.update({"pos": r3(rot_about(u, np.pi / 2) @ (p_up - cpiv) + cpiv + n * STAND_GAP, 4), "quat": r3(C.quat_of(R_lay), 5),
               "state": "on_side", "in_box": True, "t": w.t, "predicted": True, "wall": "right" if arm == "left" else "left"})
    p, R = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(R)
    M.move_path(w, arm, [(pt - 0.05 * Rt[:, 0] + np.array([0, 0, 0.01]), Rt), (pt - 0.06 * Rt[:, 0] + np.array([0, 0, 0.12]), Rt)],
                v_tcp=0.08, correct=False, box=False, what="retreat")
    return {"ok": True, "released": True, **stages, "toe_down_stopped_by_force": i3.get("guard_stopped"),
            "slide_stopped_by_force": i6.get("guard_stopped"), "note": "shoe laid on its side against the wall and let go; call look to confirm"}


def skill_place_roll(w, a):
    arm = _arm_check(a)
    h = w.belief["held"].get(arm)
    if not h:
        return {"ok": False, "error": f"the {arm} hand holds nothing"}
    if not w.holding(arm):
        return {"ok": False, "error": "finger sensors say the shoe is no longer held"}
    pb, Rb = w.bel("box")
    bm = w.box_model()
    rim_z = pb[2] + bm["rim"]
    rel_p, rel_R = np.array(h["rel_p"]), np.array(h["rel_R"])
    foot = w.belief["objects"][h["object"]].get("foot", "left")
    G = w.shoe_model("left_shoe" if foot == "left" else "right_shoe")
    pin_local = -(rel_R.T @ rel_p)
    hang = float(np.linalg.norm(G["pts"] - pin_local, axis=1).max())
    sgn = -1.0 if arm == "left" else 1.0
    n = sgn * Rb[:, 1]                                          # outward normal of the target wall
    p, R = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(R)
    # the grip holds the shoe's orientation: clear the rim with the shoe as held now and as it will be after the roll
    ps_now, Rs_now = _held_pose_pred(w, arm)
    Pn = G["pts"] @ Rs_now.T + ps_now
    drops = [pt[2] - Pn[:, 2].min()]
    for sgn_ in (1, -1):
        Rr = rot_about(Rb[:, 0], sgn_ * np.pi / 2)
        drops.append(pt[2] - ((Pn - pt) @ Rr.T + pt)[:, 2].min())
    z_carry = max(pt[2], rim_z + 0.03 + max(drops))
    # 1. straight up, 2. over the box half next to the target wall (orientation kept)
    over = pb + Rb @ np.array([0.0, 0.0, 0.0]) + 0.25 * bm["inner"]["width"] * n
    ok, i1 = M.move_path(w, arm, [(np.array([pt[0], pt[1], z_carry]), Rt)], v_tcp=0.08, correct=False, what="lift over rim")
    if not ok:
        return {"ok": False, "error": i1.get("error"), "stage": "lift", "carry_z": round(z_carry, 3)}
    if not w.holding(arm):
        w.belief["held"][arm] = None
        return {"ok": False, "error": "shoe slipped out while lifting it over the rim (finger sensors)", "stage": "lift"}
    ok, i2 = M.move_path(w, arm, [(np.array([over[0], over[1], z_carry]), Rt)], v_tcp=0.08, correct=False, what="carry")
    if not ok:
        return {"ok": False, "error": i2.get("error"), "stage": "carry"}
    # 3. roll the hand about the box's long axis until the closing axis is vertical (pinched wall on top): the shoe then
    #    lies on its side under the hand, whatever it had pitched to while hanging
    p, R = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(R)
    c = Rt[:, 1]
    best = None
    for u in (Rb[:, 0], -Rb[:, 0]):
        cp = c - u * (c @ u)                                    # closing axis component the roll can turn
        ang = np.arctan2(np.cross(cp, Z) @ u, cp @ Z)            # rotation about u taking cp to +Z... closing up
        R_new = rot_about(u, ang) @ Rt
        if best is None or abs(ang) < abs(best[0]):
            best = (ang, R_new)
    ang, R_roll = best
    ok, i3 = M.move_path(w, arm, [(pt + np.array([0, 0, 0.0]), R_roll)], v_tcp=0.05, w_rot=0.6, correct=False, what="roll")
    if not ok:
        return {"ok": False, "error": i3.get("error"), "stage": "roll", "roll_deg": round(float(np.degrees(ang)), 0)}
    w.wait(0.8)
    if not w.holding(arm):
        w.belief["held"][arm] = None
        return {"ok": False, "error": "shoe dropped during the roll (finger sensors)", "stage": "roll"}
    # 4. look at the held shoe: its heading under the hand
    p, R = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(R)
    R_pred = Rt @ rel_R
    meas = measure_held(w, arm, R_pred)
    rel_p, rel_R = np.array(h["rel_p"]), np.array(h["rel_R"])
    Rs = Rt @ rel_R
    # 5. target: shoe lying against the wall; hand pose follows from the (measured) grasp transform
    p_t, R_t, n, G, rim_z = lying_target(w, arm, Rs[:, 0])
    if abs(Rs[:, 2] @ Z) > 0.5:
        return {"ok": False, "error": "the held shoe is not lying on its side under the hand", "stage": "roll", "measured": meas}
    # rotate the hand about the vertical so the shoe's toe lines up with the box (the pinch turns the shoe about it)
    sole_now = -Rs[:, 2]
    yaw = np.arctan2(np.cross(Rs[:, 0], R_t[:, 0]) @ Z, Rs[:, 0] @ R_t[:, 0])
    Ry = rot_about(Z, yaw)
    R_tcp_t = Ry @ Rt
    Rs_t = R_tcp_t @ rel_R                                      # predicted shoe orientation after the yaw
    # the shoe's sole must face the target wall: Rs_t[:, 2] ~ -n
    if Rs_t[:, 2] @ (-n) < 0.7:
        return {"ok": False, "error": "after the roll the sole would face away from the target wall", "stage": "roll", "measured": meas}
    Lp = G["pts"] @ Rs_t.T
    Lb = Lp @ Rb
    bmm = w.box_model()
    o_t = (p_t - pb) @ Rb                                       # lying target origin, box frame
    yin = bmm["yin"][1] if sgn > 0 else bmm["yin"][0]
    o_t[1] = (yin - STAND_GAP - Lb[:, 1].max()) if sgn > 0 else (yin + STAND_GAP - Lb[:, 1].min())
    o_t[0] = -0.5 * (Lb[:, 0].max() + Lb[:, 0].min())
    o_t[2] = bmm["floor"] + RELEASE_Z - Lb[:, 2].min()
    ps_t = pb + Rb @ o_t
    p_tcp_t = ps_t - R_tcp_t @ rel_p
    above = max(0.0, rim_z + 0.03 - (ps_t + Lp)[:, 2].min())
    ok, i4 = M.move_path(w, arm, [(p_tcp_t + np.array([0, 0, above]), R_tcp_t)], v_tcp=0.06, w_rot=0.6, what="align over target")
    if not ok:
        return {"ok": False, "error": i4.get("error"), "stage": "align", "measured": meas}
    for dz in (0.0, 0.01, 0.02, 0.03, 0.04):                   # as low as the arm reaches: the shoe drops the rest
        ok, i5 = M.move_path(w, arm, [(p_tcp_t + np.array([0, 0, dz]), R_tcp_t)], v_tcp=0.03, guard=8.0, box=False, what="lower into box")
        if ok:
            i5["release_above_floor_mm"] = round((RELEASE_Z + dz) * 1000)
            break
    if not ok:
        return {"ok": False, "error": i5.get("error"), "stage": "lower", "dbg": {"ps_t": r3(ps_t), "p_tcp_t": r3(p_tcp_t), "rel_p": r3(rel_p), "meas": meas, "tcp_now": r3(w.to_task(w.fk(arm)[0])), "Rs_t_x": r3(Rs_t[:, 0], 2), "Rs_t_z": r3(Rs_t[:, 2], 2)}}
    p, R = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(R)
    ok, i6 = M.move_path(w, arm, [(pt + n * 0.06 - np.array([0, 0, 0.003]), Rt)], v_tcp=0.03, guard=5.0, box=False,
                         correct=False, what="slide to wall")
    w.set_grip(arm, PRE_U)
    w.wait(0.5)
    w.belief["held"][arm] = None
    o = w.belief["objects"][h["object"]]
    o.update({"pos": r3(ps_t + n * STAND_GAP, 4), "quat": r3(C.quat_of(Rs_t), 5), "state": "on_side", "in_box": True, "t": w.t,
              "predicted": True, "wall": "right" if arm == "left" else "left"})
    p, R = w.fk(arm)
    pt, Rt = w.to_task(p), w.R_to_task(R)
    M.move_path(w, arm, [(pt - 0.05 * Rt[:, 0] + np.array([0, 0, 0.01]), Rt), (pt - 0.06 * Rt[:, 0] + np.array([0, 0, 0.12]), Rt)],
                v_tcp=0.08, correct=False, box=False, what="retreat")
    return {"ok": True, "released": True, "carry_z": round(z_carry, 3), "held_shoe_seen": meas,
            "lower_stopped_by_force": i5.get("guard_stopped"), "released_above_floor_mm": i5.get("release_above_floor_mm"), "slide_stopped_by_force": i6.get("guard_stopped"),
            "note": "shoe laid on its side against the wall and let go; call look to confirm"}


def skill_place(w, a):
    """lay the held shoe on its side in the box: the in-air roll for a grip that holds the shoe's orientation (tripod),
    floor-supported levelling and tipping for the one-point pinch"""
    if C.TASK == "upright":
        return skill_place_floor(w, a)
    return skill_place_roll(w, a) if GRIP == "tripod" else skill_place_floor(w, a)


def skill_push(w, a):
    return {"ok": False, "error": "push is not implemented yet"}


def tool_done(w, a):
    return {"ok": True, "episode_over": True, "verdict_from_the_simulator": C.verdict(w)}


TOOLS = {"catalog": tool_catalog, "look": tool_look, "observe": tool_observe, "move": tool_move, "grip": tool_grip,
         "ready": tool_ready, "wait": tool_wait, "grasp": skill_grasp, "place": skill_place, "push": skill_push,
         "done": tool_done}


def call(sess, calls):
    """run calls against a session; returns the list of results"""
    if isinstance(calls, dict):
        calls = [calls]
    w, outs = None, []
    for a in calls:
        t = a.get("tool")
        t0 = time.time()
        sw0 = w.sim_wall if w else 0.0
        ts = w.t if w else 0.0
        try:
            if t == "reset":
                w, out = tool_reset(sess, a)
                ts = w.t
            else:
                if w is None:
                    w = C.World(sess)
                    w.load()
                    sw0, ts = w.sim_wall, w.t
                out = TOOLS[t](w, a) if t in TOOLS else {"ok": False, "error": f"unknown tool {t!r}"}
        except Exception as e:
            out = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc().splitlines()[-3:]}
        if w is not None:
            wall = time.time() - t0
            if t != "reset":
                out["robot_s"] = round(w.t - ts, 1)
                out["compute_s"] = round(max(wall - (w.sim_wall - sw0), 0.0), 1)
            w.icall += 1
            with open(w.dir / "calls.jsonl", "a") as f:
                brief = {k: v for k, v in out.items() if k in ("ok", "error", "holding", "guard_stopped", "stage", "note")}
                if t == "done":
                    brief["success"] = out["verdict_from_the_simulator"]["success"]
                f.write(json.dumps({"i": w.icall, "t0": round(ts, 2), "t1": round(w.t, 2), "call": a, "result": brief,
                                    "wall_s": round(time.time() - t0, 2)}) + "\n")
        outs.append(out)
        if out.get("ok") is False:
            break
    if w is not None:
        w.save()
    return outs


def main():
    sess = sys.argv[1]
    raw = sys.stdin.read() if sys.argv[2] == "-" else sys.argv[2]
    outs = call(sess, json.loads(raw))
    print(json.dumps(outs[0] if len(outs) == 1 else outs))


if __name__ == "__main__":
    main()
