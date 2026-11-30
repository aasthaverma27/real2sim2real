"""Parity checks P1-P5 against Real2Sim2Real (spec section 7).

Each check returns a dict of measured numbers plus `pass`. Used by
tests/test_parity.py (asserts) and scripts/parity_report.py (build report).
"""
from __future__ import annotations

import contextlib
import io
import json

import mujoco
import numpy as np

from ..util import r2s2r_root

ARM_LINKS = [f"{s}_{l}_link" for s in ("left", "right") for l in
             ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll",
              "wrist_pitch", "wrist_yaw")]
CAMS = {"head_left": "elp_left", "head_right": "elp_right", "head_pinhole": "head_pinhole",
        "wrist_left": "ego_view_left_mono", "wrist_right": "ego_view_right_mono"}


def _r2s2r_model(scene="new_table_env"):
    root = r2s2r_root()
    m = mujoco.MjModel.from_xml_path(str(root / "scenes" / scene / "mujoco/wbc/scene_wbc.xml"))
    return m, mujoco.MjData(m)


def _rot_err_deg(R1, R2):
    c = (np.trace(R1.T @ R2) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def _set_r2s2r_to(sim, m, d, arm_q):
    """Put R2S2R's floating-base model in Fast Twin's (fixed) stance + arm config."""
    fj = m.joint("floating_base_joint")
    a = fj.qposadr[0]
    d.qpos[a:a + 3] = sim.model.body_pos[sim.root_body]       # static base: model pose
    d.qpos[a + 3:a + 7] = sim.model.body_quat[sim.root_body]
    for jn, ang in sim._frozen_angles().items():
        try:
            d.qpos[m.joint(jn).qposadr[0]] = ang
        except KeyError:
            pass
    for i, jn in enumerate(sim.jnames):
        d.qpos[m.joint(jn).qposadr[0]] = arm_q[i]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)


# --------------------------------------------------------------------------- P1
def p1_kinematics(sim, n=200, seed=0):
    """Same joint vector -> link and camera poses, Fast Twin vs R2S2R MJCF."""
    m, d = _r2s2r_model(sim.cfg["scene"]["name"])
    rng = np.random.default_rng(seed)
    dp, dr = [], []
    for _ in range(n):
        q = sim.q_lo + (sim.q_hi - sim.q_lo) * rng.uniform(size=14)
        _set_r2s2r_to(sim, m, d, q)
        kd = sim._kin(q)
        for ln in ARM_LINKS + ["torso_link"]:
            b1, b2 = sim.model.body(ln).id, m.body(ln).id
            dp.append(np.linalg.norm(kd.xpos[b1] - d.xpos[b2]))
            dr.append(_rot_err_deg(kd.xmat[b1].reshape(3, 3), d.xmat[b2].reshape(3, 3)))
        for ours, theirs in CAMS.items():
            try:
                c1, c2 = sim.model.camera(ours).id, m.camera(theirs).id
            except KeyError:
                continue
            dp.append(np.linalg.norm(kd.cam_xpos[c1] - d.cam_xpos[c2]))
            dr.append(_rot_err_deg(kd.cam_xmat[c1].reshape(3, 3), d.cam_xmat[c2].reshape(3, 3)))
    out = {"n_configs": n, "max_pos_mm": float(np.max(dp) * 1e3), "max_rot_deg": float(np.max(dr))}
    out["pass"] = out["max_pos_mm"] <= 1.0 and out["max_rot_deg"] <= 0.1
    return out


# --------------------------------------------------------------------------- P2
def p2_layout(sim, seeds=range(30), task="T1_fruit_to_basket"):
    """Same seed + semantics -> identical initial layout (r2s2r_matched preset), vs
    R2S2R's own PlateBasketRandomizer run on R2S2R's own model."""
    import sys
    root = r2s2r_root()
    sys.path.insert(0, str(root / "scripts" / "realsim"))
    from randomize_plate_basket import PlateBasketRandomizer
    m, d = _r2s2r_model(sim.cfg["scene"]["name"])
    cfg = json.loads((sim.scene_dir / "layout_random.json").read_text())
    same, n, maxdiff, rows = 0, 0, 0.0, []
    for s in seeds:
        sim.reset(seed=s, task=task, options={"preset": "r2s2r_matched", "lateral_jitter_m": 0.0})
        ours = sim.log["layout"]
        tgt = sim.task_vars["target"]
        needle = sim._layout_needle(tgt)
        mujoco.mj_resetData(m, d)
        for jn, v in sim.spawn["joints"].items():       # run_mujoco_wbc_sim: apply_spawn_pose()
            d.qpos[m.joint(jn).qposadr[0]] = v
        mujoco.mj_forward(m, d)
        with contextlib.redirect_stdout(io.StringIO()):
            r = PlateBasketRandomizer(m, d, dict(cfg, only_fruits=[needle.split("_", 1)[1]]), seed=s)
            r.park(d)
            mujoco.mj_forward(m, d)
            r.apply(d)
        theirs = r.last or {}
        n += 1
        keys = ["swapped", "plate_table_xy", "basket_table_xy", "basket_yaw_deg"]
        ok = all(ours.get(k) == theirs.get(k) for k in keys)
        fo = {k.replace("rs_", ""): v for k, v in ours.get("fruit_on_plate_xy", {}).items()}
        ft = {k.replace("rs_", ""): v for k, v in theirs.get("fruit_on_plate_xy", {}).items()}
        ok = ok and fo == ft
        if ours.get("plate_table_xy") and theirs.get("plate_table_xy"):
            maxdiff = max(maxdiff, float(np.max(np.abs(np.subtract(ours["plate_table_xy"], theirs["plate_table_xy"])))))
        same += ok
        rows.append({"seed": s, "target": tgt, "identical": bool(ok)})
    out = {"n": n, "identical": same, "max_plate_xy_diff_m": maxdiff, "rows": rows}
    out["pass"] = same == n
    return out


# --------------------------------------------------------------------------- P3
def _r2s2r_K(m, cid, W=640, H=480):
    """R2S2R's camera model: MuJoCo pinhole (fovy) at the published resolution,
    then cv2.resize to the 640x480 VLA input."""
    w0, h0 = m.cam_resolution[cid]
    f0 = 0.5 * h0 / np.tan(np.radians(m.cam_fovy[cid]) / 2)
    return np.array([[f0 * W / w0, 0, W / 2], [0, f0 * H / h0, H / 2], [0, 0, 1]])


def p3_cameras(sim_r2s2r_mode, sim_calib=None, n_pts=400, seed=0):
    """Project known 3D points with each camera: Fast Twin (K, T_world_cam) vs R2S2R's
    camera model. sim_r2s2r_mode: a FastTwin built with render.intrinsics=r2s2r_fovy.
    Also reports how far the default (measured-calibration) intrinsics move pixels."""
    sim = sim_r2s2r_mode
    m, d = _r2s2r_model(sim.cfg["scene"]["name"])
    sim.reset(seed=0, options={"preset": "nominal"})
    _set_r2s2r_to(sim, m, d, sim.data.qpos[sim.q_adr])
    rng = np.random.default_rng(seed)
    res = {}
    for ours, theirs in CAMS.items():
        try:
            c2 = m.camera(theirs).id
        except KeyError:
            continue
        T = sim.camera_extrinsics(ours)
        K = sim.K[ours]
        # points in front of R2S2R's camera, 0.3-1.5 m deep, inside its frustum
        Kr = _r2s2r_K(m, c2)
        uv = rng.uniform([20, 20], [620, 460], size=(n_pts, 2))
        z = rng.uniform(0.3, 1.5, n_pts)
        pc = np.stack([(uv[:, 0] - Kr[0, 2]) / Kr[0, 0] * z, (uv[:, 1] - Kr[1, 2]) / Kr[1, 1] * z, z], 1)
        Rr = d.cam_xmat[c2].reshape(3, 3) @ np.diag([1, -1, -1])
        Pw = pc @ Rr.T + d.cam_xpos[c2]
        def proj(K_, T_):
            P = (Pw - T_[:3, 3]) @ T_[:3, :3]
            return (P[:, :2] / P[:, 2:3]) * [K_[0, 0], K_[1, 1]] + [K_[0, 2], K_[1, 2]]
        e = np.linalg.norm(proj(K, T) - uv, axis=1)
        r = {"max_px": float(e.max()), "mean_px": float(e.mean())}
        if sim_calib is not None:
            ec = np.linalg.norm(proj(sim_calib.K[ours], T) - uv, axis=1)
            r["calib_intrinsics_shift_mean_px"] = float(ec.mean())
        res[ours] = r
    out = {"cameras": res, "max_px": max(v["max_px"] for v in res.values())}
    out["pass"] = out["max_px"] <= 1.0
    return out


# --------------------------------------------------------------------------- P4
def reach_streams(sim, n=10, seed=0, T=3.0, z_range=(0.12, 0.25)):
    """n joint-target streams (50 Hz): smooth reaches from home to random IK
    targets over the table and back, per arm alternating."""
    from ..ik import solve_ik
    rng = np.random.default_rng(seed)
    sim.reset(seed=0, options={"preset": "nominal"})
    home = sim.get_robot_state()["q_setpoint"].copy()
    streams = []
    tb = sim.registry.get("table")
    top = sim.data.xpos[tb["body"]][2] + tb["aabb"][1][2]
    for i in range(n):
        arm = ("left", "right")[i % 2]
        base = sim.data.xpos[sim.base_body]
        p = base + [rng.uniform(0.25, 0.40), (1 if arm == "left" else -1) * rng.uniform(0.0, 0.25),
                    0.0]
        p[2] = top + rng.uniform(*z_range)
        q7, info = solve_ik(sim, arm, p, axis=("x", [np.sin(0.5), 0, -np.cos(0.5)]))
        tgt = home.copy()
        tgt[sim.arm_slice[arm]] = q7
        k = int(T / sim.ctrl_dt)
        s = np.linspace(0, 1, k)[:, None]
        s = s * s * (3 - 2 * s)
        go = home + s * (tgt - home)
        streams.append({"arm": arm, "target": p, "q": np.vstack([go, np.repeat(tgt[None], k // 2, 0), go[::-1]])})
    return streams


def _tcp_point(sim):
    """A point fixed in each wrist_yaw_link at the Dex3 TCP offset."""
    t = sim.cfg["grippers"]["left"].get("tcp", {})
    return {a: np.array([0.115, (-1 if a == "left" else 1) * 0.045, 0.0]) for a in ("left", "right")}


def p4_dynamics(sim, streams=None, n=10, seed=0, z_range=(0.12, 0.25)):
    """Replay the same 50 Hz joint-target streams in Fast Twin (fixed base, PD, no
    gravity compensation) and in R2S2R's own WBC loop (floating base, GR00T balance
    net). TCP-trajectory RMSE per stream. Use a Dex3 config: R2S2R's model has Dex3."""
    from .r2s2r_ref import R2S2RReference
    streams = streams or reach_streams(sim, n, seed, z_range=z_range)
    off = _tcp_point(sim)
    rmse, joint_rmse = [], []
    for st in streams:
        ref = R2S2RReference(scene=sim.cfg["scene"]["name"])
        for _ in range(150):                  # 3 s: let the WBC settle into its stance
            ref.tick(arm_q14=st["q"][0])
        sim.reset(seed=0, options={"preset": "nominal", "lateral_jitter_m": 0.0, "layout": False})
        sim.command_stream(np.repeat(st["q"][:1], 50, 0))
        a = st["arm"]
        e, ej = [], []
        lname = f"{a}_wrist_yaw_link"
        for q in st["q"]:
            ref.tick(arm_q14=q)
            sim.command_stream(q[None])
            pr, Rr = ref.body_pose(lname)
            b = sim.model.body(lname).id
            pf, Rf = sim.data.xpos[b], sim.data.xmat[b].reshape(3, 3)
            e.append(np.linalg.norm((pf + Rf @ off[a]) - (pr + Rr @ off[a])))
            ej.append(np.abs(sim.data.qpos[sim.q_adr] - ref.arm_q()).max())
        rmse.append(float(np.sqrt(np.mean(np.square(e)))))
        joint_rmse.append(float(np.sqrt(np.mean(np.square(ej)))))
    out = {"n_streams": len(streams), "tcp_rmse_m": rmse, "max_tcp_rmse_m": max(rmse),
           "joint_rmse_rad": joint_rmse}
    out["pass_tcp"] = out["max_tcp_rmse_m"] <= 0.01
    return out


def p4_grasps(sim, n=10, seeds=None, task="T1_fruit_to_basket"):
    """Grasp-outcome agreement: run the scripted grasp in Fast Twin (Dex3 config),
    record its 50 Hz arm+hand target stream, replay it in R2S2R's WBC loop from the
    same object layout; compare 'object lifted >= 5 cm' outcomes."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
    import t1_pick_place as T
    from .r2s2r_ref import R2S2RReference
    rows = []
    for s in (seeds or range(n)):
        rec_q, rec_h = [], []
        orig_tick = sim._tick

        def tick():
            rec_q.append(sim._q_sp.copy())
            rec_h.append(np.r_[[sim._grip_sp[a].copy() for a in ("left", "right")]].reshape(-1))
            orig_tick()
        obs = sim.reset(seed=s, task=task, options={"preset": "nominal", "lateral_jitter_m": 0.0})
        objs0 = {e["name"]: sim.data.qpos[e["qpos_adr"]:e["qpos_adr"] + 7].copy()
                 for e in sim.registry.entries if e["movable"]}
        tgt = sim.task_vars["target"]
        sim._tick = tick
        try:
            g, cd = T.grasp_plan(sim, tgt)
            arm = "left" if sim._to_base(g)[1] > 0 else "right"
            q = sim.get_robot_state()["q"][sim.arm_slice[arm]]
            q, _ = T.move_tcp(sim, arm, g + [0, 0, 0.12], q, 1.5, {arm: 1.0}, 5, cd)
            q, _ = T.move_tcp(sim, arm, g, q, 1.0, {arm: 1.0}, 4, cd, settle=0.3)
            sim.command(gripper_u={arm: 0.0}, duration_s=1.0)
            q, _ = T.move_tcp(sim, arm, g + [0, 0, 0.15], q, 1.2, {arm: 0.0}, 4, cd)
            sim.step(25)
        finally:
            sim._tick = orig_tick
        e = sim.registry.get(tgt)
        ft_lift = float(sim.data.xipos[e["body"]][2] - sim._rest_z[e["id"]])
        # replay in R2S2R
        ref = R2S2RReference(scene=sim.cfg["scene"]["name"])
        for _ in range(150):
            ref.tick(arm_q14=rec_q[0], hand_q14=_hand_r2s2r(sim, ref, rec_h[0]))
        rm, rd = ref.model, ref.data
        for name, q7 in objs0.items():
            b = rm.body(sim.model.body(sim.registry.get(name)["body"]).name).id
            ja = rm.jnt_qposadr[rm.body_jntadr[b]]
            rd.qpos[ja:ja + 7] = q7
            rd.qvel[rm.jnt_dofadr[rm.body_jntadr[b]]:rm.jnt_dofadr[rm.body_jntadr[b]] + 6] = 0
        mujoco.mj_forward(rm, rd)
        for _ in range(15):
            ref.tick(arm_q14=rec_q[0], hand_q14=_hand_r2s2r(sim, ref, rec_h[0]))
        b = rm.body(sim.model.body(e["body"]).name).id
        z0 = float(rd.xipos[b][2])
        for qa, qh in zip(rec_q, rec_h):
            ref.tick(arm_q14=qa, hand_q14=_hand_r2s2r(sim, ref, qh))
        ref_lift = float(rd.xipos[b][2] - z0)
        rows.append({"seed": s, "target": tgt, "fast_twin_lift_m": round(ft_lift, 3),
                     "r2s2r_lift_m": round(ref_lift, 3),
                     "agree": (ft_lift >= 0.05) == (ref_lift >= 0.05)})
    agree = sum(r["agree"] for r in rows)
    return {"rows": rows, "agree": agree, "n": len(rows), "pass": agree >= 0.9 * len(rows)}


def _hand_r2s2r(sim, ref, h14):
    """Fast Twin Dex3 targets (per hand, MJCF order) -> R2S2R hand_target order
    (spec.hand_joints = GR00T group order index, middle, thumb)."""
    out = np.zeros(ref.spec.n_hand)
    names = []
    for a in ("left", "right"):
        names += sim.grippers[a].joint_names if hasattr(sim.grippers[a], "joint_names") else []
    val = dict(zip(names, h14))
    for i, hj in enumerate(ref.spec.hand_joints):
        out[i] = val.get(hj + "_joint", val.get(hj, 0.0))
    return out


# --------------------------------------------------------------------------- P5
def p5_layouts(configs=("g1_dex1.yaml", "g1_dex3.yaml")):
    """16-D (Dex1-1) and 28-D (Dex3) vectors round-trip with the real layouts."""
    from ..sim import FastTwin
    from ..util import load_yaml
    arm = ["ShoulderPitch", "ShoulderRoll", "ShoulderYaw", "Elbow", "WristRoll", "WristPitch", "WristYaw"]
    dex1 = [f"kLeft{n}" for n in arm] + [f"kRight{n}" for n in arm] + ["kLeftGripper", "kRightGripper"]
    out = {}
    rng = np.random.default_rng(0)
    for c in configs:
        s = FastTwin(c, render=False)
        names = s.native_layout()
        if "dex3" in c:
            # R2S2R 43-D state, indices 15..42: [left arm 7, left hand 7, right arm 7, right hand 7]
            root = r2s2r_root()
            spec = load_yaml(root / "configs/robots/g1_cad.yaml")
            m, _ = _r2s2r_model()
            qadr = {m.joint(j).name: m.joint(j).qposadr[0] for j in range(m.njnt)}
            hands = {side: sorted([n for n in qadr if n.startswith(f"{side}_hand_")], key=qadr.get)
                     for side in ("left", "right")}
            expected = ([f"kLeft{n}" for n in arm] + [h.replace("_joint", "") for h in hands["left"]]
                        + [f"kRight{n}" for n in arm] + [h.replace("_joint", "") for h in hands["right"]])
        else:
            expected = dex1
        ok_names = names == expected
        rt = True
        for _ in range(20):
            v = rng.uniform(-1, 1, len(names))
            q, g = s.split_native(v)
            rt &= bool(np.array_equal(s.join_native(q, g), v))
        s.reset(seed=0)
        v = s.get_native_state()
        q, g = s.split_native(v)
        rt &= bool(np.array_equal(q, s.data.qpos[s.q_adr]))
        out[c] = {"dim": len(names), "names_match": ok_names, "roundtrip_exact": rt}
    out["pass"] = all(v["names_match"] and v["roundtrip_exact"] for v in out.values() if isinstance(v, dict))
    return out
