"""Reference damped-least-squares IK built only on the public fk()/jacobian() API.

    q7 = solve_ik(sim, "left", pos, axis=("x", [0, 0, -1]))      # 5-DoF: position + approach axis
    q7 = solve_ik(sim, "left", pos, quat=q_wxyz)                 # full 6-DoF
"""
from __future__ import annotations

import numpy as np


def _rot_err(R, R_des):
    # orientation error (world frame), small-angle: 0.5 * sum(r_i x r_des_i)
    return 0.5 * sum(np.cross(R[:, i], R_des[:, i]) for i in range(3))


def solve_ik(sim, arm, pos, quat=None, axis=None, q0=None, frame=None, iters=200,
             damping=0.05, tol_pos=1e-3, tol_rot=1e-2, step=1.0, rot_weight=0.3):
    """Returns (q7, info). axis=(local_axis in 'x'|'y'|'z', world_dir) constrains one
    axis of the frame (yaw about it free); quat constrains the full orientation."""
    import mujoco
    frame = frame or f"tcp_{arm}"
    sl = sim.arm_slice[arm]
    lo, hi = sim.q_lo[sl], sim.q_hi[sl]
    q = np.array(q0 if q0 is not None else sim.get_robot_state()["q"][sl], float)
    R_des = None
    if quat is not None:
        R_des = np.zeros(9)
        mujoco.mju_quat2Mat(R_des, np.asarray(quat, float))
        R_des = R_des.reshape(3, 3)
    ax_i = None
    if axis is not None:
        ax_i = "xyz".index(axis[0])
        ax_des = np.asarray(axis[1], float) / np.linalg.norm(axis[1])
    info = {}
    for it in range(iters):
        f = sim.fk(q, frame, arm=arm)
        e_p = np.asarray(pos) - f["pos"]
        R = f["mat"]
        if R_des is not None:
            e_r = _rot_err(R, R_des)
        elif ax_i is not None:
            e_r = np.cross(R[:, ax_i], ax_des)
        else:
            e_r = np.zeros(3)
        info = {"pos_err": float(np.linalg.norm(e_p)), "rot_err": float(np.linalg.norm(e_r)), "iters": it}
        if info["pos_err"] < tol_pos and info["rot_err"] < tol_rot:
            info["ok"] = True
            return q, info
        J = sim.jacobian(q, frame, arm=arm)
        if R_des is None and ax_i is None:
            J, e = J[:3], e_p
        else:
            J = np.vstack([J[:3], rot_weight * J[3:]])
            e = np.r_[e_p, rot_weight * e_r]
        JJt = J @ J.T + damping ** 2 * np.eye(J.shape[0])
        dq = J.T @ np.linalg.solve(JJt, e)
        # null-space pull towards mid-range keeps away from limits
        mid = 0.5 * (lo + hi)
        N = np.eye(7) - np.linalg.pinv(J) @ J
        dq += 0.02 * N @ (mid - q)
        q = np.clip(q + step * dq, lo, hi)
    info["ok"] = False
    return q, info
