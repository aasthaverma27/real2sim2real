"""Reach map of the pinch TCP over the table for the orientations the shoe skills need (left arm; right mirrors)."""
import numpy as np, mujoco
from fast_twin import FastTwin
from fast_twin.ik import solve_ik
s = FastTwin("g1_dex3_shoe.yaml", render=False); s.reset(0, task=None, options={"lateral_jitter_m": 0.0})
m, d = s.model, s.data
Rb = d.xmat[s.root_body].reshape(3, 3); pb = d.xpos[s.root_body].copy()
yaw = np.arctan2(Rb[1, 0], Rb[0, 0]); F = np.array([np.cos(yaw), np.sin(yaw), 0]); L = np.array([-np.sin(yaw), np.cos(yaw), 0]); Z = np.array([0, 0, 1.0])
TZ = 0.755
def quat(x, y):
    R = np.stack([x, y, np.cross(x, y)], 1); q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel()); return q
fams = {"down_close_lat": (-Z, L), "down_close_fwd": (-Z, F), "horiz_out_close_z": (L, Z), "horiz_in_close_z": (-L, Z), "horiz_fwd_close_z": (F, Z)}
arm = "left"; q_home = s.get_robot_state()["q"][s.arm_slice[arm]]
seeds = [q_home, q_home + np.array([-0.8, 0.3, 0, 0.6, 0, 0, 0]), q_home + np.array([-0.5, 0.0, 0.5, 1.0, 1.0, 0, 0]), q_home + np.array([-0.5, 0.2, -0.5, 1.0, -1.0, 0, 0])]
fw = np.arange(0.15, 0.56, 0.05); lf = np.arange(-0.30, 0.46, 0.05)
for h in (0.06, 0.14):
    for name, (x, y) in fams.items():
        grid = np.zeros((len(fw), len(lf)), int)
        for i, f in enumerate(fw):
            for j, l in enumerate(lf):
                p = pb + f * F + l * L; p[2] = TZ + h
                ok = False
                for sgn in (1, -1):
                    for q0 in seeds:
                        q, info = solve_ik(s, arm, p, quat=quat(x, sgn * y), q0=q0, iters=150)
                        if info["ok"] and not [c for c in s.check_collision(q, arm=arm, margin=0.0) if "table" not in str(c)]:
                            ok = True; break
                    if ok: break
                grid[i, j] = ok
        print(f"h={h} {name}: rows fwd {fw[0]:.2f}..{fw[-1]:.2f}, cols left {lf[0]:.2f}..{lf[-1]:.2f}")
        for i, f in enumerate(fw): print(f"  {f:.2f} " + "".join("#" if v else "." for v in grid[i]))
