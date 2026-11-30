import numpy as np, mujoco
from fast_twin import FastTwin
from fast_twin.ik import solve_ik
s = FastTwin("g1_dex3_shoe.yaml", render=False); s.reset(0, task=None, options={"lateral_jitter_m": 0.0})
d = s.data; Rb = d.xmat[s.root_body].reshape(3, 3); pb = d.xpos[s.root_body].copy()
yaw = np.arctan2(Rb[1, 0], Rb[0, 0]); F = np.array([np.cos(yaw), np.sin(yaw), 0]); L = np.array([-np.sin(yaw), np.cos(yaw), 0]); Z = np.array([0, 0, 1.0])
def W(x, y, z): p = pb + x * F + y * L; p[2] = z; return p
def quat(x, y):
    R = np.stack([x, y, np.cross(x, y)], 1); q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel()); return q
q_home = s.get_robot_state()["q"][:7]
seeds = [q_home + np.array(o) for o in ([0]*7, [-0.8, 0.3, 0, 0.6, 0, 0, 0], [-0.5, 0, 0.5, 1.0, 1.0, 0, 0], [-0.5, 0.2, -0.5, 1.0, -1.0, 0, 0], [-1.0, 0.0, 0.0, 0.3, 0.0, -0.5, 0], [-0.6, -0.3, 0.3, 0.5, 1.5, 0.0, 0.5])]
def ok(p, x, y):
    for sg in (1, -1):
        for q0 in seeds:
            q, info = solve_ik(s, "left", p, quat=quat(x, sg * y), q0=q0, iters=200)
            if info["ok"]: return True
    return False
print("TABLE grasp: inner wall of the left-side shoe, closing lateral, approach pitched forward by b")
for x in (0.24, 0.28, 0.32, 0.36):
    row = []
    for b in range(0, 80, 15):
        a = np.radians(b); appr = -np.cos(a) * Z + np.sin(a) * F
        row.append("#" if ok(W(x, 0.176, 0.83), appr, L) else ".")
    print(f"  x={x:.2f} b=0..75: {''.join(row)}")
print("BOX place: lying shoe top wall, closing vertical, approach -y rotated toward +x by a, and tilted down by c")
for x in (0.24, 0.28, 0.32, 0.36):
    for c in (0, 30):
        row = []
        for b in range(0, 80, 15):
            a = np.radians(b); h = -np.cos(a) * L + np.sin(a) * F; cc = np.radians(c); appr = np.cos(cc) * h - np.sin(cc) * Z
            cl = np.cross(appr, np.cross(Z, appr)); cl /= np.linalg.norm(cl)
            row.append("#" if ok(W(x, -0.04, 0.84), appr, cl) else ".")
        print(f"  x={x:.2f} tilt{c}: a=0..75: {''.join(row)}")
