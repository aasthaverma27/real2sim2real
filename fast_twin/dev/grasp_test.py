"""DEV ONLY (privileged poses): pinch a shoe's collar wall from above with the left hand, lift, report slip/pitch.
python dev/grasp_test.py [wall_x=-0.056] [lift=0.10]"""
import sys, numpy as np, mujoco
from fast_twin import FastTwin
from fast_twin.ik import solve_ik
WX = float(sys.argv[1]) if len(sys.argv) > 1 else -0.056; LIFT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10
s = FastTwin("g1_dex3_shoe.yaml", render=False)
s.reset(0, task=None, options={"lateral_jitter_m": 0.0})
d = s.data; Rb = d.xmat[s.root_body].reshape(3, 3); pb = d.xpos[s.root_body].copy()
yaw = np.arctan2(Rb[1, 0], Rb[0, 0]); F = np.array([np.cos(yaw), np.sin(yaw), 0]); L = np.array([-np.sin(yaw), np.cos(yaw), 0]); Z = np.array([0, 0, 1.0])
TZ = 0.755
def qwxyz(R): q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel()); return q
def place(name, f, l, ang):
    p = pb + f * F + l * L; p[2] = TZ + 0.002
    R = np.stack([np.cos(ang) * F + np.sin(ang) * L, -np.sin(ang) * F + np.cos(ang) * L, Z], 1)
    return list(p) + list(qwxyz(R))
poses = {"left_shoe": place("left_shoe", 0.26, 0.17, 0.0), "right_shoe": place("right_shoe", 0.26, -0.40, 0.0), "box": place("box", 0.30, -0.10, 0)}
poses["box"][0] += 2.0                                   # out of the way for this test
s.reset(0, task=None, options={"lateral_jitter_m": 0.0, "object_poses": poses})
e = s.registry.get("left_shoe"); b = e["body"]
def shoe_frame():
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
p0, R0 = shoe_frame(); print("shoe settled at", np.round(p0, 3), "z-axis", np.round(R0[:, 2], 3))
# pinch the shoe's RIGHT-side collar wall (y<0 in shoe frame, facing -L) from above; closing axis along shoe y
wall = p0 + R0 @ np.array([WX, -0.034, 0.072])
arm = "left"
def R_tcp(approach, closing): return np.stack([approach, closing, np.cross(approach, closing)], 1)
best = None
for sgn in (1, -1):
    Rt = R_tcp(-Z, sgn * R0[:, 1])
    for q0 in [s.get_robot_state()["q"][:7] + np.array(o) for o in ([0, 0, 0, 0, 0, 0, 0], [-0.6, 0.2, 0, 0.8, 0, 0, 0], [-0.5, 0.0, 0.5, 1.0, 1.0, 0, 0])]:
        q, info = solve_ik(s, arm, wall + 0.06 * Z, quat=qwxyz(Rt), q0=q0, iters=300)
        q2, info2 = solve_ik(s, arm, wall, quat=qwxyz(Rt), q0=q, iters=300)
        if info["ok"] and info2["ok"]:
            best = (sgn, q, q2, Rt); break
    if best: break
if not best: print("NO IK"); sys.exit()
sgn, qa, qg, Rt = best; print("closing sign", sgn)
r = s.command({arm: qa}, gripper_u={arm: 1.0}, duration_s=2.5, profile="minjerk"); print("pre", r["reached"], r["aborted_reason"])
r = s.command({arm: qg}, gripper_u={arm: 1.0}, duration_s=1.5, profile="minjerk", abort_on_collision=False); print("down", r["reached"], r["final_error"], r["aborted_reason"])
tcp = s.fk(frame=f"tcp_{arm}")["pos"]; print("tcp err to wall mm", np.round(1000 * (tcp - wall), 1))
r = s.command(None, gripper_u={arm: 0.0}, duration_s=1.0); print("close", r["grasp"])
qs = s.get_robot_state()["grippers"][arm]; print("gripper", {k: qs[k] for k in ("u", "grasping", "object")}, "forces", np.round(qs.get("finger_forces", []), 2))
q_lift, inf = solve_ik(s, arm, wall + LIFT * Z, quat=qwxyz(Rt), q0=qg, iters=300)
r = s.command({arm: q_lift}, gripper_u={arm: 0.0}, duration_s=2.0, profile="minjerk", abort_on_collision=False)
s.step(50)
p1, R1 = shoe_frame()
pitch = np.degrees(np.arcsin(np.clip(R1[2, 0], -1, 1))); roll = np.degrees(np.arctan2(R1[2, 1], R1[2, 2]))
print(f"after lift: shoe dz {1000*(p1[2]-p0[2]):.0f} mm, pitch(toe down -) {-pitch:.1f} deg, roll {roll:.1f} deg, held {s.is_grasping(arm)}")
