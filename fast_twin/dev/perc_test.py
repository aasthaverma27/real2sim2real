import sys, time, numpy as np
sys.path.insert(0, ".")
from shoe import core as C, perception as PC
from fast_twin.ik import solve_ik
def ready_q(w):
    q = w.q_ready.copy()
    for arm, sg in (("left", 1), ("right", -1)):
        q7, info = solve_ik(w.s, arm, w.to_world([0.12, sg * 0.27, 0.92]), q0=q[w.sl[arm]], iters=300); q[w.sl[arm]] = q7
    return q
for seed in [int(x) for x in sys.argv[1:]] or [1, 2, 3]:
    w = C.World("dev_perc"); w.reset(C.make_spec(seed)); q = ready_q(w)
    for _ in range(80): w.tick(q)
    t = time.time(); sc = PC.Scene(w); est = sc.look(); dt = time.time() - t
    print(f"seed {seed}: look {dt:.2f}s, {est['n_points']} pts")
    pb, Rb = w.obj_pose("box"); tb = w.to_task(pb); yb = np.degrees(np.arctan2(*(w.R_to_task(Rb)[:, 0][[1, 0]])))
    if est["box"]:
        e = est["box"]; ye = np.degrees(np.arctan2(e["R"][1, 0], e["R"][0, 0]))
        print(f"  box err {1000*np.linalg.norm(e['pos'][:2]-tb[:2]):.1f} mm, yaw err {((ye-yb+90)%180)-90:.1f} deg, fit {e['fit']:.2f}")
    else: print("  box NOT found")
    for reg in ("left_shoe", "right_shoe"):
        p, R = w.obj_pose(reg); pt = w.to_task(p); Rt = w.R_to_task(R)
        if not est["shoes"]: print("  no shoes"); break
        e = min(est["shoes"], key=lambda s: np.linalg.norm(s["pos"][:2] - pt[:2]))
        ang = np.degrees(np.arccos(np.clip((np.trace(e["R"].T @ Rt) - 1) / 2, -1, 1)))
        print(f"  {reg}: err {1000*np.linalg.norm(e['pos']-pt):.1f} mm, rot err {ang:.1f} deg, state {e['state']}, model {e['model']}, fit {e['fit']:.2f}")
    print("  n shoes detected", len(est["shoes"]))
