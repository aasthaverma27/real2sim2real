"""DEV: privileged printout of a session's object poses"""
import sys, json, numpy as np
sys.path.insert(0, ".")
from shoe import core as C, tools as T
w = C.World(sys.argv[1], render=False); w.load()
pb, Rb = w.obj_pose("box")
for k in ("box", "left_shoe", "right_shoe"):
    p, R = w.obj_pose(k); Rt = w.R_to_task(R)
    print(k, "pos", np.round(w.to_task(p), 3), "x", np.round(Rt[:, 0], 2), "z", np.round(Rt[:, 2], 2))
for a in C.ARMS:
    p, R = w.fk(a); print(a, "tcp", np.round(w.to_task(p), 3), "appr", np.round(w.R_to_task(R)[:, 0], 2), "holding", w.holding(a), w.finger_state(a), w.s.is_grasping(a))
print("held belief", json.dumps(w.belief["held"]))
