"""max reachable TCP height (grasp orientation of the held shoe) between the shoe and the box"""
import sys, numpy as np
sys.path.insert(0, ".")
from shoe import core as C, motion as M
w = C.World(sys.argv[1] if len(sys.argv) > 1 else "scripted_1"); w.load(); arm = "left"
p, R = w.fk(arm); Rt = w.R_to_task(R)
print("tcp now", np.round(w.to_task(p), 3), flush=True)
for x in (0.24, 0.30):
    row = []
    for y in (0.25, 0.15, 0.05, -0.05):
        zmax = 0
        for z in (1.0, 1.04, 1.07, 1.10, 1.13):
            q, i = M.solve(w, arm, np.array([x, y, z]), Rt, box=False, iters=120)
            if i["ok"]: zmax = z
        row.append(zmax)
    print("x", x, "y 0.25/0.15/0.05/-0.05 zmax", row, flush=True)
