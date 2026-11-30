import sys, numpy as np
from PIL import Image
sys.path.insert(0, ".")
from shoe import core as C
from fast_twin.ik import solve_ik
w = C.World("dev_ready"); w.reset(C.make_spec(1))
q = w.q_ready.copy(); print("rest q", np.round(q, 2))
cands = {"A": (0.12, 0.27, 0.92), "B": (0.08, 0.24, 1.00), "C": (0.15, 0.30, 0.86)}
rows = []
for name, (x, y, z) in cands.items():
    qq = q.copy(); ok = True
    for arm, sg in (("left", 1), ("right", -1)):
        p = w.to_world([x, sg * y, z]); R = w.R_to_world(C.frame_R([0.3, 0, -1], [0, -sg, 0]))
        best = None
        for q0 in (q[w.sl[arm]], q[w.sl[arm]] + np.array([-0.4, sg * 0.3, 0, 0.6, 0, 0, 0])):
            q7, info = solve_ik(w.s, arm, p, quat=C.quat_of(R), q0=q0, iters=300)
            if info["ok"]: best = q7; break
        if best is None:
            q7, info = solve_ik(w.s, arm, p, q0=q[w.sl[arm]], iters=300); print(name, arm, "pos-only", info["ok"]); best = q7
        qq[w.sl[arm]] = best
    for _ in range(100): w.tick(qq)
    im = w.s.render(["head_left"], ["rgb"])["head_left"]["rgb"]; rows.append(im); print(name, np.round(qq, 2))
Image.fromarray(np.hstack(rows)).save("dev/out/ready.png")
