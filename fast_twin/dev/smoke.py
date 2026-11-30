import sys, numpy as np, time
from PIL import Image
sys.path.insert(0, ".")
from shoe import core as C
w = C.World("dev_smoke"); t = time.time()
w.reset(C.make_spec(int(sys.argv[1]) if len(sys.argv) > 1 else 1)); print("reset", round(time.time() - t, 2), "s; t_sim", w.t)
for k in ("box", "left_shoe", "right_shoe"):
    p, R = w.obj_pose(k); print(k, "task", np.round(w.to_task(p), 3), "up", np.round(R[:, 2], 2))
print(C.verdict(w)["shoes"]["left_shoe"])
im = w.s.render(["head_left", "wrist_left", "wrist_right"], ["rgb", "depth"])
Image.fromarray(np.hstack([im[c]["rgb"] for c in ("head_left", "wrist_left", "wrist_right")])).save("dev/out/smoke.png")
w.save(); print("saved", sorted(p.name for p in w.dir.iterdir()))
