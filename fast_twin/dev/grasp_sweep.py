import sys, json
sys.path.insert(0, ".")
from shoe import tools as T, core as C
for seed in [int(x) for x in sys.argv[1:]]:
    for arm, obj in (("left", "shoe_1"), ("right", "shoe_2")):
        sess = f"gs_{seed}_{arm}"
        T.call(sess, [{"tool": "reset", "seed": seed}, {"tool": "look"}])
        out = T.call(sess, [{"tool": "grasp", "object": obj, "arm": arm}])[0]
        w = C.World(sess, render=False); w.load()
        p, R = w.obj_pose("left_shoe" if arm == "left" else "right_shoe"); toe = "away" if w.R_to_task(R)[0, 0] > 0 else "toward"
        print(seed, arm, "toe", toe, out.get("ok"), out.get("error", ""), "tilt", out.get("approach_tilt_deg", out.get("tilt")), "err", out.get("tcp_err_mm"), "z", round(w.to_task(p)[2], 3))
