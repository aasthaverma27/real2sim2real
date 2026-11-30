"""grasp + place the toe-away shoe with its own arm, then score that shoe: python dev/one_shoe.py SEED..."""
import sys, json
sys.path.insert(0, ".")
from shoe import tools as T, core as C
for seed in [int(x) for x in sys.argv[1:]]:
    spec = C.make_spec(seed)
    arm = "left" if spec["shoe_on_left_side"]["yaw_deg"] < 90 else "right"
    obj = "shoe_1" if arm == "left" else "shoe_2"
    sess = f"one_{seed}"
    outs = T.call(sess, [{"tool": "reset", "seed": seed}, {"tool": "look"}, {"tool": "grasp", "object": obj, "arm": arm},
                         {"tool": "place", "arm": arm}, {"tool": "ready", "arm": arm}])
    print("   place:", json.dumps({k: v_ for k, v_ in outs[3].items() if k not in ("trace",)})[:700] if len(outs) > 3 else "")
    w = C.World(sess, render=False); w.load(); v = C.verdict(w)
    reg = "left_shoe" if arm == "left" else "right_shoe"
    last = outs[-1]
    print(seed, arm, "calls ok" if last.get("ok") else f"FAIL at {len(outs)}: {last.get('error')}", "| shoe:", json.dumps(v["shoes"][reg]), "| box moved mm", v["box_moved_mm"], "tilt", v["box_tilt_deg"],
          "| robot s", round(sum(o.get("robot_s", 0) for o in outs), 1))
