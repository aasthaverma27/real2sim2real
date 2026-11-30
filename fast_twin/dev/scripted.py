"""scripted episode through the tool interface: python dev/scripted.py SEED [first_arm]"""
import sys, json, time
sys.path.insert(0, ".")
from shoe import tools as T
seed = int(sys.argv[1]); first = sys.argv[2] if len(sys.argv) > 2 else "left"
sess = f"scripted_{seed}"
second = "right" if first == "left" else "left"
shoe = {"left": "shoe_1", "right": "shoe_2"}
plan = [{"tool": "reset", "seed": seed}, {"tool": "look"},
        {"tool": "grasp", "object": shoe[first], "arm": first}, {"tool": "place", "arm": first}, {"tool": "ready", "arm": first}, {"tool": "look"},
        {"tool": "grasp", "object": shoe[second], "arm": second}, {"tool": "place", "arm": second}, {"tool": "ready", "arm": second},
        {"tool": "look"}, {"tool": "done"}]
t0 = time.time()
for c in plan:
    out = T.call(sess, [c])[0]
    brief = {k: v for k, v in out.items() if k not in ("objects", "images", "trace", "arms", "verdict_from_the_simulator")}
    print(c["tool"], c.get("arm", ""), json.dumps(brief)[:400])
    if c["tool"] == "done":
        v = out["verdict_from_the_simulator"]; print("VERDICT", v["success"], json.dumps(v)[:900])
    if c["tool"] == "look" and "objects" in out: print("   objects", json.dumps(out["objects"])[:600])
    if out.get("ok") is False:
        print("   TRACE", out.get("trace")); break
print("wall", round(time.time() - t0, 1))
