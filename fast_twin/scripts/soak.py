"""Pool soak test (acceptance 5): N instances for M minutes of mixed load;
reports RSS growth per instance, crashes, and reset determinism over time.

    python scripts/soak.py --n 8 --minutes 60
Pass: RSS growth <= 5 % (after a warm-up minute), no crashes, deterministic resets."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_twin.pool import FastTwinPool      # noqa: E402

TASKS = ["T1_fruit_to_basket", "T2_fruit_to_plate", "T3_two_fruits_ordered", "T5_handover",
         "T6_fruit_to_basket_distractors", "T7_simple_pick_place"]


def rss(pid):
    try:
        return int(open(f"/proc/{pid}/status").read().split("VmRSS:")[1].split()[0]) / 1024
    except Exception:
        return float("nan")


def fingerprint(obs):
    h = hashlib.md5()
    for name in sorted(obs["objects"]):
        h.update(np.asarray(obs["objects"][name]["pos"]).tobytes())
    h.update(np.asarray(obs["state"]["q"]).tobytes())
    return h.hexdigest()


def evaluate(samples, n, minutes, episodes, errors, nondet):
    """Growth is measured from a warm-up baseline (bounded caches - layouts, GL
    buffers, allocator arenas - fill in the first minutes): max(2 min, 10 % of the
    run). A leak also shows as a positive slope over the second half of the run."""
    t = np.array([s["t_min"] for s in samples])
    R = np.array([s["rss_mib"] for s in samples])
    b = int(np.searchsorted(t, max(2.0, 0.1 * minutes)))
    b = min(b, len(t) - 1)
    growth = (R[-1] - R[b]) / R[b] * 100
    half = t >= t[-1] / 2
    slope = [float(np.polyfit(t[half], R[half, i], 1)[0]) if half.sum() > 1 else 0.0 for i in range(R.shape[1])]
    return {"n": n, "minutes": minutes, "episodes": episodes, "errors": errors,
            "nondeterministic_resets": nondet, "baseline_t_min": float(t[b]),
            "rss_growth_pct_max": float(np.nanmax(growth)), "rss_growth_pct_mean": float(np.nanmean(growth)),
            "rss_slope_mib_per_min_max_2nd_half": float(np.max(slope)),
            "alive_at_end": samples[-1]["alive"], "samples": samples,
            "pass": bool(np.nanmax(growth) <= 5 and errors == 0 and nondet == 0
                         and samples[-1]["alive"] == n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--config", default="g1_dex1.yaml")
    ap.add_argument("--out", default="docs/soak_report.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    pool = FastTwinPool(n=a.n, config=a.config, timeout_s=600)
    ref = [fingerprint(o) for o in pool.reset([7] * a.n, task="T1_fruit_to_basket")]
    assert len(set(ref)) == 1, "instances disagree on the same seed"
    q_home = np.array(pool[0].info()["q_home"])
    t0, last, samples, episodes, errors, nondet = time.time(), 0, [], 0, 0, 0
    cams = ["head_left", "head_right", "wrist_left", "wrist_right"]
    while time.time() - t0 < a.minutes * 60:
        try:
            task = TASKS[int(rng.integers(len(TASKS)))]
            preset = ["nominal", "train", "r2s2r_matched"][int(rng.integers(3))]
            pool.reset([int(s) for s in rng.integers(0, 10 ** 6, a.n)], task=task, options={"preset": preset})
            for _ in range(3):
                q = q_home + rng.normal(0, 0.15, size=(a.n, 14))
                pool.command([{"arm_q": qi, "duration_s": 1.0, "gripper_u": float(rng.uniform())} for qi in q])
            pool.render(cams, ["rgb", "depth", "seg"])
            blobs = pool.get_state()
            pool.set_state(blobs)
            episodes += a.n
        except Exception as e:                     # count and continue
            errors += 1
            print("ERROR", repr(e)[:200], flush=True)
        if time.time() - last >= 60:
            last = time.time()
            fp = [fingerprint(o) for o in pool.reset([7] * a.n, task="T1_fruit_to_basket")]
            nondet += sum(f != ref[0] for f in fp)
            r = [rss(p.pid) for p in pool.procs]
            alive = sum(p.poll() is None for p in pool.procs)
            samples.append({"t_min": round((time.time() - t0) / 60, 1), "rss_mib": r, "alive": alive})
            print(f"t={samples[-1]['t_min']:5.1f} min episodes={episodes} rss mean={np.nanmean(r):.0f} "
                  f"max={np.nanmax(r):.0f} MiB alive={alive}/{a.n} errors={errors} nondet={nondet}", flush=True)
    pool.close()
    rep = evaluate(samples, a.n, a.minutes, episodes, errors, nondet)
    Path(a.out).parent.mkdir(exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "samples"}))


if __name__ == "__main__":
    main()
