"""Fit the fixed-base arm tracking model (spec 6.3) to Real2Sim2Real's WBC-tracked arms.

Replays joint-target streams (reaches + step responses) in R2S2R's own WBC loop
and in Fast Twin (fixed base), then grid-searches the tracking parameters
(setpoint first-order lag tau, rate limit, kp scale, gravity-compensation fraction)
that minimise the joint-trajectory RMSE. Writes configs/tracking_fit.json.

Joint space is compared (not TCP): the fixed base cannot reproduce the torso sway
of the balancing robot, which no arm-tracking parameter can absorb (see
base_mode: wbc for that)."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_twin import FastTwin                            # noqa: E402
from fast_twin.parity import checks as C                  # noqa: E402
from fast_twin.parity.r2s2r_ref import R2S2RReference     # noqa: E402
from fast_twin.util import load_config                    # noqa: E402


def step_streams(sim, n=6, amp=0.4):
    sim.reset(seed=0, options={"preset": "nominal", "layout": False})
    home = sim.get_robot_state()["q_setpoint"].copy()
    out = []
    for j in [0, 1, 3, 5, 7, 10][:n]:                     # shoulder pitch/roll, elbow, wrist pitch...
        q = home.copy()
        q[j] += amp * (1 if j % 2 == 0 else -1)
        out.append({"arm": "left" if j < 7 else "right",
                    "q": np.vstack([np.repeat(home[None], 25, 0), np.repeat(q[None], 75, 0)])})
    return out


def run_ref(streams, scene):
    res = []
    for st in streams:
        ref = R2S2RReference(scene=scene)
        for _ in range(150):
            ref.tick(arm_q14=st["q"][0])
        res.append(np.array([(ref.tick(arm_q14=q), ref.arm_q())[1] for q in st["q"]]))
    return res


def run_ft(cfg, streams):
    sim = FastTwin(cfg, render=False)
    res = []
    for st in streams:
        sim.reset(seed=0, options={"preset": "nominal", "layout": False, "lateral_jitter_m": 0.0})
        sim.command_stream(np.repeat(st["q"][:1], 50, 0))
        res.append(sim.command_stream(st["q"]))
    return res


def main():
    base = load_config("g1_dex3.yaml")
    sim = FastTwin(base, render=False)
    streams = C.reach_streams(sim, 6, 1) + step_streams(sim)
    ref = run_ref(streams, base["scene"]["name"])
    grid = {"lag_tau_s": [0.0, 0.01, 0.02, 0.04], "gravcomp": [0.0, 0.25],
            "kp_scale": [0.9, 1.0, 1.1]}
    best, rows = None, []
    for tau, gc, ks in itertools.product(*grid.values()):
        cfg = load_config("g1_dex3.yaml")
        cfg["tracking"]["lag_tau_s"] = tau
        cfg["robot"]["gravcomp"] = gc
        cfg["robot"]["arm_kp"] = [k * ks for k in cfg["robot"]["arm_kp"]]
        ft = run_ft(cfg, streams)
        rmse = float(np.sqrt(np.mean([np.mean((a - b) ** 2) for a, b in zip(ft, ref)])))
        rows.append({"lag_tau_s": tau, "gravcomp": gc, "kp_scale": ks, "joint_rmse_rad": rmse})
        print(rows[-1], flush=True)
        if best is None or rmse < best["joint_rmse_rad"]:
            best = rows[-1]
    out = {"best": best, "grid": rows, "n_streams": len(streams)}
    dst = Path(__file__).resolve().parents[1] / "configs/tracking_fit.json"
    json.dump(out, open(dst, "w"), indent=1)
    print("best:", best, "->", dst)


if __name__ == "__main__":
    main()
