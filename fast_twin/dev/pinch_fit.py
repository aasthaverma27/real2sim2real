"""Fit the Dex3 thumb-index pinch preset: closed (pads touching) and open poses whose
pad midpoint stays put, so the TCP is one fixed point in the wrist frame."""
import json, numpy as np, mujoco
from scipy.optimize import minimize
from fast_twin import FastTwin
s = FastTwin("g1_dex3_shoe.yaml", render=False); m = s.model
s.reset(0, task=None); d = mujoco.MjData(m); d.qpos[:] = s.data.qpos
N = ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]
out = {}
for arm in ("right",):
    sg = 1 if arm == "right" else -1                    # right: fingers +, thumb_1/2 -
    J = {n: m.joint(f"{arm}_hand_{n}_joint") for n in N}
    bT, bI = m.body(f"{arm}_hand_thumb_2_link").id, m.body(f"{arm}_hand_index_1_link").id
    gT = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bT and m.geom_contype[g]][0]
    gI = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bI and m.geom_contype[g]][0]
    wb = m.body(f"{arm}_wrist_yaw_link").id
    def setq(v):
        for k, x in v.items(): d.qpos[J[k].qposadr[0]] = x
        mujoco.mj_kinematics(m, d)
    def wrist(p): return d.xmat[wb].reshape(3, 3).T @ (p - d.xpos[wb])
    def body_local(b, p): return d.xmat[b].reshape(3, 3).T @ (p - d.xpos[b])
    def body_world(b, l): return d.xmat[b].reshape(3, 3) @ l + d.xpos[b]
    curl = dict(middle_0=sg * 1.45, middle_1=sg * 1.6)
    # closed: pads touch, contact as far out on the fingers as possible
    def vec(x): return dict(thumb_0=x[0], thumb_1=-sg * x[1], thumb_2=-sg * x[2], index_0=sg * x[3], index_1=sg * x[4], **curl)
    best = None
    for x0 in np.random.default_rng(0).uniform([-1, -0.72, 0, 0, 0], [1, 1.04, 1.74, 1.5, 1.7], (4000, 5)):
        setq(vec(x0)); fr = np.zeros(6); dist = mujoco.mj_geomDistance(m, d, gT, gI, 0.1, fr)
        if -0.003 < dist < 0.0005:
            c = 0.5 * (fr[:3] + fr[3:]); w = wrist(c)
            # tip-ness: contact near the distal ends of both links
            lT, lI = body_local(bT, fr[:3]), body_local(bI, fr[3:])
            score = np.linalg.norm(lT) + np.linalg.norm(lI) + 0.5 * np.linalg.norm(w)
            if x0[4] > 1.0: continue                     # keep the index's distal joint moderate (fingertip pinch)
            if best is None or score > best[0]: best = (score, x0, fr.copy(), w)
    sc, xc, fr, cw = best
    setq(vec(xc)); padT, padI = body_local(bT, fr[:3]), body_local(bI, fr[3:]); c_world = 0.5 * (fr[:3] + fr[3:])
    # open: maximise pad gap with the pad midpoint within 5 mm of the closed contact
    def pads(x):
        setq(vec(x)); return body_world(bT, padT), body_world(bI, padI)
    lo = np.array([-1.04, -0.72, 0.0, 0.0, 0.0]); hi = np.array([1.04, 1.04, 1.74, 1.57, 1.74])
    bo = None
    for x0 in np.random.default_rng(1).uniform(lo, hi, (6000, 5)):
        x0[0] = xc[0]                                    # same thumb rotation (pinch plane)
        pT, pI = pads(x0); mid = wrist(0.5 * (pT + pI)); gap = np.linalg.norm(pT - pI)
        fr2 = np.zeros(6); dist = mujoco.mj_geomDistance(m, d, gT, gI, 0.2, fr2)
        if np.linalg.norm(mid - cw) < 0.006 and dist > 0.0:
            if bo is None or dist > bo[0]: bo = (dist, x0.copy(), gap)
    gap, xo, _ = bo
    setq(vec(xo)); pT, pI = pads(xo)
    closing = wrist(pI) - wrist(pT); closing /= np.linalg.norm(closing)          # thumb -> index
    appr = cw / np.linalg.norm(cw); appr = appr - closing * (appr @ closing); appr /= np.linalg.norm(appr)
    out[arm] = {"joints": N, "closed": [round(float(v), 4) for v in vec(xc).values()],
                "open": [round(float(v), 4) for v in vec(xo).values()],
                "tcp": {"pos": [round(float(v), 4) for v in cw], "x": [round(float(v), 4) for v in appr], "y": [round(float(v), 4) for v in closing]},
                "max_pad_gap_mm": round(1000 * gap, 1)}
    print(arm, json.dumps(out[arm]))
r = out["right"]; flip = np.array([1, -1, -1, -1, -1, -1, -1])
mir = lambda v: [round(float(x), 4) for x in np.array(v) * flip]
out["left"] = {"joints": N, "closed": mir(r["closed"]), "open": mir(r["open"]),
               "tcp": {"pos": [r["tcp"]["pos"][0], -r["tcp"]["pos"][1], r["tcp"]["pos"][2]],
                       "x": [r["tcp"]["x"][0], -r["tcp"]["x"][1], r["tcp"]["x"][2]],
                       "y": [r["tcp"]["y"][0], -r["tcp"]["y"][1], r["tcp"]["y"][2]]},
               "max_pad_gap_mm": r["max_pad_gap_mm"]}
print("left", json.dumps(out["left"]))
json.dump(out, open("dev/out/pinch_fit.json", "w"), indent=1)
