"""Fit a Dex3 thumb vs index+middle grip ('tripod'): closed = thumb pad touching both finger pads at once (fingers flexed
equally), open = widest gap with the contact midpoint fixed. Right hand fitted, left mirrored."""
import json, numpy as np, mujoco
from fast_twin import FastTwin
s = FastTwin("g1_dex3_shoe.yaml", render=False); m = s.model
s.reset(0, task=None); d = mujoco.MjData(m); d.qpos[:] = s.data.qpos
N = ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]
arm = "right"
J = {n: m.joint(f"{arm}_hand_{n}_joint") for n in N}
def g_of(link): return [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(f"{arm}_hand_{link}_link").id and m.geom_contype[g]][0]
gT, gI, gM = g_of("thumb_2"), g_of("index_1"), g_of("middle_1")
wb = m.body(f"{arm}_wrist_yaw_link").id
def vec(x): return dict(thumb_0=x[0], thumb_1=-x[1], thumb_2=-x[2], index_0=x[3], index_1=x[4], middle_0=x[3], middle_1=x[4])
def setq(v):
    for k, x in v.items(): d.qpos[J[k].qposadr[0]] = x
    mujoco.mj_kinematics(m, d)
def dist(a, b):
    fr = np.zeros(6); return mujoco.mj_geomDistance(m, d, a, b, 0.2, fr), fr
def wrist(p): return d.xmat[wb].reshape(3, 3).T @ (p - d.xpos[wb])
rng = np.random.default_rng(0); best = None
for x0 in rng.uniform([-0.6, -0.72, 0, 0, 0], [0.6, 1.04, 1.74, 1.57, 1.74], (20000, 5)):
    setq(vec(x0)); dI, fI = dist(gT, gI); dM, fM = dist(gT, gM)
    if -0.004 < dI < 0.006 and -0.004 < dM < 0.006:
        cI, cM = 0.5 * (fI[:3] + fI[3:]), 0.5 * (fM[:3] + fM[3:])
        sc = np.linalg.norm(wrist(0.5 * (cI + cM))) - 2 * abs(x0[4] - 0.4)
        if best is None or sc > best[0]: best = (sc, x0.copy(), wrist(0.5 * (cI + cM)), cI, cM)
sc, xc, cw, cI, cM = best
print("closed", np.round(xc, 3), "tcp(wrist)", np.round(cw, 4), "finger contact spread mm", round(1000 * np.linalg.norm(cI - cM), 1))
bo = None
for x0 in rng.uniform([-0.6, -0.72, 0, 0, 0], [0.6, 1.04, 1.74, 1.57, 1.74], (20000, 5)):
    x0[0] = xc[0]
    setq(vec(x0)); dI, fI = dist(gT, gI); dM, fM = dist(gT, gM)
    if min(dI, dM) <= 0: continue
    mid = wrist(0.25 * (fI[:3] + fI[3:] + fM[:3] + fM[3:]))
    if np.linalg.norm(mid - cw) < 0.008 and (bo is None or min(dI, dM) > bo[0]): bo = (min(dI, dM), x0.copy(), fI.copy(), fM.copy())
gap, xo, fI, fM = bo
setq(vec(xo))
pT = wrist(0.5 * (fI[:3] + fM[:3])); pF = wrist(0.5 * (fI[3:] + fM[3:]))
closing = (pF - pT) / np.linalg.norm(pF - pT)
appr = cw / np.linalg.norm(cw); appr = appr - closing * (appr @ closing); appr /= np.linalg.norm(appr)
print("open", np.round(xo, 3), "gap mm", round(gap * 1000, 1), "closing", np.round(closing, 3), "approach", np.round(appr, 3))
json.dump({"closed": [float(v) for v in vec(xc).values()], "open": [float(v) for v in vec(xo).values()], "tcp": list(map(float, cw)),
           "x": list(map(float, appr)), "y": list(map(float, closing)), "gap": gap}, open("dev/out/tripod_fit.json", "w"))
