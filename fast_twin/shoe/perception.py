"""Camera-only perception for the G1 shoe-packing scene. NO simulator object state is read here.

Inputs: RGB-D images of the head stereo pair and the two wrist cameras (rendered from the scene: these are the
"cameras"), the robot's joint angles (camera poses and masking the robot's own body out of the images with its
kinematic model), the fixed table calibration, and the product models (shoe and box shapes, as from a catalogue).
Output: pose estimates of the box and the shoes (task frame) by registering the product models to the depth points.
Ported from the AR5 version (~/work/ar5_agent/perception.py).
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import core as C
from .core import Rx, Rz

CAMS = ("head_left", "head_right", "wrist_left", "wrist_right")
TABLE = dict(z=C.TABLE_Z, x=(0.13 - C.CLOSER, 0.72 - C.CLOSER), y=(-0.42, 0.42))       # task frame (calibration of the static table)


def backproject(im, stride=2, near=0.05):
    dep = im["depth"][::stride, ::stride]
    K = im["K"]
    h, w = dep.shape
    u, v = np.meshgrid(np.arange(w) * stride + 0.5 * stride, np.arange(h) * stride + 0.5 * stride)
    ok = (dep > near) & (dep < 2.0)
    z = dep[ok]
    X = np.stack([(u[ok] - K[0, 2]) / K[0, 0] * z, (v[ok] - K[1, 2]) / K[1, 1] * z, z], 1)   # OpenCV camera frame
    T = im["T_world_cam"]
    return X @ T[:3, :3].T + T[:3, 3]


def robot_mask(w, P_world, margin=0.035):
    """True for points on the robot: inside a padded box around any robot collision geom at the measured joints"""
    m, s = w.m, w.s
    d = s._kd
    d.qpos[:] = w.d.qpos
    mujoco.mj_kinematics(m, d)
    on = np.zeros(len(P_world), bool)
    for g in np.where(np.isin(s.geom_class, [2, 3, 4]))[0]:
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_group[g] not in (0, 1, 2):
            continue
        c, hs = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        L = (P_world - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3) - c
        on |= np.all(np.abs(L) < hs + margin, 1)
    return on


def surface_samples(w, body, spacing=0.004, seed=0):
    """points on the outer surface of a product model (its collision pieces at rest pose), object frame"""
    m = w.m
    rng = np.random.default_rng(seed)
    b = m.body(body).id
    sub = {b}
    for _ in range(4):
        sub |= {c for c in range(m.nbody) if m.body_parentid[c] in sub}
    d0 = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d0)
    pb, Rb = d0.xpos[b], d0.xmat[b].reshape(3, 3)
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in sub or not m.geom_contype[g] or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mi = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
        F = m.mesh_face[m.mesh_faceadr[mi]:m.mesh_faceadr[mi] + m.mesh_facenum[mi]]
        A, B, Cc = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(B - A, Cc - A), axis=1)
        n = max(int(area.sum() / spacing ** 2), 8)
        f = rng.choice(len(F), n, p=area / area.sum())
        r1, r2 = rng.random(n), rng.random(n)
        sq = np.sqrt(r1)
        P = (1 - sq)[:, None] * A[f] + (sq * (1 - r2))[:, None] * B[f] + (sq * r2)[:, None] * Cc[f]
        Pw = P @ d0.geom_xmat[g].reshape(3, 3).T + d0.geom_xpos[g]
        out.append((Pw - pb) @ Rb)
    return np.concatenate(out)


def kabsch(A, B, planar=False):
    ca, cb = A.mean(0), B.mean(0)
    Hm = (A - ca).T @ (B - cb)
    if planar:
        th = np.arctan2(Hm[0, 1] - Hm[1, 0], Hm[0, 0] + Hm[1, 1])
        R = Rz(th)
        t = cb - R @ ca
        t[2] = 0.0
        return R, t
    U, S, Vt = np.linalg.svd(Hm)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


_TREES = {}


def _tree(model):
    k = id(model)
    if k not in _TREES:
        _TREES[k] = cKDTree(model)
    return _TREES[k]


def obb_area(Q):
    c = Q[:, :2].mean(0)
    ev, V = np.linalg.eigh(np.cov((Q[:, :2] - c).T))
    L = (Q[:, :2] - c) @ V
    return float(np.ptp(np.quantile(L[:, 0], [0.01, 0.99])) * np.ptp(np.quantile(L[:, 1], [0.01, 0.99])))


def icp(obs, model, R0, t0, iters=25, planar=True, trim=0.85, free_iters=0):
    """register the model (object frame) to observed points (task frame): returns (R, t, rms residual, inlier fraction)"""
    R, t = R0.copy(), np.asarray(t0, float).copy()
    tree = _tree(model)
    if len(obs) > 1500:
        obs = obs[np.random.default_rng(0).choice(len(obs), 1500, replace=False)]
    for it in range(iters + free_iters):
        L = (obs - t) @ R
        dist, idx = tree.query(L)
        keep = dist <= np.quantile(dist, trim)
        dR, dt = kabsch(model[idx[keep]] @ R.T + t, obs[keep], planar=(planar and it < iters))
        R = dR @ R
        t = dR @ t + dt
    L = (obs - t) @ R
    dist, _ = tree.query(L)
    keep = dist <= np.quantile(dist, trim)
    return R, t, float(np.sqrt(np.mean(dist[keep] ** 2))), float(np.mean(dist < 0.006))


class Scene:
    """estimates from one look"""

    def __init__(self, w):
        self.w = w
        reg = w.s.registry
        self.models = {k: surface_samples(w, w.m.body(reg.get(r)["body"]).name)
                       for k, r in (("shoe_L", "left_shoe"), ("shoe_R", "right_shoe"), ("box", "box"))}
        P = self.models["shoe_L"]
        self.shoe_dims = (float(np.ptp(P[:, 0])), float(np.ptp(P[:, 1])), float(P[:, 2].max()))
        B = self.models["box"]
        self.box_dims = (float(np.ptp(B[:, 0])), float(np.ptp(B[:, 1])), float(B[:, 2].max()))

    def points(self, cams=CAMS, stride=2):
        w = self.w
        ims = w.s.render(list(cams), ["rgb", "depth"])
        self.images = ims
        Pw = np.concatenate([backproject(ims[c], stride, near=0.32 if c.startswith("wrist") else 0.05) for c in cams])
        Pw = Pw[~robot_mask(w, Pw)]
        P = (Pw - w.pf) @ w.Rf                                         # task frame
        ok = ((P[:, 0] > TABLE["x"][0]) & (P[:, 0] < TABLE["x"][1]) & (P[:, 1] > TABLE["y"][0]) & (P[:, 1] < TABLE["y"][1])
              & (P[:, 2] > TABLE["z"] - 0.01) & (P[:, 2] < TABLE["z"] + 0.40))
        P = P[ok]
        self.raw = P
        return P[P[:, 2] > TABLE["z"] + 0.006]

    def clusters(self, P, cell=0.01, min_pts=60):
        if len(P) < min_pts:
            return []
        ix = np.floor((P[:, 0] - TABLE["x"][0]) / cell).astype(int)
        iy = np.floor((P[:, 1] - TABLE["y"][0]) / cell).astype(int)
        G = np.zeros((ix.max() + 2, iy.max() + 2), bool)
        G[ix, iy] = True
        G = ndimage.binary_closing(G, iterations=1)
        lab, n = ndimage.label(G, structure=np.ones((3, 3)))
        pl = lab[ix, iy]
        return [P[pl == k] for k in range(1, n + 1) if (pl == k).sum() >= min_pts]

    def fit_box(self, Q, allQ=None):
        xy = Q[:, :2]
        best = None
        for th in np.radians(np.arange(0, 180, 1.0)):
            c, s_ = np.cos(th), np.sin(th)
            u = xy @ np.array([c, s_])
            v = xy @ np.array([-s_, c])
            lo_u, hi_u = np.quantile(u, [0.002, 0.998])
            lo_v, hi_v = np.quantile(v, [0.002, 0.998])
            ar = (hi_u - lo_u) * (hi_v - lo_v)
            if best is None or ar < best[0]:
                best = (ar, th, (lo_u + hi_u) / 2, (lo_v + hi_v) / 2, hi_u - lo_u, hi_v - lo_v)
        _, th, cu, cv, lu, lv = best
        hl, hw = self.box_dims[0] / 2, self.box_dims[1] / 2
        cand = None
        for yaw, (c0u, c0v) in ((th, (cu, cv)), (th + np.pi / 2, (cv, -cu))):
            ex, ey = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
            u, v = xy @ ex, xy @ ey
            tot = 0
            ctr = []
            for vals, half, c0 in ((u, hl, c0u), (v, hw, c0v)):
                offs = c0 + np.arange(-0.08, 0.0801, 0.002)
                sc = [np.sum(np.abs(np.abs(vals - o) - (half - 0.0015)) < 0.004) for o in offs]
                k = int(np.argmax(sc))
                tot += sc[k]
                ctr.append(offs[k])
            if cand is None or tot > cand[0]:
                cand = (tot, yaw, ctr[0] * ex + ctr[1] * ey)
        _, yaw, ctr = cand
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2                        # box +x: the half-turn pointing away from the robot
        R = Rz(yaw)
        t = np.array([ctr[0], ctr[1], TABLE["z"]])
        if allQ is not None:
            L = (allQ - t) @ R
            Q = allQ[(np.abs(L[:, 0]) < hl + 0.012) & (np.abs(L[:, 1]) < hw + 0.012)]
        res, frac = 1.0, 0.0
        for _ in range(2):
            L = (Q - t) @ R
            wall = (np.abs(L[:, 0]) > hl - 0.02) | (np.abs(L[:, 1]) > hw - 0.02)
            if wall.sum() < 200:
                break
            R, t, res, frac = icp(Q[wall], self.models["box"], R, t, iters=15, trim=0.9)
        L = (Q - t) @ R
        wall = (np.abs(L[:, 0]) > hl - 0.02) | (np.abs(L[:, 1]) > hw - 0.02)
        if wall.sum() > 50:
            _, _, res, frac = icp(Q[wall], self.models["box"], R, t, iters=0, trim=0.9)
        return R, t, res, frac, (max(lu, lv), min(lu, lv))

    def fit_shoe(self, Q, support_z, keys=("shoe_L", "shoe_R")):
        """tries upright and lying on either side, both headings, left and right model; keeps the best registration"""
        c = Q[:, :2].mean(0)
        ev, V = np.linalg.eigh(np.cov((Q[:, :2] - c).T))
        yaw = np.arctan2(V[1, 1], V[0, 1])
        bests = {}
        hw = self.shoe_dims[1] / 2
        hyps = [("upright", 0.0, 0.0)] + [("on_side", sg * np.radians(88), hw) for sg in (1, -1)]
        for key in keys:
            M = self.models[key]
            for st, roll, zoff in hyps:
                for dy in (0, np.pi):
                    R0 = Rz(yaw + dy) @ Rx(roll)
                    t0 = np.array([c[0], c[1], support_z + zoff])
                    if st != "upright":
                        t0[:2] -= (R0 @ np.array([0.0, 0.0, self.shoe_dims[2] / 2]))[:2]
                    R, t, res, frac = icp(Q, M, R0, t0, iters=20, planar=True, trim=0.93, free_iters=8 if st != "upright" else 0)
                    low = float((M @ R.T + t)[:, 2].min())
                    pen = max(0.0, support_z - 0.004 - low) + max(0.0, low - support_z - 0.02)
                    sc = res + pen
                    if st not in bests or sc < bests[st][0]:
                        bests[st] = (sc, R, t, res, frac, st, key)
        up = bests.get("upright")
        side = min((v for k, v in bests.items() if k != "upright"), key=lambda v: v[0], default=None)
        if side is not None and (up is None or side[0] < 0.7 * up[0]):    # on its side only if clearly better
            return side[1:]
        return up[1:]

    def look(self, cams=CAMS):
        P = self.points(cams)
        out = {"shoes": [], "box": None, "n_points": int(len(P))}
        if len(P) < 200:
            return out
        rimP = P[P[:, 2] > TABLE["z"] + self.box_dims[2] - 0.013]
        rest = P
        if len(rimP) > 150:
            cl = self.clusters(rimP, min_pts=100)
            big = max(cl, key=len) if cl else None
            if big is not None and obb_area(big) > 0.03:
                c = big[:, :2].mean(0)
                near = P[np.linalg.norm(P[:, :2] - c, axis=1) < 0.26]
                Rb, tb, res, frac, size = self.fit_box(big, near)
                hl, hw = self.box_dims[0] / 2, self.box_dims[1] / 2
                Lb = (P - tb) @ Rb
                inbox = (np.abs(Lb[:, 0]) < hl + 0.008) & (np.abs(Lb[:, 1]) < hw + 0.008)
                Q, Lb, rest = P[inbox], Lb[inbox], P[~inbox]
                out["box"] = dict(pos=tb, R=Rb, residual_mm=res * 1000, fit=frac, outline=size)
                dbox, _ = _tree(self.models["box"]).query(Lb)
                inside = (np.abs(Lb[:, 0]) < hl) & (np.abs(Lb[:, 1]) < hw) & (Lb[:, 2] > 0.012) & (dbox > 0.008)
                Qin = Q[inside]
                if len(Qin) > 300:
                    groups = []
                    for Qs in self.clusters(Qin, min_pts=300):
                        Ls = (Qs - tb) @ Rb
                        if np.ptp(np.quantile(Ls[:, 1], [0.02, 0.98])) > 0.135:      # two shoes side by side
                            lab = Ls[:, 1] > (Ls[:, 1].min() + Ls[:, 1].max()) / 2
                            fits = None
                            for _ in range(3):
                                fits = [self.fit_shoe(Qs[lab == v], tb[2] + 0.003) for v in (False, True)]
                                dist = np.stack([_tree(self.models[f[5]]).query((Qs - f[1]) @ f[0])[0] for f in fits], 1)
                                new = dist[:, 1] < dist[:, 0]
                                if (new != lab).mean() < 0.02 or new.sum() < 300 or (~new).sum() < 300:
                                    break
                                lab = new
                            groups += [(Qs[lab == v], f) for v, f in zip((False, True), fits)]
                        else:
                            groups.append((Qs, self.fit_shoe(Qs, tb[2] + 0.003)))
                    for Qs, (R, t, res, frac, st, key) in groups:
                        if frac > 0.5:
                            out["shoes"].append(dict(pos=t, R=R, state=st, model=key, residual_mm=res * 1000, fit=frac,
                                                     in_box=True, n=len(Qs)))
        table = [Q for Q in self.clusters(rest, min_pts=150) if 0.008 < obb_area(Q) < 0.045]
        fits = [{k: self.fit_shoe(Q, TABLE["z"], keys=(k,)) for k in ("shoe_L", "shoe_R")} for Q in table]
        inbox_models = [s_["model"] for s_ in out["shoes"]]
        choice = [None] * len(table)
        if len(table) == 2 and not inbox_models:          # a pair: one left and one right shoe
            a = fits[0]["shoe_L"][2] + fits[1]["shoe_R"][2]
            b = fits[0]["shoe_R"][2] + fits[1]["shoe_L"][2]
            choice = ["shoe_L", "shoe_R"] if a <= b else ["shoe_R", "shoe_L"]
        elif len(table) == 1 and len(inbox_models) == 1:
            choice = ["shoe_R" if inbox_models[0] == "shoe_L" else "shoe_L"]
        for Q, f, ch in zip(table, fits, choice):
            k = ch or min(f, key=lambda k_: f[k_][2])
            R, t, res, frac, st, key = f[k]
            if frac > 0.5:
                out["shoes"].append(dict(pos=t, R=R, state=st, model=key, residual_mm=res * 1000, fit=frac, in_box=False,
                                         n=len(Q)))
        return out


def fit_held(sc, tcp_task, model_key, R_guess, near=0.30):
    """pose of a shoe held in a hand (lying on its side under the pinch): ICP over headings, no support constraint.
    tcp_task: pinch point (task frame) from the robot's encoders; R_guess: predicted orientation."""
    P = sc.points()
    Q = P[np.linalg.norm(P - tcp_task, axis=1) < near]
    Q = Q[Q[:, 2] > TABLE["z"] + 0.12]                          # above the box rim: only the held shoe
    if len(Q) < 150:
        return None
    M = sc.models[model_key]
    best = None
    z_ax = R_guess[:, 2]
    for dyaw in np.radians(np.arange(-90, 91, 15)):
        R0 = Rz(dyaw) @ R_guess
        t0 = Q.mean(0) - R0 @ M.mean(0)
        R, t, res, frac = icp(Q, M, R0, t0, iters=0, planar=False, trim=0.9, free_iters=25)
        if best is None or res < best[2]:
            best = (R, t, res, frac, len(Q))
    return best


def fit_swing(sc, tcp_task, axis, R0, pin_local, model_key, near=0.32, z_min=None):
    """pose of a shoe hanging from a pinch: only its swing about the pinch axis is unknown (the fingers sit at a known
    point of the shoe). 1-D search over the swing angle, scored by the distance of camera points to the model."""
    P = sc.points()
    Q = P[np.linalg.norm(P - tcp_task, axis=1) < near]
    if z_min is not None:
        Q = Q[Q[:, 2] > z_min]
    if len(Q) < 150:
        return None
    if len(Q) > 2500:
        Q = Q[np.random.default_rng(0).choice(len(Q), 2500, replace=False)]
    M = sc.models[model_key]
    tree = _tree(M)
    u = axis / np.linalg.norm(axis)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])

    def R_of(a):
        return (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K) @ R0

    def score(a):
        R = R_of(a)
        t = tcp_task - R @ pin_local
        d, _ = tree.query((Q - t) @ R)
        return float(np.mean(np.minimum(d, 0.02))), R, t
    grid = np.radians(np.arange(-100, 100.1, 4.0))                 # it can only have swung so far from the grasp pose
    sc_ = [score(a)[0] for a in grid]
    a0 = grid[int(np.argmin(sc_))]
    fine = a0 + np.radians(np.arange(-4, 4.01, 0.5))
    best = min((score(a) + (a,) for a in fine), key=lambda x: x[0])
    s_, R, t, a = best
    d, _ = tree.query((Q - t) @ R)
    return R, t, s_, float(np.mean(d < 0.006)), len(Q)
