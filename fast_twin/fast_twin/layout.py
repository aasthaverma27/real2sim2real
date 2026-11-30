"""Layout randomisation for plate + fruits + basket scenes.

`PlateBasketLayout` is a port of Real2Sim2Real's
scripts/realsim/randomize_plate_basket.py (Apache-2.0) with the SAME random
draw sequence, so the "r2s2r_matched" preset reproduces its layouts for the same
seed (parity test P2). Extensions (wider jitter, distractor sets, explicit
object subsets) are layered on top via config overrides; they never change the
draw order of the matched preset.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .util import quat_mul, yaw_quat


def any_closer(model, data, A, B, thr):
    """True if any geom pair (a in A, b in B) is closer than thr. Pairs whose
    bounding spheres are >= thr apart are skipped (cannot be closer), so the
    decision is identical to testing every pair, but much cheaper."""
    if not len(A) or not len(B):
        return False
    A, B = np.asarray(A), np.asarray(B)
    pa, pb = data.geom_xpos[A], data.geom_xpos[B]
    ra, rb = model.geom_rbound[A], model.geom_rbound[B]
    gap = np.linalg.norm(pa[:, None] - pb[None], axis=2) - ra[:, None] - rb[None]
    ii, jj = np.where(gap < thr)
    fr = np.zeros(6)
    for i, j in zip(ii, jj):
        if mujoco.mj_geomDistance(model, data, int(A[i]), int(B[j]), thr, fr) < thr:
            return True
    return False


class PlateBasketLayout:
    def __init__(self, model, data, cfg: dict, robot_root_body: int, present=None, ref_pose=None):
        """cfg: layout_random.json dict (+ overrides). present: list of fruit body
        names to keep on the table (others are parked); None = all.
        ref_pose: (xy, yaw) the robot reference R2S2R samples layouts against: its
        SPAWN pose (the WBC later settles ~8 cm back). None = the body's pose."""
        self.m = model
        self.ref_pose = ref_pose
        m = model

        def find(needle):
            for b in range(m.nbody):
                if needle in m.body(b).name:
                    return b
            raise ValueError(f"no body matching {needle!r}")

        tb = find(cfg["table"])
        self.t_xy = data.xpos[tb][:2].copy()
        R = data.xmat[tb].reshape(3, 3)
        self.ax = R[:2, 0] / np.linalg.norm(R[:2, 0])
        self.ay = np.array([-self.ax[1], self.ax[0]])
        pts = self._geom_points(data, tb)
        rel = pts[:, :2] - self.t_xy
        self.half = np.array([np.abs(rel @ self.ax).max(), np.abs(rel @ self.ay).max()])
        self.top_z = float(pts[:, 2].max())

        all_fruits = list(cfg["fruits"])
        hidden = [f for f in all_fruits if present is not None and f not in present]
        cfg = dict(cfg, fruits=[f for f in all_fruits if f not in hidden])
        self.cfg = cfg
        self.parked = []
        for needle in hidden:
            b = find(needle)
            j = int(m.body_jntadr[b])
            adr = int(m.jnt_qposadr[j])
            z = float(data.qpos[adr + 2] - self.top_z + 0.01)
            self.parked.append((adr, int(m.jnt_dofadr[j]), m.body(b).name, z))

        self.items = []
        for key in ["plate", "basket"] + list(cfg["fruits"]):
            needle = cfg[key] if key in ("plate", "basket") else key
            b = find(needle)
            j = int(m.body_jntadr[b])
            adr = int(m.jnt_qposadr[j])
            q = data.qpos[adr:adr + 7].copy()
            p = self._geom_points(data, b)
            foot = float(np.linalg.norm(p[:, :2] - data.xpos[b][:2], axis=1).max())
            self.items.append({"name": m.body(b).name, "key": key, "body": b, "adr": adr,
                               "dof": int(m.jnt_dofadr[j]), "q0": q, "foot": foot,
                               "local": p - data.xpos[b]})
        self.it = {i["key"]: i for i in self.items}
        self.spot = {k: self._to_table(self.it[k]["q0"][:2]) for k in ("plate", "basket")}

        # robot reference: base xy / heading (fixed base here)
        rb = robot_root_body
        if ref_pose is not None:
            ref_xy = np.asarray(ref_pose[0], float)
            ref_f = np.array([np.cos(ref_pose[1]), np.sin(ref_pose[1])])
        else:
            ref_xy = data.xpos[rb][:2].copy()
            f0 = data.xmat[rb].reshape(3, 3)[:2, 0]
            ref_f = f0 / np.linalg.norm(f0)
        rx = self._to_table(ref_xy)[0]
        r_p = self.it["plate"]["foot"]
        if cfg.get("swap_mode", "mirror") == "mirror":
            px = np.clip(2 * rx - self.spot["plate"][0], -(self.half[0] - r_p - 0.01),
                         self.half[0] - r_p - 0.01)
            self.spot_swap = {"plate": np.array([px, self.spot["plate"][1]]),
                              "basket": np.array([2 * rx - self.spot["basket"][0],
                                                  self.spot["basket"][1]])}
        else:
            self.spot_swap = {"plate": self.spot["basket"], "basket": self.spot["plate"]}
        bl = self.it["basket"]["local"][:, :2] @ data.xmat[self.it["basket"]["body"]].reshape(3, 3)[:2, :2]
        self.basket_half = np.abs(bl).max(0)
        self.fruit_off = {k: self.it[k]["q0"][:2] - self.it["plate"]["q0"][:2]
                          for k in cfg["fruits"]}
        self.fixed = [k for k in cfg["fruits"]
                      if np.linalg.norm(self.fruit_off[k]) > self.it["plate"]["foot"]]
        self.cfg = cfg = dict(cfg, fruits=[k for k in cfg["fruits"] if k not in self.fixed])
        self.r_fwd = ref_f
        self.r_left = np.array([-self.r_fwd[1], self.r_fwd[0]])
        self.r_xy = ref_xy
        self.side = {k: r for k in self.fixed for n, r in cfg.get("side_items", {}).items() if n in k}
        self.robot = [g for g in range(m.ngeom) if m.geom_contype[g]
                      and self._in_subtree(m.geom_bodyid[g], rb)]
        self.objs = {i["key"]: [g for g in range(m.ngeom)
                                if m.geom_bodyid[g] == i["body"] and m.geom_contype[g]]
                     for i in self.items}
        self.last = None

    def _in_subtree(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.m.body_parentid[b]
        return False

    def _geom_points(self, data, b):
        m = self.m
        out = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if not m.geom_contype[g] and not m.geom_conaffinity[g]:
                # R2S2R reads ALL mesh geoms (visual too); keep identical
                pass
            mi = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
            out.append(V @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
        return np.vstack(out)

    def _to_table(self, xy):
        v = np.asarray(xy) - self.t_xy
        return np.array([v @ self.ax, v @ self.ay])

    def _to_world(self, t):
        return self.t_xy + self.ax * t[0] + self.ay * t[1]

    def _basket_corners(self, c, yaw):
        hx, hy = self.basket_half
        k = np.array([[hx, hy], [hx, -hy], [-hx, hy], [-hx, -hy]])
        cs, sn = np.cos(yaw), np.sin(yaw)
        return c + k @ np.array([[cs, sn], [-sn, cs]])

    def _sample(self, rng, swap):
        c = self.cfg
        jit = lambda: np.array([rng.uniform(-1, 1) * c["jitter_along_m"],
                                rng.uniform(-1, 1) * c["jitter_depth_m"]])
        spot = self.spot_swap if swap else self.spot
        plate_t = spot["plate"] + jit()
        basket_t = spot["basket"] + jit()
        byaw = np.radians(rng.uniform(-1, 1) * c["basket_yaw_deg"])
        mg = 0.01
        r_p = self.it["plate"]["foot"]
        if np.any(np.abs(plate_t) + r_p > self.half - mg):
            return None
        bc = self._basket_corners(basket_t, byaw)
        if np.any(np.abs(bc) > self.half - mg):
            return None
        cs, sn = np.cos(byaw), np.sin(byaw)
        local = np.array([[cs, sn], [-sn, cs]]) @ (plate_t - basket_t)
        nearest = np.clip(local, -self.basket_half, self.basket_half)
        if np.linalg.norm(local - nearest) < r_p + c["min_gap_m"]:
            return None
        r_in = r_p - c["plate_rim_m"]
        fr = {}
        for k in sorted(self.cfg["fruits"], key=lambda k: -self.it[k]["foot"]):
            f = self.it[k]["foot"] * 0.8
            for _ in range(200):
                rr = (r_in - f) * np.sqrt(rng.uniform())
                a = rng.uniform(0, 2 * np.pi)
                p = rr * np.array([np.cos(a), np.sin(a)])
                if all(np.linalg.norm(p - q) >= f + self.it[o]["foot"] * 0.8 + 0.004
                       for o, q in fr.items()):
                    fr[k] = p
                    break
            else:
                return None
        return swap, plate_t, basket_t, byaw, fr

    def _write(self, data, s, rng):
        swap, plate_t, basket_t, byaw, fr = s
        pw = self._to_world(plate_t)
        put = {"plate": (pw, rng.uniform(0, 2 * np.pi)),
               "basket": (self._to_world(basket_t), byaw)}
        for k, p in fr.items():
            put[k] = (pw + self.ax * p[0] + self.ay * p[1], rng.uniform(0, 2 * np.pi))
        for k, (xy, yaw) in put.items():
            it = self.it[k]
            q0 = it["q0"]
            data.qpos[it["adr"]:it["adr"] + 2] = xy
            data.qpos[it["adr"] + 2] = q0[2]
            quat = quat_mul(yaw_quat(yaw), q0[3:7])
            data.qpos[it["adr"] + 3:it["adr"] + 7] = quat / np.linalg.norm(quat)
        return swap

    def plate_fits(self, keys, density=0.5):
        """Cheap feasibility test for putting `keys` (layout needles) on the plate:
        total disc area of their footprints vs the plate's inner area."""
        r_in = self.it["plate"]["foot"] - self.cfg["plate_rim_m"]
        need = sum((0.8 * self.it[k]["foot"] + 0.002) ** 2 for k in keys if k in self.it)
        return need <= density * r_in ** 2

    def _robot_clear(self, data):
        """== R2S2R `_robot_gap(data) >= robot_clearance_m`, computed with a
        bounding-sphere prefilter (same decision, ~100x cheaper)."""
        objs = self.objs["plate"] + self.objs["basket"]
        return not any_closer(self.m, data, self.robot, objs, self.cfg["robot_clearance_m"])

    def park(self, data):
        for i, (adr, dof, _, z) in enumerate(self.parked):
            xy = self.t_xy + self.ax * (4.0 + 0.3 * i)
            data.qpos[adr:adr + 3] = [xy[0], xy[1], z]
            data.qvel[dof:dof + 6] = 0.0

    def _place_side(self, data, rng):
        fr = np.zeros(6)
        out = {it["key"] for it in self.items} - {p[2].replace("rs_", "") for p in self.parked}
        for k, reg in self.side.items():
            it = self.it[k]
            mine = self.objs[k]
            others = self.robot + [g for kk, gs in self.objs.items() if kk != k
                                   and any(kk in o for o in out) for g in gs]
            need = float(reg.get("clearance_m", 0.04))
            for _ in range(300):
                xy = self.r_xy + self.r_fwd * rng.uniform(*reg["fwd"]) + self.r_left * rng.uniform(*reg["left"])
                q = quat_mul(yaw_quat(rng.uniform(0, 2 * np.pi)), it["q0"][3:7])
                data.qpos[it["adr"]:it["adr"] + 2] = xy
                data.qpos[it["adr"] + 2] = it["q0"][2]
                data.qpos[it["adr"] + 3:it["adr"] + 7] = q / np.linalg.norm(q)
                data.qvel[it["dof"]:it["dof"] + 6] = 0
                mujoco.mj_kinematics(self.m, data)   # geom poses only (distance checks)
                pts = self._geom_points(data, it["body"])
                tf = (pts[:, :2] - self.t_xy) @ np.stack([self.ax, self.ay], 1)   # vectorised _to_table
                if np.any(np.abs(tf) > self.half - 0.02):
                    continue
                if not any_closer(self.m, data, mine, others, need):
                    break
            else:
                data.qpos[it["adr"]:it["adr"] + 7] = it["q0"]
                mujoco.mj_kinematics(self.m, data)   # geom poses only (distance checks)

    def apply(self, data, rng):
        self.park(data)
        for k in self.fixed:
            it = self.it[k]
            data.qpos[it["adr"]:it["adr"] + 7] = it["q0"]
            data.qvel[it["dof"]:it["dof"] + 6] = 0
        swap = rng.uniform() < self.cfg["swap_prob"]
        s = None
        for _ in range(300):
            s = self._sample(rng, swap)
            if s is None:
                continue
            swap = self._write(data, s, rng)
            mujoco.mj_kinematics(self.m, data)   # geom poses only (distance checks)
            if self._robot_clear(data):
                break
        else:
            for it in self.items:
                data.qpos[it["adr"]:it["adr"] + 7] = it["q0"]
            mujoco.mj_kinematics(self.m, data)   # geom poses only (distance checks)
            self._place_side(data, rng)
            self.last = {"fallback": "built layout"}
            return self.last
        self._place_side(data, rng)
        self.last = {"swapped": bool(swap),
                     "plate_table_xy": np.round(s[1], 4).tolist(),
                     "basket_table_xy": np.round(s[2], 4).tolist(),
                     "basket_yaw_deg": round(float(np.degrees(s[3])), 2),
                     "fruit_on_plate_xy": {self.it[k]["name"]: np.round(v, 4).tolist()
                                           for k, v in s[4].items()}}
        for it in self.items:
            data.qvel[it["dof"]:it["dof"] + 6] = 0.0
        return self.last


# ============================================================================
def _body_aabb(model, data, body):
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) != body:
            continue
        pos, mat = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(model.geom_dataid[g])
            v0, n0 = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            V = model.mesh_vert[v0:v0 + n0].reshape(-1, 3) @ mat.T + pos
            lo, hi = np.minimum(lo, V.min(0)), np.maximum(hi, V.max(0))
        else:
            r = float(model.geom_size[g].max())
            lo, hi = np.minimum(lo, pos - r), np.maximum(hi, pos + r)
    return lo, hi


class TableLayout:
    """Port of Real2Sim2Real scripts/realsim/randomize_objects.py (TableRandomizer),
    same draw order, for scenes without layout_random.json (new_env): objects
    anywhere in a reachable annulus/sector of the table around the robot."""

    TOP_EPS = 0.002

    def __init__(self, model, data, cfg, robot_root_body, ref_pose=None):
        m = self.m = model
        self.reach = tuple(cfg.get("reach", (0.18, 0.45)))
        sec = cfg.get("sector", (-80.0, 45.0))
        self.sector = None if sec is None else tuple(float(v) for v in sec)
        self.reach_overrides = {k: tuple(v) for k, v in cfg.get("reach_overrides", {}).items()}
        self.margin = float(cfg.get("margin", 0.02))
        find = lambda n: next(b for b in range(m.nbody) if n in m.body(b).name)
        tb = find(cfg["table"])
        lo, hi = _body_aabb(m, data, tb)
        self.top_z = float(hi[2])
        self.center = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2])
        self.radius = float(min(hi[0] - lo[0], hi[1] - lo[1]) / 2)
        self.base_xy = (np.asarray(ref_pose[0], float) if ref_pose is not None
                        else data.xpos[robot_root_body][:2].copy())
        u = self.center - self.base_xy
        n = float(np.linalg.norm(u))
        self.toward = u / n if n > 1e-9 else np.array([1.0, 0.0])
        if ref_pose is not None:
            f = np.array([np.cos(ref_pose[1]), np.sin(ref_pose[1])])
        else:
            R = data.xmat[robot_root_body].reshape(3, 3)
            f = R[:2, 0] / np.linalg.norm(R[:2, 0])
        self.fwd, self.left = f, np.array([-f[1], f[0]])
        self.items = []
        for needle in cfg["objects"]:
            b = find(needle)
            j = int(m.body_jntadr[b])
            olo, ohi = _body_aabb(m, data, b)
            adr = int(m.jnt_qposadr[j])
            nominal = data.qpos[adr:adr + 7].copy()
            self.items.append({"name": m.body(b).name, "key": needle, "body": b,
                               "reach": self.reach_overrides.get(needle, self.reach),
                               "near_only": True,
                               "gap": float(min(ohi[0] - olo[0], ohi[1] - olo[1]) / 2) + 0.01,
                               "adr": adr, "dof": int(m.jnt_dofadr[j]), "quat": nominal[3:7].copy(),
                               "foot": float(max(ohi[0] - olo[0], ohi[1] - olo[1]) / 2),
                               "lift": float(nominal[2] - olo[2])})
        self.keepout = None
        own = {it["adr"] for it in self.items}
        self.obstacles = []
        for b in range(m.nbody):
            j = int(m.body_jntadr[b])
            if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE or int(m.jnt_qposadr[j]) in own:
                continue
            olo, ohi = _body_aabb(m, data, b)
            if not np.isfinite(olo).all() or not (self.top_z - 0.02 <= olo[2] <= self.top_z + 0.15):
                continue
            if np.linalg.norm((olo[:2] + ohi[:2]) / 2 - self.center) > self.radius:
                continue
            self.obstacles.append(((olo[:2] + ohi[:2]) / 2, float(max(ohi[0] - olo[0], ohi[1] - olo[1]) / 2)))
        for it in self.items:
            self._fit_reach(it)
        self.parked, self.last = [], None

    def _clear_of_hands(self, xy, gap):
        return True if self.keepout is None or gap is None else \
            bool(np.all(np.linalg.norm(self.keepout - xy, axis=1) >= gap))

    def _fit_reach(self, it, tries=2000, want=20):
        lo_r, hi_r = it["reach"]
        limit = float(np.linalg.norm(self.center - self.base_xy)) + self.radius
        rng = np.random.default_rng(0)
        for near_only in (True, False):
            hi = hi_r
            while hi <= limit + 1e-9:
                hits = sum(self._sample_xy(it["foot"], rng, (lo_r, hi), near_only, tries=1,
                                           gap=it["gap"]) is not None for _ in range(tries))
                if hits >= want:
                    it["reach"], it["near_only"] = (lo_r, hi), near_only
                    return
                hi += 0.03
        it["reach"], it["near_only"] = (lo_r, limit), False

    def _sample_xy(self, foot, rng, reach=None, near_only=True, tries=400, gap=None):
        r_max = self.radius - foot - self.margin
        lo_r, hi_r = reach if reach is not None else self.reach
        for _ in range(tries):
            a = rng.uniform(0, 2 * np.pi)
            r = r_max * np.sqrt(rng.uniform())
            off = np.array([np.cos(a), np.sin(a)]) * r
            if self.sector is None and near_only and off @ self.toward > 0:
                off -= 2 * (off @ self.toward) * self.toward
            xy = self.center + off
            v = xy - self.base_xy
            d = float(np.linalg.norm(v))
            if not (lo_r <= d <= hi_r):
                continue
            if self.sector is not None:
                ang = np.degrees(np.arctan2(v @ self.left, v @ self.fwd))
                if not (self.sector[0] <= ang <= self.sector[1]):
                    continue
            if self._clear_of_hands(xy, gap):
                return xy
        return None

    def park(self, data):
        pass

    def apply(self, data, rng):
        order = sorted(range(len(self.items)), key=lambda i: -self.items[i]["foot"])
        xys = None
        for obstacles, rounds in ((self.obstacles, 4), ([], 25)):
            for _ in range(rounds):
                placed, trial = list(obstacles), {}
                for i in order:
                    it = self.items[i]
                    for _ in range(200):
                        cand = self._sample_xy(it["foot"], rng, it["reach"], it["near_only"], gap=it["gap"])
                        if cand is None:
                            break
                        if all(np.linalg.norm(cand - p) >= it["foot"] + f + self.margin for p, f in placed):
                            placed.append((cand, it["foot"]))
                            trial[i] = cand
                            break
                    else:
                        break
                    if i not in trial:
                        break
                if len(trial) == len(self.items):
                    xys = trial
                    break
            if xys is not None:
                break
        if xys is None:
            self.last = {"fallback": "built layout"}
            return self.last
        out = {}
        for i, it in enumerate(self.items):
            xy = xys[i]
            yaw = rng.uniform(-np.pi, np.pi)
            q = quat_mul(yaw_quat(yaw), it["quat"])
            data.qpos[it["adr"]:it["adr"] + 2] = xy
            data.qpos[it["adr"] + 2] = self.top_z + it["lift"] + self.TOP_EPS
            data.qpos[it["adr"] + 3:it["adr"] + 7] = q / np.linalg.norm(q)
            data.qvel[it["dof"]:it["dof"] + 6] = 0.0
            out[it["name"]] = np.round(xy, 4).tolist()
        self.last = {"xy": out}
        return self.last


def place_on_table(model, data, bodies, table_body, region, rng, avoid_geoms,
                   robot_body, clearance=0.03, top_z=None, half=None, table_frame=None):
    """Drop free bodies at random spots of a robot-frame region on the table top,
    clear (by `clearance`) of `avoid_geoms` and of each other. region:
    {fwd: [lo, hi], left: [lo, hi]} in metres from the robot base. Returns {name: xy}."""
    fr = np.zeros(6)
    R = data.xmat[robot_body].reshape(3, 3)
    fwd = R[:2, 0] / np.linalg.norm(R[:2, 0])
    left = np.array([-fwd[1], fwd[0]])
    r_xy = data.xpos[robot_body][:2].copy()
    placed_geoms = list(avoid_geoms)
    out = {}
    for b in bodies:
        j = int(model.body_jntadr[b])
        adr, dof = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
        q0 = data.qpos[adr:adr + 7].copy()
        mine = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b and model.geom_contype[g]]
        # resting height: put the lowest collision vertex on the table top
        mujoco.mj_kinematics(model, data)   # geom poses only
        lo, _ = _body_aabb(model, data, b)
        lift = float(data.xpos[b][2] - lo[2])
        ok = False
        for _ in range(300):
            xy = r_xy + fwd * rng.uniform(*region["fwd"]) + left * rng.uniform(*region["left"])
            q = quat_mul(yaw_quat(rng.uniform(0, 2 * np.pi)), q0[3:7])
            data.qpos[adr:adr + 2] = xy
            data.qpos[adr + 2] = top_z + lift + 0.002
            data.qpos[adr + 3:adr + 7] = q / np.linalg.norm(q)
            data.qvel[dof:dof + 6] = 0
            mujoco.mj_kinematics(model, data)   # geom poses only
            if table_frame is not None:
                t_xy, ax, ay = table_frame
                v = xy - t_xy
                if abs(v @ ax) > half[0] - 0.05 or abs(v @ ay) > half[1] - 0.05:
                    continue
            if not any_closer(model, data, mine, placed_geoms, clearance):
                ok = True
                break
        if ok:
            placed_geoms += mine
        out[model.body(b).name] = np.round(xy, 4).tolist() if ok else None
    return out
