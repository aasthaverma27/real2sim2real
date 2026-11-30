"""Success predicates computed from privileged sim state.

Predicate forms (tuples or strings):
  ("in", obj, container)        obj COM inside the container's interior box, not grasped
  ("on", obj, surface)          obj touches the surface, COM over its footprint, not grasped
  ("lifted", obj, h_cm)         obj COM >= h_cm above its rest height at reset
  ("upright", obj)              body z-axis within max_tilt_deg of world up
  ("grasped", obj[, arm])       held by (that) gripper
  ("not_grasped", obj)          held by no gripper
  ("gripper_empty", arm)
  ("near", obj, ref[, d])       COM distance <= d (m)
  ("left_of", obj, ref) / ("right_of", obj, ref)   robot base frame (+y = left)
  ("not", P)
  ("before", P1, P2)            P1 first became true (stably) strictly before P2
  ("ever", P)                   P has been (stably) true at some point this episode
Strings: "in(mango, basket)", "before(in(mango,basket), in(kiwi,basket))".
"""
from __future__ import annotations

import re

import numpy as np

ARITY = {"in": 2, "on": 2, "lifted": (1, 2), "upright": 1, "grasped": (1, 2),
         "not_grasped": 1, "gripper_empty": 1, "near": (2, 3), "left_of": 2,
         "right_of": 2, "not": 1, "before": 2, "ever": 1}


def parse(p):
    """Normalise to a nested tuple."""
    if isinstance(p, (list, tuple)):
        name = p[0]
        args = tuple(parse(a) if isinstance(a, (list, tuple)) or
                     (isinstance(a, str) and "(" in a) else a for a in p[1:])
        return (name,) + args
    s = str(p).strip()
    m = re.fullmatch(r"(\w+)\s*\((.*)\)", s)
    if not m:
        raise ValueError(f"bad predicate {p!r}")
    name, body = m.group(1), m.group(2)
    args, depth, cur = [], 0, ""
    for ch in body:
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
            continue
        depth += ch == "("
        depth -= ch == ")"
        cur += ch
    if cur.strip():
        args.append(cur.strip())
    out = []
    for a in args:
        if "(" in a:
            out.append(parse(a))
        else:
            try:
                out.append(float(a))
            except ValueError:
                out.append(a.strip("'\""))
    return (name,) + tuple(out)


def to_str(p):
    p = parse(p)
    return f"{p[0]}(" + ", ".join(to_str(a) if isinstance(a, tuple) else
                                  (f"{a:g}" if isinstance(a, float) else str(a))
                                  for a in p[1:]) + ")"


def atoms(p):
    """Atomic (non before/not) sub-predicates, for event tracking."""
    p = parse(p)
    if p[0] in ("before",):
        return atoms(p[1]) + atoms(p[2])
    if p[0] in ("not", "ever"):
        return atoms(p[1])
    return [p]


class PredicateEvaluator:
    def __init__(self, sim, tol: dict):
        self.sim = sim
        self.tol = tol
        self.events = {}           # atom str -> first stable sim time
        self._streak = {}
        self.tracked = []

    def reset(self, tracked):
        self.events, self._streak = {}, {}
        self.tracked = []
        for p in tracked:
            for a in atoms(p):
                if to_str(a) not in [to_str(t) for t in self.tracked]:
                    self.tracked.append(a)

    def track(self, p):
        for a in atoms(p):
            if to_str(a) not in [to_str(t) for t in self.tracked]:
                self.tracked.append(a)

    def tick(self, t):
        """Called every control tick: update event first-times."""
        need = self.tol.get("events", {}).get("stable_ticks", 5)
        for a in self.tracked:
            k = to_str(a)
            if k in self.events:
                continue
            ok, _ = self.eval_atom(a)
            self._streak[k] = self._streak.get(k, 0) + 1 if ok else 0
            if self._streak[k] >= need:
                # time at which it first became true
                self.events[k] = t - (need - 1) * self.sim.ctrl_dt

    # ------------------------------------------------------------------
    def evaluate(self, preds):
        res, det = {}, {}
        for p in preds:
            k = to_str(p)
            ok, d = self.eval(parse(p))
            res[k] = bool(ok)
            det[k] = d
        return {"all": all(res.values()) if res else True, "results": res, "details": det}

    def eval(self, p):
        if p[0] == "not":
            ok, d = self.eval(p[1])
            return (not ok), {"inner": d}
        if p[0] == "ever":
            k = to_str(p[1])
            ok_now, d = self.eval(p[1])
            t = self.events.get(k)
            return (t is not None) or False, {"t_first": t, "now": ok_now}
        if p[0] == "before":
            ka, kb = to_str(p[1]), to_str(p[2])
            ta, tb = self.events.get(ka), self.events.get(kb)
            ok = ta is not None and tb is not None and ta < tb
            tracked = [to_str(t) for t in self.tracked]
            return ok, {"t_first": ta, "t_second": tb,
                        "tracked": ka in tracked and kb in tracked}
        return self.eval_atom(p)

    def eval_atom(self, p):
        s, name = self.sim, p[0]
        T = self.tol
        if name in ("in", "on"):
            obj, ref = s.registry.get(p[1]), s.registry.get(p[2])
            role = ref["role"]
            if name == "in" and role == "support":
                name = "on"
            if name == "on" and role == "container":
                name = "in"
            held = s._grasped_by(obj["id"]) is not None
            if name == "in":
                t = T.get("in", {})
                pl = s._in_frame(obj, ref)
                lo, hi = ref["aabb"]
                m = t.get("xy_margin", 0.005)
                inside_xy = bool(np.all(pl[:2] >= lo[:2] + m) and np.all(pl[:2] <= hi[:2] - m))
                inside_z = bool(lo[2] - t.get("z_below", 0.01) <= pl[2] <= hi[2] + t.get("z_above_rim", 0.02))
                ok = inside_xy and inside_z and not (t.get("require_not_grasped", True) and held)
                return ok, {"local_com": np.round(pl, 4).tolist(), "inside_xy": inside_xy,
                            "inside_z": inside_z, "grasped": held}
            t = T.get("on", {})
            pl = s._in_frame(obj, ref)
            lo, hi = ref["aabb"]
            m = t.get("xy_margin", 0.0)
            over = bool(np.all(pl[:2] >= lo[:2] + m) and np.all(pl[:2] <= hi[:2] - m))
            touch = ref["id"] in s._contacts_of(obj["id"])
            ok = over and touch and not (t.get("require_not_grasped", True) and held)
            return ok, {"over": over, "touching": touch, "grasped": held}
        if name == "lifted":
            obj = s.registry.get(p[1])
            h = (p[2] if len(p) > 2 else T.get("lifted", {}).get("default_h_cm", 5.0)) / 100.0
            dz = float(s.data.xipos[obj["body"]][2] - s._rest_z.get(obj["id"], np.inf))
            return dz >= h, {"dz": round(dz, 4)}
        if name == "upright":
            obj = s.registry.get(p[1])
            z = s.data.xmat[obj["body"]].reshape(3, 3)[:, 2]
            tilt = float(np.degrees(np.arccos(np.clip(z[2], -1, 1))))
            return tilt <= T.get("upright", {}).get("max_tilt_deg", 30.0), {"tilt_deg": round(tilt, 2)}
        if name == "grasped":
            obj = s.registry.get(p[1])
            by = s._grasped_by(obj["id"])
            ok = by is not None and (len(p) < 3 or by == p[2])
            return ok, {"by": by}
        if name == "not_grasped":
            obj = s.registry.get(p[1])
            by = s._grasped_by(obj["id"])
            return by is None, {"by": by}
        if name == "gripper_empty":
            ok, oid = s.is_grasping(p[1])
            return not ok, {"holding": s.registry.name_of(oid) if ok else None}
        if name == "near":
            a, b = s.registry.get(p[1]), s.registry.get(p[2])
            d = p[3] if len(p) > 3 else T.get("near", {}).get("default_d", 0.10)
            dist = float(np.linalg.norm(s.data.xipos[a["body"]] - s.data.xipos[b["body"]]))
            return dist <= d, {"dist": round(dist, 4)}
        if name in ("left_of", "right_of"):
            a, b = s.registry.get(p[1]), s.registry.get(p[2])
            ya = s._to_base(s.data.xipos[a["body"]])[1]
            yb = s._to_base(s.data.xipos[b["body"]])[1]
            m = T.get("left_of", {}).get("margin", 0.0)
            ok = (ya - yb > m) if name == "left_of" else (yb - ya > m)
            return ok, {"dy_base": round(float(ya - yb), 4)}
        raise ValueError(f"unknown predicate {name!r}")
