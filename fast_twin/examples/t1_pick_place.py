"""Scripted T1 (fruit -> basket) using only the public API: command() + fk()/jacobian()
(via the reference DLS IK in fast_twin.ik) + privileged object state.

Works for any gripper whose TCP frame has +x = approach axis and y = closing axis
(Dex1-1, the generic parallel gripper)."""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_twin import FastTwin          # noqa: E402
from fast_twin.ik import solve_ik       # noqa: E402

# candidate approach axes: straight down, then tilted forward (robot +x) by 20/35/50 deg
APPROACH = [np.array([np.sin(a), 0, -np.cos(a)]) for a in np.radians([0, 20, 35, 50])]


def _frame_from(approach, close_dir):
    x = np.asarray(approach, float) / np.linalg.norm(approach)
    y = np.asarray(close_dir, float)
    y = y - x * (y @ x)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def best_ik(sim, arm, p, q0, close_dir=None):
    """IK over candidate approach tilts; with close_dir the closing axis is fixed too."""
    best = None
    for ax in APPROACH:
        if close_dir is None:
            q, info = solve_ik(sim, arm, p, axis=("x", ax), q0=q0)
        else:
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, _frame_from(ax, close_dir).reshape(9))
            q, info = solve_ik(sim, arm, p, quat=quat, q0=q0)
        score = info["pos_err"] + 0.05 * info["rot_err"]
        if best is None or score < best[1]:
            best = (q, score, info)
        if info["ok"]:
            break
    return best[0], best[2]


def move_tcp(sim, arm, pos, q_prev, duration, gripper_u=None, n_way=1, close_dir=None, settle=0.0):
    """IK to pos; straight-ish Cartesian line via n_way IK waypoints."""
    start = sim.fk(None, f"tcp_{arm}")["pos"]
    way, q = [], q_prev
    for k in range(1, n_way + 1):
        p = start + (np.asarray(pos) - start) * k / n_way
        q, _ = best_ik(sim, arm, p, q, close_dir)
        full = sim.get_robot_state()["q_target"].copy()
        full[sim.arm_slice[arm]] = q
        way.append(full)
    res = sim.command(waypoints=way if n_way > 1 else None, arm_q=way[-1],
                      gripper_u=gripper_u, duration_s=duration,
                      compensate_sag=True)      # IK targets + static gravity offset
    if settle > 0:
        sim.step(int(round(settle / sim.ctrl_dt)))
    return q, res


def grasp_plan(sim, name):
    """Grasp point + horizontal closing direction from privileged object geometry."""
    e = sim.registry.get(name)
    d = sim.data
    lo, hi = e["aabb"]
    R = d.xmat[e["body"]].reshape(3, 3)
    ext = hi - lo
    k = 0 if ext[0] < ext[1] else 1                   # close across the narrower side
    close_dir = R[:, k].copy()
    close_dir[2] = 0.0
    if np.linalg.norm(close_dir) < 1e-6:
        close_dir = np.array([0.0, 1.0, 0.0])
    close_dir /= np.linalg.norm(close_dir)
    centre = d.xpos[e["body"]] + R @ ((lo + hi) / 2)
    top = d.xpos[e["body"]][2] + hi[2]
    bottom = d.xpos[e["body"]][2] + lo[2]
    z = max(centre[2], bottom + 0.038)                # fingertips (TCP - 3.3 cm) clear the support
    z = min(z, top - 0.01)
    return np.array([centre[0], centre[1], z]), close_dir


def run_episode(sim, seed, verbose=True, target=None, task="T1_fruit_to_basket", dest=None):
    """Scripted pick-and-place for any task whose success is in/on(target, dest)
    (T1, T2, T6, T7)."""
    opts = {"target": target} if target else {}
    if dest:
        opts["dest"] = dest
    obs = sim.reset(seed=seed, task=task, options=opts)
    tgt = sim.task_vars["target"]
    dest = sim.task_vars.get("dest") or next(p[2] for p in sim.success_preds if p[0] in ("in", "on"))
    objs = sim.get_object_states()
    basket = objs[dest]["pos"].copy()
    g, close_dir = grasp_plan(sim, tgt)
    arm = "left" if sim._to_base(g)[1] > 0 else "right"
    if verbose:
        print(f"seed {seed}: '{obs['instruction']}'  target {tgt} at {np.round(g, 3)} -> arm {arm}")
    q = obs["state"]["q"][sim.arm_slice[arm]]
    other = "right" if arm == "left" else "left"
    park = sim.q_home.copy()
    park[sim.arm_slice[other].start + 1] += 0.35 if other == "left" else -0.35   # idle arm out
    sim.command(arm_q=park, duration_s=0.8, compensate_sag=True)
    hb = sim.registry.get(dest)["aabb"][1][2]
    above_basket = np.r_[basket[:2], basket[2] + hb + (0.12 if dest == "basket" else 0.09)]
    steps = [  # name, tcp target, duration, gripper u, waypoints, close_dir, settle
        ("pregrasp", g + [0, 0, 0.12], 1.5, 1.0, 5, close_dir, 0.0),
        ("descend", g, 1.0, 1.0, 4, close_dir, 0.3),
        ("close", None, 0.8, 0.0, 1, None, 0.0),
        ("lift", g + [0, 0, 0.15], 1.2, 0.0, 4, close_dir, 0.0),
    ]
    # cross-body transfer: go through a high via point in front of the chest
    if abs(sim._to_base(above_basket)[1] - sim._to_base(g)[1]) > 0.25:
        via = sim.data.xpos[sim.base_body] + sim.data.xmat[sim.base_body].reshape(3, 3) @ [0.38, 0.0, 0.25]
        via[1] = 0.5 * (via[1] + above_basket[1])
        steps.append(("via", via, 1.2, 0.0, 4, None, 0.0))
    steps.append(("to_basket", above_basket, 1.8, 0.0, 6, None, 0.4))
    steps_tail = []
    if sim.registry.get(dest)["role"] == "support":
        # flat support (plate): lower until the object is ~1.5 cm above it, then open
        e = sim.registry.get(tgt)
        hang = g[2] - (sim.data.xpos[e["body"]][2] + e["aabb"][0][2])      # TCP above object bottom
        top = basket[2] + hb
        steps.append(("lower", np.r_[basket[:2], top + hang + 0.015], 1.0, 0.0, 4, None, 0.3))
    steps += [
        ("release", None, 0.8, 1.0, 1, None, 0.0),
        ("retreat", above_basket + [0, 0, 0.1], 0.8, 1.0, 1, None, 0.0),
    ]
    log = []
    for name, pos, dur, u, nw, cd, settle in steps:
        if pos is None:
            res = sim.command(gripper_u={arm: u}, duration_s=dur)
        else:
            q, res = move_tcp(sim, arm, pos, q, dur, gripper_u={arm: u}, n_way=nw,
                              close_dir=cd, settle=settle)
        log.append((name, res["aborted_reason"], res["grasp"][arm]))
        if verbose:
            print(f"  {name:10s} err {res['final_error'][arm]:.3f} abort={res['aborted_reason']} "
                  f"grasp={res['grasp'][arm]}")
    sim.command(arm_q=sim.q_home, gripper_u=1.0, duration_s=1.5, compensate_sag=True)
    sim.step(25)
    r = sim.task_success()
    if verbose:
        print(f"  success={r['success']}  {r['results']}")
    return r["success"], log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="g1_dex1.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--target", default=None)
    ap.add_argument("--task", default="T1_fruit_to_basket")
    ap.add_argument("--dest", default=None)
    a = ap.parse_args()
    sim = FastTwin(a.config, render=False)
    ok, t0 = 0, time.perf_counter()
    for s in a.seeds:
        ok += run_episode(sim, s, target=a.target, task=a.task, dest=a.dest)[0]
    print(f"{ok}/{len(a.seeds)} succeeded, {time.perf_counter() - t0:.2f}s wall")
