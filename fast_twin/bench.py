"""Fast Twin benchmark (spec section 8). Single-instance metrics now; pool scaling is
added with the pool (phase 2).  Usage: MUJOCO_GL=egl python bench.py [--config ...]"""
import argparse
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import mujoco          # noqa: E402
import numpy as np     # noqa: E402

from fast_twin import FastTwin   # noqa: E402


def vram_by_pid():
    """{pid: MiB} from nvidia-smi's process table (EGL contexts show as type G)."""
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    res = {}
    for line in out.splitlines():
        parts = line.strip("| ").split()
        if len(parts) >= 6 and parts[-1].endswith("MiB") and parts[3].isdigit():
            res[int(parts[3])] = float(parts[-1][:-3])
    return res


def pool_bench(config, n_list=(1, 8), rounds=3):
    from fast_twin.pool import FastTwinPool
    rows = []
    cams = ["head_left", "head_right", "wrist_left", "wrist_right"]
    base = None
    for n in n_list:
        pool = FastTwinPool(n=n, config=config, timeout_s=600)
        pool.reset(range(n))
        pool.render(cams, ["rgb", "depth", "seg"])
        q = np.array(pool[0].info()["q_home"])
        q[[0, 7]] -= 0.4
        t = time.perf_counter()
        for k in range(rounds):
            pool.reset(range(k * n, (k + 1) * n))
            pool.command({"arm_q": q, "duration_s": 3.0})
            pool.render(cams, ["rgb", "depth", "seg"])
        dt = (time.perf_counter() - t) / rounds
        thr = n / dt                                      # episodes-steps per second
        base = base or thr
        vr = vram_by_pid()
        vram = [vr.get(p.pid, float("nan")) for p in pool.procs]
        rss = []
        for p in pool.procs:
            try:
                rss.append(int(open(f"/proc/{p.pid}/status").read().split("VmRSS:")[1].split()[0]) / 1024)
            except Exception:
                rss.append(float("nan"))
        rows.append((f"pool n={n}: reset+3 s motion+4-cam render per round", f"{dt:.3f} s",
                     f"speedup {thr / base:.1f}x (ideal {n}x)"))
        rows.append((f"pool n={n}: VRAM total / per instance",
                     f"{np.nansum(vram):.0f} / {np.nanmean(vram):.0f} MiB", "<= 4096 MiB total for 8"))
        rows.append((f"pool n={n}: RSS per instance (max)", f"{np.nanmax(rss):.0f} MiB",
                     "<= 2048 MiB; pool <= 16 GiB"))
        pool.close()
    return rows


def vram_mb(pid):
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        out += subprocess.run(["nvidia-smi", "--query-graphics-apps=pid,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        return sum(float(l.split(",")[1]) for l in out.strip().splitlines()
                   if l.strip() and int(l.split(",")[0]) == pid)
    except Exception:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="g1_dex1.yaml")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--pool", type=int, nargs="*", default=[1, 8], help="pool sizes ([] to skip)")
    a = ap.parse_args()
    all_cpus = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {sorted(all_cpus)[0]})     # single-instance metrics: 1 core
    except Exception:
        pass
    rows = []
    t = time.perf_counter()
    sim = FastTwin(a.config, render=True)
    rows.append(("build (compile model)", f"{time.perf_counter() - t:.2f} s", ""))
    sim.reset(seed=0)

    # physics only: hold + a moving arm, 1 core
    m, d = sim.model, sim.data
    sim.reset(seed=1)
    n = 5000
    t = time.perf_counter()
    mujoco.mj_step(m, d, nstep=n)
    rtf_hold = n * sim.dt / (time.perf_counter() - t)
    rtfs = []
    for s in range(a.reps):
        sim.reset(seed=s)
        q = sim.q_home.copy()
        q[[0, 7]] -= 0.5
        q[[3, 10]] += 0.3
        t = time.perf_counter()
        sim.command(arm_q=q, gripper_u=0.3, duration_s=3.0)
        rtfs.append(3.0 / (time.perf_counter() - t))
    rows.append(("physics RTF, resting scene (raw mj_step)", f"{rtf_hold:.1f}x", ">= 20x"))
    try:
        from fast_twin.wbc import find_wbc_models
        find_wbc_models()
        sw = FastTwin("g1_dex1_wbc.yaml", render=False)
        wr = []
        for sd in range(3):
            sw.reset(seed=sd)
            qw = sw.q_home.copy()
            qw[[0, 7]] -= 0.5
            t = time.perf_counter()
            sw.command(arm_q=qw, duration_s=3.0)
            wr.append(3.0 / (time.perf_counter() - t))
        rows.append(("physics RTF, base_mode: wbc (balance net in loop)", f"{np.median(wr):.1f}x", "(optional mode)"))
    except Exception as e:
        rows.append(("physics RTF, base_mode: wbc", "skipped", str(e)[:40]))
    rows.append(("physics RTF, 3 s arm motion via command()", f"{np.median(rtfs):.1f}x", ">= 20x"))

    # one tool-level motion + 4-camera RGB+depth+seg at 640x480
    tm = []
    for s in range(a.reps):
        sim.reset(seed=s)
        q = sim.q_home.copy()
        q[[0, 7]] -= 0.4
        t = time.perf_counter()
        sim.command(arm_q=q, duration_s=3.0)
        sim.render(["head_left", "head_right", "wrist_left", "wrist_right"], ["rgb", "depth", "seg"])
        tm.append(time.perf_counter() - t)
    t = time.perf_counter()
    for _ in range(a.reps):
        sim.render(["head_left", "head_right", "wrist_left", "wrist_right"], ["rgb", "depth", "seg"])
    rt = (time.perf_counter() - t) / a.reps
    rows.append(("3 s motion + 4-cam RGB/D/seg 640x480", f"{np.median(tm):.3f} s", "<= 0.25 s"))
    rows.append(("  of which render (4 cams x 3 modes)", f"{rt:.3f} s", ""))

    # reset
    tr = []
    for s in range(a.reps):
        t = time.perf_counter()
        sim.reset(seed=100 + s)
        tr.append(time.perf_counter() - t)
    rows.append(("reset incl. layout randomisation + obs render", f"{np.median(tr):.3f} s", "<= 0.2 s"))
    sim._render_enabled = False
    tr = []
    for s in range(a.reps):
        t = time.perf_counter()
        sim.reset(seed=200 + s)
        tr.append(time.perf_counter() - t)
    sim._render_enabled = True
    rows.append(("reset without images", f"{np.median(tr):.3f} s", ""))

    # state
    tg, ts = [], []
    for _ in range(50):
        t = time.perf_counter()
        b = sim.get_state()
        tg.append(time.perf_counter() - t)
        t = time.perf_counter()
        sim.set_state(b)
        ts.append(time.perf_counter() - t)
    rows.append(("get_state / set_state", f"{np.median(tg) * 1e3:.2f} / {np.median(ts) * 1e3:.2f} ms",
                 "<= 10 ms"))
    rows.append(("state blob size", f"{len(b) / 1024:.1f} KiB", ""))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    rows.append(("RAM (peak RSS, 1 instance)", f"{rss:.0f} MiB", "<= 2048 MiB"))
    rows.append(("VRAM (this process)", f"{vram_by_pid().get(os.getpid(), float('nan')):.0f} MiB",
                 "<= 512 MiB (4 GB / 8)"))
    sim.close()
    if a.pool:
        try:
            os.sched_setaffinity(0, all_cpus)
        except Exception:
            pass
        rows += pool_bench(a.config, a.pool)

    w = max(len(r[0]) for r in rows)
    load = os.getloadavg()[0]
    print(f"\nFast Twin bench  config={a.config}  mujoco={mujoco.__version__}  "
          f"cpus={len(all_cpus)}  load avg={load:.1f}"
          + ("   ** machine busy: timings are pessimistic **" if load > 0.5 * len(all_cpus) else ""))
    for name, val, tgt in rows:
        print(f"  {name:<{w}}  {val:>14}  {tgt}")


if __name__ == "__main__":
    main()
