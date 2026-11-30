"""FastTwinPool: N isolated Fast Twin instances in separate processes.

    pool = FastTwinPool(n=8, config="g1_dex1.yaml")
    obs  = pool.reset(seeds=range(8), task="T1_fruit_to_basket")      # list of 8 obs
    res  = pool.command([{"arm_q": q, "duration_s": 1.5}] * 8)        # per-instance kwargs
    blobs = pool.get_state(); pool.set_state(blobs)
    pool.close()

Calls are sent to every instance before any reply is awaited, so instances run
concurrently. No shared state, ports, domain ids or temp dirs between instances.
"""
from __future__ import annotations

import atexit
import os
from concurrent.futures import ThreadPoolExecutor

from .client import start_server, wait_ready


def cpu_order(cpus=None):
    """CPUs ordered for pinning one instance each: one hardware thread per physical
    core first (fastest cores first, e.g. P-cores before E-cores), SMT siblings last."""
    cpus = sorted(cpus or os.sched_getaffinity(0))
    def read(c, f, default):
        try:
            return open(f"/sys/devices/system/cpu/cpu{c}/{f}").read().strip()
        except OSError:
            return default
    first, rest, seen = [], [], set()
    for c in cpus:
        sib = read(c, "topology/thread_siblings_list", str(c))
        (rest if sib in seen else first).append(c)
        seen.add(sib)
    freq = lambda c: -int(read(c, "cpufreq/cpuinfo_max_freq", "0") or 0)
    return sorted(first, key=freq) + sorted(rest, key=freq)


class FastTwinPool:
    def __init__(self, n=8, config="g1_dex1.yaml", render=True, python=None, pin_cpus=True,
                 env=None, timeout_s=600.0):
        cpus = cpu_order() if pin_cpus else None
        # processes are launched from THIS thread (their parent-death signal is
        # bound to the spawning thread), then awaited concurrently
        self.procs = [start_server(config, python, render, cpus[i % len(cpus)] if cpus else None, env)
                      for i in range(n)]
        with ThreadPoolExecutor(n) as ex:
            self.clients = list(ex.map(lambda p: wait_ready(p, timeout_s), self.procs))
        self.n = n
        atexit.register(self.close)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.clients[i]

    def call(self, method, args_list=None, kwargs_list=None):
        """Call `method` on every instance with per-instance args/kwargs."""
        args_list = args_list or [()] * self.n
        kwargs_list = kwargs_list or [{}] * self.n
        for c, a, k in zip(self.clients, args_list, kwargs_list):
            c.send(method, *a, **k)
        out, err = [], None
        for c in self.clients:
            try:
                out.append(c.recv())
            except Exception as e:      # drain every reply before raising
                out.append(e)
                err = err or e
        if err:
            raise err
        return out

    def broadcast(self, method, *args, **kwargs):
        return self.call(method, [args] * self.n, [kwargs] * self.n)

    # batched API ----------------------------------------------------------
    def reset(self, seeds, task="T1_fruit_to_basket", options=None):
        seeds = list(seeds)
        opts = options if isinstance(options, list) else [options or {}] * self.n
        return self.call("reset", kwargs_list=[{"seed": int(s), "task": task, "options": o}
                                               for s, o in zip(seeds, opts)])

    def command(self, kwargs_list):
        if isinstance(kwargs_list, dict):
            kwargs_list = [kwargs_list] * self.n
        return self.call("command", kwargs_list=kwargs_list)

    def render(self, cameras=None, modes=None):
        return self.broadcast("render", cameras, modes)

    def get_state(self):
        return self.broadcast("get_state")

    def set_state(self, blobs):
        return self.call("set_state", args_list=[(b,) for b in blobs])

    def evaluate(self, preds_list):
        if preds_list and not isinstance(preds_list[0], list):
            preds_list = [preds_list] * self.n
        return self.call("evaluate", args_list=[(p,) for p in preds_list])

    def close(self):
        for c in getattr(self, "clients", []):
            c.shutdown()
        for p in getattr(self, "procs", []):
            try:
                p.wait(timeout=10)
            except Exception:
                p.kill()
        self.clients, self.procs = [], []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
