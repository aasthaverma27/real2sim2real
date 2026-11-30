"""Pure-Python client for a Fast Twin server (deps: pyzmq, msgpack, numpy).

    from fast_twin.client import FastTwinClient, spawn_server
    sim, proc = spawn_server("g1_dex1.yaml")         # or FastTwinClient("tcp://127.0.0.1:5555")
    obs = sim.reset(seed=1, task="T1_fruit_to_basket")
    res = sim.command(arm_q=q14, duration_s=1.5, until=["grasped(apple)"])   # until: predicates
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import zmq

from .wire import decode, encode

REPO = Path(__file__).resolve().parents[1]


class RemoteError(RuntimeError):
    pass


class FastTwinClient:
    def __init__(self, endpoint: str, timeout_s: float = 600.0, copy_arrays: bool = False):
        """copy_arrays=False: numpy arrays in results are read-only zero-copy views
        (fast for images); pass True to get writeable copies."""
        self.endpoint = endpoint
        self.copy_arrays = copy_arrays
        self._ctx = zmq.Context.instance()
        self._timeout_ms = int(timeout_s * 1000)
        self._connect()

    def _connect(self):
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
        self._sock.connect(self.endpoint)

    # split send/recv so a pool can overlap many instances
    def send(self, method, *args, **kwargs):
        self._sock.send_multipart(encode({"method": method, "args": list(args), "kwargs": kwargs}),
                                  copy=False)

    def recv(self):
        try:
            frames = self._sock.recv_multipart(copy=False)
        except zmq.Again:
            self._sock.close()
            self._connect()               # REQ socket is unusable after a timeout
            raise TimeoutError(f"no reply from {self.endpoint}")
        out = decode([f.bytes if i == 0 else f for i, f in enumerate(frames)], copy=self.copy_arrays)
        if not out["ok"]:
            raise RemoteError(out["error"] + "\n" + out.get("traceback", ""))
        return out["result"]

    def call(self, method, *args, **kwargs):
        self.send(method, *args, **kwargs)
        return self.recv()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: self.call(name, *a, **k)

    def shutdown(self):
        try:
            self.call("shutdown")
        except Exception:
            pass
        self._sock.close()


def start_server(config="g1_dex1.yaml", python=None, render=True, cpu=None, env=None,
                 endpoint="auto"):
    """Launch a server process (non-blocking). Call from a long-lived thread: the
    server's parent-death signal is tied to the thread that spawns it."""
    cmd = [python or sys.executable, "-m", "fast_twin.server", "--config", str(config),
           "--endpoint", endpoint]
    if not render:
        cmd.append("--no-render")
    if cpu is not None:
        cmd += ["--cpu", str(cpu)]
    e = dict(os.environ)
    e.setdefault("MUJOCO_GL", "egl")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        e.setdefault(v, "1")
    # fixed glibc mmap threshold: large image buffers are mmapped and returned on
    # free instead of fragmenting the heap (keeps long-running servers flat)
    e.setdefault("MALLOC_MMAP_THRESHOLD_", "1048576")
    e["PYTHONPATH"] = str(REPO) + os.pathsep + e.get("PYTHONPATH", "")
    e.update(env or {})
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=None, env=e, text=True,
                            cwd=str(REPO))


def wait_ready(p, timeout_s=600.0, startup_timeout_s=300.0):
    """Block until a started server prints its endpoint; returns a client."""
    import select
    import time
    t_end = time.time() + startup_timeout_s
    while True:
        r, _, _ = select.select([p.stdout], [], [], max(0.0, t_end - time.time()))
        if not r:
            p.kill()
            raise TimeoutError("server did not start")
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(f"server exited with code {p.wait()}")
        if line.startswith("FAST_TWIN_READY "):
            p.stdout.close()          # nothing else is read; never let a full pipe block it
            return FastTwinClient(line.split()[1], timeout_s=timeout_s)


def spawn_server(config="g1_dex1.yaml", python=None, render=True, cpu=None, env=None,
                 endpoint="auto", timeout_s=600.0, startup_timeout_s=300.0):
    """Start `python -m fast_twin.server` in a new process; returns (client, Popen).
    `python` may be another interpreter/venv (the server needs MuJoCo; the client
    does not)."""
    p = start_server(config, python, render, cpu, env, endpoint)
    return wait_ready(p, timeout_s, startup_timeout_s), p
