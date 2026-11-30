"""One Fast Twin instance behind a ZeroMQ REP socket.

    python -m fast_twin.server --config g1_dex1.yaml [--endpoint auto|tcp://..|ipc]

Prints `FAST_TWIN_READY <endpoint>` on stdout once listening. Ports and IPC
paths are auto-assigned, so any number of servers can coexist. The server exits
when its parent process dies (Linux PDEATHSIG) or on `shutdown`.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import tempfile
import traceback

ALLOWED = {
    "reset", "command", "command_native", "step", "render", "observe", "get_state", "set_state",
    "get_robot_state", "get_object_states", "evaluate", "task_success", "track", "inject",
    "fk", "jacobian", "joint_limits", "check_collision", "native_layout", "get_native_state",
    "split_native", "join_native", "is_grasping", "episode_log", "camera_names",
    "reachable_workspace", "command_stream", "sag_offset",
}


def _die_with_parent():
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)    # PR_SET_PDEATHSIG
    except Exception:
        pass


def _trim():
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def info(sim):
    return {"arms": sim.arms, "joint_names": sim.jnames, "native_layout": sim.native_layout(),
            "cameras": sim.camera_names(), "ctrl_dt": sim.ctrl_dt, "dt": sim.dt,
            "grippers": {a: g.type_name for a, g in sim.grippers.items()},
            "objects": sim.registry.public(), "scene": sim.cfg["scene"]["name"],
            "q_home": sim.q_home, "pid": os.getpid()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="g1_dex1.yaml")
    ap.add_argument("--endpoint", default="auto")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--cpu", type=int, default=None, help="pin to this CPU core")
    a = ap.parse_args(argv)
    _die_with_parent()
    if a.cpu is not None:
        try:
            os.sched_setaffinity(0, {a.cpu})
        except Exception:
            pass
    os.environ.setdefault("MUJOCO_GL", "egl")
    import zmq
    from .wire import decode, encode
    from .sim import FastTwin
    from .tasks import list_tasks

    sim = FastTwin(a.config, render=not a.no_render)
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    tmpdir = None
    if a.endpoint == "auto":
        port = sock.bind_to_random_port("tcp://127.0.0.1")
        endpoint = f"tcp://127.0.0.1:{port}"
    elif a.endpoint == "ipc":
        tmpdir = tempfile.mkdtemp(prefix="fast_twin_")
        endpoint = f"ipc://{tmpdir}/sock"
        sock.bind(endpoint)
    else:
        endpoint = a.endpoint
        sock.bind(endpoint)
    print(f"FAST_TWIN_READY {endpoint}", flush=True)
    try:                     # the parent stops reading stdout: never block on it
        sys.stdout = open(os.devnull, "w")
    except OSError:
        pass

    n_req = 0
    while True:
        frames = sock.recv_multipart(copy=False)
        try:
            req = decode([f.bytes if i == 0 else f for i, f in enumerate(frames)], copy=True)
            meth, args, kw = req["method"], req.get("args", []), req.get("kwargs", {})
            if meth == "shutdown":
                sock.send_multipart(encode({"ok": True, "result": None}))
                break
            if meth == "ping":
                res = "pong"
            elif meth == "info":
                res = info(sim)
            elif meth == "list_tasks":
                res = list_tasks()
            elif meth in ALLOWED:
                if meth == "command" and isinstance(kw.get("until"), list):
                    preds = kw["until"]
                    kw["until"] = lambda s, p=preds: s.evaluate(p)["all"]
                if meth == "set_state" and args and not isinstance(args[0], bytes):
                    args[0] = bytes(args[0])
                res = getattr(sim, meth)(*args, **kw)
            else:
                raise AttributeError(f"method {meth!r} not available over RPC")
            out = {"ok": True, "result": res}
        except Exception as e:   # report, keep serving
            out = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        try:
            sock.send_multipart(encode(out), copy=False)
        except Exception as e:
            sock.send_multipart(encode({"ok": False, "error": f"unserialisable result: {e}"}))
        out = res = None
        n_req += 1
        if n_req % 50 == 0:                    # hand freed heap pages back to the OS
            _trim()
    sim.close()
    sock.close()
    if tmpdir:
        try:
            os.unlink(f"{tmpdir}/sock")
            os.rmdir(tmpdir)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
