"""Small shared helpers: paths, config loading, quaternion math."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

PKG_ROOT = Path(__file__).resolve().parent.parent          # repo root (configs/, assets/)
CONFIG_DIR = PKG_ROOT / "configs"
TASK_DIR = PKG_ROOT / "tasks"


def r2s2r_root() -> Path:
    """Real2Sim2Real checkout (read-only). $FAST_TWIN_R2S2R overrides."""
    env = os.environ.get("FAST_TWIN_R2S2R")
    cands = [Path(env)] if env else []
    cands += [PKG_ROOT / "third_party" / "real2sim2real",
              PKG_ROOT.parent / "third_party" / "real2sim2real",
              PKG_ROOT.parent]                                  # in-tree: fast_twin/ inside the Real2Sim2Real repo
    for c in cands:
        if (c / "scenes").is_dir():
            return c.resolve()
    raise FileNotFoundError(
        "Real2Sim2Real checkout not found; set FAST_TWIN_R2S2R or run install.sh")


def resolve(path: str | Path, base: Path = CONFIG_DIR) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    for b in (base, CONFIG_DIR, PKG_ROOT):
        if (b / p).exists():
            return (b / p).resolve()
    return (base / p).resolve()


def load_yaml(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(config) -> dict:
    """Top-level config: dict or path. Sub-files (robot, scene, grippers,
    predicates) given as paths are loaded and inlined."""
    if isinstance(config, (str, Path)):
        path = resolve(config)
        cfg = load_yaml(path)
        base = path.parent
    else:
        cfg, base = dict(config), CONFIG_DIR
    if "extends" in cfg:
        parent = load_config(resolve(cfg.pop("extends"), base))
        cfg = deep_merge(parent, cfg)
    for key in ("robot", "scene", "predicates"):
        if isinstance(cfg.get(key), str):
            cfg[key] = load_yaml(resolve(cfg[key], base))
    gr = cfg.get("grippers", {})
    for arm, g in list(gr.items()):
        if isinstance(g, str):
            gr[arm] = load_yaml(resolve(g, base))
        elif isinstance(g, dict) and "file" in g:
            gr[arm] = deep_merge(load_yaml(resolve(g["file"], base)),
                                 {k: v for k, v in g.items() if k != "file"})
    return cfg


# ---------------------------------------------------------------- quaternions (w, x, y, z)
def quat_mul(a, b):
    w0, x0, y0, z0 = a
    w1, x1, y1, z1 = b
    return np.array([w0*w1 - x0*x1 - y0*y1 - z0*z1, w0*x1 + x0*w1 + y0*z1 - z0*y1,
                     w0*y1 - x0*z1 + y0*w1 + z0*x1, w0*z1 + x0*y1 - y0*x1 + z0*w1])


def axis_angle_quat(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]


def yaw_quat(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def mat_to_quat(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def quat_to_mat(q):
    import mujoco
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def rpy_to_mat(r, p, y):
    """URDF fixed-axis roll-pitch-yaw: R = Rz(y) Ry(p) Rx(r)."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
