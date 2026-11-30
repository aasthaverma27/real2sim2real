"""Assemble the Fast Twin MjModel from a scene MJCF + robot description + grippers.

Steps (all on an MjSpec, Real2Sim2Real files are only read):
  1. load the scene MJCF (it contains the robot and the objects)
  2. weld the robot base, freeze legs/waist at a fixed stance, drop all actuators
  3. per arm: strip the default hand, attach the configured gripper module
  4. add arm position actuators (PD) + gravity compensation
  5. rename cameras, set camera intrinsics, physics options
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .grippers import make_gripper
from .util import axis_angle_quat, load_yaml, quat_mul, r2s2r_root


# sign convention of MuJoCo's principal offset vs OpenCV (cx - W/2, cy - H/2);
# verified by tests/test_camera.py (projection of known points)
PP_SIGN = (-1.0, -1.0)


@dataclass
class BuildInfo:
    spec: mujoco.MjSpec
    grippers: dict
    arm_joints: dict
    scene_dir: object
    base_pose: tuple
    frozen: dict = field(default_factory=dict)
    camera_cfg: dict = field(default_factory=dict)


def _freeze_joint(spec, j, angle):
    """Weld a hinge at `angle`: rotate its body frame about the joint axis."""
    b = j.parent
    if j.type == mujoco.mjtJoint.mjJNT_HINGE and angle != 0.0:
        # rotate the body frame about the joint axis through the joint anchor
        R = np.zeros(9)
        q_rel = axis_angle_quat(j.axis, angle)
        mujoco.mju_quat2Mat(R, np.asarray(b.quat, float))
        R = R.reshape(3, 3)
        anchor = np.asarray(j.pos, float)
        # child frame = parent * T(anchor) * Rot * T(-anchor)
        R_rel = np.zeros(9)
        mujoco.mju_quat2Mat(R_rel, q_rel)
        R_rel = R_rel.reshape(3, 3)
        b.pos = np.asarray(b.pos, float) + R @ (anchor - R_rel @ anchor)
        b.quat = quat_mul(np.asarray(b.quat, float), q_rel)
    spec.delete(j)


def build_spec(cfg: dict, grippers=None) -> BuildInfo:
    root = r2s2r_root()
    sc = cfg["scene"]
    scene_dir = root / sc["r2s2r_scene"]
    spec = mujoco.MjSpec.from_file(str(scene_dir / sc["mjcf"]))
    rc = cfg["robot"]

    # ---- scene edits: drop unused scene bodies, attach extra object MJCFs
    for bn in sc.get("delete_bodies", []):
        b = spec.body(bn)
        if b is not None:
            spec.delete(b)
    for xf in sc.get("extra_mjcf", []):
        from .util import resolve
        xp = resolve(xf)
        child = mujoco.MjSpec.from_file(str(xp))
        child.meshdir = str(xp.parent)
        child.texturedir = str(xp.parent)
        excl = [(ex.bodyname1, ex.bodyname2) for ex in child.excludes]
        spec.attach(child, frame=spec.worldbody.add_frame(), prefix="")
        have = {(ex.bodyname1, ex.bodyname2) for ex in spec.excludes}
        for b1, b2 in excl:
            if (b1, b2) not in have:
                spec.add_exclude(bodyname1=b1, bodyname2=b2)

    # ---- physics options
    ph = cfg.get("physics", {})
    spec.option.timestep = ph.get("timestep", spec.option.timestep)
    integ = {"euler": mujoco.mjtIntegrator.mjINT_EULER,
             "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
             "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
             "rk4": mujoco.mjtIntegrator.mjINT_RK4}
    if "integrator" in ph:
        spec.option.integrator = integ[ph["integrator"]]
    if "cone" in ph:
        spec.option.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
                            "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[ph["cone"]]
    if "impratio" in ph:
        spec.option.impratio = float(ph["impratio"])
    if "noslip_iterations" in ph:
        spec.option.noslip_iterations = int(ph["noslip_iterations"])
    # island sleeping: bodies at rest skip computation (big win with many resting
    # objects). Arms are marked never-sleep below; sleeping objects wake on contact.
    if ph.get("sleep", True):
        spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        if ph.get("sleep_tolerance"):
            spec.option.sleep_tolerance = ph["sleep_tolerance"]
    mhv = ph.get("max_hull_vert")
    if mhv:
        for me in spec.meshes:
            me.maxhullvert = int(mhv)

    # ---- base: weld
    pelvis = spec.body(rc["root_body"])
    wbc_mode = rc.get("base_mode", "fixed") == "wbc"
    fj = spec.joint(rc["free_joint"])
    if fj is not None and not wbc_mode:
        spec.delete(fj)
    bp = rc.get("base_pose", {})
    measured = None
    if bp.get("source") == "measured":
        from .util import resolve
        import json as _json
        allm = _json.loads(resolve(bp["file"]).read_text())
        measured = allm.get(cfg["scene"].get("stance_from", cfg["scene"]["name"]))
        if measured is None:
            raise KeyError(f"no measured WBC stance for scene {cfg['scene']['name']!r} in {bp['file']}")
        pelvis.pos = measured["pelvis_pos"]
        pelvis.quat = measured["pelvis_quat"]
    if bp.get("pos") is not None:
        pelvis.pos = bp["pos"]
    if bp.get("quat") is not None:
        pelvis.quat = bp["quat"]
    if bp.get("z") is not None:
        p = list(pelvis.pos)
        p[2] = bp["z"]
        pelvis.pos = p
    frozen_cfg = dict(rc.get("frozen_joints", {}))
    if measured is not None:
        frozen_cfg.update(measured["joints"])

    # ---- actuators: drop all (re-added below for what we drive)
    for a in list(spec.actuators):
        spec.delete(a)
    for x in list(spec.sensors) + list(spec.keys):   # reference removed joints
        spec.delete(x)

    # ---- freeze legs / waist (fixed base) or drive them with the WBC (base_mode: wbc)
    frozen = {}
    pats = [re.compile(r) for r in rc.get("freeze_regex", [])]
    if wbc_mode:
        from .wbc import descriptor
        dsc = descriptor(rc)
        kp_w, kd_w = dsc["wbc"]["kp"], dsc["wbc"]["kd"]
        for i, n in enumerate(dsc["body_joints"][:int(dsc["wbc"]["n_act"])]):
            jn = n + "_joint"
            j = spec.joint(jn)
            act = spec.add_actuator(name=f"ft_wbc_{jn}", target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            act.set_to_position(kp=float(kp_w[i]), kv=float(kd_w[i]))
            act.ctrlrange = list(j.range)
            act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            if j.actfrcrange[1] > j.actfrcrange[0]:
                act.forcerange = list(j.actfrcrange)
                act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        pelvis.sleep = mujoco.mjtSleepPolicy.mjSLEEP_NEVER
    for j in list(spec.joints):
        if wbc_mode:
            break
        if j.name in frozen_cfg or any(p.search(j.name) for p in pats):
            ang = float(frozen_cfg.get(j.name, 0.0))
            frozen[j.name] = ang
            _freeze_joint(spec, j, ang)

    # ---- grippers
    grippers = dict(grippers or {})
    for arm in rc["arm_order"]:
        g = grippers.get(arm) or make_gripper(cfg["grippers"][arm], arm, rc)
        g.strip(spec)
        g.build(spec)
        grippers[arm] = g

    # ---- arm actuators (PD) + gravity compensation
    kp, kd = rc["arm_kp"], rc["arm_kd"]
    arm_joints = {}
    for arm in rc["arm_order"]:
        names = rc["arms"][arm]["joints"]
        arm_joints[arm] = names
        for i, jn in enumerate(names):
            j = spec.joint(jn)
            act = spec.add_actuator(name=f"ft_{jn}", target=jn,
                                    trntype=mujoco.mjtTrn.mjTRN_JOINT)
            act.set_to_position(kp=float(kp[i]), kv=float(kd[i]))
            fr = list(j.actfrcrange) if j.actfrclimited != mujoco.mjtLimited.mjLIMITED_FALSE \
                and j.actfrcrange[1] > j.actfrcrange[0] else None
            if fr:
                act.forcerange = fr
                act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
                # joint-level limit would double count with actuatorgravcomp off
            act.ctrlrange = list(j.range)
            act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    for arm in rc["arm_order"]:                       # actuated trees never sleep
        if not wbc_mode:                              # (wbc: one tree rooted at the pelvis)
            spec.joint(rc["arms"][arm]["joints"][0]).parent.sleep = mujoco.mjtSleepPolicy.mjSLEEP_NEVER
    gc = float(rc.get("gravcomp", 1.0))
    if gc:
        for arm in rc["arm_order"]:
            first = spec.joint(rc["arms"][arm]["joints"][0]).parent
            stack = [first]
            while stack:
                b = stack.pop()
                b.gravcomp = gc
                stack.extend(b.bodies)

    for b1, b2 in rc.get("contact_exclude", []):
        spec.add_exclude(bodyname1=b1, bodyname2=b2)

    # ---- cameras
    for old, new in rc.get("cameras", {}).get("rename", {}).items():
        c = spec.camera(old)
        if c is not None:
            c.name = new

    # spawn pose (home) + base pose
    base_pose = (np.array(pelvis.pos, float), np.array(pelvis.quat, float))
    return BuildInfo(spec=spec, grippers=grippers, arm_joints=arm_joints,
                     scene_dir=scene_dir, base_pose=base_pose, frozen=frozen)


def camera_K(cam_cfg: dict, mode: str = "calib", fovy_default=None):
    """K (3x3) per configured camera at its output resolution (see below)."""
    root = r2s2r_root()
    Ks = {}
    for name, cc in cam_cfg.items():
        W, H = cc.get("resolution", [640, 480])
        calib = load_yaml(root / "calib" / cc["calib"]) if cc.get("calib") else None
        if mode == "calib" and calib:
            K0 = np.array(calib["K"], float)
            sx, sy = W / calib["image_width"], H / calib["image_height"]
            K = np.array([[K0[0, 0] * sx, 0, K0[0, 2] * sx],
                          [0, K0[1, 1] * sy, K0[1, 2] * sy], [0, 0, 1]])
        else:
            w0, h0 = (calib["image_width"], calib["image_height"]) if calib else (W, H)
            fovy = cc.get("fovy", (fovy_default or {}).get(name, 53.35))
            f0 = 0.5 * h0 / np.tan(np.radians(fovy) / 2)
            K = np.array([[f0 * W / w0, 0, W / 2], [0, f0 * H / h0, H / 2], [0, 0, 1]])
        Ks[name] = K
    return Ks


def build_model(cfg: dict, cache: bool = True):
    """Compile (or load from the .mjb cache) the model for a config.
    Returns (model, grippers, K). The cache key covers the config, MuJoCo version
    and source files, so a stale cache is never used."""
    import hashlib
    import json
    import os
    from pathlib import Path
    from .grippers import make_gripper
    from .util import PKG_ROOT
    rc = cfg["robot"]
    grippers = {a: make_gripper(cfg["grippers"][a], a, rc) for a in rc["arm_order"]}
    mode = cfg.get("render", {}).get("intrinsics", "calib")
    root = r2s2r_root()
    scene_xml = root / cfg["scene"]["r2s2r_scene"] / cfg["scene"]["mjcf"]
    # only what shapes the compiled model (not every source file: edits elsewhere
    # must not invalidate the cache)
    srcs = [scene_xml, PKG_ROOT / "fast_twin/builder.py", PKG_ROOT / "fast_twin/util.py",
            PKG_ROOT / "fast_twin/wbc.py"] + \
        sorted((PKG_ROOT / "fast_twin/grippers").glob("*.py")) + \
        sorted((PKG_ROOT / "assets").rglob("*.*")) + \
        [__import__("fast_twin.util", fromlist=["resolve"]).resolve(x) for x in cfg["scene"].get("extra_mjcf", [])]
    def _norm(x):
        if isinstance(x, dict):
            return {str(k): _norm(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_norm(v) for v in x]
        return x
    h = hashlib.sha256(json.dumps(_norm(cfg), sort_keys=True, default=str).encode())
    h.update(mujoco.__version__.encode())
    for s in srcs:
        st = s.stat()
        h.update(f"{s}:{st.st_size}:{st.st_mtime_ns}".encode())
    cdir = Path(os.environ.get("FAST_TWIN_CACHE", Path.home() / ".cache" / "fast_twin"))
    path = cdir / f"{h.hexdigest()[:24]}.mjb"
    if cache and path.exists():
        try:
            model = mujoco.MjModel.from_binary_path(str(path))
            os.utime(path)                            # LRU bookkeeping
            K = camera_K(cfg.get("cameras", {}), mode)
            return model, grippers, K
        except Exception:                             # truncated/corrupt (e.g. disk full): rebuild
            try:
                path.unlink()
            except OSError:
                pass
    bi = build_spec(cfg, grippers=grippers)
    K = set_camera_intrinsics(bi.spec, cfg.get("cameras", {}), mode)
    # offscreen framebuffer only as large as the largest camera (VRAM per instance)
    res = [c.get("resolution", [640, 480]) for c in cfg.get("cameras", {}).values()] or [[640, 480]]
    rc_ = cfg.get("render", {})
    bi.spec.visual.global_.offwidth = int(rc_.get("offwidth", max(r[0] for r in res)))
    bi.spec.visual.global_.offheight = int(rc_.get("offheight", max(r[1] for r in res)))
    bi.spec.visual.quality.offsamples = int(rc_.get("msaa_samples", 4))
    model = bi.spec.compile()
    del bi
    if cache:
        cdir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        try:
            mujoco.mj_saveModel(model, str(tmp), None)
            mujoco.MjModel.from_binary_path(str(tmp))   # verify before publishing
            os.replace(tmp, path)                       # atomic: safe with parallel builds
        except Exception:                               # e.g. disk full: run uncached
            try:
                tmp.unlink()
            except OSError:
                pass
        prune_cache(cdir)
    return model, grippers, K


def prune_cache(cdir, keep=None):
    """Keep only the most recently used compiled models (each is ~0.4 GB).
    $FAST_TWIN_CACHE_MAX (default 6) sets how many."""
    import os
    keep = int(keep or os.environ.get("FAST_TWIN_CACHE_MAX", 6))
    import time
    files = sorted(cdir.glob("*.mjb"), key=lambda p: p.stat().st_mtime, reverse=True)
    stale_tmp = [f for f in cdir.glob("*.tmp*") if time.time() - f.stat().st_mtime > 600]
    for f in files[keep:] + stale_tmp:
        try:
            f.unlink()
        except OSError:
            pass


def set_camera_intrinsics(spec, cam_cfg: dict, mode: str = "calib"):
    """Give each configured camera the measured intrinsics at its output resolution.

    The VLA client resizes the published stream (e.g. 768x432) to 640x480 with
    cv2.resize; that is an anisotropic scaling of K, reproduced here exactly by a
    MuJoCo camera with sensorsize + two focal lengths + principal point.
    Returns {cam: K (3x3) at output resolution}.
    """
    root = r2s2r_root()
    Ks = {}
    for name, cc in cam_cfg.items():
        cam = spec.camera(name)
        if cam is None:
            continue
        W, H = cc.get("resolution", [640, 480])
        calib = load_yaml(root / "calib" / cc["calib"]) if cc.get("calib") else None
        if mode == "calib" and calib:
            K0 = np.array(calib["K"], float)
            w0, h0 = calib["image_width"], calib["image_height"]
            sx, sy = W / w0, H / h0
            K = np.array([[K0[0, 0] * sx, 0, K0[0, 2] * sx],
                          [0, K0[1, 1] * sy, K0[1, 2] * sy], [0, 0, 1]])
        else:   # Real2Sim2Real style: fovy only, square pixels at native, centred
            w0, h0 = (calib["image_width"], calib["image_height"]) if calib else (W, H)
            fovy = cc.get("fovy", cam.fovy)
            f0 = 0.5 * h0 / np.tan(np.radians(fovy) / 2)
            sx, sy = W / w0, H / h0
            K = np.array([[f0 * sx, 0, W / 2], [0, f0 * sy, H / 2], [0, 0, 1]])
        # sensor in pixel units: sensorsize = (W, H), focal in pixels
        cam.resolution = [W, H]
        cam.sensor_size = [W, H]
        # MuJoCo principal point: offset of the principal point from the sensor
        # centre, in the same units, +y up (image y is down)
        cam.focal_length = [K[0, 0], K[1, 1]]
        cam.principal_length = [PP_SIGN[0] * (K[0, 2] - W / 2), PP_SIGN[1] * (K[1, 2] - H / 2)]
        Ks[name] = K
    return Ks
