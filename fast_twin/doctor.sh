#!/usr/bin/env bash
# Fast Twin environment check. Exit code = number of FAILed checks.
HERE="$(cd "$(dirname "$0")" && pwd)"
[[ -f "$HERE/.env.wbc" ]] && source "$HERE/.env.wbc"
cd "$HERE"
VENV="${FAST_TWIN_VENV:-$HERE/.venv}"
MUJOCO_GL="${MUJOCO_GL:-egl}" "$VENV/bin/python" - <<'PY'
import os, shutil, subprocess, sys, time
sys.path.insert(0, ".")
fails = 0
def check(name, ok, info="", warn=False):
    global fails
    tag = "OK  " if ok else ("WARN" if warn else "FAIL")
    fails += (not ok) and not warn
    print(f"[{tag}] {name:42s} {info}")
check("python 3.12", sys.version_info[:2] == (3, 12), sys.version.split()[0], warn=True)
try:
    import mujoco, numpy, zmq, msgpack, cv2, yaml
    check("mujoco 3.12.0 (same as Real2Sim2Real)", mujoco.__version__ == "3.12.0", mujoco.__version__)
except Exception as e:
    check("core imports", False, repr(e))
from fast_twin.util import r2s2r_root
try:
    root = r2s2r_root()
    c = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    check("Real2Sim2Real checkout", True, f"{root} @ {c[:10]}")
    xml = root / "scenes/new_table_env/mujoco/wbc/scene_wbc.xml"
    check("R2S2R scenes (git lfs pulled)", xml.exists() and (root / "scenes/new_table_env/mujoco/assets").is_dir())
except Exception as e:
    check("Real2Sim2Real checkout", False, str(e))
try:
    import onnxruntime
    from fast_twin.wbc import find_wbc_models
    check("GR00T WBC nets (base_mode: wbc, P4)", True, str(find_wbc_models()))
except Exception as e:
    check("GR00T WBC nets (base_mode: wbc, P4)", False, "optional: install.sh --with-wbc", warn=True)
smi = shutil.which("nvidia-smi")
if smi:
    g = subprocess.run([smi, "--query-gpu=name,memory.used,memory.total,driver_version", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    check("NVIDIA GPU", bool(g), g)
else:
    check("NVIDIA GPU", False, "nvidia-smi not found: rendering falls back to OSMesa (MUJOCO_GL=osmesa)", warn=True)
try:
    from fast_twin import FastTwin
    t = time.perf_counter(); s = FastTwin("g1_dex1.yaml", render=True); tb = time.perf_counter() - t
    check("build/load model", True, f"{tb:.2f} s")
    s.reset(seed=0)
    t = time.perf_counter(); mujoco.mj_step(s.model, s.data, nstep=2000); rtf = 4.0 / (time.perf_counter() - t)
    check("physics speed (>= 20x real time)", rtf >= 20, f"{rtf:.1f}x  (load avg {os.getloadavg()[0]:.1f})", warn=True)
    im = s.render(["head_left"], ["rgb", "depth", "seg"])["head_left"]
    check(f"headless render ({os.environ.get('MUJOCO_GL')})", im["rgb"].mean() > 5 and im["seg"].max() >= 0)
    s.close()
except Exception as e:
    check("simulator smoke test", False, repr(e))
cache = os.path.expanduser(os.environ.get("FAST_TWIN_CACHE", "~/.cache/fast_twin"))
os.makedirs(cache, exist_ok=True)
free = shutil.disk_usage(cache).free / 2**30
check("model cache disk space (>= 3 GiB free)", free >= 3, f"{cache}: {free:.0f} GiB free", warn=True)
mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES") / 2**30
check("free RAM for an 8-instance pool (~7 GiB)", mem >= 7, f"{mem:.0f} GiB available", warn=True)
print(f"\n{fails} check(s) failed")
sys.exit(fails)
PY
