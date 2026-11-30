#!/usr/bin/env bash
# Fast Twin installer (Ubuntu 22.04+, Python 3.12, uv).
#   bash install.sh                 # venv + pinned deps + Real2Sim2Real checkout + doctor
#   bash install.sh --with-wbc      # + GR00T-WBC ONNX nets (base_mode: wbc, parity test P4)
# Env: FAST_TWIN_R2S2R=/path/to/real2sim2real to reuse an existing checkout.
#      FAST_TWIN_VENV=/path/to/venv (default ./.venv).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TP="${FAST_TWIN_THIRD_PARTY:-$HERE/third_party}"
[[ -z "${FAST_TWIN_THIRD_PARTY:-}" && -d "$HERE/../third_party/real2sim2real" ]] && TP="$(cd "$HERE/../third_party" && pwd)"
R2S2R_URL=https://github.com/aasthaverma27/real2sim2real.git
R2S2R_COMMIT=1cf3f54b8fea524b9c1eebc585bfb0f3e60ace66        # tested
WBC_URL=https://github.com/NVlabs/GR00T-WholeBodyControl.git
WBC_COMMIT=b042411                                             # = Real2Sim2Real's pin
WITH_WBC=0
for a in "$@"; do [[ "$a" == "--with-wbc" ]] && WITH_WBC=1; done

command -v uv >/dev/null || { echo "installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
command -v git-lfs >/dev/null || git lfs version >/dev/null 2>&1 || { echo "ERROR: git-lfs required (sudo apt install git-lfs)"; exit 1; }

VENV="${FAST_TWIN_VENV:-$HERE/.venv}"
echo "== Python env ($VENV, Python 3.12, requirements.lock)"
cd "$HERE"
[[ -x "$VENV/bin/python" ]] || uv venv --python 3.12 "$VENV"
uv pip sync --python "$VENV/bin/python" requirements.lock

if [[ -z "${FAST_TWIN_R2S2R:-}" ]]; then
  mkdir -p "$TP"
  if [[ ! -d "$TP/real2sim2real/.git" ]]; then
    echo "== Real2Sim2Real (read-only source of scenes, robot, cameras)"
    git clone "$R2S2R_URL" "$TP/real2sim2real"
  fi
  if [[ "$(git -C "$TP/real2sim2real" rev-parse HEAD)" != "$R2S2R_COMMIT" ]]; then
    git -C "$TP/real2sim2real" checkout -q "$R2S2R_COMMIT"
    git -C "$TP/real2sim2real" lfs pull --include="scenes/**,assets/**" || true
  fi
  export FAST_TWIN_R2S2R="$TP/real2sim2real"
fi

if [[ "$WITH_WBC" == 1 ]]; then
  echo "== GR00T-WholeBodyControl ONNX nets (NVIDIA Open Model License)"
  if [[ ! -d "$TP/gr00t_wbc_src/.git" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none "$WBC_URL" "$TP/gr00t_wbc_src"
  fi
  NETS="$TP/gr00t_wbc_src/decoupled_wbc/sim2mujoco/resources/robots/g1/policy"
  if [[ "$(git -C "$TP/gr00t_wbc_src" rev-parse HEAD)" == "$WBC_COMMIT"* ]] && \
     [[ -n "$(find "$NETS" -name '*.onnx' -size +100k 2>/dev/null)" ]]; then
    echo "   already at $WBC_COMMIT with ONNX nets"
  else
    git -C "$TP/gr00t_wbc_src" checkout -q "$WBC_COMMIT"
    git -C "$TP/gr00t_wbc_src" lfs pull --include="decoupled_wbc/sim2mujoco/resources/robots/g1/policy/*.onnx"
  fi
  echo "export RS_WBC_MODELS=$TP/gr00t_wbc_src/decoupled_wbc/sim2mujoco/resources/robots/g1/policy" > "$HERE/.env.wbc"
fi

echo "== Build model caches"
MUJOCO_GL=egl "$VENV/bin/python" - <<'PY'
import sys; sys.path.insert(0, ".")
from fast_twin import FastTwin
for c in ["g1_dex1.yaml", "g1_dex3.yaml", "g1_mixed.yaml"]:
    s = FastTwin(c, render=False); print("built", c, f"{s.build_time_s:.1f}s")
PY
bash "$HERE/doctor.sh"
