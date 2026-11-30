"""Measure the pose Real2Sim2Real's whole-body controller stands in, per scene, and
write configs/robots/g1_wbc_stance_measured.json (used by base_pose: measured).

Runs R2S2R's own in-process WBC loop (GR00T balance net) for 12 s from R2S2R's
stand() and averages the last 6 s. Needs onnxruntime + the ONNX nets."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_twin.parity.r2s2r_ref import R2S2RReference   # noqa: E402

out = {}
for scene in sys.argv[1:] or ["new_table_env", "new_env"]:
    r = R2S2RReference(scene=scene)
    B, Q = [], []
    for k in range(600):
        r.tick()
        if k >= 300:
            B.append(r.data.qpos[r.adr["base_q"]:r.adr["base_q"] + 7].copy())
            Q.append(r.data.qpos[r.adr["body_q"]].copy())
    B, Q = np.mean(B, 0), np.mean(Q, 0)
    B[3:] /= np.linalg.norm(B[3:])
    names = r.spec.body_joints
    out[scene] = {"pelvis_pos": B[:3].round(5).tolist(), "pelvis_quat": B[3:].round(6).tolist(),
                  "joints": {n + "_joint": round(float(v), 5) for n, v in zip(names[:15], Q[:15])},
                  "arm_rest_q": np.round(Q[15:29], 5).tolist()}
    print(scene, out[scene]["pelvis_pos"], out[scene]["pelvis_quat"])
dst = Path(__file__).resolve().parents[1] / "configs/robots/g1_wbc_stance_measured.json"
json.dump(out, open(dst, "w"), indent=1)
print("wrote", dst)
