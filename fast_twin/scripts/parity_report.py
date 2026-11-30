"""Run parity checks P1-P5 and write docs/parity_report.{json,md}.
P4 runs in both base modes (needs onnxruntime + the GR00T ONNX nets)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_twin import FastTwin                 # noqa: E402
from fast_twin.parity import checks as C       # noqa: E402


def main():
    rep = {"date": time.strftime("%Y-%m-%d %H:%M")}
    sim = FastTwin("g1_dex1.yaml", render=False)
    rep["P1"] = C.p1_kinematics(sim, n=200)
    rep["P2"] = C.p2_layout(sim, seeds=range(50))
    rep["P3"] = C.p3_cameras(FastTwin("g1_dex1_r2s2r_cameras.yaml", render=False), sim)
    rep["P5"] = C.p5_layouts()
    for cfg in ("g1_dex3_wbc.yaml", "g1_dex3.yaml"):
        s = FastTwin(cfg, render=False)
        r = C.p4_dynamics(s, n=10)
        rc = C.p4_dynamics(s, n=10, z_range=(0.0, 0.06))
        g = C.p4_grasps(s, seeds=range(10))
        rep[f"P4[{cfg}]"] = {"free_tcp_rmse_mm": np.round(np.array(r["tcp_rmse_m"]) * 1e3, 1).tolist(),
                             "contact_tcp_rmse_mm": np.round(np.array(rc["tcp_rmse_m"]) * 1e3, 1).tolist(),
                             "grasp_agree": f"{g['agree']}/{g['n']}", "grasp_rows": g["rows"],
                             "pass": bool(r["pass_tcp"] and max(rc["tcp_rmse_m"]) <= 0.01 and g["pass"])}
    (ROOT / "docs").mkdir(exist_ok=True)
    json.dump(rep, open(ROOT / "docs/parity_report.json", "w"), indent=1, default=float)
    lines = ["# Parity report (Fast Twin vs Real2Sim2Real)", "", f"Generated {rep['date']}.", "",
             "| test | result | criterion | pass |", "|---|---|---|---|"]
    lines.append(f"| P1 kinematics (200 random configs, 15 links + 5 cameras) | max {rep['P1']['max_pos_mm']:.4f} mm, "
                 f"{rep['P1']['max_rot_deg']:.6f} deg | <= 1 mm, 0.1 deg | {rep['P1']['pass']} |")
    lines.append(f"| P2 layout (50 seeds, r2s2r_matched) | {rep['P2']['identical']}/{rep['P2']['n']} identical | identical | {rep['P2']['pass']} |")
    lines.append(f"| P3 cameras (r2s2r_fovy intrinsics) | max {rep['P3']['max_px']:.2e} px | <= 1 px | {rep['P3']['pass']} |")
    for k, v in rep.items():
        if k.startswith("P4"):
            lines.append(f"| {k} TCP RMSE free / table-contact | max {max(v['free_tcp_rmse_mm'])} / "
                         f"{max(v['contact_tcp_rmse_mm'])} mm; grasps agree {v['grasp_agree']} | <= 10 mm; >= 9/10 | {v['pass']} |")
    lines.append(f"| P5 native layouts 16-D / 28-D | exact round trip, names match | exact | {rep['P5']['pass']} |")
    (ROOT / "docs/parity_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
