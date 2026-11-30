# Parity report (Fast Twin vs Real2Sim2Real)

Generated 2026-11-20 09:48.

| test | result | criterion | pass |
|---|---|---|---|
| P1 kinematics (200 random configs, 15 links + 5 cameras) | max 0.0000 mm, 0.000005 deg | <= 1 mm, 0.1 deg | True |
| P2 layout (50 seeds, r2s2r_matched) | 50/50 identical | identical | True |
| P3 cameras (r2s2r_fovy intrinsics) | max 5.81e-07 px | <= 1 px | True |
| P4[g1_dex3_wbc.yaml] TCP RMSE free / table-contact | max 3.8 / 4.5 mm; grasps agree 10/10 | <= 10 mm; >= 9/10 | True |
| P4[g1_dex3.yaml] TCP RMSE free / table-contact | max 19.3 / 56.5 mm; grasps agree 8/10 | <= 10 mm; >= 9/10 | False |
| P5 native layouts 16-D / 28-D | exact round trip, names match | exact | True |
