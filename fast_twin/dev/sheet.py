"""contact sheet of a session: python dev/sheet.py SESSION N [view] [t0 t1]"""
import sys, json, numpy as np, mujoco
from PIL import Image
sys.path.insert(0, ".")
from shoe import core as C, render as RD
sess, N = sys.argv[1], int(sys.argv[2]); view = sys.argv[3] if len(sys.argv) > 3 else "front"
w = C.World(sess, render=False); w.meta = json.loads((w.dir / "meta.json").read_text()); w._load_frame()
T, Q = RD.frames(str(w.dir))
t0 = float(sys.argv[4]) if len(sys.argv) > 4 else T[0]; t1 = float(sys.argv[5]) if len(sys.argv) > 5 else T[-1]
idx = [int(np.argmin(abs(T - t))) for t in np.linspace(t0, t1, N)]
m = w.m; d = mujoco.MjData(m); r = mujoco.Renderer(m, 300, 400)
c = mujoco.MjvCamera(); c.lookat[:] = w.to_world([0.30, 0.0, 0.80]); yaw = np.degrees(w.meta["frame"]["yaw"])
c.distance, c.elevation, c.azimuth = {"front": (1.15, -35, 180 + yaw), "side": (1.0, -20, 120 + yaw), "side2": (1.0, -20, 240 + yaw), "top": (0.9, -85, 180 + yaw)}[view]
ims = []
for i in idx:
    d.qpos[:] = Q[i]; mujoco.mj_forward(m, d); r.update_scene(d, camera=c); im = r.render().copy()
    ims.append(im)
cols = 4; rows = [np.hstack(ims[k:k + cols] + [np.zeros_like(ims[0])] * (cols - len(ims[k:k + cols]))) for k in range(0, len(ims), cols)]
Image.fromarray(np.vstack(rows)).save(f"dev/out/sheet_{sess}_{view}.png"); print([round(float(T[i]), 1) for i in idx])
