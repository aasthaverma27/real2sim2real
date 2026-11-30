"""Render the hand in a given finger pose from 3 views: python dev/view_hand.py out.png '{"thumb_0":..}' [arm]"""
import sys, json, numpy as np, mujoco
from PIL import Image
from fast_twin import FastTwin
s = FastTwin("g1_dex3_shoe.yaml", render=False); m = s.model
s.reset(0, task=None); d = mujoco.MjData(m); d.qpos[:] = s.data.qpos
arm = sys.argv[3] if len(sys.argv) > 3 else "right"
for k, x in json.loads(sys.argv[2]).items():
    d.qpos[m.joint(f"{arm}_hand_{k}_joint").qposadr[0]] = x
mujoco.mj_forward(m, d)
c = d.site_xpos[m.site(f"tcp_{arm}").id]
r = mujoco.Renderer(m, 400, 400); ims = []
opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]
for az, el in ((180, -10), (90, -10), (180, -80)):
    cam = mujoco.MjvCamera(); cam.lookat[:] = c; cam.distance = 0.35; cam.azimuth = az; cam.elevation = el
    r.update_scene(d, cam, opt); ims.append(r.render())
Image.fromarray(np.hstack(ims)).save(sys.argv[1]); print("tcp", c)
