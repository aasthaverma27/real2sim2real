"""Render a session's logged frames (30 fps qpos) to MP4: python -m shoe.render <session> [out.mp4] [--views front,head]"""
from __future__ import annotations

import glob
import os
import subprocess
import sys

import mujoco
import numpy as np

from . import core as C


def frames(d):
    fs = sorted(glob.glob(os.path.join(d, "frames_*.npz")))
    T, Q = [], []
    for f in fs:
        z = np.load(f)
        T.append(z["t"])
        Q.append(z["qpos"])
    return np.concatenate(T), np.concatenate(Q)


def main():
    sess = sys.argv[1]
    w = C.World(sess, render=False)
    w.meta = __import__("json").loads((w.dir / "meta.json").read_text())
    w._load_frame()
    out = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else str(w.dir / "episode.mp4")
    views = "front,side,head"
    for a in sys.argv:
        if a.startswith("--views="):
            views = a.split("=", 1)[1]
    views = views.split(",")
    T, Q = frames(str(w.dir))
    m = w.m
    d = mujoco.MjData(m)
    H, W = 360, 480
    r = mujoco.Renderer(m, H, W)
    look = w.to_world([0.30, 0.0, 0.80])
    cams = {}
    for v in views:
        if v == "head":
            cams[v] = "head_left"
            continue
        c = mujoco.MjvCamera()
        c.lookat[:] = look
        yaw = np.degrees(w.meta["frame"]["yaw"])
        c.distance, c.elevation, c.azimuth = {"front": (1.25, -35, 180 + yaw), "side": (1.1, -25, 120 + yaw),
                                              "top": (1.0, -80, 180 + yaw)}[v]
        cams[v] = c
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W * len(cams)}x{H}",
                             "-r", "30", "-i", "-", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], stdin=subprocess.PIPE)
    import json as _j
    from PIL import Image, ImageDraw
    segs = []
    mp = w.dir / "motion.jsonl"
    if mp.exists():
        for line in mp.read_text().splitlines():
            e = _j.loads(line)
            segs.append((e["t_end"], f"{e['arm']} arm: {e['what']}"))
    title = os.environ.get("RENDER_TITLE", sess)
    for t, q in zip(T, Q):
        cap = next((c for te, c in segs if t <= te + 1e-6), "")
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        ims = []
        for v, c in cams.items():
            r.update_scene(d, camera=c)
            ims.append(r.render())
        im = Image.fromarray(np.hstack(ims))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
        dr.text((6, 5), f"{title}   t={t:5.1f}s   {cap}", fill=(255, 255, 255))
        proc.stdin.write(np.asarray(im).tobytes())
    proc.stdin.close()
    proc.wait()
    print(out, len(Q), "frames")


if __name__ == "__main__":
    main()
