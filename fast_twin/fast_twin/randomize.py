"""Per-episode domain randomisation: physics, visual, camera extrinsics, image noise,
command latency. All draws are seeded, logged, and part of get_state().

Model parameters are restored to nominal at the start of every reset, then the
preset's ranges are sampled. Presets and ranges live in configs/randomization.yaml.
Object scale randomisation is not done at runtime (MuJoCo mesh geometry is fixed
after compile); see docs/known_limitations.md.
"""
from __future__ import annotations

import numpy as np

from .util import CONFIG_DIR, deep_merge, load_yaml, quat_mul, r2s2r_root


def _u(rng, r):
    return float(rng.uniform(r[0], r[1]))


def load_presets(path=None):
    cfg = load_yaml(path or CONFIG_DIR / "randomization.yaml")
    vis = cfg.get("visual", {})
    for k, v in list(vis.items()):
        if isinstance(v, dict) and v.get("from_r2s2r"):
            base = load_yaml(r2s2r_root() / v["from_r2s2r"])
            vis[k] = deep_merge(base, {kk: vv for kk, vv in v.items() if kk != "from_r2s2r"})
    return cfg


class Randomizer:
    # model arrays touched by randomisation (snapshotted into get_state)
    FIELDS = ["geom_friction", "body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm",
              "light_pos", "light_dir", "light_diffuse", "light_ambient", "light_specular",
              "light_castshadow", "light_cutoff", "mat_rgba", "mat_specular", "mat_shininess",
              "cam_pos", "cam_quat"]

    def __init__(self, sim, presets=None):
        self.sim = sim
        self.cfg = presets or load_presets()
        m = sim.model
        self.nominal = {f: getattr(m, f).copy() for f in self.FIELDS}
        self.nominal_head = (m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy())
        self.obj_geoms = np.array([g for g in range(m.ngeom) if sim.geom_class[g] == 1
                                   and (m.geom_contype[g] or m.geom_conaffinity[g])], int)
        self.pad_geoms = np.array(sorted({g for gr in sim.grippers.values()
                                          for gs in gr.ids.pad_geoms for g in gs}), int)
        self.obj_bodies = [e["body"] for e in sim.registry.entries if e["movable"]]
        self.robot_acts = np.r_[sim.a_ids, [a for g in sim.grippers.values() for a in g.ids.actuators]].astype(int)
        self.cams = [m.camera(c).id for c in sim.K]
        self.latency_ticks = 0
        self.image_noise = 0.0
        self.active = {}

    # ------------------------------------------------------------------
    def restore(self):
        m = self.sim.model
        for f, v in self.nominal.items():
            getattr(m, f)[:] = v
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = self.nominal_head
        self.latency_ticks, self.image_noise = 0, 0.0

    def preset(self, name_or_dict):
        if isinstance(name_or_dict, dict):
            return name_or_dict
        p = self.cfg["presets"].get(name_or_dict)
        if p is None:
            raise KeyError(f"unknown randomisation preset {name_or_dict!r}; "
                           f"have {sorted(self.cfg['presets'])}")
        return p

    def resolve(self, preset, overrides=None):
        """Preset -> concrete sub-configs ({physics: {...}, visual: {...}, ...})."""
        p = dict(self.preset(preset))
        out = {}
        for key in ("layout", "physics", "visual", "camera_jitter", "image_noise", "latency"):
            v = p.get(key)
            if isinstance(v, str):
                v = self.cfg.get(key, {}).get(v)
            out[key] = v
        if overrides:
            out = deep_merge(out, overrides)
        return out

    def apply(self, spec: dict, rngs: dict):
        """spec from resolve(); rngs: {physics, visual} np.random.Generators."""
        self.restore()
        draws = {}
        if spec.get("physics"):
            draws["physics"] = self._physics(spec["physics"], rngs["physics"])
        if spec.get("latency"):
            ms = _u(rngs["physics"], spec["latency"]["ms"])
            self.latency_ticks = int(round(ms / 1000.0 / self.sim.ctrl_dt))
            draws["latency_ms"] = ms
        if spec.get("visual"):
            draws["visual"] = self._visual(spec["visual"], rngs["visual"])
        if spec.get("camera_jitter"):
            draws["camera_jitter"] = self._cameras(spec["camera_jitter"], rngs["visual"])
        if spec.get("image_noise"):
            self.image_noise = _u(rngs["visual"], spec["image_noise"]["gaussian_std"])
            draws["image_noise_std"] = self.image_noise
        self.active = draws
        return draws

    # ------------------------------------------------------------------ physics
    def _physics(self, c, rng):
        m = self.sim.model
        d = {}
        if c.get("object_friction"):
            per_body = {}
            for g in self.obj_geoms:
                b = int(m.geom_bodyid[g])
                if b not in per_body:
                    per_body[b] = _u(rng, c["object_friction"])
                m.geom_friction[g, 0] = per_body[b]
            d["object_friction"] = {self.sim.registry.name_of(self.sim.body_owner[b]): round(v, 4)
                                    for b, v in per_body.items()}
        if c.get("mass_scale"):
            d["mass_scale"] = {}
            for b in self.obj_bodies:
                s = _u(rng, c["mass_scale"])
                m.body_mass[b] = self.nominal["body_mass"][b] * s
                m.body_inertia[b] = self.nominal["body_inertia"][b] * s
                d["mass_scale"][self.sim.registry.name_of(self.sim.body_owner[b])] = round(s, 4)
        if c.get("pad_friction") and len(self.pad_geoms):
            f = _u(rng, c["pad_friction"])
            m.geom_friction[self.pad_geoms, 0] = f
            d["pad_friction"] = f
        if c.get("actuator_gain_scale"):
            s = np.array([_u(rng, c["actuator_gain_scale"]) for _ in self.robot_acts])
            # position actuator: force = kp*ctrl - kp*q - kv*qdot -> scale kp in both
            m.actuator_gainprm[self.robot_acts, 0] = self.nominal["actuator_gainprm"][self.robot_acts, 0] * s
            m.actuator_biasprm[self.robot_acts, 1] = self.nominal["actuator_biasprm"][self.robot_acts, 1] * s
            d["actuator_gain_scale"] = np.round(s, 4).tolist()
        return d

    # ------------------------------------------------------------------ visual
    def _visual(self, c, rng):
        """Real2Sim2Real visual_randomization.yaml semantics (lights, headlight,
        material colour jitter); one look per episode, resampled under the
        brightness guard."""
        m, sim = self.sim.model, self.sim
        tb = sim.registry.get("table")
        aim = sim.data.xpos[tb["body"]] + [0, 0, tb["aabb"][1][2]]
        key_i, spot_i = c.get("key_light_index", 1), c.get("spot_light_index", 2)
        guard = c.get("brightness_guard", [0.0, 1e9])
        for _ in range(50):
            tint = [rng.uniform(*c["color_tint"], size=3) for _ in range(m.nlight)]
            k = c["key_light"]
            el, az = np.radians(_u(rng, k["elevation_deg"])), np.radians(_u(rng, k["azimuth_deg"]))
            kdir = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            kd, ka, ks = _u(rng, k["diffuse"]), _u(rng, k["ambient"]), _u(rng, k["specular"])
            s = c["spot_light"]
            soff = rng.uniform(-s["offset_xy_m"], s["offset_xy_m"], size=2)
            sh = _u(rng, s["height_m"])
            sd, sa, ss = _u(rng, s["diffuse"]), _u(rng, s["ambient"]), _u(rng, s["specular"])
            sc = _u(rng, s["cutoff_deg"])
            sshadow = rng.uniform() < s.get("castshadow_prob", 0.5)
            h = c["headlight"]
            ha, hd = _u(rng, h["ambient"]), _u(rng, h["diffuse"])
            if guard[0] <= kd + sd + hd <= guard[1]:
                break
        for i in range(m.nlight):
            if i == spot_i:
                continue
            m.light_dir[i] = kdir                     # all directional lights follow the key
            scale = kd / max(self.nominal["light_diffuse"][key_i].max(), 1e-6)
            m.light_diffuse[i] = self.nominal["light_diffuse"][i] * scale * tint[i]
            m.light_ambient[i] = ka * tint[i]
            m.light_specular[i] = ks
            m.light_pos[i] = aim - kdir * 3.0
        if spot_i < m.nlight:
            p = aim + np.r_[soff, sh]
            m.light_pos[spot_i] = p
            m.light_dir[spot_i] = (aim - p) / np.linalg.norm(aim - p)
            m.light_diffuse[spot_i] = sd * tint[spot_i]
            m.light_ambient[spot_i] = sa * tint[spot_i]
            m.light_specular[spot_i] = ss
            m.light_cutoff[spot_i] = sc
            m.light_castshadow[spot_i] = sshadow
        m.vis.headlight.ambient[:] = ha
        m.vis.headlight.diffuse[:] = hd
        mats = {}
        default = c.get("default_material")
        for i in range(m.nmat):
            name = m.mat(i).name
            spec_ = next((v for v in c.get("materials", {}).values() if v["match"] in name), None)
            if spec_ is None:
                if default is None or not name.startswith("rs_obj"):
                    continue
                spec_ = default
            b = _u(rng, spec_["brightness"])
            j = rng.uniform(-spec_["channel_jitter"], spec_["channel_jitter"], size=3)
            rgb = np.clip(self.nominal["mat_rgba"][i, :3] * b * (1 + j), 0, 1)
            m.mat_rgba[i, :3] = rgb
            if "specular" in spec_:
                m.mat_specular[i] = _u(rng, spec_["specular"])
            if "shininess" in spec_:
                m.mat_shininess[i] = _u(rng, spec_["shininess"])
            mats[name] = np.round(rgb, 3).tolist()
        return {"key_light": {"elevation_deg": float(np.degrees(el)), "azimuth_deg": float(np.degrees(az)),
                              "diffuse": kd}, "spot_diffuse": sd, "headlight_diffuse": hd,
                "materials": mats}

    def _cameras(self, c, rng):
        m = self.sim.model
        out = {}
        for cid in self.cams:
            dp = rng.uniform(-c["pos_m"], c["pos_m"], size=3)
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax)
            ang = np.radians(rng.uniform(-c["rot_deg"], c["rot_deg"]))
            dq = np.r_[np.cos(ang / 2), np.sin(ang / 2) * ax]
            m.cam_pos[cid] = self.nominal["cam_pos"][cid] + dp
            q = quat_mul(self.nominal["cam_quat"][cid], dq)
            m.cam_quat[cid] = q / np.linalg.norm(q)
            out[m.camera(cid).name] = {"dpos": np.round(dp, 4).tolist(), "drot_deg": float(np.degrees(ang))}
        return out

    def add_image_noise(self, img, rng):
        if self.image_noise <= 0:
            return img
        n = rng.normal(0, self.image_noise, size=img.shape)
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ state
    def snapshot(self):
        m = self.sim.model
        snap = {f: getattr(m, f).tobytes() for f in self.FIELDS}
        snap["head"] = np.r_[m.vis.headlight.ambient, m.vis.headlight.diffuse].astype(np.float64).tobytes()
        snap["latency_ticks"] = self.latency_ticks
        snap["image_noise"] = self.image_noise
        return snap

    def load(self, snap):
        m = self.sim.model
        for f in self.FIELDS:
            arr = getattr(m, f)
            arr[:] = np.frombuffer(snap[f], dtype=arr.dtype).reshape(arr.shape)
        h = np.frombuffer(snap["head"])
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = h[:3], h[3:]
        self.latency_ticks = snap["latency_ticks"]
        self.image_noise = snap["image_noise"]
