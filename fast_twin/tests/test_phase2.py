import hashlib

import numpy as np
import pytest

from fast_twin import FastTwin
from fast_twin.tasks import list_tasks


def _h(s):
    return hashlib.md5(s.data.qpos.tobytes() + s.model.geom_friction.tobytes()
                       + s.model.body_mass.tobytes() + s.model.light_diffuse.tobytes()).hexdigest()


def test_all_tasks_listed():
    assert {"T1_fruit_to_basket", "T2_fruit_to_plate", "T3_two_fruits_ordered",
            "T4_apple_to_basket_new_env", "T5_handover",
            "T6_fruit_to_basket_distractors"} <= set(list_tasks())


def test_train_preset_deterministic_and_logged(sim):
    sim.reset(seed=11, options={"preset": "train"})
    a, log = _h(sim), sim.episode_log()
    sim.reset(seed=12, options={"preset": "train"})
    b = _h(sim)
    sim.reset(seed=11, options={"preset": "train"})
    assert _h(sim) == a != b
    r = log["randomisation"]
    assert {"physics", "visual", "camera_jitter", "latency_ms", "image_noise_std"} <= set(r)
    assert 0.3 <= min(r["physics"]["object_friction"].values()) <= 1.2


def test_nominal_restores_params(sim):
    sim.reset(seed=0, options={"preset": "nominal"})
    nominal = _h(sim)
    sim.reset(seed=5, options={"preset": "train"})
    sim.reset(seed=0, options={"preset": "nominal"})
    assert _h(sim) == nominal


def test_state_restores_randomised_model(sim):
    sim.reset(seed=21, options={"preset": "train"})
    blob = sim.get_state()
    fr = sim.model.geom_friction.copy()
    sim.command(arm_q=sim.q_home - 0.1, duration_s=0.5)
    live = sim.data.qpos.copy()
    sim.reset(seed=3, options={"preset": "train"})          # different params
    sim.set_state(blob)
    assert np.array_equal(sim.model.geom_friction, fr)
    sim.command(arm_q=sim.q_home - 0.1, duration_s=0.5)
    assert np.array_equal(sim.data.qpos, live)


def test_latency_delays_motion(sim):
    q = sim.q_home.copy()
    q[0] -= 0.5
    sim.reset(seed=0, options={"randomize": {"latency": {"ms": [60, 60]}}})
    assert sim.rand.latency_ticks == 3
    sp0 = sim.get_robot_state()["q_setpoint"][0]
    sim.command(arm_q=q, duration_s=0.06)                 # within the latency window
    assert abs(sim.get_robot_state()["q_setpoint"][0] - sp0) < 1e-9
    sim.reset(seed=0)
    sp0 = sim.get_robot_state()["q_setpoint"][0]
    sim.command(arm_q=q, duration_s=0.06)
    assert abs(sim.get_robot_state()["q_setpoint"][0] - sp0) > 1e-4


def test_image_noise_only_rgb(sim):
    sim.reset(seed=0, options={"randomize": {"image_noise": {"gaussian_std": [5, 5]}}})
    a = sim.render(["head_left"], ["rgb", "depth"])["head_left"]
    sim.reset(seed=0)
    b = sim.render(["head_left"], ["rgb", "depth"])["head_left"]
    assert np.abs(a["rgb"].astype(int) - b["rgb"]).mean() > 2
    assert np.array_equal(a["depth"], b["depth"])


def _place(sim, name, xyz):
    e = sim.registry.get(name)
    sim.data.qpos[e["qpos_adr"]:e["qpos_adr"] + 3] = xyz
    sim.data.qvel[e["dof_adr"]:e["dof_adr"] + 6] = 0
    sim._wake()


def test_t2_target_on_table_then_plate(sim):
    for seed in range(5):
        sim.reset(seed=seed, task="T2_fruit_to_plate")
        t = sim.task_vars["target"]
        r = sim.evaluate([("on", t, "table"), ("on", t, "plate")])["results"]
        assert r[f"on({t}, table)"] and not r[f"on({t}, plate)"]
    p = sim.get_object_states()["plate"]["pos"]
    _place(sim, t, p + [0, 0, 0.06])
    sim.step(50)
    assert sim.task_success()["success"]


def test_t3_order(sim):
    sim.reset(seed=2, task="T3_two_fruits_ordered")
    a, b = sim.task_vars["first"], sim.task_vars["second"]
    assert a != b
    bk = sim.get_object_states()["basket"]["pos"]
    _place(sim, b, bk + [0.05, 0, 0.06])           # wrong order first
    sim.step(30)
    _place(sim, a, bk + [-0.06, 0, 0.06])
    sim.step(40)
    r = sim.task_success()
    assert r["results"][f"in({a}, basket)"] and r["results"][f"in({b}, basket)"]
    assert not r["success"]                       # before() fails
    sim.reset(seed=2, task="T3_two_fruits_ordered")
    _place(sim, a, bk + [-0.06, 0, 0.06])
    sim.step(30)
    _place(sim, b, bk + [0.05, 0, 0.06])
    sim.step(40)
    assert sim.task_success()["success"]


def test_t5_requires_both_arms(sim):
    sim.reset(seed=1, task="T5_handover")
    t = sim.task_vars["target"]
    _place(sim, t, sim.get_object_states()["basket"]["pos"] + [0, 0, 0.06])
    sim.step(40)
    r = sim.task_success()
    assert r["results"][f"in({t}, basket)"] and not r["success"]       # no handover happened


def test_t6_distractors_present_and_separate(sim):
    for seed in range(8):
        sim.reset(seed=seed, task="T6_fruit_to_basket_distractors")
        objs = sim.get_object_states()
        present = [n for n, o in objs.items() if not o["parked"] and o["category"] in ("fruit", "toy")]
        assert sim.task_vars["target"] in present
        assert 3 <= len(present) - 1 <= 5 or len(present) - 1 == len(sim.task_vars["distractors"])
        # nothing interpenetrates / gets pushed after settling: no drift over 1 s
        sim.step(50)
        later = sim.get_object_states()
        for n in present:
            assert np.linalg.norm(later[n]["pos"] - objs[n]["pos"]) < 0.005, (seed, n)


def test_t4_new_env():
    s = FastTwin("g1_dex1_new_env.yaml", render=False)
    s.reset(seed=0, task="T4_apple_to_basket_new_env")
    st = s.get_object_states()
    assert s.evaluate(["on(apple, table)"])["all"]
    _place(s, "apple", st["basket"]["pos"] + [0, 0, 0.07])
    s.step(50)
    assert s.task_success()["success"]
    with pytest.raises(ValueError):
        s.reset(seed=0, task="T1_fruit_to_basket")          # wrong scene


def test_sleeping_objects_wake_on_contact(sim):
    """A sleeping object must wake and react when the (always-awake) robot touches it,
    with several other objects asleep around it."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import t1_pick_place as T
    sim.reset(seed=1, task="T6_fruit_to_basket_distractors")
    m, d = sim.model, sim.data
    tgt = sim.registry.get(sim.task_vars["target"])
    tree = m.body_treeid[tgt["body"]]
    for _ in range(100):
        if d.tree_asleep[tree] >= 0:
            break
        sim.step(5)
    assert d.tree_asleep[tree] >= 0, "target never fell asleep"
    n_asleep = sum(d.tree_asleep[m.body_treeid[e["body"]]] >= 0 for e in sim.registry.entries
                   if e["movable"] and e["name"] not in sim._hidden)
    assert n_asleep >= 3
    p0 = d.xpos[tgt["body"]].copy()
    g, cd = T.grasp_plan(sim, tgt["name"])
    arm = "left" if sim._to_base(g)[1] > 0 else "right"
    q = sim.get_robot_state()["q"][sim.arm_slice[arm]]
    top = d.xpos[tgt["body"]][2] + tgt["aabb"][1][2]
    # closed fingers pressed 2 cm into the top of the sleeping object
    q, _ = T.move_tcp(sim, arm, [g[0], g[1], top + 0.08], q, 1.5, {arm: 0.0}, 5, cd)
    q, _ = T.move_tcp(sim, arm, [g[0], g[1], top + 0.033 - 0.02], q, 1.0, {arm: 0.0}, 4, cd)
    assert d.tree_asleep[tree] < 0                                # woken by the contact
    f = sum(c["force_n"] for c in sim.robot_contacts() if c["other"] == tgt["name"])
    assert f > 1.0                       # a real contact force acts on it (it is simulated, not frozen)


def test_server_and_pool_roundtrip():
    from fast_twin.client import spawn_server
    from fast_twin.pool import FastTwinPool
    local = FastTwin("g1_dex1.yaml", render=False)
    c, p = spawn_server(render=False, timeout_s=120)
    try:
        o = c.reset(seed=4, task="T1_fruit_to_basket")
        lo = local.reset(seed=4, task="T1_fruit_to_basket")
        assert np.array_equal(o["state"]["q"], lo["state"]["q"])
        q = np.array(c.info()["q_home"])
        q[0] -= 0.3
        r = c.command(arm_q=q, duration_s=1.0)
        local.command(arm_q=q, duration_s=1.0)
        assert r["aborted_reason"] is None
        assert np.array_equal(c.get_robot_state()["q"], local.get_robot_state()["q"])   # bit-identical
        blob = c.get_state()
        c.set_state(blob)
        r = c.command(arm_q=q, duration_s=0.2, until=["gripper_empty(left)"])
        assert r["ticks"] == 1
    finally:
        c.shutdown()
        p.wait(timeout=20)
    with FastTwinPool(n=3, render=False, timeout_s=120) as pool:
        obs = pool.reset([1, 2, 1])
        assert np.array_equal(obs[0]["objects"]["basket"]["pos"], obs[2]["objects"]["basket"]["pos"])
        assert not np.array_equal(obs[0]["objects"]["basket"]["pos"], obs[1]["objects"]["basket"]["pos"])
        blobs = pool.get_state()
        pool.set_state(blobs[::-1])
        assert len({o for o in pool.broadcast("ping")}) == 1
