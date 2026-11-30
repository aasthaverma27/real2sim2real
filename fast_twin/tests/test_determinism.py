import hashlib

import numpy as np


def _h(sim):
    return hashlib.md5(sim.data.qpos.tobytes() + sim.data.qvel.tobytes()).hexdigest()


def _episode(sim, seed):
    sim.reset(seed=seed)
    h0 = _h(sim)
    q = sim.q_home.copy()
    q[0] -= 0.3
    q[7] -= 0.3
    sim.command(arm_q=q, gripper_u=0.4, duration_s=1.0)
    return h0, _h(sim)


def test_reset_bit_identical_across_history(sim):
    a = _episode(sim, 3)
    _episode(sim, 7)
    _episode(sim, 11)
    b = _episode(sim, 3)
    assert a == b


def test_reset_identical_fresh_instance(sim):
    from fast_twin import FastTwin
    other = FastTwin("g1_dex1.yaml", render=False)
    assert _episode(sim, 5) == _episode(other, 5)


def test_options_change_layout(sim):
    sim.reset(seed=3, options={"target": "mango"})
    a = sim.get_object_states()["mango"]["pos"].copy()
    assert sim.task_vars["target"] == "mango"
    sim.reset(seed=4, options={"target": "mango"})
    assert not np.allclose(a, sim.get_object_states()["mango"]["pos"])


def test_state_save_restore_exact(sim):
    sim.reset(seed=5)
    sim.step(60)                                    # let resting objects fall asleep
    q = sim.q_home.copy()
    q[0] -= 0.4
    blob = sim.get_state()
    sim.command(arm_q=q, duration_s=1.0, gripper_u=0.3)
    live = sim.data.qpos.copy()
    sim.set_state(blob)
    sim.command(arm_q=q, duration_s=1.0, gripper_u=0.3)
    r1 = sim.data.qpos.copy()
    sim.set_state(blob)
    sim.command(arm_q=q, duration_s=1.0, gripper_u=0.3)
    assert np.array_equal(live, r1) and np.array_equal(r1, sim.data.qpos)


def test_state_restores_task_and_events(sim):
    sim.reset(seed=6, options={"target": "kiwi"})
    blob = sim.get_state()
    sim.reset(seed=9, options={"target": "apple"})
    sim.set_state(blob)
    assert sim.task_vars["target"] == "kiwi"
    assert "in(kiwi, basket)" in sim.observe()["task_meta"]["success"]
