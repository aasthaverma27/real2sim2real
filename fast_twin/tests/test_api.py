import numpy as np


def test_reset_obs(sim):
    obs = sim.reset(seed=1, task="T1_fruit_to_basket")
    assert obs["instruction"]
    assert set(obs["images"]) == {"head_left", "head_right", "wrist_left", "wrist_right"}
    st = obs["state"]
    assert st["q"].shape == (14,) and st["dq"].shape == (14,)
    assert np.allclose(st["q"], sim.q_home, atol=1e-6)
    assert set(st["tcp"]) == {"left", "right"}
    for a in ("left", "right"):
        assert abs(st["grippers"][a]["u"] - 1.0) < 1e-3
    objs = obs["objects"]
    tgt = sim.task_vars["target"]
    assert not objs[tgt]["parked"] and objs["basket"]["id"] == 2


def test_command_reaches_target(sim):
    sim.reset(seed=2)
    q = sim.q_home.copy()
    q[0] -= 0.3
    q[7] -= 0.3
    res = sim.command(arm_q=q, duration_s=1.5, compensate_sag=True)
    sim.step(15)
    assert res["aborted_reason"] is None
    assert np.max(np.abs(sim.get_robot_state()["q"] - q)) < 0.03


def test_command_partial_and_hold(sim):
    sim.reset(seed=2)
    q_r = sim.q_home[7:].copy()
    q_r[3] += 0.2
    res = sim.command(arm_q={"right": q_r}, duration_s=1.0, compensate_sag=True)
    assert res["aborted_reason"] is None
    sim.step(15)
    st = sim.get_robot_state()["q"]
    assert np.max(np.abs(st[7:] - q_r)) < 0.03
    assert np.max(np.abs(st[:7] - sim.q_home[:7])) < 0.03


def test_raw_targets_sag_like_the_real_arm(sim):
    """No gravity compensation (GR00T-WBC): raw targets sag; the home pose is held."""
    sim.reset(seed=2)
    sim.step(50)
    assert np.abs(sim.get_robot_state()["q"] - sim.q_home).max() < 1e-4
    q = sim.q_home.copy()
    q[3] = -0.2                                        # left elbow
    sim.command(arm_q=q, duration_s=1.5)
    sim.step(25)
    assert sim.get_robot_state()["q"][3] > -0.18       # sags under gravity
    sim.command(arm_q=q, duration_s=1.5, compensate_sag=True)
    sim.step(25)
    assert abs(sim.get_robot_state()["q"][3] + 0.2) < 0.01


def test_joint_limit_rejected(sim):
    sim.reset(seed=0)
    q = sim.q_home.copy()
    q[3] = sim.q_hi[3] + 0.5
    t0 = sim.data.time
    res = sim.command(arm_q=q, duration_s=1.0)
    assert res["aborted_reason"] == "joint_limit"
    assert sim.data.time == t0            # nothing simulated


def test_until_and_timeout(sim):
    sim.reset(seed=0)
    res = sim.command(arm_q=sim.q_home, duration_s=1.0, until=lambda s: s.data.time > 0.2)
    assert res["aborted_reason"] is None and res["sim_time"] < 0.3
    res = sim.command(arm_q=sim.q_home, duration_s=0.2, until=lambda s: False)
    assert res["aborted_reason"] == "timeout"


def test_gripper_u_and_native(sim):
    sim.reset(seed=0)
    sim.command(gripper_u={"left": 0.0, "right": 0.5}, duration_s=0.8)
    st = sim.get_robot_state()["grippers"]
    assert st["left"]["u"] < 0.02 and abs(st["right"]["u"] - 0.5) < 0.02
    assert 0.004 < st["left"]["width"] < 0.008                 # fully closed: 5.8 mm pad gap
    sim.command(gripper_native={"left": 1.0}, duration_s=0.8)
    assert sim.get_robot_state()["grippers"]["left"]["u"] > 0.98


def test_native_layout_roundtrip(sim):
    names = sim.native_layout()
    assert names == ["kLeftShoulderPitch", "kLeftShoulderRoll", "kLeftShoulderYaw", "kLeftElbow",
                     "kLeftWristRoll", "kLeftWristPitch", "kLeftWristYaw", "kRightShoulderPitch",
                     "kRightShoulderRoll", "kRightShoulderYaw", "kRightElbow", "kRightWristRoll",
                     "kRightWristPitch", "kRightWristYaw", "kLeftGripper", "kRightGripper"]
    v = np.r_[np.linspace(-0.3, 0.3, 14), 1.0, 0.0]
    q, g = sim.split_native(v)
    assert np.array_equal(sim.join_native(q, g), v)


def test_render_modes(sim):
    sim.reset(seed=1)
    im = sim.render(["head_left"], ["rgb", "depth", "seg"])["head_left"]
    assert im["rgb"].dtype == np.uint8 and im["rgb"].shape == (480, 640, 3)
    assert im["depth"].dtype == np.float32 and 0.2 < np.median(im["depth"]) < 3.0
    assert im["seg"].dtype == np.int32
    ids = set(np.unique(im["seg"]))
    assert {0, 2, 3} <= ids                          # table, basket, plate visible
    assert sim.registry.get(sim.task_vars["target"])["id"] in ids
    hidden = [e["id"] for e in sim.registry.entries if sim.get_object_states()[e["name"]]["parked"]]
    assert not (set(hidden) & ids)                    # parked objects are not rendered
    assert im["K"].shape == (3, 3) and im["T_world_cam"].shape == (4, 4)


def test_episode_log(sim):
    sim.reset(seed=4)
    sim.command(arm_q=sim.q_home, duration_s=0.2)
    sim.task_success()
    log = sim.episode_log()
    assert log["seed"] == 4 and log["task"] == "T1_fruit_to_basket"
    assert len(log["commands"]) == 1 and log["outcome"] is not None
    import json
    json.dumps(log)
