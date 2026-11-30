"""Gripper swap by config only: Dex1-1, Dex3, mixed, generic parallel."""
import numpy as np
import pytest

from fast_twin import FastTwin

ARM = ["kLeftShoulderPitch", "kLeftShoulderRoll", "kLeftShoulderYaw", "kLeftElbow",
       "kLeftWristRoll", "kLeftWristPitch", "kLeftWristYaw"]
ARM_R = [n.replace("Left", "Right") for n in ARM]
HAND_L = [f"left_hand_{j}" for j in ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]]
HAND_R = [f"right_hand_{j}" for j in ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]]


@pytest.fixture(scope="module", params=["g1_dex3.yaml", "g1_mixed.yaml", "g1_parallel.yaml"])
def gsim(request):
    s = FastTwin(request.param, render=False)
    yield request.param, s
    s.close()


def test_native_layout(gsim):
    cfg, s = gsim
    expected = {"g1_dex3.yaml": ARM + HAND_L + ARM_R + HAND_R,                     # 28-D, R2S2R order
                "g1_mixed.yaml": ARM + ["kLeftGripper"] + ARM_R + HAND_R,          # 22-D interleaved
                "g1_parallel.yaml": ARM + ARM_R + ["kLeftGripper", "kRightGripper"]}[cfg]
    assert s.native_layout() == expected
    s.reset(seed=0)
    v = s.get_native_state()
    q, g = s.split_native(v)
    assert np.array_equal(s.join_native(q, g), v) and np.allclose(q, s.q_home, atol=1e-6)


def test_open_close(gsim):
    cfg, s = gsim
    s.reset(seed=0)
    s.command(gripper_u=0.0, duration_s=1.0)
    st = s.get_robot_state()["grippers"]
    assert all(v["u"] < 0.1 for v in st.values()), st
    s.command(gripper_u=1.0, duration_s=1.0)
    st = s.get_robot_state()["grippers"]
    assert all(v["u"] > 0.9 for v in st.values()), st


def test_dex3_raw_command():
    s = FastTwin("g1_dex3.yaml", render=False)
    s.reset(seed=0)
    raw = np.array([0.2, 0.3, 0.5, -0.4, -0.4, -0.3, -0.3])
    s.command(gripper_native={"left": raw}, duration_s=1.5)
    assert np.allclose(s.get_robot_state()["grippers"]["left"]["native"], raw, atol=0.08)


def test_wrist_cameras_follow_config(gsim):
    cfg, s = gsim
    m = s.model
    for a in ("left", "right"):
        cid = m.camera(f"wrist_{a}").id
        assert m.body(m.cam_bodyid[cid]).name == f"{a}_wrist_yaw_link"   # R2S2R mount


@pytest.mark.parametrize("config,target", [("g1_dex1.yaml", "apple"), ("g1_dex3.yaml", "mango"),
                                           ("g1_parallel.yaml", "apple"), ("g1_mixed.yaml", "grapes")])
def test_t1_example_succeeds(config, target):
    """Acceptance 4: the scripted T1 example succeeds with each gripper config
    (a scripted baseline, so: at least 2 of 6 seeds)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import t1_pick_place as T
    s = FastTwin(config, render=False)
    ok = sum(T.run_episode(s, seed, verbose=False, target=target)[0] for seed in range(6))
    assert ok >= 2, ok
