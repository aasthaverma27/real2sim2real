import numpy as np


def _grasp(sim, seed=1):
    """Hand-place a gripper around the target and close it (no IK dependency)."""
    sys_path = __import__("sys").path
    from pathlib import Path
    sys_path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import t1_pick_place as T
    sim.reset(seed=seed, options={"target": "apple"})
    g, cd = T.grasp_plan(sim, "apple")
    arm = "left" if sim._to_base(g)[1] > 0 else "right"
    q = sim.get_robot_state()["q"][sim.arm_slice[arm]]
    q, _ = T.move_tcp(sim, arm, g + [0, 0, 0.12], q, 1.5, {arm: 1.0}, 5, cd)
    q, _ = T.move_tcp(sim, arm, g, q, 1.0, {arm: 1.0}, 4, cd, settle=0.3)
    sim.command(gripper_u={arm: 0.0}, duration_s=0.8)
    q, _ = T.move_tcp(sim, arm, g + [0, 0, 0.15], q, 1.2, {arm: 0.0}, 4, cd)
    return arm


def test_grasp_detect_and_drop_fault(sim):
    for seed in range(6):                   # scripted grasp: use the first seed that holds
        arm = _grasp(sim, seed=seed)
        ok, oid = sim.is_grasping(arm)
        if ok:
            break
    assert ok and sim.registry.name_of(oid) == "apple"
    assert sim.evaluate([("grasped", "apple", arm), ("lifted", "apple", 5)])["all"]
    sim.inject("drop_grasped", arm=arm)
    sim.step(30)
    assert not sim.is_grasping(arm)[0]
    assert not sim.evaluate([("lifted", "apple", 5)])["all"]


def test_fail_next_close(sim):
    sim.reset(seed=1)
    sim.inject("fail_next_close", arm="left")
    sim.command(gripper_u={"left": 0.0}, duration_s=0.6)
    assert sim.get_robot_state()["grippers"]["left"]["u"] > 0.95       # close ignored
    sim.command(gripper_u={"left": 0.0}, duration_s=0.6)
    assert sim.get_robot_state()["grippers"]["left"]["u"] < 0.05       # next one works


def test_displace_and_perturb(sim):
    sim.reset(seed=1, options={"target": "kiwi"})
    p0 = sim.get_object_states()["basket"]["pos"].copy()
    info = sim.inject("displace", obj="basket", dx=0.03, dy=-0.02, dyaw=0.2)
    sim.step(10)
    p1 = sim.get_object_states()["basket"]["pos"]
    assert np.allclose(p1[:2] - p0[:2], [0.03, -0.02], atol=0.005)
    info = sim.inject("perturb_object_pose", obj="kiwi", sigma=0.01)
    assert "dx" in info
    assert any(f["fault"] == "displace" for f in sim.episode_log()["faults"])
