import numpy as np


def test_fk_matches_sim(sim):
    sim.reset(seed=0)
    f = sim.fk(None, "tcp_left")
    st = sim.get_robot_state()
    assert np.allclose(f["pos"], st["tcp"]["left"]["world"]["pos"], atol=1e-9)
    fb = sim.fk(None, "tcp_left", ref="base")
    assert np.allclose(fb["pos"], st["tcp"]["left"]["base"]["pos"], atol=1e-9)


def test_jacobian_finite_difference(sim):
    sim.reset(seed=0)
    q = sim.q_home.copy() + 0.1
    for frame, arm in (("tcp_left", "left"), ("tcp_right", "right")):
        J = sim.jacobian(q, frame)
        eps = 1e-6
        p0 = sim.fk(q, frame)["pos"]
        for i in range(14):
            dq = q.copy()
            dq[i] += eps
            num = (sim.fk(dq, frame)["pos"] - p0) / eps
            assert np.allclose(num, J[:3, i], atol=1e-4), (frame, i)
        J7 = sim.jacobian(q[sim.arm_slice[arm]], frame, arm=arm)
        assert np.allclose(J7, J[:, sim.arm_slice[arm]])


def test_fk_does_not_touch_state(sim):
    sim.reset(seed=0)
    before = sim.data.qpos.copy()
    sim.fk(sim.q_home + 0.3, "tcp_left")
    sim.jacobian(sim.q_home + 0.3, "tcp_left")
    sim.check_collision(sim.q_home + 0.3)
    assert np.array_equal(before, sim.data.qpos)


def test_check_collision(sim):
    sim.reset(seed=0)
    assert sim.check_collision(sim.q_home) == []
    q = sim.q_home.copy()
    q[0] = -1.2          # left arm swung up/forward ...
    q[3] = 0.0
    lo = sim.joint_limits()
    assert len(lo["lower"]) == 14


def test_ik_reference(sim):
    from fast_twin.ik import solve_ik
    sim.reset(seed=0)
    target = sim.fk(None, "tcp_left")["pos"] + [0.05, -0.03, -0.05]
    q, info = solve_ik(sim, "left", target, axis=("x", [1, 0, 0]))
    assert info["pos_err"] < 2e-3


def test_camera_projection_table_plane(sim):
    """Unproject depth with K, T_world_cam: table-top pixels must land on the plane
    (checks intrinsics incl. principal point, extrinsics and metric depth)."""
    sim.reset(seed=1)
    tb = sim.registry.get("table")
    top = sim.data.xpos[tb["body"]][2] + tb["aabb"][1][2]
    for cam in ("head_left", "head_right", "head_pinhole"):
        im = sim.render([cam], ["depth", "seg"])[cam]
        K, T, D, S = im["K"], im["T_world_cam"], im["depth"], im["seg"]
        v, u = np.where(S == tb["id"])
        z = D[v, u]
        X = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z, np.ones_like(z)])
        e = (T @ X)[2] - top
        e = e[np.abs(e) < 0.05]
        assert np.median(np.abs(e)) < 1e-3, cam


def test_camera_principal_point_x(sim):
    """Table edge pixels unproject onto the table's rectangular boundary (x sign)."""
    import cv2
    sim.reset(seed=1)
    tb = sim.registry.get("table")
    d = sim.data
    R, x0 = d.xmat[tb["body"]].reshape(3, 3), d.xpos[tb["body"]]
    hi = tb["aabb"][1]
    for cam in ("head_left", "head_right"):
        im = sim.render([cam], ["depth", "seg"])[cam]
        K, T, D, S = im["K"], im["T_world_cam"], im["depth"], im["seg"]
        mask = (S == tb["id"]).astype(np.uint8)
        edge = (mask - cv2.erode(mask, np.ones((3, 3), np.uint8))) > 0
        bg = cv2.dilate((S == -1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        v, u = np.where(edge & bg)
        z = D[v, u]
        X = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z, np.ones_like(z)])
        L = ((T @ X)[:3].T - x0) @ R
        err = np.minimum(np.abs(np.abs(L[:, 0]) - hi[0]), np.abs(np.abs(L[:, 1]) - hi[1]))
        assert np.median(err) < 0.006, cam
