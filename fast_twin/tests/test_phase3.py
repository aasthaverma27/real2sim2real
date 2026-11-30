import numpy as np
import pytest

from tests.test_parity import _have_wbc


def test_reachable_workspace(sim):
    sim.reset(seed=0)
    ws = sim.reachable_workspace("left", n=300)
    assert ws["n_valid"] > 100 and ws["points"].shape == (ws["n_valid"], 3)
    lo, hi = ws["aabb"]
    assert hi[0] > 0.3 and lo[2] < 0.0 < hi[2]                    # reaches forward, above/below pelvis
    assert np.mean(ws["points"][:, 1]) > 0                          # left arm: mostly the left side


def test_command_stream_matches_targets(sim):
    sim.reset(seed=0, options={"layout": False})
    q = np.repeat(sim.get_robot_state()["q_setpoint"][None], 60, 0)
    q[:, 3] += np.linspace(0, 0.3, 60)
    meas = sim.command_stream(q)
    assert meas.shape == (60, 14) and meas[-1, 3] > meas[0, 3] + 0.2


@pytest.mark.skipif(not _have_wbc(), reason="needs onnxruntime + GR00T WBC ONNX nets")
def test_wbc_mode_stands_and_restores():
    from fast_twin import FastTwin
    s = FastTwin("g1_dex1_wbc.yaml", render=False)
    s.reset(seed=1)
    z0 = s.data.xpos[s.root_body][2]
    assert 0.70 < z0 < 0.78                                          # the WBC's own stance height
    s.step(100)
    assert abs(s.data.xpos[s.root_body][2] - z0) < 0.01             # balances, does not fall
    blob = s.get_state()
    q = s.q_home.copy()
    q[0] -= 0.4
    s.command(arm_q=q, duration_s=1.0)
    a = s.data.qpos.copy()
    s.set_state(blob)
    s.command(arm_q=q, duration_s=1.0)
    assert np.array_equal(a, s.data.qpos)                            # WBC history is in the state
