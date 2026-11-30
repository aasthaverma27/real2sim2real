"""Parity with Real2Sim2Real (spec section 7). P4 needs onnxruntime + the GR00T
ONNX nets and takes ~1 min: run with `pytest -m slow` (skipped otherwise)."""
import importlib.util
import os

import pytest

from fast_twin import FastTwin
from fast_twin.parity import checks as C


def test_p1_kinematics(sim):
    r = C.p1_kinematics(sim, n=100)
    assert r["pass"], r


def test_p2_layout(sim):
    r = C.p2_layout(sim, seeds=range(15))
    assert r["pass"], [x for x in r["rows"] if not x["identical"]]


def test_p3_cameras():
    a = FastTwin("g1_dex1_r2s2r_cameras.yaml", render=False)
    r = C.p3_cameras(a)
    assert r["pass"], r


def test_p5_layouts():
    r = C.p5_layouts()
    assert r["pass"], r


def _have_wbc():
    if importlib.util.find_spec("onnxruntime") is None:
        return False
    try:
        from fast_twin.wbc import find_wbc_models
        find_wbc_models()
        return True
    except FileNotFoundError:
        return False


@pytest.mark.slow
@pytest.mark.skipif(not _have_wbc(), reason="needs onnxruntime + GR00T WBC ONNX nets")
def test_p4_dynamics_and_grasps_wbc_mode():
    s = FastTwin("g1_dex3_wbc.yaml", render=False)
    r = C.p4_dynamics(s, n=10)
    assert r["pass_tcp"], r["tcp_rmse_m"]
    g = C.p4_grasps(s, seeds=range(10))
    assert g["pass"], g["rows"]
