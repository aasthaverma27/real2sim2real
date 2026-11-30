import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")


@pytest.fixture(scope="session")
def sim():
    from fast_twin import FastTwin
    s = FastTwin("g1_dex1.yaml", render=True)
    yield s
    s.close()
