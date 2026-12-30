import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def processed():
    if not (ROOT / "data/processed/score.npz").exists():
        pytest.skip("run scripts/prepare.py first")
    return ROOT
