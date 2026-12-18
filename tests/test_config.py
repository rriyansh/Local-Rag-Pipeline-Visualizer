import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(("name", "value"), [
    ("TOP_K", "5.5"),
    ("TOP_K", "6"),
    ("MAX_DISTANCE", "0"),
    ("MAX_DISTANCE", "nan"),
    ("OLLAMA_TIMEOUT", "-1"),
    ("OLLAMA_TIMEOUT", "inf"),
])
def test_invalid_numeric_environment_points_to_the_correct_setting(name, value):
    env = {**os.environ, "TOP_K": "3", "MAX_DISTANCE": "0.5", "OLLAMA_TIMEOUT": "120", name: value}
    result = subprocess.run(
        [sys.executable, "-c", "import config"], env=env,
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0
    assert f"{name} must be" in result.stderr
