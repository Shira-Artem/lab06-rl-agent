import subprocess
import sys
import tomllib

from packaging.requirements import Requirement

from lab06.common import ROOT


def test_requirements_match_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    expected = project["dependencies"] + project["optional-dependencies"]["dev"]
    actual = [
        line
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith(("#", "-", " "))
    ]

    def normalize(value):
        return str(Requirement(value)).lower()

    assert set(map(normalize, actual)) == set(map(normalize, expected))
    assert "box2d" not in " ".join(actual).lower()


def test_tensorboard_cli_available():
    result = subprocess.run(
        [sys.executable, "-m", "tensorboard.main", "--version"], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert "2.20.0" in result.stdout
