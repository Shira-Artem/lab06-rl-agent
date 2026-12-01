from zipfile import ZipFile

import pytest

from scripts.download_artifacts import safe_extract


def test_artifact_extract(tmp_path):
    archive = tmp_path / "models.zip"
    with ZipFile(archive, "w") as file:
        file.writestr("models/example.txt", "model")
    target = tmp_path / "output"
    safe_extract(archive, target)
    assert (target / "models/example.txt").read_text() == "model"


def test_reject_artifact_path_traversal(tmp_path):
    archive = tmp_path / "bad.zip"
    with ZipFile(archive, "w") as file:
        file.writestr("../outside.txt", "invalid")
    with pytest.raises(ValueError, match="Небезопасный"):
        safe_extract(archive, tmp_path / "output")
    assert not (tmp_path / "outside.txt").exists()
