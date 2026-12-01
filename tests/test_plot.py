from pathlib import Path

import pytest
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

from lab06.plot import plot, read_scalars, selected_run, training_curve


def test_plot_real_tensorboard_and_export(trained):
    root, _ = trained
    outputs = plot(runs=root / "runs", results=root / "results", strict_logs=True)
    for output in outputs:
        with Image.open(output) as image:
            assert image.size[0] >= 1000 and image.size[1] >= 600
    for algo in ("ppo", "dqn"):
        curve = read_scalars(root / "runs" / algo / "smoke/tb")
        assert curve and curve[-1][0] <= 128
        assert (root / "results/experiments" / algo / "smoke/training_curve.csv").is_file()


def test_missing_logs_and_selections(tmp_path):
    with pytest.raises(FileNotFoundError, match="TensorBoard"):
        read_scalars(tmp_path)
    with pytest.raises(FileNotFoundError):
        selected_run("ppo", tmp_path)
    with pytest.raises(FileNotFoundError):
        training_curve("ppo", "absent", runs=tmp_path, results=tmp_path)


def test_missing_scalar_tag(tmp_path):
    writer = SummaryWriter(str(tmp_path))
    writer.add_scalar("other/value", 1, 1)
    writer.close()
    with pytest.raises(ValueError, match="scalar"):
        read_scalars(tmp_path)


def test_missing_log_fallback(trained):
    root, _ = trained
    training_curve("ppo", "smoke", root / "runs", root / "results")
    with pytest.warns(UserWarning, match="экспорт"):
        values = training_curve("ppo", "smoke", root / "absent", root / "results")
    assert values
    with pytest.raises(FileNotFoundError):
        training_curve("ppo", "smoke", root / "absent", root / "results", strict_logs=True)


def test_explicit_run_selection(trained, tmp_path):
    root, _ = trained
    outputs = plot("smoke", "smoke", tmp_path / "selected.png", root / "runs", root / "results")
    assert all(Path(p).is_file() for p in outputs)
