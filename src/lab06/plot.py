"""Сравнение выбранных запусков по реальным scalar-событиям TensorBoard."""

import argparse
import csv
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

from .common import RESULTS, RUNS  # noqa: E402

COLORS = {"ppo": "#2563eb", "dqn": "#d97706"}


def selected_run(algo: str, results: Path = RESULTS) -> str:
    pointer = results / f"selected_{algo}.json"
    if not pointer.is_file():
        raise FileNotFoundError(
            f"Нет выбранного запуска {algo}: {pointer}. Укажите --{algo}-run или запустите обучение."
        )
    return json.loads(pointer.read_text(encoding="utf-8"))["run_id"]


def read_scalars(directory: Path, tag: str = "rollout/ep_rew_mean") -> list[tuple[int, float]]:
    event_dirs = sorted({p.parent for p in directory.rglob("events.out.tfevents.*")})
    if not event_dirs:
        raise FileNotFoundError(f"TensorBoard-логи не найдены: {directory}")
    events = {}
    for folder in event_dirs:
        accumulator = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
        if tag in accumulator.Tags().get("scalars", []):
            for event in accumulator.Scalars(tag):
                events[event.step] = float(event.value)
    if not events:
        raise ValueError(f"В логах {directory} отсутствует scalar {tag}.")
    return sorted(events.items())


def training_curve(
    algo: str, run_id: str, runs: Path = RUNS, results: Path = RESULTS, strict_logs: bool = False
) -> list[tuple[int, float]]:
    export = results / "experiments" / algo / run_id / "training_curve.csv"
    try:
        values = read_scalars(runs / algo / run_id / "tb")
    except FileNotFoundError:
        if strict_logs or not export.is_file():
            raise
        warnings.warn(f"Нет TensorBoard-логов: использован сохранённый экспорт {export}", stacklevel=2)
        with export.open(encoding="utf-8") as file:
            values = [(int(r["timesteps"]), float(r["mean_reward"])) for r in csv.DictReader(file)]
        if not values:
            raise ValueError(f"Пустой экспорт: {export}") from None
        return values
    export.parent.mkdir(parents=True, exist_ok=True)
    with export.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["timesteps", "mean_reward"])
        writer.writerows(values)
    return values


def plot(
    ppo_run: str | None = None,
    dqn_run: str | None = None,
    output: Path | None = None,
    runs: Path = RUNS,
    results: Path = RESULTS,
    strict_logs: bool = False,
) -> tuple[Path, Path]:
    selections = {"ppo": ppo_run or selected_run("ppo", results), "dqn": dqn_run or selected_run("dqn", results)}
    output = output or results / "learning_curves.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Сначала читаем данные, чтобы не создавать пустые картинки при ошибке.
    curves = {algo: training_curve(algo, run_id, runs, results, strict_logs) for algo, run_id in selections.items()}
    figures = []
    try:
        fig, axis = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
        figures.append(fig)
        for algo, values in curves.items():
            axis.plot(
                *zip(*values, strict=True),
                color=COLORS[algo],
                label=f"{algo.upper()} ({selections[algo]})",
                linewidth=1.6,
            )
        _decorate(axis, "CartPole-v1: training reward (last 100 episodes)")
        fig.savefig(output, dpi=160)
        validation_output = output.with_name(output.stem + "_validation.png")
        fig_val, axis_val = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
        figures.append(fig_val)
        for algo, run_id in selections.items():
            path = results / "experiments" / algo / run_id / "validation.json"
            if not path.is_file():
                raise FileNotFoundError(f"Нет периодических оценок: {path}")
            data = json.loads(path.read_text(encoding="utf-8"))
            rows = data["evaluations"]
            x = [r["timesteps"] for r in rows]
            mean = [r["mean_reward"] for r in rows]
            low = [max(0, r["mean_reward"] - r["std_reward"]) for r in rows]
            high = [min(500, r["mean_reward"] + r["std_reward"]) for r in rows]
            axis_val.plot(x, mean, marker=".", color=COLORS[algo], label=f"{algo.upper()} ({run_id})")
            axis_val.fill_between(x, low, high, color=COLORS[algo], alpha=0.1)
        _decorate(axis_val, "CartPole-v1: deterministic validation (10 fixed seeds, shading: +/- std)")
        fig_val.savefig(validation_output, dpi=160)
    finally:
        for figure in figures:
            plt.close(figure)
    print(f"Saved: {output}\nSaved: {validation_output}")
    return output, validation_output


def _decorate(axis, title):
    axis.axhline(450, color="#dc2626", linestyle="--", label="Threshold = 450")
    axis.set(title=title, xlabel="Actual environment timesteps", ylabel="Mean episode reward", ylim=(0, 520))
    axis.grid(alpha=0.22)
    axis.legend(loc="lower right", fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo-run")
    parser.add_argument("--dqn-run")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict-logs", action="store_true", help="Не использовать сохранённые CSV-экспорты.")
    args = parser.parse_args()
    try:
        plot(args.ppo_run, args.dqn_run, args.output, strict_logs=args.strict_logs)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
