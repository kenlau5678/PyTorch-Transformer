"""Render reproducible training curves from one or more checkpoints."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


@dataclass(frozen=True)
class Experiment:
    label: str
    steps: np.ndarray
    train_loss: np.ndarray
    validation_loss: np.ndarray
    learning_rate: np.ndarray

    @property
    def best_index(self) -> int:
        return int(np.argmin(self.validation_loss))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot loss and learning-rate histories stored in checkpoints."
    )
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--labels", nargs="*")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Transformer Training Curves")
    parser.add_argument("--smooth-window", type=int, default=5)
    return parser.parse_args()


def safe_load(path: Path) -> dict:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint must contain a dictionary: {path}")
    return payload


def default_label(payload: dict, path: Path) -> str:
    architecture = payload.get("architecture", "transformer")
    names = {
        "decoder_lm": "Decoder-only Transformer",
        "encoder_decoder_transformer": "Encoder-Decoder Transformer",
    }
    return names.get(str(architecture), path.stem)


def load_experiment(path: Path, label: str | None) -> Experiment:
    payload = safe_load(path)
    history = payload.get("training_history")
    if not isinstance(history, list) or not history:
        raise ValueError(f"Checkpoint has no training history: {path}")
    required = {"step", "train", "val", "learning_rate"}
    for index, item in enumerate(history):
        if not required.issubset(item):
            missing = ", ".join(sorted(required - set(item)))
            raise ValueError(f"History item {index} in {path} is missing: {missing}")
    return Experiment(
        label=label or default_label(payload, path),
        steps=np.asarray([item["step"] for item in history], dtype=float),
        train_loss=np.asarray([item["train"] for item in history], dtype=float),
        validation_loss=np.asarray([item["val"] for item in history], dtype=float),
        learning_rate=np.asarray(
            [item["learning_rate"] for item in history], dtype=float
        ),
    )


def moving_average(
    steps: np.ndarray,
    values: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    window = min(window, len(values))
    if window <= 1:
        return steps, values
    weights = np.ones(window, dtype=float) / window
    smoothed = np.convolve(values, weights, mode="valid")
    offset = window - 1
    return steps[offset:], smoothed


def plot_experiment(
    loss_axis: plt.Axes,
    rate_axis: plt.Axes,
    experiment: Experiment,
    smooth_window: int,
) -> None:
    train_color = "#2563EB"
    validation_color = "#EA580C"
    rate_color = "#059669"

    loss_axis.plot(
        experiment.steps,
        experiment.train_loss,
        color=train_color,
        linewidth=1.0,
        alpha=0.25,
        label="Train loss (raw)",
    )
    smooth_steps, smooth_train = moving_average(
        experiment.steps,
        experiment.train_loss,
        smooth_window,
    )
    loss_axis.plot(
        smooth_steps,
        smooth_train,
        color=train_color,
        linewidth=2.2,
        label=f"Train loss ({min(smooth_window, len(experiment.steps))}-point mean)",
    )
    loss_axis.plot(
        experiment.steps,
        experiment.validation_loss,
        color=validation_color,
        linewidth=2.2,
        marker="o",
        markersize=3.0,
        markevery=max(1, len(experiment.steps) // 12),
        label="Validation loss",
    )

    best_index = experiment.best_index
    best_step = experiment.steps[best_index]
    best_value = experiment.validation_loss[best_index]
    loss_axis.scatter(
        [best_step],
        [best_value],
        color=validation_color,
        edgecolor="white",
        linewidth=1.0,
        marker="*",
        s=150,
        zorder=5,
    )
    loss_axis.annotate(
        f"Best val {best_value:.3f}\nstep {best_step:,.0f}",
        xy=(best_step, best_value),
        xytext=(8, 12),
        textcoords="offset points",
        fontsize=9,
        color="#7C2D12",
        arrowprops={"arrowstyle": "-", "color": validation_color, "alpha": 0.7},
    )
    loss_axis.set_title(experiment.label, loc="left", fontweight=400)
    loss_axis.set_xlabel("Training step")
    loss_axis.set_ylabel("Cross-entropy loss")
    loss_axis.grid(True, color="#CBD5E1", linewidth=0.7, alpha=0.55)
    loss_axis.legend(frameon=False, fontsize=9)

    rate_axis.plot(
        experiment.steps,
        experiment.learning_rate,
        color=rate_color,
        linewidth=2.2,
    )
    rate_axis.fill_between(
        experiment.steps,
        experiment.learning_rate,
        color=rate_color,
        alpha=0.12,
    )
    rate_axis.set_title("Learning-rate schedule", loc="left", fontweight=400)
    rate_axis.set_xlabel("Training step")
    rate_axis.set_ylabel("Learning rate")
    rate_axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
    rate_axis.grid(True, color="#CBD5E1", linewidth=0.7, alpha=0.55)


def output_paths(path: Path) -> list[Path]:
    if path.suffix.lower() in {".png", ".svg", ".pdf"}:
        return [path]
    return [path.with_suffix(".png"), path.with_suffix(".svg")]


def main() -> None:
    args = parse_args()
    if args.smooth_window <= 0:
        raise ValueError("--smooth-window must be positive")
    if args.labels is not None and len(args.labels) not in {0, len(args.checkpoints)}:
        raise ValueError("--labels must provide one label per checkpoint")

    labels = args.labels or [None] * len(args.checkpoints)
    experiments = [
        load_experiment(path.expanduser().resolve(), label)
        for path, label in zip(args.checkpoints, labels)
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    figure, axes = plt.subplots(
        len(experiments),
        2,
        figsize=(12.0, 4.4 * len(experiments)),
        squeeze=False,
        constrained_layout=True,
    )
    figure.suptitle(args.title, fontsize=16, fontweight=400)
    for row, experiment in enumerate(experiments):
        plot_experiment(
            axes[row, 0],
            axes[row, 1],
            experiment,
            args.smooth_window,
        )

    for output in output_paths(args.output.expanduser().resolve()):
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
        print(f"Saved {output}")
    plt.close(figure)

    for experiment in experiments:
        best = experiment.best_index
        print(
            f"{experiment.label}: best validation loss "
            f"{experiment.validation_loss[best]:.4f} at step "
            f"{experiment.steps[best]:,.0f}"
        )


if __name__ == "__main__":
    main()
