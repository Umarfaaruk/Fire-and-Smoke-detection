"""Plot the metrics that YOLO writes to results.csv during training."""

from __future__ import annotations

import csv
from pathlib import Path

from fire_smoke.errors import FireSmokeError
from fire_smoke.training import f1_score

COLUMNS = {
    "Precision": "metrics/precision(B)",
    "Recall": "metrics/recall(B)",
    "mAP50-95": "metrics/mAP50-95(B)",
}


def read_history(results_csv: Path) -> dict[str, list[float]]:
    """Return the epoch numbers and the value of each metric per epoch."""
    if not results_csv.is_file():
        raise FireSmokeError(f"Training results not found: {results_csv}")
    with results_csv.open(newline="") as file:
        # Some ultralytics versions pad the column names with spaces.
        rows = [{k.strip(): v for k, v in row.items() if k} for row in csv.DictReader(file)]
    try:
        history = {name: [float(row[col]) for row in rows] for name, col in COLUMNS.items()}
        history["epoch"] = [int(row["epoch"]) for row in rows]
    except (KeyError, TypeError, ValueError) as error:
        raise FireSmokeError(f"{results_csv} is not a YOLO detection results file.") from error
    if not rows:
        raise FireSmokeError(f"{results_csv} has no finished epochs yet.")
    history["F1 score"] = [
        f1_score(p, r) for p, r in zip(history["Precision"], history["Recall"], strict=True)
    ]
    return history


def plot_history(run_dir: Path) -> Path:
    """Draw the metrics of a training run and return the image path."""
    history = read_history(run_dir / "results.csv")

    from matplotlib.figure import Figure

    ink, muted, grid = "#191919", "#666666", "#e5e5e5"
    figure = Figure(figsize=(10, 7), layout="constrained", facecolor="white")
    figure.suptitle("Validation metrics per epoch", color=ink, fontsize=14)
    axes = figure.subplots(2, 2, sharex=True, sharey=True)
    epochs = history["epoch"]
    for axis, name in zip(axes.flat, ("Precision", "Recall", "F1 score", "mAP50-95"), strict=True):
        values = history[name]
        axis.plot(epochs, values, color="#257de0", linewidth=2)
        axis.plot(epochs[-1], values[-1], "o", color="#257de0", markersize=8)
        axis.set_title(f"{name} (last epoch: {values[-1]:.2f})", loc="left", color=ink, fontsize=11)
        axis.set_ylim(0, 1.05)
        axis.xaxis.get_major_locator().set_params(integer=True)
        axis.grid(axis="y", color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, length=0)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color(grid)
    for axis in axes[1]:
        axis.set_xlabel("Epoch", color=muted)

    image = run_dir / "metrics.png"
    figure.savefig(image, dpi=150)
    return image
