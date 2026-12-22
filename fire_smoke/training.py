"""Train and evaluate the YOLO model."""

from __future__ import annotations

from pathlib import Path

from fire_smoke.errors import FireSmokeError


def _require_dataset(data: Path) -> str:
    if not data.is_file():
        raise FireSmokeError(f"Dataset file not found: {data}. See data.example.yaml.")
    return str(data)


def train(
    data: Path,
    *,
    weights: str = "yolo11m.pt",
    epochs: int = 100,
    batch: int = 16,
    imgsz: int = 640,
    device: str | None = None,
    workers: int = 2,
    output_dir: Path = Path("runs"),
) -> Path:
    """Train a model and return the run folder, which holds weights/best.pt."""
    data_path = _require_dataset(data)
    from ultralytics import YOLO

    model = YOLO(weights)
    model.train(
        data=data_path,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=workers,
        optimizer="Adam",
        lr0=0.001,
        momentum=0.937,
        weight_decay=0.0005,
        project=str(output_dir.resolve()),
        name="train",
    )
    return Path(model.trainer.save_dir)


def evaluate(
    model,
    data: Path,
    *,
    split: str = "test",
    imgsz: int = 640,
    device: str | None = None,
    output_dir: Path = Path("runs"),
) -> dict[str, float]:
    """Measure the model on one split of the dataset."""
    metrics = model.val(
        data=_require_dataset(data),
        split=split,
        imgsz=imgsz,
        device=device,
        project=str(output_dir.resolve()),
        name="evaluate",
    )
    precision, recall = float(metrics.box.mp), float(metrics.box.mr)
    return {
        "Precision": precision,
        "Recall": recall,
        "F1 score": f1_score(precision, recall),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
    }


def f1_score(precision: float, recall: float) -> float:
    total = precision + recall
    return 2 * precision * recall / total if total else 0.0
