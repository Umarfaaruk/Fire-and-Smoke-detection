"""Detect fire and smoke in images, videos and camera streams."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from fire_smoke.alerts import SmsAlerter
from fire_smoke.errors import FireSmokeError

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
HAZARD_WORDS = {"fire", "flame", "flames", "smoke"}


@dataclass
class Summary:
    frames: int = 0
    frames_with_hazard: int = 0
    events: int = 0
    alerts_sent: int = 0


class EventTracker:
    """Turns per-frame detections into events.

    An event starts after ``confirm`` detected frames in a row, which filters out
    one-frame false positives. It ends after ``release`` clear frames in a row, so
    that a flickering detection counts as one event.
    """

    def __init__(self, confirm: int = 3, release: int = 15):
        self._confirm = confirm
        self._release = release
        self._hits = 0
        self._misses = 0
        self.active = False

    def update(self, detected: bool) -> bool:
        """Record one frame. Return True if an event starts on this frame."""
        if detected:
            self._hits += 1
            self._misses = 0
            if not self.active and self._hits >= self._confirm:
                self.active = True
                return True
        else:
            self._hits = 0
            self._misses += 1
            if self._misses >= self._release:
                self.active = False
        return False


def check_source(source: str) -> None:
    is_camera_or_url = source.isdigit() or "://" in source
    if not is_camera_or_url and not Path(source).exists():
        raise FireSmokeError(f"Source not found: {source}")


def is_image_source(source: str) -> bool:
    path = Path(source)
    return path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES


def hazard_class_ids(names: Mapping[int, str], wanted: Iterable[str] | None = None) -> list[int]:
    """Return the ids of the model classes that mean fire or smoke."""
    if wanted:
        wanted_names = {name.lower() for name in wanted}
        unknown = wanted_names - {name.lower() for name in names.values()}
        ids = [i for i, name in names.items() if name.lower() in wanted_names]
        if unknown:
            raise FireSmokeError(
                f"The model has no class named {', '.join(sorted(unknown))}. "
                f"Its classes are: {', '.join(names.values())}."
            )
        return ids

    # Every word must match, so that the "fire hydrant" class of the stock models does not.
    ids = []
    for class_id, name in names.items():
        words = set(re.findall(r"[a-z]+", name.lower()))
        if words and words <= HAZARD_WORDS:
            ids.append(class_id)
    if not ids:
        shown = ", ".join(list(names.values())[:10])
        raise FireSmokeError(
            f"This model has no fire or smoke class (it knows: {shown}). Use the best.pt "
            "from your own training, or name the classes with --classes."
        )
    return ids


def describe(result) -> dict[str, float]:
    """Return the highest confidence for each class found in a YOLO result."""
    found: dict[str, float] = {}
    for class_id, confidence in zip(
        result.boxes.cls.tolist(), result.boxes.conf.tolist(), strict=True
    ):
        name = result.names[int(class_id)]
        found[name] = max(found.get(name, 0.0), confidence)
    return found


def load_model(weights: Path):
    # Checked here because YOLO() tries to download a file that does not exist.
    if not weights.is_file():
        raise FireSmokeError(f"Model weights not found: {weights}. Train a model first.")
    from ultralytics import YOLO

    return YOLO(str(weights))


def detect(
    model,
    source: str,
    *,
    output_dir: Path,
    conf: float = 0.4,
    imgsz: int = 640,
    device: str | None = None,
    classes: Iterable[str] | None = None,
    confirm: int = 3,
    save: bool = False,
    show: bool = False,
    alerter: SmsAlerter | None = None,
) -> Summary:
    """Run detection on ``source``, saving a snapshot of each event to ``output_dir``."""
    class_ids = hazard_class_ids(model.names, classes)
    # Separate images have nothing to do with each other, so each one is its own event.
    separate_images = is_image_source(source)
    tracker = EventTracker(confirm=confirm)
    summary = Summary()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # stream=True yields one frame at a time instead of holding a whole video in memory.
    results = model.predict(
        source=source,
        stream=True,
        conf=conf,
        imgsz=imgsz,
        device=device,
        classes=class_ids,
        save=save,
        show=show,
        project=str(output_dir),
        name="annotated",
        verbose=False,
    )
    for result in results:
        summary.frames += 1
        found = describe(result)
        summary.frames_with_hazard += bool(found)

        started = bool(found) if separate_images else tracker.update(bool(found))
        if started:
            summary.events += 1
            snapshot = output_dir / _snapshot_name(result.path, summary.frames)
            result.save(filename=str(snapshot))
            log.warning("%s detected, snapshot: %s", _label(found), snapshot)

        # During a long event this is called on every frame; the cooldown limits the SMS.
        if alerter and found and (started or tracker.active):
            summary.alerts_sent += alerter.send(f"Alert! {_label(found)} detected.")
    return summary


def _label(found: Mapping[str, float]) -> str:
    return ", ".join(f"{name} ({confidence:.0%})" for name, confidence in found.items())


def _snapshot_name(source_path: str, frame: int) -> str:
    return f"{Path(source_path).stem or 'stream'}_{frame:06d}.jpg"
