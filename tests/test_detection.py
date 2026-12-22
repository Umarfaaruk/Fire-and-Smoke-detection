from pathlib import Path

import numpy as np
import pytest

from fire_smoke.detection import EventTracker, check_source, detect, hazard_class_ids, load_model
from fire_smoke.errors import FireSmokeError

NAMES = {0: "Fire", 1: "smoke", 2: "person"}


class FakeResult:
    names = NAMES
    path = "clip.mp4"

    def __init__(self, detections):
        self.boxes = self
        self.cls = np.array([d[0] for d in detections], dtype=float)
        self.conf = np.array([d[1] for d in detections], dtype=float)

    def save(self, filename):
        Path(filename).write_bytes(b"jpg")


class FakeModel:
    names = NAMES

    def __init__(self, frames):
        self.frames = frames

    def predict(self, **options):
        self.options = options
        return (FakeResult(frame) for frame in self.frames)


class FakeAlerter:
    def __init__(self):
        self.bodies = []

    def send(self, body):
        self.bodies.append(body)
        return len(self.bodies) == 1


FIRE = [(0, 0.9), (0, 0.5)]
CLEAR = []


def test_event_needs_confirmation_and_survives_flicker():
    tracker = EventTracker(confirm=2, release=2)
    frames = [True, False, True, True, False, True, True, False, False, True, True]
    started = [i for i, detected in enumerate(frames) if tracker.update(detected)]
    assert started == [3, 10]


def test_hazard_classes_ignore_other_classes():
    assert hazard_class_ids(NAMES) == [0, 1]
    assert hazard_class_ids(NAMES, ["SMOKE"]) == [1]


@pytest.mark.parametrize("wanted", [None, ["fire"]])
def test_model_without_hazard_class_is_rejected(wanted):
    with pytest.raises(FireSmokeError):
        hazard_class_ids({0: "0", 10: "fire hydrant"}, wanted)


def test_video_saves_one_snapshot_per_event_and_alerts(tmp_path):
    model, alerter = FakeModel([CLEAR, FIRE, FIRE, FIRE, FIRE]), FakeAlerter()
    summary = detect(model, "clip.mp4", output_dir=tmp_path, alerter=alerter)
    assert (summary.frames, summary.frames_with_hazard, summary.events) == (5, 4, 1)
    assert summary.alerts_sent == 1
    assert alerter.bodies == ["Alert! Fire (90%) detected."] * 2
    assert [p.name for p in tmp_path.iterdir()] == ["clip_000004.jpg"]
    assert model.options["classes"] == [0, 1]


def test_nothing_detected_sends_no_alert(tmp_path):
    alerter = FakeAlerter()
    summary = detect(FakeModel([CLEAR] * 5), "clip.mp4", output_dir=tmp_path, alerter=alerter)
    assert summary.events == 0
    assert alerter.bodies == []


def test_each_image_is_its_own_event(tmp_path):
    summary = detect(FakeModel([FIRE, FIRE, CLEAR]), str(tmp_path), output_dir=tmp_path / "out")
    assert summary.events == 2


def test_sources(tmp_path):
    for source in ("0", "rtsp://camera/stream", str(tmp_path)):
        check_source(source)
    with pytest.raises(FireSmokeError, match="Source not found"):
        check_source(str(tmp_path / "missing.mp4"))


def test_missing_weights(tmp_path):
    with pytest.raises(FireSmokeError, match="not found"):
        load_model(tmp_path / "best.pt")


def test_works_with_the_real_yolo_api(tmp_path):
    """Untrained network, so only the interface is checked, not the accuracy."""
    from PIL import Image
    from ultralytics import YOLO

    model = YOLO("yolo11n.yaml")
    model.model.names = {i: "fire" for i in model.names}
    image = tmp_path / "image.jpg"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), "uint8")).save(image)
    summary = detect(model, str(image), output_dir=tmp_path / "out", conf=0.0, imgsz=64)
    assert summary.frames == 1
    assert summary.events == 1
    assert len(list((tmp_path / "out").glob("image_*.jpg"))) == 1
