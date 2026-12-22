"""Command line interface: python -m fire_smoke <command>."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from fire_smoke import detection, plots, training
from fire_smoke.alerts import SmsAlerter, TwilioSettings
from fire_smoke.errors import FireSmokeError


def _confidence(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def _seconds(text: str) -> float:
    value = float(text)
    if not value >= 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fire_smoke", description="Fire and smoke detection with YOLO."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--imgsz", type=_positive_int, default=640, help="image size (default 640)")
    shared.add_argument("--device", help='"cpu", "0" for the first GPU; default: automatic')

    train = commands.add_parser("train", parents=[shared], help="train a model on your dataset")
    train.add_argument("--data", type=Path, required=True, help="path to data.yaml")
    train.add_argument("--weights", default="yolo11m.pt", help="starting weights")
    train.add_argument("--epochs", type=_positive_int, default=100)
    train.add_argument("--batch", type=_positive_int, default=16)
    train.add_argument("--workers", type=int, default=2)
    train.add_argument("--output", type=Path, default=Path("runs"))

    evaluate = commands.add_parser("evaluate", parents=[shared], help="measure a trained model")
    evaluate.add_argument("--weights", type=Path, required=True, help="path to best.pt")
    evaluate.add_argument("--data", type=Path, required=True, help="path to data.yaml")
    evaluate.add_argument("--split", choices=["train", "val", "test"], default="test")
    evaluate.add_argument("--output", type=Path, default=Path("runs"))

    plot = commands.add_parser("plot", help="plot the metrics of a training run")
    plot.add_argument("run", type=Path, help="run folder that contains results.csv")

    detect = commands.add_parser("detect", parents=[shared], help="detect fire and smoke")
    detect.add_argument("--weights", type=Path, required=True, help="path to best.pt")
    detect.add_argument(
        "--source", required=True, help='image, video, folder or stream URL; "0" for the webcam'
    )
    detect.add_argument("--conf", type=_confidence, default=0.4, help="minimum confidence")
    detect.add_argument("--classes", nargs="+", help="class names that count as fire or smoke")
    detect.add_argument(
        "--confirm", type=_positive_int, default=3, help="detected frames in a row before an event"
    )
    detect.add_argument("--output", type=Path, default=Path("output"))
    detect.add_argument("--save", action="store_true", help="also save the full annotated media")
    detect.add_argument("--show", action="store_true", help="show the frames in a window")
    detect.add_argument("--sms", action="store_true", help="send an SMS alert through Twilio")
    detect.add_argument(
        "--cooldown", type=_seconds, default=300, help="seconds between two SMS (default 300)"
    )
    return parser


def run(args: argparse.Namespace) -> None:
    if args.command == "train":
        run_dir = training.train(
            args.data,
            weights=args.weights,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            output_dir=args.output,
        )
        print(f"Best weights: {run_dir / 'weights' / 'best.pt'}")
        print(f"Metrics plot: {plots.plot_history(run_dir)}")
    elif args.command == "evaluate":
        scores = training.evaluate(
            detection.load_model(args.weights),
            args.data,
            split=args.split,
            imgsz=args.imgsz,
            device=args.device,
            output_dir=args.output,
        )
        for name, value in scores.items():
            print(f"{name:<10} {value:.3f}")
    elif args.command == "plot":
        print(f"Metrics plot: {plots.plot_history(args.run)}")
    elif args.command == "detect":
        detection.check_source(args.source)
        # Settings are checked first, so a missing one fails before the model loads.
        alerter = SmsAlerter(TwilioSettings.from_env(), args.cooldown) if args.sms else None
        summary = detection.detect(
            detection.load_model(args.weights),
            args.source,
            output_dir=args.output,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            classes=args.classes,
            confirm=args.confirm,
            save=args.save,
            show=args.show,
            alerter=alerter,
        )
        print(
            f"Checked {summary.frames} frames: fire or smoke in {summary.frames_with_hazard}, "
            f"{summary.events} events, {summary.alerts_sent} SMS sent."
        )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("twilio").setLevel(logging.WARNING)  # it logs phone numbers at INFO
    load_dotenv(Path.cwd() / ".env")
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except FireSmokeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    return 0
