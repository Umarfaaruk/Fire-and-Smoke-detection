# Fire and Smoke Detection

[![Tests](https://github.com/Umarfaaruk/Fire-and-Smoke-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Umarfaaruk/Fire-and-Smoke-detection/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Umarfaaruk/Fire-and-Smoke-detection/blob/main/notebooks/fire_smoke_colab.ipynb)

Detects fire and smoke in images, videos and live camera streams with a YOLO11 model that you
train on your own dataset, and sends an SMS alert through Twilio.

> This is a learning project. Do not use it in place of a certified smoke or fire alarm.

## Features

- Trains, evaluates and plots a YOLO11 model from the command line or on Google Colab.
- Works on images, folders, videos, webcams and RTSP/HTTP streams.
- Waits for several detected frames in a row before it raises an event, to cut false alarms.
- Saves an annotated snapshot of each event.
- Sends at most one SMS per cooldown period, and keeps detecting if an SMS fails.

## Setup

You need Python 3.10 or newer. A GPU is strongly recommended for training.

```bash
git clone https://github.com/Umarfaaruk/Fire-and-Smoke-detection.git
cd Fire-and-Smoke-detection
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

The dataset and the trained weights are not part of this repository. Use a dataset in the YOLO
format, with a `data.yaml` that lists the image folders and class names.
[`data.example.yaml`](data.example.yaml) is a template:

```text
dataset_directory/
├── data.yaml
├── train/{images,labels}
├── valid/{images,labels}
└── test/{images,labels}
```

## Usage

### Train

```bash
python -m fire_smoke train --data path/to/data.yaml
```

This trains for 100 epochs from `yolo11m.pt`, which is downloaded on first use. It prints the
path of the best weights and saves a plot of precision, recall, F1 score and mAP50-95 per epoch as
`metrics.png`. Use `--weights yolo11n.pt` for a smaller, faster model, or a lower `--batch` if the
GPU runs out of memory.

To train without your own GPU, open the
[Colab notebook](notebooks/fire_smoke_colab.ipynb).

### Evaluate

```bash
python -m fire_smoke evaluate --weights runs/train/weights/best.pt --data path/to/data.yaml
```

This measures the model on the test split. Use `--split val` if your dataset has no test images.

### Detect

```bash
# image, folder or video
python -m fire_smoke detect --weights runs/train/weights/best.pt --source video.mp4

# webcam, shown in a window
python -m fire_smoke detect --weights runs/train/weights/best.pt --source 0 --show
```

Snapshots go to `output/`. Useful options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--conf` | `0.4` | Minimum confidence of a detection |
| `--confirm` | `3` | Detected frames in a row before an event starts (video only) |
| `--classes` | automatic | Class names to react to, if yours are not called fire, flame or smoke |
| `--save` | off | Also save the full annotated video or images |
| `--sms` | off | Send an SMS alert |
| `--cooldown` | `300` | Seconds between two SMS |

Run `python -m fire_smoke detect --help` for the full list.

### SMS alerts

1. Create a [Twilio](https://www.twilio.com) account and get a phone number.
2. Copy `.env.example` to `.env` and fill in your account SID, auth token and both numbers.
   Git ignores `.env`, so your credentials stay on your computer.
3. Add `--sms` to the `detect` command.

A Twilio trial account can only send to numbers that you have verified with Twilio.

## Project structure

```text
fire_smoke/
├── cli.py          command line interface
├── training.py     training and evaluation
├── detection.py    detection and event tracking
├── alerts.py       SMS alerts
├── plots.py        training metrics plot
└── errors.py       error type for problems the user can fix
notebooks/          Google Colab notebook
tests/              automated tests
```

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check . && ruff format --check .
```

Issues and pull requests are welcome. For a large change, please open an issue first.

## Built with

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and
[Twilio](https://www.twilio.com/docs/messaging).
