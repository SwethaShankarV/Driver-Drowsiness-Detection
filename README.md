# Driver Drowsiness Detection

Real-time computer vision system to detect driver drowsiness from live video streams using deep learning (PyTorch, CNN, transfer learning) and OpenCV, with PERCLOS-based temporal aggregation to reduce false fatigue alerts.

## Architecture

```mermaid
flowchart LR
  subgraph capture [Capture]
    Cam[Webcam/Video]
  end
  subgraph opencv [OpenCV Pipeline]
    Face[Face Detection]
    Eyes[Eye Region Extract]
  end
  subgraph model [PyTorch]
    CNN[CNN Classifier]
  end
  subgraph temporal [Temporal Logic]
    Window[Rolling Window]
    PERCLOS[PERCLOS Threshold]
    Alert[Fatigue Alert]
  end
  Cam --> Face --> Eyes --> CNN --> Window --> PERCLOS --> Alert
```

- **Capture**: Webcam or video file supplies frames.
- **OpenCV pipeline**: Face detection (Haar cascade), then eye-region extraction (eye cascade or left/right upper-face fallback). Crops are resized and normalized for the classifier.
- **PyTorch model**: Fine-tuned CNN (MobileNet V2 or ResNet18) classifies each eye crop as open or closed. Frame is “closed” if either eye is predicted closed.
- **Temporal logic**: A rolling window of frame-level open/closed labels is used to compute PERCLOS (percentage of eye closure over the window). A “DROWSY” alert is raised only when PERCLOS exceeds a threshold, reducing false alerts from brief blinks.

## Setup

- Python 3.9+

1. Create and activate a virtual environment (recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

Use the same activated venv for all commands below (train, run inference, scripts).

## Data

Download the dataset and place it under `data/`:

- [Eye Dataset (open/close) for drowsiness prediction](https://www.kaggle.com/datasets/dhirdevansh/eye-dataset-openclose-for-drowsiness-prediction)

**Where to place files:** put your `train/` and (optionally) `val/` folders so the layout is:

- `data/eye_dataset/train/Open_Eyes/*.png`, `data/eye_dataset/train/Closed_Eyes/*.png` (and optionally `val/Open_Eyes/`, `val/Closed_Eyes/`)

Images should sit directly in the class folder (e.g. `train/Open_Eyes/` and `train/Closed_Eyes/`). The loader also supports one level of subfolders if your dataset uses that structure.

*Another dataset in YOLO format (e.g. [Open closed eyes and yawning labelled](https://www.kaggle.com/datasets/aryansharma8911/open-closed-eyes-and-yawning-labelled)) can be used by converting it first with `scripts/convert_yolo_to_folders.py`; for simplicity this project uses the single eye open/closed dataset above.*

## Train

Fine-tune the model on your dataset:

```bash
python scripts/train.py --data data/eye_dataset --model mobilenet_v2 --epochs 10 --output models/best.pt
```

Options: `--model resnet18`, `--batch_size`, `--lr`, `--freeze_backbone_epochs`. Best checkpoint by validation accuracy is saved to `models/best.pt`.

## Run inference

Webcam (default device 0):

```bash
python run_inference.py --model models/best.pt --source 0
```

Video file:

```bash
python run_inference.py --model models/best.pt --source path/to/video.mp4
```

Optional: `--window_sec`, `--perclos_threshold`, `--output output.mp4` to save output video. Press **q** to quit.

## Project structure

```
├── data/                 # Dataset (download separately)
├── models/               # Saved checkpoints (e.g. best.pt)
├── src/
│   ├── dataset.py        # PyTorch Dataset and transforms
│   ├── model.py          # MobileNet/ResNet + head
│   ├── inference.py      # OpenCV face/eye + model inference
│   └── temporal.py       # PERCLOS rolling-window aggregation
├── scripts/
│   ├── train.py                  # Training script
│   └── convert_yolo_to_folders.py # Convert YOLO merged_dataset to folder-by-class
├── run_inference.py      # Demo: webcam/video + alerts + FPS
├── requirements.txt
└── README.md
```

## License / attribution

Model code in this repo is provided as-is. Dataset usage should follow the terms of the respective dataset (e.g. Kaggle dataset licenses).
