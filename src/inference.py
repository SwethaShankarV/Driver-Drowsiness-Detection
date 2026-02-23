"""
OpenCV inference pipeline: frame capture, face detection, eye region extraction,
model inference. Returns open/closed (and optionally drowsy) per frame.
"""

import cv2
import torch
import numpy as np
from pathlib import Path

from .dataset import IMAGENET_MEAN, IMAGENET_STD, DEFAULT_INPUT_SIZE
from .model import load_checkpoint


def _get_face_detector():
    """OpenCV Haar cascade for face."""
    base = Path(cv2.__file__).parent / "data"
    face_cascade = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_default.xml"))
    if face_cascade.empty():
        face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
    return face_cascade


def _get_eye_detector():
    """OpenCV Haar cascade for eyes (tight crops for model trained on eye images)."""
    base = Path(cv2.__file__).parent / "data"
    eye_cascade = cv2.CascadeClassifier(str(base / "haarcascade_eye.xml"))
    if eye_cascade.empty():
        eye_cascade = cv2.CascadeClassifier("haarcascade_eye.xml")
    return eye_cascade


def _preprocess_eye(crop, input_size=DEFAULT_INPUT_SIZE):
    """Resize and normalize for model (ImageNet stats)."""
    if crop is None or crop.size == 0:
        return None
    img = cv2.resize(crop, (input_size, input_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    img = (img - mean) / std
    img = img.transpose(2, 0, 1)
    return torch.from_numpy(img).float().unsqueeze(0)


def extract_eye_regions(frame, face_cascade, eye_cascade=None):
    """
    Detect face, then extract tight eye regions for the classifier.
    Uses eye cascade when available for per-eye crops (matches training on eye images);
    falls back to left/right halves of upper face if no eyes detected.
    Returns list of (x, y, w, h) eye rois and the face bbox; if no face, returns [], None.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        return [], None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    face_roi_gray = gray[y : y + h, x : x + w]
    # Restrict eye search to upper ~60% of face to avoid false positives
    eye_zone_h = int(0.6 * h)
    eye_zone = face_roi_gray[0:eye_zone_h, 0:w]

    eye_rois = []
    if eye_cascade is not None and not eye_cascade.empty():
        eyes = eye_cascade.detectMultiScale(
            eye_zone, scaleFactor=1.1, minNeighbors=7, minSize=(20, 20), maxSize=(w // 2, eye_zone_h // 2)
        )
        if len(eyes) >= 2:
            # Take left and right eye by x position (in face-relative coords)
            eyes = sorted(eyes, key=lambda e: e[0])[:2]
            for (ex_rel, ey_rel, ew, eh) in eyes:
                eye_rois.append((x + ex_rel, y + ey_rel, ew, eh))
        elif len(eyes) == 1:
            (ex_rel, ey_rel, ew, eh) = eyes[0]
            eye_rois.append((x + ex_rel, y + ey_rel, ew, eh))

    if len(eye_rois) == 0:
        # Fallback: left and right half of upper face (tighter than one full strip)
        ey = y + int(0.15 * h)
        eh = int(0.45 * h)
        half_w = max(w // 2, 30)
        eye_rois = [
            (x, ey, half_w, eh),
            (x + w - half_w, ey, half_w, eh),
        ]
    return eye_rois, (x, y, w, h)


class DrowsinessInference:
    """
    Full pipeline: load model, run OpenCV capture → face → eyes → model → frame label.
    """

    def __init__(self, checkpoint_path: str, device=None, input_size: int = DEFAULT_INPUT_SIZE):
        self.input_size = input_size
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_checkpoint(checkpoint_path, device=self.device)
        self.face_cascade = _get_face_detector()
        self.eye_cascade = _get_eye_detector()
        self.closed_idx = self._closed_index()

    def _closed_index(self):
        classes = getattr(self.model, "classes", ["open", "closed"])
        for i, c in enumerate(classes):
            if "closed" in c.lower():
                return i
        if "closed" in classes:
            return classes.index("closed")
        return 1

    def set_closed_index(self, idx: int):
        self.closed_idx = idx

    def process_frame(self, frame):
        """
        Run face detection, eye crop, model inference.
        Returns: (is_closed: bool, eye_crops_used: list of rois, face_bbox).
        """
        eye_rois, face_bbox = extract_eye_regions(frame, self.face_cascade, self.eye_cascade)
        if not eye_rois:
            return None, [], face_bbox

        tensors = []
        for (ex, ey, ew, eh) in eye_rois:
            crop = frame[ey : ey + eh, ex : ex + ew]
            t = _preprocess_eye(crop, self.input_size)
            if t is not None:
                tensors.append(t)
        if not tensors:
            return None, eye_rois, face_bbox

        batch = torch.cat(tensors, dim=0).to(self.device)
        with torch.no_grad():
            logits = self.model(batch)
            probs = torch.softmax(logits, dim=1)
            # Per-eye: closed if argmax is closed_idx; frame closed if any eye closed
            preds = logits.argmax(dim=1)
            is_closed = (preds == self.closed_idx).any().item()
        return is_closed, eye_rois, face_bbox
