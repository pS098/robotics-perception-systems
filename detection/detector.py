"""
Real-time Object Detector using YOLOv8
AI-Powered Robotics Perception System
"""

import cv2
import numpy as np
import time
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Single detection result."""
    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2
    class_id: int
    class_name: str
    confidence: float
    center: Tuple[int, int]
    area: int


class YOLOv8Detector:
    """
    YOLOv8-based real-time object detector.
    
    Usage:
        detector = YOLOv8Detector(model_path='yolov8n.pt', conf_threshold=0.5)
        detections = detector.detect(frame)
    """

    COCO_CLASSES = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
        'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
        'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep',
        'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
        'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
        'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
        'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork',
        'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
        'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
        'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv',
        'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
        'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
        'scissors', 'teddy bear', 'hair drier', 'toothbrush'
    ]

    def __init__(
        self,
        model_path: str = 'yolov8n.pt',
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = 'cpu',
        target_classes: Optional[List[str]] = None
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.target_classes = target_classes
        self.model = None
        self.use_ultralytics = False

        self._load_model(model_path)
        self.fps_tracker = FPSTracker()

    def _load_model(self, model_path: str):
        """Load YOLOv8 model via Ultralytics or fall back to ONNX."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.use_ultralytics = True
            logger.info(f"YOLOv8 model loaded from {model_path} (Ultralytics)")
        except ImportError:
            logger.warning("Ultralytics not found. Trying ONNX fallback.")
            self._load_onnx(model_path.replace('.pt', '.onnx'))

    def _load_onnx(self, onnx_path: str):
        """Load ONNX model as fallback."""
        try:
            import onnxruntime as ort
            self.ort_session = ort.InferenceSession(onnx_path)
            logger.info(f"ONNX model loaded from {onnx_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run detection on a single frame.
        
        Args:
            frame: BGR image (H, W, 3)
        Returns:
            List of Detection objects
        """
        self.fps_tracker.tick()

        if self.use_ultralytics:
            return self._detect_ultralytics(frame)
        return []

    def _detect_ultralytics(self, frame: np.ndarray) -> List[Detection]:
        """Run inference with Ultralytics YOLO."""
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )

        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0])
                class_name = self.COCO_CLASSES[class_id] if class_id < len(self.COCO_CLASSES) else 'unknown'

                if self.target_classes and class_name not in self.target_classes:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                area = (x2 - x1) * (y2 - y1)

                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    class_id=class_id,
                    class_name=class_name,
                    confidence=conf,
                    center=(cx, cy),
                    area=area
                ))

        return detections

    def draw_detections(self, frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Draw bounding boxes and labels on frame."""
        output = frame.copy()
        color_map = {}

        for det in detections:
            if det.class_id not in color_map:
                np.random.seed(det.class_id * 42)
                color_map[det.class_id] = tuple(np.random.randint(100, 255, 3).tolist())

            color = color_map[det.class_id]
            x1, y1, x2, y2 = det.bbox

            # Draw filled rect for label
            label = f"{det.class_name} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(output, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            cv2.putText(output, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

        # FPS overlay
        fps = self.fps_tracker.fps
        cv2.putText(output, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        return output

    @property
    def current_fps(self) -> float:
        return self.fps_tracker.fps


class FPSTracker:
    """Rolling-window FPS calculator."""

    def __init__(self, window: int = 30):
        self.timestamps = []
        self.window = window
        self.fps = 0.0

    def tick(self):
        now = time.time()
        self.timestamps.append(now)
        if len(self.timestamps) > self.window:
            self.timestamps.pop(0)
        if len(self.timestamps) > 1:
            elapsed = self.timestamps[-1] - self.timestamps[0]
            self.fps = (len(self.timestamps) - 1) / elapsed if elapsed > 0 else 0.0
