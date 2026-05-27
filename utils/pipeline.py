"""
Multi-Camera Perception Pipeline
AI-Powered Robotics Perception System

Runs N camera streams in parallel threads, each feeding its own
detection + tracking + distance estimation pipeline.
Results are merged into a single dashboard window.
"""

import cv2
import numpy as np
import threading
import time
import queue
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  Thread-safe camera reader with frame-skipping optimisation
# ──────────────────────────────────────────────────────────────────────────────

class CameraStream:
    """
    Reads frames from a source in a background daemon thread.
    Drops stale frames so the pipeline always processes the latest one.
    """

    def __init__(self, source, name: str = 'cam', width: int = 640, height: int = 480):
        self.name = name
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._q: queue.Queue = queue.Queue(maxsize=2)
        self._stopped = False
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while not self._stopped:
            ret, frame = self.cap.read()
            if not ret:
                # Loop video file
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            if not self._q.full():
                self._q.put(frame)
            else:
                # Drop stale frame, put fresh one
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    pass
                self._q.put(frame)

    def read(self) -> Optional[np.ndarray]:
        try:
            return self._q.get(timeout=0.05)
        except queue.Empty:
            return None

    def stop(self):
        self._stopped = True
        self._thread.join(timeout=1.0)
        self.cap.release()


# ──────────────────────────────────────────────────────────────────────────────
#  Per-camera perception worker
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CameraResult:
    """Holds the latest annotated frame and track list for one camera."""
    name: str
    annotated_frame: Optional[np.ndarray] = None
    track_count: int = 0
    fps: float = 0.0
    alerts: List[str] = field(default_factory=list)


class PerceptionWorker:
    """
    Runs detector + tracker + distance estimator for one camera in a thread.
    Results stored in a shared CameraResult object.
    """

    def __init__(
        self,
        stream: CameraStream,
        result: CameraResult,
        model_path: str = 'yolov8n.pt',
        conf_threshold: float = 0.5,
        restricted_zones: Optional[List[Tuple[int, int, int, int]]] = None,
    ):
        self.stream = stream
        self.result = result
        self.restricted_zones = restricted_zones or []
        self._stopped = False

        # Import here so the module is importable without heavy deps
        from detection.detector import YOLOv8Detector, FPSTracker
        from tracking.tracker import DeepSORTTracker
        from calibration.stereo_vision import MonocularDistanceEstimator

        self.detector = YOLOv8Detector(model_path=model_path, conf_threshold=conf_threshold)
        self.tracker = DeepSORTTracker()
        self.estimator = MonocularDistanceEstimator()
        self.fps_tracker = FPSTracker()

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stopped:
            frame = self.stream.read()
            if frame is None:
                continue

            self.fps_tracker.tick()

            # Detect
            detections = self.detector.detect(frame)

            # Track
            tracks = self.tracker.update(detections)

            # Distance estimation
            for track in tracks:
                h_px = track.bbox[3] - track.bbox[1]
                track.distance_m = self.estimator.estimate(track.class_name, h_px)

            # Draw
            annotated = self.tracker.draw_tracks(frame, tracks)

            # Restricted zone alerts
            alerts = self._check_zones(tracks, annotated)

            # Overlay camera name + FPS
            cv2.putText(annotated, f"[{self.result.name}]", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(annotated, f"FPS {self.fps_tracker.fps:.1f}", (8, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 200), 1)

            self.result.annotated_frame = annotated
            self.result.track_count = len(tracks)
            self.result.fps = self.fps_tracker.fps
            self.result.alerts = alerts

    def _check_zones(self, tracks, frame: np.ndarray) -> List[str]:
        alerts = []
        for zone in self.restricted_zones:
            zx1, zy1, zx2, zy2 = zone
            cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (0, 0, 255), 2)
            cv2.putText(frame, "RESTRICTED", (zx1, zy1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            for track in tracks:
                cx, cy = track.center
                if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
                    alert = f"INTRUSION #{track.track_id} ({track.class_name})"
                    alerts.append(alert)
                    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (0, 0, 255), 3)
        return alerts

    def stop(self):
        self._stopped = True
        self._thread.join(timeout=1.0)
        self.stream.stop()


# ──────────────────────────────────────────────────────────────────────────────
#  Dashboard compositor
# ──────────────────────────────────────────────────────────────────────────────

class MultiCameraDashboard:
    """
    Composites N camera feeds into a single tiled window.
    Shows alert overlay and per-camera stats.
    """

    def __init__(self, results: List[CameraResult], tile_size: Tuple[int, int] = (640, 360)):
        self.results = results
        self.tile_w, self.tile_h = tile_size
        n = len(results)
        cols = 2 if n > 1 else 1
        rows = (n + 1) // 2
        self.canvas_w = cols * tile_w if 'tile_w' in dir() else cols * self.tile_w
        self.canvas_h = rows * self.tile_h
        self.cols = cols

    def render(self) -> np.ndarray:
        canvas = np.zeros((self.canvas_h, self.cols * self.tile_w, 3), dtype=np.uint8)

        for idx, result in enumerate(self.results):
            row = idx // self.cols
            col = idx % self.cols
            x0 = col * self.tile_w
            y0 = row * self.tile_h

            frame = result.annotated_frame
            if frame is None:
                tile = np.zeros((self.tile_h, self.tile_w, 3), dtype=np.uint8)
                cv2.putText(tile, "No signal", (20, self.tile_h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
            else:
                tile = cv2.resize(frame, (self.tile_w, self.tile_h))

            # Alert overlay
            if result.alerts:
                overlay = tile.copy()
                cv2.rectangle(overlay, (0, 0), (self.tile_w, self.tile_h), (0, 0, 200), -1)
                cv2.addWeighted(overlay, 0.15, tile, 0.85, 0, tile)
                for i, alert in enumerate(result.alerts[:3]):
                    cv2.putText(tile, f"⚠ {alert}", (6, self.tile_h - 20 - i * 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 50, 255), 1)

            canvas[y0:y0 + self.tile_h, x0:x0 + self.tile_w] = tile

        # Global header bar
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
        total_tracks = sum(r.track_count for r in self.results)
        header = f"Robotics Perception System  |  Cameras: {len(self.results)}  |  Total Tracks: {total_tracks}"
        cv2.putText(canvas, header, (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        return canvas


# ──────────────────────────────────────────────────────────────────────────────
#  Main pipeline entry point
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    sources: List,
    camera_names: Optional[List[str]] = None,
    model_path: str = 'yolov8n.pt',
    conf_threshold: float = 0.5,
    restricted_zones: Optional[Dict[str, List[Tuple]]] = None,
    tile_size: Tuple[int, int] = (640, 360),
    display: bool = True,
    save_output: Optional[str] = None,
):
    """
    Launch the full multi-camera perception system.

    Args:
        sources: list of camera indices or video paths
        camera_names: optional friendly names per source
        model_path: YOLOv8 weights
        conf_threshold: detection confidence cutoff
        restricted_zones: dict mapping camera name → list of (x1,y1,x2,y2) zones
        tile_size: (width, height) of each tile in the dashboard
        display: show live window
        save_output: path to save output video (optional)
    """
    names = camera_names or [f"CAM_{i}" for i in range(len(sources))]
    results = [CameraResult(name=n) for n in names]
    streams = [CameraStream(s, name=n) for s, n in zip(sources, names)]
    zones = restricted_zones or {}

    workers = [
        PerceptionWorker(
            stream=streams[i],
            result=results[i],
            model_path=model_path,
            conf_threshold=conf_threshold,
            restricted_zones=zones.get(names[i], []),
        )
        for i in range(len(sources))
    ]

    dashboard = MultiCameraDashboard(results, tile_size=tile_size)
    writer = None

    logger.info(f"Multi-camera pipeline started with {len(sources)} source(s).")

    try:
        while True:
            canvas = dashboard.render()

            if save_output:
                if writer is None:
                    h, w = canvas.shape[:2]
                    writer = cv2.VideoWriter(
                        save_output,
                        cv2.VideoWriter_fourcc(*'mp4v'),
                        20, (w, h)
                    )
                writer.write(canvas)

            if display:
                cv2.imshow("Robotics Perception System", canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break

    except KeyboardInterrupt:
        pass
    finally:
        for w in workers:
            w.stop()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        logger.info("Pipeline stopped.")


if __name__ == '__main__':
    # ── Quick demo: two webcams (or fall back to one) ──
    run_pipeline(
        sources=[0],
        camera_names=['Front Camera'],
        model_path='yolov8n.pt',
        conf_threshold=0.45,
        restricted_zones={
            'Front Camera': [(100, 100, 400, 400)],
        },
    )
