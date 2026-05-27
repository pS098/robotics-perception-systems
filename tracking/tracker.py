"""
Multi-Object Tracker using DeepSORT algorithm.
AI-Powered Robotics Perception System
"""

import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from collections import deque
import time


@dataclass
class Track:
    """Represents a tracked object."""
    track_id: int
    class_name: str
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    confidence: float
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    state: str = 'tentative'     # tentative | confirmed | deleted
    trail: deque = field(default_factory=lambda: deque(maxlen=30))
    velocity: Tuple[float, float] = (0.0, 0.0)
    distance_m: Optional[float] = None


class KalmanBoxTracker:
    """
    Kalman filter for a single bounding box.
    State: [cx, cy, s, r, cx_dot, cy_dot, s_dot]
      cx, cy  — center coords
      s       — scale (area)
      r       — aspect ratio (fixed)
      _dot    — velocities
    """

    count = 0

    def __init__(self, bbox: Tuple[int, int, int, int]):
        from filterpy.kalman import KalmanFilter

        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ], dtype=float)

        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ], dtype=float)

        self.kf.R[2:, 2:] *= 10.
        self.kf.P[4:, 4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = self._bbox_to_z(bbox)
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    @staticmethod
    def _bbox_to_z(bbox):
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        cx = x1 + w / 2.
        cy = y1 + h / 2.
        s = w * h
        r = w / float(h) if h != 0 else 1.0
        return np.array([[cx], [cy], [s], [r]])

    @staticmethod
    def _z_to_bbox(x, score=None):
        w = np.sqrt(abs(x[2] * x[3]))
        h = x[2] / w if w != 0 else 0
        x1 = x[0] - w / 2.
        y1 = x[1] - h / 2.
        x2 = x[0] + w / 2.
        y2 = x[1] + h / 2.
        if score is None:
            return np.array([x1, y1, x2, y2])
        return np.array([x1, y1, x2, y2, score])

    def predict(self):
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(self._z_to_bbox(self.kf.x.flatten()))
        return self.history[-1]

    def update(self, bbox):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._bbox_to_z(bbox))

    def get_state(self):
        return self._z_to_bbox(self.kf.x.flatten())


def _iou_batch(bb_test, bb_gt):
    """Vectorised IoU computation."""
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h
    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])
    return inter / (area_test + area_gt - inter + 1e-6)


def _linear_assignment(cost_matrix):
    """Hungarian algorithm via scipy."""
    try:
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        return np.stack([row_ind, col_ind], axis=1)
    except ImportError:
        return np.empty((0, 2), dtype=int)


class DeepSORTTracker:
    """
    Simplified DeepSORT-style tracker combining Kalman filtering + IoU matching.
    For full appearance embedding, integrate a Reid model.
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0
        self._tracks: Dict[int, Track] = {}
        KalmanBoxTracker.count = 0

    def update(self, detections, class_names: Optional[List[str]] = None) -> List[Track]:
        """
        Update tracker with new detections.
        
        Args:
            detections: list of Detection objects (from detector.py)
            class_names: parallel list of class names (optional, uses det.class_name)
        
        Returns:
            List of active Track objects
        """
        self.frame_count += 1

        # Predict existing trackers
        trks = np.zeros((len(self.trackers), 4))
        to_del = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[:4]
            trks[t] = pos
            if np.any(np.isnan(pos)):
                to_del.append(t)
        for t in reversed(to_del):
            self.trackers.pop(t)
        trks = np.delete(trks, to_del, axis=0)

        # Convert detections to array
        if detections:
            dets_arr = np.array([[d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]] for d in detections])
        else:
            dets_arr = np.empty((0, 4))

        # Match detections to trackers via IoU
        matched, unmatched_dets, unmatched_trks = self._associate(dets_arr, trks)

        # Update matched trackers
        for m in matched:
            self.trackers[m[1]].update(dets_arr[m[0]])

        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(tuple(dets_arr[i]))
            self.trackers.append(trk)

        # Build active track list
        active_tracks = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()
            i -= 1
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                x1, y1, x2, y2 = map(int, d[:4])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # Match detection class
                det_idx = None
                for m in matched:
                    if m[1] == i:
                        det_idx = m[0]
                        break
                class_name = detections[det_idx].class_name if det_idx is not None and detections else 'unknown'
                conf = detections[det_idx].confidence if det_idx is not None and detections else 0.0

                # Update or create Track
                if trk.id not in self._tracks:
                    self._tracks[trk.id] = Track(
                        track_id=trk.id,
                        class_name=class_name,
                        bbox=(x1, y1, x2, y2),
                        center=(cx, cy),
                        confidence=conf,
                    )
                track = self._tracks[trk.id]
                prev_center = track.center
                track.bbox = (x1, y1, x2, y2)
                track.center = (cx, cy)
                track.confidence = conf
                track.age = trk.age
                track.hits = trk.hits
                track.time_since_update = trk.time_since_update
                track.state = 'confirmed' if trk.hits >= self.min_hits else 'tentative'
                track.trail.append((cx, cy))

                # Compute velocity
                vx = cx - prev_center[0]
                vy = cy - prev_center[1]
                track.velocity = (vx, vy)

                active_tracks.append(track)

            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        return active_tracks

    def _associate(self, detections, trackers):
        if len(trackers) == 0:
            return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty(0, dtype=int)
        if len(detections) == 0:
            return np.empty((0, 2), dtype=int), np.empty(0, dtype=int), np.arange(len(trackers))

        iou_matrix = _iou_batch(detections, trackers)
        matched_indices = _linear_assignment(-iou_matrix)

        unmatched_dets = [d for d in range(len(detections)) if d not in matched_indices[:, 0]]
        unmatched_trks = [t for t in range(len(trackers)) if t not in matched_indices[:, 1]]

        matches = []
        for m in matched_indices:
            if iou_matrix[m[0], m[1]] < self.iou_threshold:
                unmatched_dets.append(m[0])
                unmatched_trks.append(m[1])
            else:
                matches.append(m.reshape(1, 2))

        if matches:
            matches = np.concatenate(matches, axis=0)
        else:
            matches = np.empty((0, 2), dtype=int)

        return matches, np.array(unmatched_dets), np.array(unmatched_trks)

    def draw_tracks(self, frame: np.ndarray, tracks: List[Track]) -> np.ndarray:
        """Render tracks with ID labels and motion trails."""
        output = frame.copy()

        PALETTE = [
            (255, 99, 71), (100, 149, 237), (50, 205, 50), (255, 215, 0),
            (255, 20, 147), (0, 206, 209), (255, 140, 0), (138, 43, 226),
        ]

        for track in tracks:
            color = PALETTE[track.track_id % len(PALETTE)]
            x1, y1, x2, y2 = track.bbox
            tid = track.track_id

            # Draw trail
            pts = list(track.trail)
            for i in range(1, len(pts)):
                alpha = i / len(pts)
                c = tuple(int(v * alpha) for v in color)
                cv2.line(output, pts[i - 1], pts[i], c, 2)

            # Draw bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

            # Draw label
            dist_str = f" | {track.distance_m:.1f}m" if track.distance_m else ""
            label = f"#{tid} {track.class_name}{dist_str}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
            cv2.rectangle(output, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
            cv2.putText(output, label, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

            # Draw center dot
            cv2.circle(output, track.center, 4, color, -1)

        # Track count
        cv2.putText(output, f"Tracks: {len(tracks)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        return output
