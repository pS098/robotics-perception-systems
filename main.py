#!/usr/bin/env python3
"""
AI-Powered Robotics Perception System
======================================
Entry point — choose mode via CLI:

  python main.py --mode single          # single webcam
  python main.py --mode multi           # two webcams / videos
  python main.py --mode calibrate       # camera calibration wizard
  python main.py --mode ros2_camera     # start ROS2 camera node
  python main.py --mode ros2_detect     # start ROS2 detection node

Author : <your name>
Project: CV Internship Portfolio — D-Tech Global
"""

import argparse
import logging
import sys
import cv2
import numpy as np
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s — %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger('main')


# ─────────────────────────────────────────────────────────────────────────────
#  Single-camera demo (no threading, good for debugging)
# ─────────────────────────────────────────────────────────────────────────────

def run_single(args):
    from detection.detector import YOLOv8Detector
    from tracking.tracker import DeepSORTTracker
    from calibration.stereo_vision import MonocularDistanceEstimator

    detector = YOLOv8Detector(model_path=args.model, conf_threshold=args.conf)
    tracker = DeepSORTTracker()
    estimator = MonocularDistanceEstimator()

    source = args.source if args.source != '0' else 0
    cap = cv2.VideoCapture(source if isinstance(source, int) else source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    writer = None
    if args.save:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*'mp4v'), 25, (w, h))

    logger.info("Single-camera pipeline started. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect → Track → Estimate
        detections = detector.detect(frame)
        tracks = tracker.update(detections)
        for track in tracks:
            h_px = track.bbox[3] - track.bbox[1]
            track.distance_m = estimator.estimate(track.class_name, h_px)

        # Draw
        annotated = tracker.draw_tracks(frame, tracks)

        if writer:
            writer.write(annotated)

        cv2.imshow('Robotics Perception — Single Camera', annotated)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────────────────────────────────────
#  Multi-camera demo
# ─────────────────────────────────────────────────────────────────────────────

def run_multi(args):
    from utils.pipeline import run_pipeline

    sources = []
    names = []
    for i, s in enumerate(args.sources):
        try:
            sources.append(int(s))
        except ValueError:
            sources.append(s)
        names.append(f"CAM_{i}")

    run_pipeline(
        sources=sources,
        camera_names=names,
        model_path=args.model,
        conf_threshold=args.conf,
        save_output=args.save,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Camera calibration wizard
# ─────────────────────────────────────────────────────────────────────────────

def run_calibrate(args):
    from calibration.stereo_vision import CameraCalibrator

    calib = CameraCalibrator(board_size=(9, 6), square_size_m=0.025)
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)

    print("Point camera at chessboard. Press SPACE to capture, Q when done (need ≥ 10 frames).")
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        preview = calib.draw_corners(frame.copy())
        cv2.putText(preview, f"Captured: {count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow('Calibration', preview)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            if calib.add_image(frame):
                count += 1
                print(f"  ✓ Frame {count} captured")
            else:
                print("  ✗ Board not detected — try again")

        elif key in (ord('q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()

    if count < 10:
        print("Not enough frames — aborting calibration.")
        return

    K, dist, rms = calib.calibrate()
    out = args.calib_out or 'calibration/camera_calibration.json'
    calib.save(out, K, dist)
    print(f"\n✓ Calibration complete! RMS={rms:.4f}  Saved to {out}")
    print(f"  Focal length: fx={K[0,0]:.1f}  fy={K[1,1]:.1f}")
    print(f"  Principal pt: cx={K[0,2]:.1f}  cy={K[1,2]:.1f}")


# ─────────────────────────────────────────────────────────────────────────────
#  ROS2 modes
# ─────────────────────────────────────────────────────────────────────────────

def run_ros2_camera(args):
    from ros2_nodes.perception_nodes import run_camera_node
    run_camera_node()


def run_ros2_detect(args):
    from ros2_nodes.perception_nodes import run_detection_node
    run_detection_node()


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description='AI-Powered Robotics Perception System',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--mode', choices=['single', 'multi', 'calibrate', 'ros2_camera', 'ros2_detect'],
                   default='single', help='Operating mode')
    p.add_argument('--source', default='0',
                   help='Camera index or video file path (single / calibrate mode)')
    p.add_argument('--sources', nargs='+', default=['0'],
                   help='Space-separated list of sources for multi mode')
    p.add_argument('--model', default='yolov8n.pt', help='YOLOv8 model weights')
    p.add_argument('--conf', type=float, default=0.5, help='Detection confidence threshold')
    p.add_argument('--save', default=None, help='Path to save output video')
    p.add_argument('--calib-out', default=None, dest='calib_out',
                   help='Where to save calibration JSON')
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    MODES = {
        'single': run_single,
        'multi': run_multi,
        'calibrate': run_calibrate,
        'ros2_camera': run_ros2_camera,
        'ros2_detect': run_ros2_detect,
    }

    logger.info(f"Starting in mode: {args.mode}")
    MODES[args.mode](args)


if __name__ == '__main__':
    main()
