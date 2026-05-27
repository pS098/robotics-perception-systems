# AI-Powered Robotics Perception System

> Real-time robotics perception using **YOLOv8 · OpenCV · DeepSORT · Stereo Vision · ROS2**

Built as a portfolio project targeting Computer Vision internship / full-time roles in robotics.

---

## What it does

| Feature | Tech |
|---|---|
| Real-time object detection | YOLOv8 + PyTorch |
| Multi-object tracking with IDs | DeepSORT (Kalman + IoU) |
| Distance estimation | Monocular (pinhole model) + Stereo SGBM |
| Camera calibration | OpenCV chessboard |
| Multi-camera monitoring | Threaded pipeline + tiled dashboard |
| Robotics integration | ROS2 publisher / subscriber nodes |
| Restricted zone alerts | Intrusion detection |
| FPS optimisation | Thread-per-camera, frame-drop strategy |

---

## Architecture

```
Camera Feed(s)
      │
      ▼
OpenCV Preprocessing          ← resize, undistort, colour normalise
      │
      ▼
YOLOv8 Detection              ← bounding boxes + class + confidence
      │
      ▼
DeepSORT Tracking             ← Kalman prediction + IoU matching → Track IDs
      │
      ▼
Distance Estimation           ← monocular or stereo depth
      │
      ▼
ROS2 Communication            ← /tracked_objects · /detection_image · /object_markers
      │
      ▼
Visualisation Dashboard       ← tiled multi-cam, alerts, motion trails
```

---

## Project Structure

```
robotics-perception-system/
├── main.py                     ← CLI entry point (all modes)
├── requirements.txt
│
├── detection/
│   └── detector.py             ← YOLOv8Detector, FPSTracker
│
├── tracking/
│   └── tracker.py              ← DeepSORTTracker, KalmanBoxTracker, Track
│
├── calibration/
│   └── stereo_vision.py        ← CameraCalibrator, MonocularDistanceEstimator,
│                                  StereoDistanceEstimator
│
├── ros2_nodes/
│   └── perception_nodes.py     ← CameraNode, DetectionNode (ROS2)
│
├── utils/
│   └── pipeline.py             ← CameraStream, PerceptionWorker,
│                                  MultiCameraDashboard, run_pipeline
│
├── models/                     ← Place YOLOv8 .pt weights here
├── demo_videos/                ← Sample test videos
└── docs/                       ← Additional documentation
```

---

## Quick Start

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

> ROS2 (optional) must be installed separately:
> ```bash
> sudo apt install ros-humble-desktop ros-humble-cv-bridge
> source /opt/ros/humble/setup.bash
> ```

### 2 — Single camera (webcam)

```bash
python main.py --mode single --source 0 --model yolov8n.pt --conf 0.5
```

### 3 — Multi-camera dashboard

```bash
python main.py --mode multi --sources 0 1 --model yolov8n.pt
```

Use video files instead of camera indices:

```bash
python main.py --mode multi --sources video1.mp4 video2.mp4
```

### 4 — Camera calibration wizard

```bash
python main.py --mode calibrate --source 0 --calib-out calibration/my_cam.json
```

Point at a 9×6 chessboard, press **SPACE** to capture ≥ 10 frames, then **Q**.

### 5 — ROS2 nodes

```bash
# Terminal 1 — publish camera frames
python main.py --mode ros2_camera

# Terminal 2 — run detection + tracking
python main.py --mode ros2_detect
```

Inspect output:

```bash
ros2 topic echo /tracked_objects
ros2 run rqt_image_view rqt_image_view /detection_image
rviz2   # add MarkerArray on /object_markers
```

### 6 — Save output video

```bash
python main.py --mode single --source 0 --save output.mp4
```

---

## Key Design Decisions

### Threading model
Each camera runs inside its own `CameraStream` thread (daemon) using a size-2 queue.
When the pipeline can't keep up, stale frames are dropped automatically, so the model always sees the latest frame — trading completeness for latency.

### Kalman filter state
State vector `[cx, cy, s, r, ċx, ċy, ṡ]` where `s = area`, `r = aspect ratio`.
Aspect ratio is assumed constant, a reasonable approximation for rigid objects.

### Distance estimation
- **Monocular**: `D = (H_real × f_y) / H_pixels` using known average heights per class.
- **Stereo**: SGBM disparity followed by `D = (f × B) / disparity`. Requires stereo calibration.

### ROS2 message types
- Raw frames → `sensor_msgs/Image` via `cv_bridge`
- Track data → `std_msgs/String` (JSON, easy to parse in any language / node)
- 3-D markers → `visualization_msgs/MarkerArray` for RViz

---

## Resume Bullet Points (copy-ready)

```
AI-Powered Robotics Perception System  |  Python · OpenCV · YOLOv8 · PyTorch · ROS2 · DeepSORT

• Developed a real-time computer vision pipeline for object detection, tracking, and
  distance estimation using YOLOv8 and OpenCV, achieving low-latency inference.

• Implemented multi-object tracking with DeepSORT (Kalman filter + IoU matching),
  assigning persistent IDs and motion trails to detected objects.

• Integrated perception modules with ROS2 publisher/subscriber nodes, publishing
  annotated frames, JSON track data, and 3-D RViz markers for robotics communication.

• Built a threaded multi-camera monitoring dashboard with intrusion-detection alerts
  and restricted-zone enforcement across N simultaneous video streams.

• Applied camera calibration (chessboard, OpenCV) and stereo vision concepts for
  spatial perception; implemented monocular depth estimation via the pinhole model.
```

---

## Extending the Project

| Extension | How |
|---|---|
| Pose estimation | Add `YOLOv8-pose` or MediaPipe Holistic |
| Appearance Re-ID | Plug in a Torchreid feature extractor into `DeepSORTTracker` |
| TensorRT inference | Export `model.export(format='engine')` and load via Ultralytics |
| ONNX export | `model.export(format='onnx')` and load with `onnxruntime` |
| Stereo depth | Calibrate two cameras with `cv2.stereoCalibrate` and use `StereoDistanceEstimator` |
| Activity recognition | Buffer pose keypoints and classify with an LSTM |

---

## Requirements Mapping (D-Tech Global JD)

| JD Requirement | Implementation |
|---|---|
| Detection / tracking / segmentation | YOLOv8 + DeepSORT |
| 2D/3D vision | OpenCV + stereo depth |
| OpenCV + deep learning | Core pipeline |
| Camera calibration + multi-camera | `CameraCalibrator`, `MultiCameraDashboard` |
| ROS/ROS2 integration | `CameraNode`, `DetectionNode` |
| CV pipeline optimisation | Threading, frame-skipping, FPS tracking |
| TensorFlow/PyTorch | PyTorch backend via Ultralytics |
| Python/C++ | Python (C++ port straightforward via OpenCV C++ API) |

---

## License
MIT — free to use, modify, and include in your portfolio.
