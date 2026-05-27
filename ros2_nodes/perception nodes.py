"""
ROS2 Integration — Camera & Detection/Tracking Publisher/Subscriber Nodes
AI-Powered Robotics Perception System

Node graph:
  /camera_node  →  /raw_image  →  /detection_node  →  /tracked_objects
                                                    →  /detection_image

Run with:
  ros2 run robotics_perception camera_node
  ros2 run robotics_perception detection_node
"""

import sys
import json
import numpy as np
import cv2
from typing import Optional

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image, CameraInfo
    from std_msgs.msg import String, Header
    from geometry_msgs.msg import Point, PoseArray, Pose
    from visualization_msgs.msg import Marker, MarkerArray
    from cv_bridge import CvBridge
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    print("[WARN] rclpy not found. ROS2 nodes will not run. "
          "Install ROS2 Humble and source /opt/ros/humble/setup.bash")


# ──────────────────────────────────────────────────────────────────────────────
#  Camera Node — publishes raw frames
# ──────────────────────────────────────────────────────────────────────────────

if ROS2_AVAILABLE:

    class CameraNode(Node):
        """
        Captures frames from a webcam (or video file) and publishes them
        to /raw_image as sensor_msgs/Image at the target FPS.
        """

        def __init__(self):
            super().__init__('camera_node')

            # Declare parameters (can be overridden via ros2 run ... --ros-args -p)
            self.declare_parameter('camera_id', 0)
            self.declare_parameter('fps', 30)
            self.declare_parameter('width', 1280)
            self.declare_parameter('height', 720)
            self.declare_parameter('video_path', '')

            cam_id = self.get_parameter('camera_id').value
            fps = self.get_parameter('fps').value
            w = self.get_parameter('width').value
            h = self.get_parameter('height').value
            video_path = self.get_parameter('video_path').value

            # Publishers
            self.pub_image = self.create_publisher(Image, '/raw_image', 10)
            self.pub_info = self.create_publisher(CameraInfo, '/camera_info', 10)
            self.bridge = CvBridge()

            # OpenCV capture
            source = video_path if video_path else cam_id
            self.cap = cv2.VideoCapture(source)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self.cap.set(cv2.CAP_PROP_FPS, fps)

            self.timer = self.create_timer(1.0 / fps, self._publish_frame)
            self.get_logger().info(f"CameraNode started (source={source}, {w}x{h} @ {fps}fps)")

        def _publish_frame(self):
            ret, frame = self.cap.read()
            if not ret:
                self.get_logger().warn("Failed to read frame — looping video or camera disconnected.")
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return

            stamp = self.get_clock().now().to_msg()

            # Publish image
            msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            msg.header = Header(stamp=stamp, frame_id='camera_link')
            self.pub_image.publish(msg)

        def destroy_node(self):
            self.cap.release()
            super().destroy_node()


    # ──────────────────────────────────────────────────────────────────────────
    #  Detection Node — subscribes to images, publishes detections + tracks
    # ──────────────────────────────────────────────────────────────────────────

    class DetectionNode(Node):
        """
        Subscribes to /raw_image, runs YOLO + DeepSORT, publishes:
          /tracked_objects  (std_msgs/String — JSON array of tracks)
          /detection_image  (sensor_msgs/Image — annotated frame)
          /object_markers   (visualization_msgs/MarkerArray — RViz 3D markers)
        """

        def __init__(self):
            super().__init__('detection_node')

            # Parameters
            self.declare_parameter('model_path', 'yolov8n.pt')
            self.declare_parameter('conf_threshold', 0.5)
            self.declare_parameter('max_age', 30)
            self.declare_parameter('min_hits', 3)

            model_path = self.get_parameter('model_path').value
            conf = self.get_parameter('conf_threshold').value
            max_age = self.get_parameter('max_age').value
            min_hits = self.get_parameter('min_hits').value

            self.bridge = CvBridge()

            # Lazy-import perception modules
            import sys, os
            sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
            from detection.detector import YOLOv8Detector
            from tracking.tracker import DeepSORTTracker
            from calibration.stereo_vision import MonocularDistanceEstimator

            self.detector = YOLOv8Detector(model_path=model_path, conf_threshold=conf)
            self.tracker = DeepSORTTracker(max_age=max_age, min_hits=min_hits)
            self.estimator = MonocularDistanceEstimator()

            # Sub / pub
            self.sub = self.create_subscription(Image, '/raw_image', self._callback, 10)
            self.pub_tracks = self.create_publisher(String, '/tracked_objects', 10)
            self.pub_image = self.create_publisher(Image, '/detection_image', 10)
            self.pub_markers = self.create_publisher(MarkerArray, '/object_markers', 10)

            self.get_logger().info("DetectionNode ready.")

        def _callback(self, msg: Image):
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

            detections = self.detector.detect(frame)
            tracks = self.tracker.update(detections)

            # Distance estimation
            for track in tracks:
                bbox_h = track.bbox[3] - track.bbox[1]
                track.distance_m = self.estimator.estimate(track.class_name, bbox_h)

            # Draw
            annotated = self.tracker.draw_tracks(frame, tracks)

            # Publish annotated image
            img_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            img_msg.header = msg.header
            self.pub_image.publish(img_msg)

            # Publish JSON tracks
            payload = []
            for t in tracks:
                payload.append({
                    'id': t.track_id,
                    'class': t.class_name,
                    'bbox': list(t.bbox),
                    'center': list(t.center),
                    'confidence': round(t.confidence, 3),
                    'distance_m': round(t.distance_m, 2) if t.distance_m else None,
                    'velocity': list(t.velocity),
                })
            self.pub_tracks.publish(String(data=json.dumps(payload)))

            # Publish RViz markers
            self._publish_markers(tracks, msg.header)

        def _publish_markers(self, tracks, header):
            markers = MarkerArray()
            for i, t in enumerate(tracks):
                m = Marker()
                m.header = header
                m.ns = 'detected_objects'
                m.id = t.track_id
                m.type = Marker.CUBE
                m.action = Marker.ADD
                m.pose.position.x = float(t.center[0])
                m.pose.position.y = float(t.center[1])
                m.pose.position.z = t.distance_m if t.distance_m else 1.0
                m.pose.orientation.w = 1.0
                m.scale.x = 0.3
                m.scale.y = 0.3
                m.scale.z = 0.3
                m.color.a = 0.8
                m.color.r = 0.0
                m.color.g = 1.0
                m.color.b = 0.5
                m.lifetime.sec = 1
                markers.markers.append(m)
            self.pub_markers.publish(markers)


    # ──────────────────────────────────────────────────────────────────────────
    #  Entry points
    # ──────────────────────────────────────────────────────────────────────────

    def run_camera_node():
        rclpy.init()
        node = CameraNode()
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy_node()
            rclpy.shutdown()


    def run_detection_node():
        rclpy.init()
        node = DetectionNode()
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy_node()
            rclpy.shutdown()


else:
    # Stub so the rest of the project can import without ROS2
    def run_camera_node():
        print("ROS2 not available. Install ROS2 Humble to use this node.")

    def run_detection_node():
        print("ROS2 not available. Install ROS2 Humble to use this node.")


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'detection'
    if mode == 'camera':
        run_camera_node()
    else:
        run_detection_node()
