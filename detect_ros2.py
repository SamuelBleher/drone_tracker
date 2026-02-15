#!/usr/bin/env python3
"""
ROS2 Node: YOLO webcam drone detector.

Architecture
============
This node sits at the start of the perception pipeline:

    ┌──────────┐      ┌────────────────┐      ┌──────────────┐      ┌─────────┐
    │  Webcam  │─────▶│  detector_node │─────▶│ guidance_node│─────▶│  PX4    │
    │ (or sim) │ BGR  │  (this file)   │ det  │  (phase 3)   │ cmd  │ offboard│
    └──────────┘      └────────────────┘      └──────────────┘      └─────────┘

What this node does
-------------------
1. Opens a video source (webcam index or file path).
2. Grabs frames in a timer callback at ~30 Hz.
3. Runs YOLOv8 inference on each frame.
4. Publishes:
   - /detector/detection   (geometry_msgs/PointStamped)
       The (u, v, confidence) of the best detection in image coordinates.
       x = u (pixels from left),  y = v (pixels from top),  z = confidence.
       frame_id = "camera" so downstream nodes know the coordinate space.
   - /detector/annotated    (sensor_msgs/Image)
       The BGR frame with bounding boxes drawn, so you can view it in
       `rqt_image_view` or `rviz2` without needing a display on the robot.
5. Optionally shows a local OpenCV window (--show flag).

Why PointStamped?
-----------------
It's the simplest standard message that carries a stamped 3D point.
We pack (u, v, conf) into (x, y, z) since at this stage we only have
2D pixel coordinates — no depth yet.  The guidance node will convert
these pixel coordinates into a bearing (yaw/pitch error) and generate
velocity commands for PX4.

Running
-------
    # Terminal 1 – make sure ROS2 is sourced
    source /opt/ros/humble/setup.bash

    # Terminal 2 – run the node (PYTHONPATH trick explained below)
    cd ~/drone_tracker
    source /opt/ros/humble/setup.bash
    PYTHONPATH="/opt/ros/humble/local/lib/python3.10/dist-packages:\
/opt/ros/humble/lib/python3.10/site-packages:$PYTHONPATH" \
        uv run detect_ros2.py --show

    # Terminal 3 – verify topics
    ros2 topic list
    ros2 topic echo /detector/detection
"""

import argparse
import sys
import time
import struct

import cv2
import numpy as np
from ultralytics import YOLO

# ROS2 imports — these come from the system ROS2 installation,
# not from the uv venv.  We add them to PYTHONPATH at launch time.
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import Image
from std_msgs.msg import Header


def cv2_to_imgmsg(cv_image: np.ndarray, encoding: str = "bgr8") -> Image:
    """Convert an OpenCV image (numpy array) to a sensor_msgs/Image.

    We do this manually instead of using cv_bridge to avoid the
    numpy 1.x vs 2.x incompatibility in the ROS2 Humble cv_bridge.
    """
    msg = Image()
    msg.height, msg.width = cv_image.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = False
    msg.step = cv_image.strides[0]  # bytes per row
    msg.data = cv_image.tobytes()
    return msg


class DetectorNode(Node):
    """ROS2 node that runs YOLOv8 on a webcam and publishes detections."""

    def __init__(self, args):
        super().__init__("detector_node")

        # --- Parameters (could also be ROS2 params, kept as args for clarity) ---
        self.show_gui = args.show
        self.conf_threshold = args.conf
        self.filter_classes = args.classes  # e.g. [4] for "airplane"

        # --- Load YOLO model ---
        self.get_logger().info(f"Loading YOLO model: {args.model}")
        self.model = YOLO(args.model)
        self.get_logger().info("Model loaded.")

        # --- Open video source ---
        source = int(args.source) if args.source.isdigit() else args.source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            self.get_logger().error(f"Cannot open video source: {source}")
            sys.exit(1)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(f"Video source opened: {w}x{h}")

        # --- Publishers ---
        #  /detector/detection  → best detection centroid (u, v, conf)
        self.det_pub = self.create_publisher(PointStamped, "/detector/detection", 10)

        #  /detector/annotated  → annotated image for rqt_image_view / rviz
        self.img_pub = self.create_publisher(Image, "/detector/annotated", 5)

        # --- Timer: drives the grab→detect→publish loop ---
        fps = 30.0
        self.timer = self.create_timer(1.0 / fps, self.timer_callback)

        self.fps_smooth = 0.0
        self.get_logger().info("DetectorNode running.  Ctrl+C to stop.")

    # ------------------------------------------------------------------ #
    def timer_callback(self):
        """Called ~30 times/sec.  Grabs a frame, runs YOLO, publishes."""
        t0 = time.perf_counter()

        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warn("Cannot read frame — end of stream?")
            return

        # --- Run inference ---
        results = self.model(
            frame,
            conf=self.conf_threshold,
            classes=self.filter_classes,
            verbose=False,
        )

        boxes = results[0].boxes
        now = self.get_clock().now().to_msg()

        # --- Publish best detection ---
        if len(boxes) > 0:
            # Pick highest-confidence detection
            best_idx = int(boxes.conf.argmax())
            best_box = boxes[best_idx]

            cls_id = int(best_box.cls[0])
            cls_name = self.model.names[cls_id]
            conf = float(best_box.conf[0])
            x1, y1, x2, y2 = best_box.xyxy[0].tolist()
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

            pt = PointStamped()
            pt.header = Header(stamp=now, frame_id="camera")
            pt.point.x = cx   # u  (pixels)
            pt.point.y = cy   # v  (pixels)
            pt.point.z = conf # confidence
            self.det_pub.publish(pt)

            self.get_logger().info(
                f"[{cls_name}] conf={conf:.2f} center=({cx:.0f},{cy:.0f})",
                throttle_duration_sec=0.5,
            )

        # --- Annotate & publish image ---
        annotated = results[0].plot()

        dt = time.perf_counter() - t0
        fps_now = 1.0 / dt if dt > 0 else 0
        self.fps_smooth = 0.1 * fps_now + 0.9 * self.fps_smooth
        cv2.putText(
            annotated,
            f"FPS: {self.fps_smooth:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )

        img_msg = cv2_to_imgmsg(annotated, encoding="bgr8")
        img_msg.header = Header(stamp=now, frame_id="camera")
        self.img_pub.publish(img_msg)

        # --- Local GUI (optional) ---
        if self.show_gui:
            cv2.imshow("Detector Node", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self.get_logger().info("'q' pressed — shutting down.")
                raise SystemExit

    # ------------------------------------------------------------------ #
    def destroy_node(self):
        self.cap.release()
        if self.show_gui:
            cv2.destroyAllWindows()
        super().destroy_node()


def main():
    parser = argparse.ArgumentParser(description="ROS2 YOLO Detector Node")
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model file")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--classes", type=int, nargs="*", default=None,
                        help="COCO class IDs to filter (e.g. 4 = airplane)")
    parser.add_argument("--show", action="store_true", help="Show local OpenCV window")

    # ROS2 may inject its own args; split them out
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = DetectorNode(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
