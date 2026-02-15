#!/usr/bin/env python3
"""
ROS2 Node: Guidance module — converts YOLO detections into PX4 offboard commands.

State machine
=============
    PREFLIGHT  →  stream setpoints for 2 s so PX4 accepts offboard
    TAKEOFF    →  position-mode climb to --takeoff-alt metres
    SEARCH     →  hover and wait for a YOLO detection
    TRACKING   →  velocity-mode pursuit (yaw + climb/descend + forward)

Detection topic
===============
    /detector/detection (geometry_msgs/PointStamped)
        point.x = u (px),  point.y = v (px),  point.z = confidence

Running
=======
    # Terminal 1: PX4 SITL + Gazebo  (make px4_sitl gz_x500)
    # Terminal 2: MicroXRCEAgent udp4 -p 8888
    # Terminal 3: detect_ros2.py  (webcam YOLO)
    # Terminal 4: guidance_node.py

    cd ~/drone_tracker
    source /opt/ros/humble/setup.bash && source ~/ws_px4/install/setup.bash
    export PATH="$HOME/snap/code/224/.local/bin:$PATH"
    PYTHONPATH="/opt/ros/humble/local/lib/python3.10/dist-packages:$PYTHONPATH" \
        uv run guidance_node.py
"""

from enum import IntEnum, auto
import math
import time
import argparse

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import PointStamped

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)


# ─── State machine ────────────────────────────────────────────────────
class Phase(IntEnum):
    PREFLIGHT = auto()   # stream setpoints, then arm + offboard
    TAKEOFF   = auto()   # climb to target altitude  (position mode)
    SEARCH    = auto()   # hover and wait for detection
    TRACKING  = auto()   # pursue the detected object (velocity mode)


class GuidanceNode(Node):
    """Subscribes to YOLO detections and sends velocity commands to PX4."""

    def __init__(self, args):
        super().__init__("guidance_node")

        # ── Configuration ──────────────────────────────────────────────
        self.IMG_W = args.img_width
        self.IMG_H = args.img_height
        self.MAX_VXY = args.max_vxy
        self.MAX_VZ = args.max_vz
        self.MAX_YAWSPEED = args.max_yawspeed
        self.APPROACH_VX = args.approach_speed
        self.TAKEOFF_ALT = args.takeoff_alt       # positive-up metres
        self.DETECTION_TIMEOUT = 1.0              # seconds w/o detection → search

        # ── Gains (proportional control) ───────────────────────────────
        self.KP_YAW = 1.0
        self.KP_VZ  = 0.8

        # ── Vehicle state ──────────────────────────────────────────────
        self.vehicle_x = 0.0
        self.vehicle_y = 0.0
        self.vehicle_z = 0.0          # NED (negative = above ground)
        self.vehicle_heading = 0.0
        self.arming_state = 0
        self.nav_state = 0

        # ── Detection state ────────────────────────────────────────────
        self.last_detection_time = 0.0
        self.det_u = self.IMG_W / 2.0
        self.det_v = self.IMG_H / 2.0
        self.det_conf = 0.0

        # ── Phase ──────────────────────────────────────────────────────
        self.phase = Phase.PREFLIGHT
        self.counter = 0               # 20 Hz tick counter
        self.last_cmd_time = 0.0

        # ── QoS for PX4 topics ─────────────────────────────────────────
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ── Subscribers ────────────────────────────────────────────────
        self.create_subscription(
            PointStamped, "/detector/detection", self._detection_cb, 10,
        )
        self.create_subscription(
            VehicleLocalPosition, "/fmu/out/vehicle_local_position_v1",
            self._pos_cb, qos,
        )
        self.create_subscription(
            VehicleStatus, "/fmu/out/vehicle_status_v1",
            self._status_cb, qos,
        )

        # ── Publishers ─────────────────────────────────────────────────
        self.ocm_pub = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", qos,
        )
        self.sp_pub = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos,
        )
        self.cmd_pub = self.create_publisher(
            VehicleCommand, "/fmu/in/vehicle_command", qos,
        )

        # ── 20 Hz loop ────────────────────────────────────────────────
        self.timer = self.create_timer(0.05, self._loop)
        self.get_logger().info(
            f"GuidanceNode started  |  image={self.IMG_W}x{self.IMG_H}  "
            f"takeoff_alt={self.TAKEOFF_ALT}m  approach={self.APPROACH_VX}m/s"
        )

    # ================================================================ #
    #  Callbacks                                                        #
    # ================================================================ #

    def _detection_cb(self, msg: PointStamped):
        self.det_u = msg.point.x
        self.det_v = msg.point.y
        self.det_conf = msg.point.z
        self.last_detection_time = time.monotonic()

    def _pos_cb(self, msg):
        self.vehicle_x = msg.x
        self.vehicle_y = msg.y
        self.vehicle_z = msg.z
        self.vehicle_heading = msg.heading

    def _status_cb(self, msg):
        prev_arm, prev_nav = self.arming_state, self.nav_state
        self.arming_state = msg.arming_state
        self.nav_state = msg.nav_state
        if msg.arming_state != prev_arm or msg.nav_state != prev_nav:
            self.get_logger().info(
                f"STATUS: arming={msg.arming_state}  nav={msg.nav_state}"
            )

    # ================================================================ #
    #  Helpers                                                          #
    # ================================================================ #

    def _ts(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    @property
    def is_armed(self):
        return self.arming_state == 2

    @property
    def is_offboard(self):
        return self.nav_state == 14

    @property
    def altitude(self):
        return -self.vehicle_z          # positive up

    def _send_cmd(self, command, **params):
        msg = VehicleCommand()
        msg.timestamp = self._ts()
        msg.command = command
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        for k, v in params.items():
            setattr(msg, k, v)
        self.cmd_pub.publish(msg)

    def _publish_ocm(self, *, position=False, velocity=False):
        ocm = OffboardControlMode()
        ocm.timestamp = self._ts()
        ocm.position = position
        ocm.velocity = velocity
        ocm.acceleration = False
        ocm.attitude = False
        ocm.body_rate = False
        self.ocm_pub.publish(ocm)

    def _publish_position_sp(self, x, y, z, yaw):
        sp = TrajectorySetpoint()
        sp.timestamp = self._ts()
        sp.position = [x, y, z]
        sp.velocity = [float("nan")] * 3
        sp.acceleration = [float("nan")] * 3
        sp.jerk = [float("nan")] * 3
        sp.yaw = yaw
        sp.yawspeed = float("nan")
        self.sp_pub.publish(sp)

    def _publish_velocity_sp(self, vx, vy, vz, yawspeed):
        sp = TrajectorySetpoint()
        sp.timestamp = self._ts()
        sp.position = [float("nan")] * 3
        sp.velocity = [vx, vy, vz]
        sp.acceleration = [float("nan")] * 3
        sp.jerk = [float("nan")] * 3
        sp.yaw = float("nan")
        sp.yawspeed = yawspeed
        self.sp_pub.publish(sp)

    # ================================================================ #
    #  Main loop  (20 Hz)                                               #
    # ================================================================ #

    def _loop(self):
        self.counter += 1

        if self.phase == Phase.PREFLIGHT:
            self._phase_preflight()
        elif self.phase == Phase.TAKEOFF:
            self._phase_takeoff()
        elif self.phase == Phase.SEARCH:
            self._phase_search()
        elif self.phase == Phase.TRACKING:
            self._phase_tracking()

    # ── PREFLIGHT ──────────────────────────────────────────────────────
    def _phase_preflight(self):
        """Stream position setpoints for 2 s, then arm + offboard."""
        self._publish_ocm(position=True)
        self._publish_position_sp(
            self.vehicle_x, self.vehicle_y, self.vehicle_z,
            self.vehicle_heading,
        )

        now = time.monotonic()
        if self.counter >= 40 and (now - self.last_cmd_time) > 1.0:
            self.last_cmd_time = now
            if not self.is_offboard:
                self.get_logger().info("→ Sending OFFBOARD mode command")
                self._send_cmd(
                    VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                    param1=1.0, param2=6.0,
                )
            if not self.is_armed:
                self.get_logger().info("→ Sending ARM command")
                self._send_cmd(
                    VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                    param1=1.0,
                )

        if self.is_armed and self.is_offboard:
            self.get_logger().info("=== ARMED + OFFBOARD → TAKEOFF ===")
            self.phase = Phase.TAKEOFF

    # ── TAKEOFF ────────────────────────────────────────────────────────
    def _phase_takeoff(self):
        """Climb to TAKEOFF_ALT using position mode."""
        self._publish_ocm(position=True)
        target_z = -self.TAKEOFF_ALT   # NED
        self._publish_position_sp(
            self.vehicle_x, self.vehicle_y, target_z,
            self.vehicle_heading,
        )

        if self.counter % 20 == 0:
            self.get_logger().info(
                f"TAKEOFF  alt={self.altitude:.2f}/{self.TAKEOFF_ALT:.1f}m"
            )

        if self.altitude >= self.TAKEOFF_ALT - 0.3:
            self.get_logger().info("=== TAKEOFF COMPLETE → SEARCH ===")
            self.phase = Phase.SEARCH

    # ── SEARCH  ────────────────────────────────────────────────────────
    def _phase_search(self):
        """Hover in place and wait for a YOLO detection."""
        self._publish_ocm(velocity=True)
        self._publish_velocity_sp(0.0, 0.0, 0.0, 0.0)

        if self.counter % 40 == 0:
            self.get_logger().info(
                f"SEARCH — hovering at {self.altitude:.1f}m, waiting for detection…"
            )

        if self._has_detection():
            self.get_logger().info("=== DETECTION ACQUIRED → TRACKING ===")
            self.phase = Phase.TRACKING

    # ── TRACKING ───────────────────────────────────────────────────────
    def _phase_tracking(self):
        """Pursue detected object with velocity commands."""
        if not self._has_detection():
            self.get_logger().info("Detection lost → SEARCH")
            self.phase = Phase.SEARCH
            return

        self._publish_ocm(velocity=True)

        # Normalised pixel error [-1, +1]
        cx, cy = self.IMG_W / 2.0, self.IMG_H / 2.0
        err_x = (self.det_u - cx) / cx      # >0 = object right of centre
        err_y = (self.det_v - cy) / cy       # >0 = object below centre

        # Yaw toward the object
        yawspeed = self.KP_YAW * err_x * self.MAX_YAWSPEED
        yawspeed = max(-self.MAX_YAWSPEED, min(self.MAX_YAWSPEED, yawspeed))

        # Vertical: centre object in frame (NED +z = down)
        vz = self.KP_VZ * err_y * self.MAX_VZ
        vz = max(-self.MAX_VZ, min(self.MAX_VZ, vz))

        # Forward approach in body-forward direction → NED
        vx_ned = self.APPROACH_VX * math.cos(self.vehicle_heading)
        vy_ned = self.APPROACH_VX * math.sin(self.vehicle_heading)

        # Clamp horizontal speed
        speed = math.hypot(vx_ned, vy_ned)
        if speed > self.MAX_VXY:
            s = self.MAX_VXY / speed
            vx_ned *= s
            vy_ned *= s

        self._publish_velocity_sp(vx_ned, vy_ned, vz, yawspeed)

        self.get_logger().info(
            f"TRACK err=({err_x:+.2f},{err_y:+.2f})  "
            f"vel=({vx_ned:+.2f},{vy_ned:+.2f},{vz:+.2f})  "
            f"yaw={yawspeed:+.2f}  conf={self.det_conf:.2f}",
            throttle_duration_sec=0.5,
        )

    # ── helpers ────────────────────────────────────────────────────────
    def _has_detection(self):
        return (time.monotonic() - self.last_detection_time) < self.DETECTION_TIMEOUT


# ====================================================================
def main():
    parser = argparse.ArgumentParser(description="Guidance node for PX4 offboard")
    parser.add_argument("--img-width",  type=int,   default=640)
    parser.add_argument("--img-height", type=int,   default=480)
    parser.add_argument("--max-vxy",    type=float, default=1.5,  help="m/s")
    parser.add_argument("--max-vz",     type=float, default=0.5,  help="m/s")
    parser.add_argument("--max-yawspeed", type=float, default=0.5, help="rad/s")
    parser.add_argument("--approach-speed", type=float, default=0.5, help="m/s")
    parser.add_argument("--takeoff-alt", type=float, default=5.0, help="metres")
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = GuidanceNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
