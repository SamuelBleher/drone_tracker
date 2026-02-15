#!/usr/bin/env python3
"""
Minimal PX4 offboard test: arm → takeoff → hover at 5m.
No YOLO, no detector — just verifies ROS2 ↔ PX4 communication.

Usage:
    cd ~/drone_tracker
    source /opt/ros/humble/setup.bash && source ~/ws_px4/install/setup.bash
    export PATH="$HOME/snap/code/224/.local/bin:$PATH"
    PYTHONPATH="/opt/ros/humble/local/lib/python3.10/dist-packages:$PYTHONPATH" \
        uv run offboard_test.py
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)

import time


class OffboardTest(Node):
    def __init__(self):
        super().__init__("offboard_test")

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Subscribers
        self.create_subscription(
            VehicleLocalPosition, "/fmu/out/vehicle_local_position_v1",
            self._pos_cb, qos,
        )
        self.create_subscription(
            VehicleStatus, "/fmu/out/vehicle_status_v1",
            self._status_cb, qos,
        )

        # Publishers
        self.ocm_pub = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self.sp_pub = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos)
        self.cmd_pub = self.create_publisher(
            VehicleCommand, "/fmu/in/vehicle_command", qos)

        # State
        self.vehicle_x = 0.0
        self.vehicle_y = 0.0
        self.vehicle_z = 0.0
        self.vehicle_heading = 0.0
        self.arming_state = 0
        self.nav_state = 0
        self.counter = 0
        self.last_cmd_time = 0.0

        # 20 Hz control loop
        self.timer = self.create_timer(0.05, self._loop)
        self.get_logger().info("OffboardTest node started — will arm + takeoff to 5m")

    # ── Callbacks ──────────────────────────────────────────────────────

    def _pos_cb(self, msg):
        self.vehicle_x = msg.x
        self.vehicle_y = msg.y
        self.vehicle_z = msg.z
        self.vehicle_heading = msg.heading

    def _status_cb(self, msg):
        prev_arm = self.arming_state
        prev_nav = self.nav_state
        self.arming_state = msg.arming_state
        self.nav_state = msg.nav_state
        if msg.arming_state != prev_arm or msg.nav_state != prev_nav:
            self.get_logger().info(
                f"STATUS CHANGE: arming={msg.arming_state} nav={msg.nav_state}"
            )

    # ── Helpers ────────────────────────────────────────────────────────

    def _ts(self):
        return int(self.get_clock().now().nanoseconds / 1000)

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

    @property
    def is_armed(self):
        return self.arming_state == 2  # ARMING_STATE_ARMED

    @property
    def is_offboard(self):
        return self.nav_state == 14  # NAVIGATION_STATE_OFFBOARD

    @property
    def altitude(self):
        return -self.vehicle_z  # NED → positive-up

    # ── Main loop ──────────────────────────────────────────────────────

    def _loop(self):
        self.counter += 1

        # 1. Always publish OffboardControlMode (position mode)
        ocm = OffboardControlMode()
        ocm.timestamp = self._ts()
        ocm.position = True
        ocm.velocity = False
        ocm.acceleration = False
        ocm.attitude = False
        ocm.body_rate = False
        self.ocm_pub.publish(ocm)

        # 2. Always publish a position setpoint (hold XY, target Z)
        target_z = -5.0  # NED: -5 = 5m above ground
        sp = TrajectorySetpoint()
        sp.timestamp = self._ts()
        sp.position = [self.vehicle_x, self.vehicle_y, target_z]
        sp.velocity = [float("nan"), float("nan"), float("nan")]
        sp.acceleration = [float("nan"), float("nan"), float("nan")]
        sp.jerk = [float("nan"), float("nan"), float("nan")]
        sp.yaw = self.vehicle_heading
        sp.yawspeed = float("nan")
        self.sp_pub.publish(sp)

        # 3. After 2 seconds of streaming, try arm + offboard (retry every 1s)
        now = time.monotonic()
        if self.counter >= 40 and (now - self.last_cmd_time) > 1.0:
            self.last_cmd_time = now

            if not self.is_offboard:
                self.get_logger().info("Sending OFFBOARD mode command...")
                self._send_cmd(
                    VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                    param1=1.0, param2=6.0,
                )

            if not self.is_armed:
                self.get_logger().info("Sending ARM command...")
                self._send_cmd(
                    VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                    param1=1.0,
                )

        # 4. Log progress
        if self.counter % 20 == 0:
            self.get_logger().info(
                f"counter={self.counter}  armed={self.is_armed}  "
                f"offboard={self.is_offboard}  alt={self.altitude:.2f}m"
            )


def main():
    rclpy.init()
    node = OffboardTest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
