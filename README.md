# Drone Tracker

This is what I worked on the EDTH Hackathon in Munich on 12.02.-15.02.2026. 

Detect objects with a webcam (YOLOv8) and fly a PX4 drone toward them in
Gazebo simulation. The system is split into two ROS 2 nodes connected by a
standard topic.

## Architecture

```
┌────────────┐  /detector/detection   ┌────────────────┐  px4_msgs   ┌────────────┐
│ detect_ros │ ────────────────────▶  │ guidance_node  │ ──────────▶ │  PX4 SITL  │
│  (YOLOv8)  │   PointStamped        │                │             │  + Gazebo   │
└─────┬──────┘   (u, v, confidence)   └───────┬────────┘             └──────┬─────┘
      │                                       │                            │
   webcam                              /fmu/out/vehicle_*           MicroXRCEAgent
                                       /fmu/in/offboard_*            (DDS bridge)
                                       /fmu/in/trajectory_setpoint
                                       /fmu/in/vehicle_command
```

| Node | File | Purpose |
|---|---|---|
| **detect_ros2** | `detect_ros2.py` | Grabs webcam frames, runs YOLOv8, publishes the highest-confidence detection as a `PointStamped` (`x`=u px, `y`=v px, `z`=confidence) on `/detector/detection` and an annotated image on `/detector/annotated`. |
| **guidance_node** | `guidance_node.py` | State machine (PREFLIGHT → TAKEOFF → SEARCH → TRACKING). Arms the drone, takes off to a target altitude, then converts pixel-space detection error into velocity + yaw-rate commands sent to PX4 via offboard control. Hovers when no detection is present. |

### Guidance state machine

```
PREFLIGHT ──▶ TAKEOFF ──▶ SEARCH ◀──▶ TRACKING
   │              │           │             │
   │ stream       │ climb to  │ hover,      │ velocity pursuit:
   │ setpoints    │ target    │ wait for    │  yaw toward target
   │ for 2 s,     │ altitude  │ detection   │  climb/descend to
   │ then arm +   │           │             │  center in frame
   │ offboard     │           │             │  fly forward
```

## Prerequisites

| Component | Version used | Notes |
|---|---|---|
| Ubuntu | 22.04 | |
| ROS 2 | Humble | `sudo apt install ros-humble-desktop` |
| PX4-Autopilot | v1.17+ (main branch) | Cloned to `~/PX4-Autopilot` |
| Gazebo | Harmonic (8.x) | Installed with PX4 |
| Micro XRCE-DDS Agent | any recent build | `MicroXRCEAgent` on PATH |
| uv | ≥ 0.10 | Python package manager — `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| px4_msgs (ROS 2) | matching PX4 branch | Built in `~/ws_px4` (see below) |
| Webcam | any USB / laptop cam | `/dev/video0` by default |

### One-time setup

```bash
# 1. Build px4_msgs (only needed once)
mkdir -p ~/ws_px4/src && cd ~/ws_px4/src
git clone https://github.com/PX4/px4_msgs.git
cd ~/ws_px4
source /opt/ros/humble/setup.bash
colcon build --packages-select px4_msgs

# 2. Install Python dependencies (run from this repo)
cd ~/drone_tracker
uv sync          # creates .venv and installs ultralytics + opencv
```

## Launching

You need **four terminals**. Each one needs the ROS 2 and workspace
environment sourced. The common preamble for every terminal is:

```bash
source /opt/ros/humble/setup.bash
source ~/ws_px4/install/setup.bash
export PATH="$HOME/snap/code/224/.local/bin:$PATH"   # if uv was installed via snap/code
cd ~/drone_tracker
```

### Terminal 1 — PX4 SITL + Gazebo

```bash
cd ~/PX4-Autopilot
make px4_sitl gz_x500
```

Wait until you see the PX4 shell prompt (`pxh>`) and Gazebo opens with the
x500 quadrotor sitting on the ground.

### Terminal 2 — Micro XRCE-DDS Agent

```bash
MicroXRCEAgent udp4 -p 8888
```

This bridges PX4's internal DDS client to the ROS 2 network. You should see
`[info] session established` messages once PX4 connects.

**Verify topics are flowing:**

```bash
# in a spare terminal
ros2 topic list | grep fmu     # should show ~65 topics
```

### Terminal 3 — YOLO Detector

```bash
PYTHONPATH="/opt/ros/humble/local/lib/python3.10/dist-packages:$PYTHONPATH" \
    uv run detect_ros2.py --show
```

| Flag | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index or video file path |
| `--model` | `yolov8n.pt` | YOLO model weights |
| `--conf` | `0.5` | Minimum detection confidence |
| `--classes` | all | COCO class IDs to detect (e.g. `--classes 0` for person only) |
| `--show` | off | Open an OpenCV window with annotated video |

### Terminal 4 — Guidance Node

```bash
PYTHONPATH="/opt/ros/humble/local/lib/python3.10/dist-packages:$PYTHONPATH" \
    uv run guidance_node.py
```

| Flag | Default | Description |
|---|---|---|
| `--img-width` | `640` | Detector image width (pixels) |
| `--img-height` | `480` | Detector image height (pixels) |
| `--max-vxy` | `1.5` | Max horizontal speed (m/s) |
| `--max-vz` | `0.5` | Max vertical speed (m/s) |
| `--max-yawspeed` | `0.5` | Max yaw rate (rad/s) |
| `--approach-speed` | `0.5` | Forward approach speed (m/s) |
| `--takeoff-alt` | `5.0` | Takeoff altitude (m) |

Once the guidance node starts you should see:

```
GuidanceNode started  |  image=640x480  takeoff_alt=5.0m  approach=0.5m/s
→ Sending OFFBOARD mode command
→ Sending ARM command
=== ARMED + OFFBOARD → TAKEOFF ===
TAKEOFF  alt=0.51/5.0m
...
=== TAKEOFF COMPLETE → SEARCH ===
=== DETECTION ACQUIRED → TRACKING ===
TRACK err=(+0.06,+0.47)  vel=(-0.05,+0.50,+0.19)  yaw=+0.03  conf=0.88
```

## Standalone scripts

| Script | What it does |
|---|---|
| `detect_webcam.py` | Pure-Python YOLO webcam test (no ROS 2). Good for verifying the camera + model work. |
| `offboard_test.py` | Minimal arm → takeoff → hover test (no YOLO). Good for verifying PX4 offboard communication. |

## Troubleshooting

| Problem | Fix |
|---|---|
| `ros2 topic list` shows nothing from PX4 | Make sure `MicroXRCEAgent udp4 -p 8888` is running |
| ARM command is rejected | PX4 SITL needs a few seconds after boot for EKF to converge; the guidance node retries automatically |
| `cv_bridge` / numpy errors | The node avoids `cv_bridge` entirely due to numpy 1.x/2.x incompatibility — no fix needed |
| `uv: command not found` | `export PATH="$HOME/snap/code/224/.local/bin:$PATH"` or reinstall uv |
| Webcam not found | Check `ls /dev/video*` and pass `--source <index>` to the detector |
