# Walkie XR Teleoperation System

XR (VR) teleoperation system for Walkie dual-arm robot using Quest 3 headset.

## Overview

This system enables teleoperation of the Walkie robot arms via:
- **Quest 3 VR headset** for pose tracking (hand or controller)
- **Keyboard control** for testing without VR
- **WalkieSDK** for robot communication
- **LeRobot** format for dataset recording

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Quest 3 VR Headset                           │
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────────────┐   │
│  │ Hand Tracking │  │   Pinch       │  │ Camera Passthrough    │   │
│  │ (Wrist Poses) │  │  (Gripper)    │  │ (Robot View)          │   │
│  └───────┬───────┘  └───────┬───────┘  └───────────┬───────────┘   │
└──────────┼──────────────────┼──────────────────────┼───────────────┘
           │                  │                      │
           ▼                  ▼                      ▲
    ┌──────────────────────────────────────────────────────────────┐
    │                      TeleVuer (WebXR)                        │
    │  - VR Pose Streaming                                         │
    │  - Image Rendering                                           │
    └──────────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌──────────────────────────────────────────────────────────────┐
    │                   teleop_walkie_arm.py                       │
    │  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
    │  │  IK Solver   │  │   Gripper    │  │   LeRobot        │   │
    │  │ (Pinocchio)  │  │   Mapping    │  │   Recorder       │   │
    │  └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘   │
    └─────────┼─────────────────┼───────────────────┼─────────────┘
              │                 │                   │
              ▼                 ▼                   ▼
    ┌──────────────────────────────────────────────────────────────┐
    │                       WalkieSDK                              │
    │  - Joint Position Control                                    │
    │  - State Feedback                                            │
    └──────────────────────────────────────────────────────────────┘
                              │
                              ▼
    ┌──────────────────────────────────────────────────────────────┐
    │                    Walkie Robot                              │
    │  - 14 Arm Joints (7 per arm)                                 │
    │  - 2 Grippers                                                │
    └──────────────────────────────────────────────────────────────┘
```

## Directory Structure

```
walkie-xr-teleop/
├── assets/
│   └── walkie_arm/
│       └── dual-walkie-arm.urdf     # Robot URDF with EE frames
├── teleop/
│   ├── __init__.py
│   ├── teleop_walkie_arm.py         # Main VR teleop script
│   ├── teleop_walkie_keyboard.py    # Keyboard teleop (no VR)
│   ├── robot_control/
│   │   ├── walkie_arm_config.py     # Robot configuration
│   │   ├── walkie_arm_ik.py         # IK solver (Pinocchio + CasADi)
│   │   └── walkie_arm_controller.py # High-level controller
│   └── utils/
│       ├── weighted_moving_filter.py # Motion smoothing
│       ├── dataset_config.py          # LeRobot v3.0 feature config
│       └── lerobot_recorder.py        # DEPRECATED - use dataset_config.py
├── config/                           # Configuration files
├── data/                             # Recorded datasets
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites

- Ubuntu 20.04/22.04 (recommended) or macOS
- Python 3.8 - 3.11
- Conda (Miniconda or Anaconda)

### Step 1: Create Conda Environment

```bash
# Create a new conda environment
conda create -n walkie-teleop python=3.10 -y

# Activate the environment
conda activate walkie-teleop
```

### Step 2: Install Pinocchio (Robot Kinematics)

Pinocchio is best installed via conda-forge:

```bash
# Install Pinocchio and its dependencies
conda install -c conda-forge pinocchio -y
```

**Alternative (Ubuntu only):**
```bash
# Add robotpkg repository
sudo sh -c "echo 'deb [arch=amd64] http://robotpkg.openrobots.org/packages/debian/pub $(lsb_release -cs) robotpkg' > /etc/apt/sources.list.d/robotpkg.list"
curl http://robotpkg.openrobots.org/packages/debian/robotpkg.key | sudo apt-key add -
sudo apt update

# Install Pinocchio
sudo apt install robotpkg-py3*-pinocchio
```

### Step 3: Install CasADi (Optimization)

```bash
# Install CasADi via pip
pip install casadi
```

### Step 4: Clone and Install Project

```bash
# Clone the repository
git clone <repository-url> walkie-xr-teleop
cd walkie-xr-teleop

# Install Python dependencies
pip install -r requirements.txt
```

### Step 5: Install WalkieSDK (Robot Communication)

The WalkieSDK is required for communicating with the real robot:

```bash
# Clone WalkieSDK (if not already available)
git clone <walkie-sdk-repo-url> walkie-sdk
cd walkie-sdk

# Install in development mode
pip install -e .
cd ..
```

**Note:** WalkieSDK is optional for simulation mode. You can skip this step if only testing with `--sim` flag.

### Step 6: Install TeleVuer (VR Communication) - Optional

TeleVuer is required only for VR teleoperation with Quest 3:

```bash
# Clone TeleVuer
git clone https://github.com/unitreerobotics/televuer.git
cd televuer

# Install in development mode
pip install -e .
cd ..
```

**Alternative:** Add TeleVuer to PYTHONPATH:
```bash
export PYTHONPATH=$PYTHONPATH:/path/to/televuer/src
```

**Note:** TeleVuer is optional. You can use keyboard control (`teleop_walkie_keyboard.py`) without it.

### Verify Installation

```bash
# Activate environment
conda activate walkie-teleop

# Test import (should not raise errors)
python -c "import numpy; import pinocchio; import casadi; print('Core packages OK')"

# Test keyboard teleop (no robot connection)
python teleop/teleop_walkie_keyboard.py --test --mode joint
```

### Quick Install (All-in-One)

```bash
# Create environment and install everything
conda create -n walkie-teleop python=3.10 -y
conda activate walkie-teleop
conda install -c conda-forge pinocchio -y
pip install -r requirements.txt

# Verify
python -c "import pinocchio; print('Pinocchio version:', pinocchio.__version__)"
```

## Usage

### Keyboard Teleoperation (No VR Required)

For testing without VR headset:

```bash
# Activate environment first
conda activate walkie-teleop

# Test mode - Cartesian control (IK, no robot connection)
python teleop/teleop_walkie_keyboard.py --test

# Real robot - Cartesian control
python teleop/teleop_walkie_keyboard.py --robot-ip 192.168.1.100

# Direct joint control mode (test)
python teleop/teleop_walkie_keyboard.py --test --mode joint
```

**Keyboard Controls:**

| Key | Action |
|-----|--------|
| W/S, A/D, Q/E | Move left arm (X, Y, Z) |
| I/K, J/L, U/O | Move right arm (X, Y, Z) |
| R/F, T/G, Y/H | Rotate selected arm (Roll, Pitch, Yaw) |
| 1/2 | Left gripper open/close |
| 9/0 | Right gripper open/close |
| TAB | Switch arm for rotation |
| HOME | Go to home position |
| ESC | Exit |

### VR Teleoperation (Quest 3)

Requires TeleVuer and Quest 3 headset:

```bash
# Connect to real robot with hand tracking
python teleop/teleop_walkie_arm.py --robot-ip 192.168.1.100

# Use controller tracking instead
python teleop/teleop_walkie_arm.py --robot-ip 192.168.1.100 --input-mode controller

# Test mode (no robot connection)
python teleop/teleop_walkie_arm.py --test

# Test mode without VR (simulated VR input)
python teleop/teleop_walkie_arm.py --test --no-vr
```

### With Data Recording

```bash
# Record teleoperation data
python teleop/teleop_walkie_arm.py --robot-ip 192.168.1.100 --record --task-name pick_cube

# Specify output directory
python teleop/teleop_walkie_arm.py --robot-ip 192.168.1.100 --record \
    --task-dir ./data/my_dataset --task-name task1
```

### Command Line Options

#### teleop_walkie_arm.py (VR Teleop)

| Option | Default | Description |
|--------|---------|-------------|
| `--robot-ip` | None | Robot IP address |
| `--test` | False | Test mode (no robot connection) |
| `--frequency` | 30.0 | Control loop frequency (Hz) |
| `--input-mode` | hand | VR input: `hand` or `controller` |
| `--display-mode` | immersive | VR display: `immersive`, `ego`, `pass-through` |
| `--record` | False | Enable data recording |
| `--task-dir` | ./data/ | Recording output directory |
| `--task-name` | teleop_demo | Task name for recording |
| `--no-vr` | False | Run without VR (simulated input) |
| `--no-camera` | False | Disable camera streaming |
| `--debug` | False | Enable debug logging |

#### teleop_walkie_keyboard.py (Keyboard Teleop)

| Option | Default | Description |
|--------|---------|-------------|
| `--robot-ip` | None | Robot IP address |
| `--test` | False | Test mode (no robot connection) |
| `--mode` | cartesian | Control mode: `cartesian` (IK) or `joint` (direct) |
| `--frequency` | 50.0 | Control loop frequency (Hz) |
| `--translation-speed` | 0.002 | Translation speed (m per tick) |
| `--rotation-speed` | 0.02 | Rotation speed (rad per tick) |
| `--debug` | False | Enable debug logging |

### VR Keyboard Controls

During VR operation:
- **[r]** - Start robot following (VR tracking)
- **[s]** - Start/Stop recording (toggle)
- **[q]** - Stop and exit

## Data Format

Recorded data follows **LeRobot v3.0** format using the official `lerobot` package:

```
data/task_name/
├── meta/
│   ├── info.json           # Dataset metadata
│   ├── tasks.parquet       # Task descriptions
│   ├── stats.json          # Dataset statistics
│   └── episodes/           # Episode metadata (chunked)
│       └── chunk-000/
│           └── file-000.parquet
├── data/
│   └── chunk-000/
│       └── file-000.parquet    # Observation and action data
└── videos/
    ├── observation.images.head/
    │   └── chunk-000/
    │       └── file-000.mp4
    ├── observation.images.left_wrist/
    └── observation.images.right_wrist/
```

### Using the Dataset

```python
# Load recorded dataset for training
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset(
    repo_id="walkie/pick_cube",
    root="./data/pick_cube"
)

# Access samples
sample = dataset[0]
print(sample["observation.state"].shape)  # torch.Size([16])
print(sample["action"].shape)              # torch.Size([16])
print(sample["observation.images.head"].shape)  # torch.Size([3, 480, 640])
```

### Creating a Dataset Programmatically

```python
from teleop.utils.dataset_config import create_walkie_dataset

# Create new dataset
dataset = create_walkie_dataset(
    repo_id="walkie/my_task",
    root="./data/my_task",
)

# Add frames
dataset.add_frame({
    "observation.state": state_array,    # np.ndarray (16,)
    "action": action_array,              # np.ndarray (16,)
    "observation.images.head": head_img, # np.ndarray (H, W, 3)
    "observation.images.left_wrist": left_img,
    "observation.images.right_wrist": right_img,
    "task": "Pick up the cube",
})

# Save episode
dataset.save_episode()

# CRITICAL: Must call finalize() before using dataset!
dataset.finalize()
```

### State/Action Vector (16 dims)

| Index | Name | Description |
|-------|------|-------------|
| 0-6 | left_joint1-7 | Left arm joint positions |
| 7-13 | right_joint1-7 | Right arm joint positions |
| 14 | left_gripper | Left gripper position |
| 15 | right_gripper | Right gripper position |

## Robot Configuration

### Joint Limits

| Joint | Lower | Upper |
|-------|-------|-------|
| Arm joints | -3.14 rad | +3.14 rad |
| Gripper | -31.4 rad | +31.4 rad |

### End-Effector Frames

The URDF includes custom `left_ee` and `right_ee` frames at 12cm offset from the flange for IK targeting.

## Troubleshooting

### Pinocchio import error

```bash
# Make sure conda environment is activated
conda activate walkie-teleop

# Reinstall Pinocchio
conda install -c conda-forge pinocchio --force-reinstall
```

### CasADi import error

```bash
pip install casadi --upgrade
```

### WalkieSDK not found

If you don't have WalkieSDK, use test mode:
```bash
python teleop/teleop_walkie_keyboard.py --test
```

### TeleVuer not found

For VR teleop without TeleVuer installed:
```bash
# Use simulated VR input
python teleop/teleop_walkie_arm.py --test --no-vr
```

Or install TeleVuer:
```bash
pip install vuer
```

### Keyboard input not working

Install keyboard library:
```bash
pip install pynput
# or
pip install sshkeyboard
```

### IK solver errors

Check that Pinocchio and CasADi are properly installed:
```bash
python -c "import pinocchio; import casadi; print('OK')"
```

### Permission denied for keyboard

On Linux, you may need to run with sudo or add user to input group:
```bash
sudo usermod -aG input $USER
# Then log out and log back in
```

## Dependencies

### Required

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | >= 1.24.0 | Numerical computing |
| scipy | >= 1.10.0 | Scientific computing |
| pinocchio | >= 3.0.0 | Robot kinematics/dynamics |
| casadi | >= 3.6.0 | Optimization solver |
| opencv-python | >= 4.8.0 | Image processing |
| pynput | >= 1.7.0 | Keyboard input |

### Optional

| Package | Version | Purpose |
|---------|---------|---------|
| lerobot | >= 0.4.0 | LeRobot v3.0 dataset recording |
| pyarrow | >= 14.0.0 | Parquet file support (via lerobot) |
| vuer | >= 0.1.0 | VR communication |
| pyzmq | >= 25.0.0 | ZMQ messaging |
| meshcat | >= 0.3.2 | IK visualization |

## License

Copyright (c) 2025, Walkie Robotics. All Rights Reserved.
