# Copyright (c) 2025, Walkie Robotics. All Rights Reserved.
"""Walkie robot dataset configuration for LeRobot v3.0.

This module provides standardized feature definitions for creating
LeRobotDataset instances compatible with Walkie dual-arm robot data.

Usage:
    from teleop.utils.dataset_config import create_walkie_dataset, WALKIE_FEATURES

    # Create a new dataset
    dataset = create_walkie_dataset(
        repo_id="walkie/my_task",
        root="./data/my_task",
    )

    # Add frames during teleoperation
    dataset.add_frame({
        "observation.state": state_array,
        "action": action_array,
        "observation.images.head": head_image,
        "observation.images.left_wrist": left_wrist_image,
        "observation.images.right_wrist": right_wrist_image,
        "task": "Pick up the cube",
    })

    # Save episode
    dataset.save_episode()

    # CRITICAL: Must call when done recording
    dataset.finalize()
"""

from typing import Dict, List, Any

# Joint names for Walkie dual-arm robot (7 DOF per arm + 1 gripper per arm)
WALKIE_JOINT_NAMES: List[str] = [
    "left_joint1",
    "left_joint2",
    "left_joint3",
    "left_joint4",
    "left_joint5",
    "left_joint6",
    "left_joint7",
    "right_joint1",
    "right_joint2",
    "right_joint3",
    "right_joint4",
    "right_joint5",
    "right_joint6",
    "right_joint7",
    "left_gripper",
    "right_gripper",
]

# Camera configuration
WALKIE_CAMERA_NAMES: List[str] = ["head", "left_wrist", "right_wrist"]
WALKIE_CAMERA_HEIGHT: int = 480
WALKIE_CAMERA_WIDTH: int = 640

# Default recording FPS
DEFAULT_FPS: int = 30

# Robot type identifier
ROBOT_TYPE: str = "walkie_dual_arm"

# State and action dimensions
STATE_DIM: int = 16  # 7 left arm + 7 right arm + 2 grippers
ACTION_DIM: int = 16


def get_walkie_features(
    camera_names: List[str] = None,
    camera_height: int = WALKIE_CAMERA_HEIGHT,
    camera_width: int = WALKIE_CAMERA_WIDTH,
    use_videos: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Get LeRobot feature definitions for Walkie robot.

    Args:
        camera_names: List of camera names. Defaults to ["head", "left_wrist", "right_wrist"].
        camera_height: Camera frame height. Defaults to 480.
        camera_width: Camera frame width. Defaults to 640.
        use_videos: If True, store images as video. If False, store as images. Defaults to True.

    Returns:
        Dictionary of feature definitions compatible with LeRobotDataset.
    """
    if camera_names is None:
        camera_names = WALKIE_CAMERA_NAMES

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (STATE_DIM,),
            "names": WALKIE_JOINT_NAMES,
        },
        "action": {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": WALKIE_JOINT_NAMES,
        },
    }

    # Add camera features
    dtype = "video" if use_videos else "image"
    for cam_name in camera_names:
        features[f"observation.images.{cam_name}"] = {
            "dtype": dtype,
            "shape": (3, camera_height, camera_width),  # (C, H, W) format
        }

    return features


# Default feature configuration
WALKIE_FEATURES: Dict[str, Dict[str, Any]] = get_walkie_features()


def create_walkie_dataset(
    repo_id: str,
    root: str,
    fps: int = DEFAULT_FPS,
    camera_names: List[str] = None,
    camera_height: int = WALKIE_CAMERA_HEIGHT,
    camera_width: int = WALKIE_CAMERA_WIDTH,
    use_videos: bool = True,
    **kwargs,
):
    """Create a LeRobotDataset configured for Walkie robot.

    Args:
        repo_id: HuggingFace-style repository ID (e.g., "walkie/pick_cube").
        root: Local directory path to store the dataset.
        fps: Recording frame rate. Defaults to 30.
        camera_names: List of camera names. Defaults to ["head", "left_wrist", "right_wrist"].
        camera_height: Camera frame height. Defaults to 480.
        camera_width: Camera frame width. Defaults to 640.
        use_videos: If True, encode images as video. Defaults to True.
        **kwargs: Additional arguments passed to LeRobotDataset.create().

    Returns:
        LeRobotDataset instance ready for recording.

    Raises:
        ImportError: If lerobot package is not installed.

    Example:
        dataset = create_walkie_dataset(
            repo_id="walkie/pick_cube",
            root="./data/pick_cube",
        )

        # Record frames
        for frame in frames:
            dataset.add_frame({
                "observation.state": state,
                "action": action,
                "observation.images.head": head_img,
                "task": "Pick up the cube",
            })

        dataset.save_episode()
        dataset.finalize()  # CRITICAL!
    """
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as e:
        raise ImportError(
            "lerobot package not installed. Install with: pip install lerobot>=0.4.0"
        ) from e

    features = get_walkie_features(
        camera_names=camera_names,
        camera_height=camera_height,
        camera_width=camera_width,
        use_videos=use_videos,
    )

    return LeRobotDataset.create(
        repo_id=repo_id,
        root=root,
        fps=fps,
        robot_type=ROBOT_TYPE,
        features=features,
        **kwargs,
    )
