# Copyright (c) 2025, Walkie Robotics. All Rights Reserved.
"""Configuration for Walkie dual-arm robot teleoperation.

This module defines joint names, limits, home configurations, and other
robot-specific parameters for the Walkie dual-arm system.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple
import numpy as np
from pathlib import Path


@dataclass
class WalkieArmConfig:
    """Configuration for Walkie dual-arm robot."""

    # ==================== Paths ====================
    # URDF path (relative to this file's parent directory)
    urdf_path: str = str(
        Path(__file__).parent.parent.parent
        / "assets"
        / "walkie_arm"
        / "dual-walkie-arm.urdf"
    )
    model_dir: str = str(Path(__file__).parent.parent.parent / "assets" / "walkie_arm")

    # Cache path for Pinocchio model
    cache_path: str = str(
        Path(__file__).parent.parent.parent
        / "assets"
        / "walkie_arm"
        / "walkie_arm_model_cache.pkl"
    )

    # ==================== Joint Configuration ====================
    # Left arm joint names (in order from base to end-effector)
    left_arm_joints: List[str] = field(
        default_factory=lambda: [
            "left_joint1",
            "left_joint2",
            "left_joint3",
            "left_joint4",
            "left_joint5",
            "left_joint6",
            "left_joint7",
        ]
    )

    # Right arm joint names (in order from base to end-effector)
    right_arm_joints: List[str] = field(
        default_factory=lambda: [
            "right_joint1",
            "right_joint2",
            "right_joint3",
            "right_joint4",
            "right_joint5",
            "right_joint6",
            "right_joint7",
        ]
    )

    # Gripper joint names (worm gear controller)
    left_gripper_joint: str = "left_gripper_controller"
    right_gripper_joint: str = "right_gripper_controller"

    # ==================== Joint Limits ====================
    # Arm joint limits (same for all arm joints): [-3.14, 3.14] rad
    arm_joint_lower_limit: float = -3.14
    arm_joint_upper_limit: float = 3.14

    # Gripper joint limits: [-31.4, 31.4] rad (worm gear mechanism)
    gripper_joint_lower_limit: float = -31.4
    gripper_joint_upper_limit: float = 31.4

    # ==================== End-Effector Frames ====================
    left_ee_frame: str = "left_ee"
    right_ee_frame: str = "right_ee"

    # Flange frames (before EE offset)
    left_flange_frame: str = "left_link_flange"
    right_flange_frame: str = "right_link_flange"

    # EE offset from flange (in meters, along flange Z-axis negative direction)
    ee_offset: float = 0.12

    # ==================== Home Configuration ====================
    # Home position for arms (all zeros = straight out)
    # This is a safe starting position
    left_arm_home: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    )
    right_arm_home: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    )

    # Gripper home position (0 = neutral, negative = closed, positive = open)
    left_gripper_home: float = 0.0
    right_gripper_home: float = 0.0

    # ==================== Control Parameters ====================
    # Control frequency in Hz
    control_frequency: float = 50.0

    # Maximum joint velocity (rad/s)
    max_joint_velocity: float = 1.0

    # Smoothing filter weights (most recent first)
    filter_weights: np.ndarray = field(
        default_factory=lambda: np.array([0.4, 0.3, 0.2, 0.1])
    )

    # ==================== IK Solver Parameters ====================
    # Cost weights for IK optimization
    ik_translation_weight: float = 50.0
    ik_rotation_weight: float = 1.0
    ik_regularization_weight: float = 0.02
    ik_smooth_weight: float = 0.1

    # IPOPT solver parameters
    ik_max_iterations: int = 30
    ik_tolerance: float = 1e-4
    ik_acceptable_tolerance: float = 5e-4

    # ==================== Arm Scaling ====================
    # Human arm length (approximate, for scaling)
    human_arm_length: float = 0.60  # meters
    # Robot arm length (approximate reach from shoulder to EE)
    robot_arm_length: float = 0.65  # meters (needs calibration)

    # ==================== Gripper Configuration ====================
    # Gripper mapping: pinch value (0-1) to gripper position
    # 0 = fully open, 1 = fully closed
    gripper_open_position: float = 15.0  # rad (worm gear position for open)
    gripper_closed_position: float = -15.0  # rad (worm gear position for closed)

    # ==================== Joints to Lock for IK ====================
    # Joints to lock when building reduced model for IK
    # (All gripper joints - we only do IK for arm joints)
    joints_to_lock: List[str] = field(
        default_factory=lambda: [
            # Left gripper
            "left_gripper_controller",
            "left_gripper_base_to_left_gripper_right1",
            "left_gripper_right1_to_left_gripper_right2",
            "left_gripper_right2_to_left_gripper_right3",
            "left_gripper_base_to_left_gripper_left1",
            "left_gripper_left1_to_left_gripper_left2",
            "left_gripper_left2_to_left_gripper_left3",
            # Right gripper
            "right_gripper_controller",
            "right_gripper_base_to_right_gripper_right1",
            "right_gripper_right1_to_right_gripper_right2",
            "right_gripper_right2_to_right_gripper_right3",
            "right_gripper_base_to_right_gripper_left1",
            "right_gripper_left1_to_right_gripper_left2",
            "right_gripper_left2_to_right_gripper_left3",
        ]
    )

    @property
    def num_arm_joints(self) -> int:
        """Number of joints per arm."""
        return len(self.left_arm_joints)

    @property
    def num_total_arm_joints(self) -> int:
        """Total number of arm joints (both arms)."""
        return len(self.left_arm_joints) + len(self.right_arm_joints)

    @property
    def all_arm_joints(self) -> List[str]:
        """All arm joint names (left first, then right)."""
        return self.left_arm_joints + self.right_arm_joints

    def get_arm_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get lower and upper limits for all arm joints."""
        n = self.num_total_arm_joints
        lower = np.full(n, self.arm_joint_lower_limit)
        upper = np.full(n, self.arm_joint_upper_limit)
        return lower, upper

    def get_home_configuration(self) -> np.ndarray:
        """Get home configuration for all arm joints."""
        return np.concatenate([self.left_arm_home, self.right_arm_home])

    def pinch_to_gripper_position(self, pinch_value: float) -> float:
        """Convert pinch value (0-1) to gripper joint position.

        Args:
            pinch_value: Pinch value from 0 (open) to 1 (closed)

        Returns:
            Gripper joint position in radians
        """
        # Linear interpolation from open to closed
        pinch_clamped = np.clip(pinch_value, 0.0, 1.0)
        return self.gripper_open_position + pinch_clamped * (
            self.gripper_closed_position - self.gripper_open_position
        )


# Default configuration instance
DEFAULT_CONFIG = WalkieArmConfig()
