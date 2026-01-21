# Copyright (c) 2025, Walkie Robotics. All Rights Reserved.
"""Controller for Walkie dual-arm robot using WalkieSDK.

This module provides a high-level interface to control the Walkie robot arms
via the WalkieSDK, integrating IK solving, gripper control, and state feedback.
"""

import logging
import time
from typing import Optional, Tuple, Dict, Any, List
import numpy as np

from teleop.robot_control.walkie_arm_config import WalkieArmConfig, DEFAULT_CONFIG
from teleop.robot_control.walkie_arm_ik import WalkieArmIK

# Try importing WalkieSDK (may not be installed in development)
try:
    from walkie_sdk import WalkieRobot

    HAS_WALKIE_SDK = True
except ImportError:
    HAS_WALKIE_SDK = False
    WalkieRobot = None

logger = logging.getLogger(__name__)


class WalkieArmController:
    """High-level controller for Walkie dual-arm robot.

    Integrates IK solving, gripper control, and communication with the
    physical robot via WalkieSDK.

    Example:
        controller = WalkieArmController(robot_ip="192.168.1.100")

        # Control with SE3 poses
        left_target = np.eye(4)
        right_target = np.eye(4)
        controller.set_ee_poses(left_target, right_target)

        # Control grippers
        controller.set_grippers(left=0.5, right=0.5)  # 0=open, 1=closed

        # Get current state
        state = controller.get_state()
    """

    def __init__(
        self,
        robot_ip: Optional[str] = None,
        config: WalkieArmConfig = None,
        ros_protocol: str = "zenoh",
        ros_port: int = 7447,
        enable_ik: bool = True,
        simulation_mode: bool = False,
    ):
        """Initialize the arm controller.

        Args:
            robot_ip: Robot IP address. None for simulation/offline mode.
            config: Robot configuration. Uses DEFAULT_CONFIG if None.
            ros_protocol: Communication protocol ("rosbridge" or "zenoh")
            ros_port: Port for ROS transport
            enable_ik: Whether to enable IK solving
            simulation_mode: If True, don't connect to real robot
        """
        self.config = config or DEFAULT_CONFIG
        self.robot_ip = robot_ip
        self.simulation_mode = simulation_mode or robot_ip is None

        # Initialize state
        self._left_arm_q = self.config.left_arm_home.copy()
        self._right_arm_q = self.config.right_arm_home.copy()
        self._left_gripper = self.config.left_gripper_home  # Raw position (radians)
        self._right_gripper = self.config.right_gripper_home  # Raw position (radians)
        self._left_gripper_normalized = 0.0  # Normalized (0-1) for SDK
        self._right_gripper_normalized = 0.0  # Normalized (0-1) for SDK
        self._last_command_time = 0.0

        # Track last sent values to avoid flooding SDK with duplicate commands
        self._last_sent_left_arm_q: Optional[np.ndarray] = None
        self._last_sent_right_arm_q: Optional[np.ndarray] = None
        self._last_sent_left_gripper: Optional[float] = None
        self._last_sent_right_gripper: Optional[float] = None
        self._position_tolerance = 1e-4  # Tolerance for position change detection

        # Initialize IK solver
        self.ik_solver: Optional[WalkieArmIK] = None
        if enable_ik:
            try:
                self.ik_solver = WalkieArmIK(config=self.config)
                logger.info("IK solver initialized")
            except Exception as e:
                logger.error(f"Failed to initialize IK solver: {e}")
                self.ik_solver = None

        # Connect to robot
        self.robot: Optional[WalkieRobot] = None
        if not self.simulation_mode:
            self._connect_robot(ros_protocol, ros_port)

    def _connect_robot(self, ros_protocol: str, ros_port: int) -> None:
        """Connect to the physical robot."""
        if not HAS_WALKIE_SDK:
            logger.error("WalkieSDK not installed. Running in simulation mode.")
            self.simulation_mode = True
            return

        try:
            logger.info(f"Connecting to robot at {self.robot_ip}...")
            self.robot = WalkieRobot(
                ip=self.robot_ip,
                ros_protocol=ros_protocol,
                ros_port=ros_port,
                camera_protocol="none",  # Camera handled separately
                namespace="",
                timeout=10.0,
            )
            logger.info("Robot connected successfully")
        except Exception as e:
            logger.error(f"Failed to connect to robot: {e}")
            self.robot = None
            self.simulation_mode = True

    def set_ee_poses(
        self,
        left_pose: np.ndarray,
        right_pose: np.ndarray,
        scale_to_robot: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Set end-effector poses using IK.

        Args:
            left_pose: 4x4 SE3 target pose for left end-effector
            right_pose: 4x4 SE3 target pose for right end-effector
            scale_to_robot: Whether to scale human poses to robot workspace

        Returns:
            Tuple of (joint_positions, joint_torques) from IK solver
        """
        if self.ik_solver is None:
            logger.warning("IK solver not available")
            return self._get_current_arm_q(), np.zeros(self.config.num_total_arm_joints)

        # Scale poses if requested
        if scale_to_robot:
            left_pose, right_pose = self.ik_solver.scale_arms(left_pose, right_pose)

        # Solve IK
        current_q = self._get_current_arm_q()
        joint_q, joint_tau = self.ik_solver.solve_ik(
            left_pose, right_pose, current_q=current_q
        )

        # Split into left and right
        n = self.config.num_arm_joints
        self._left_arm_q = joint_q[:n].copy()
        self._right_arm_q = joint_q[n:].copy()

        # Send to robot
        self._send_arm_command()

        return joint_q, joint_tau

    def set_joint_positions(
        self,
        left_arm: Optional[np.ndarray] = None,
        right_arm: Optional[np.ndarray] = None,
    ) -> bool:
        """Set joint positions directly (bypassing IK).

        Args:
            left_arm: Array of 7 joint positions for left arm
            right_arm: Array of 7 joint positions for right arm

        Returns:
            True if command was sent successfully
        """
        if left_arm is not None:
            self._left_arm_q = np.array(left_arm)
        if right_arm is not None:
            self._right_arm_q = np.array(right_arm)

        return self._send_arm_command()

    def set_grippers(
        self,
        left: Optional[float] = None,
        right: Optional[float] = None,
    ) -> bool:
        """Set gripper positions.

        Args:
            left: Left gripper value (0=open, 1=closed)
            right: Right gripper value (0=open, 1=closed)

        Returns:
            True if command was sent successfully
        """
        if left is not None:
            # Store normalized value (0-1) for SDK, and raw value for internal state
            self._left_gripper_normalized = np.clip(left, 0.0, 1.0)
            self._left_gripper = self.config.pinch_to_gripper_position(left)
        if right is not None:
            self._right_gripper_normalized = np.clip(right, 0.0, 1.0)
            self._right_gripper = self.config.pinch_to_gripper_position(right)

        return self._send_gripper_command()

    def set_grippers_raw(
        self,
        left: Optional[float] = None,
        right: Optional[float] = None,
    ) -> bool:
        """Set gripper positions in raw joint units (radians).

        Note: This sets the internal raw value but SDK still uses normalized 0-1.
        For SDK communication, use set_grippers() with 0-1 values.

        Args:
            left: Left gripper position in radians
            right: Right gripper position in radians

        Returns:
            True if command was sent successfully
        """
        if left is not None:
            self._left_gripper = left
            # Convert raw to normalized for SDK (inverse of pinch_to_gripper_position)
            # open=15, closed=-15, so: normalized = (open - raw) / (open - closed)
            cfg = self.config
            self._left_gripper_normalized = np.clip(
                (cfg.gripper_open_position - left)
                / (cfg.gripper_open_position - cfg.gripper_closed_position),
                0.0,
                1.0,
            )
        if right is not None:
            self._right_gripper = right
            cfg = self.config
            self._right_gripper_normalized = np.clip(
                (cfg.gripper_open_position - right)
                / (cfg.gripper_open_position - cfg.gripper_closed_position),
                0.0,
                1.0,
            )

        return self._send_gripper_command()

    def _send_arm_command(self, force: bool = False) -> bool:
        """Send current arm positions to robot.

        Args:
            force: If True, send command even if positions haven't changed.
                   If False, skip sending if positions are within tolerance of last sent.

        Returns:
            True if command was sent successfully (or skipped due to no change)
        """
        # Check if positions have changed (only send on change to avoid flooding SDK)
        positions_changed = force
        grippers_changed = force

        if not force:
            # Check arm positions
            if (
                self._last_sent_left_arm_q is None
                or self._last_sent_right_arm_q is None
            ):
                positions_changed = True
            elif not np.allclose(
                self._left_arm_q,
                self._last_sent_left_arm_q,
                atol=self._position_tolerance,
            ):
                positions_changed = True
            elif not np.allclose(
                self._right_arm_q,
                self._last_sent_right_arm_q,
                atol=self._position_tolerance,
            ):
                positions_changed = True

            # Check grippers
            if (
                self._last_sent_left_gripper is None
                or self._last_sent_right_gripper is None
            ):
                grippers_changed = True
            elif (
                abs(self._left_gripper_normalized - self._last_sent_left_gripper) > 0.01
            ):
                grippers_changed = True
            elif (
                abs(self._right_gripper_normalized - self._last_sent_right_gripper)
                > 0.01
            ):
                grippers_changed = True

        # Skip if nothing changed
        if not positions_changed and not grippers_changed:
            return True

        if self.simulation_mode or self.robot is None:
            logger.debug(f"[SIM] Left arm: {self._left_arm_q}")
            logger.debug(f"[SIM] Right arm: {self._right_arm_q}")
            # Update last sent values even in simulation
            self._last_sent_left_arm_q = self._left_arm_q.copy()
            self._last_sent_right_arm_q = self._right_arm_q.copy()
            self._last_sent_left_gripper = self._left_gripper_normalized
            self._last_sent_right_gripper = self._right_gripper_normalized
            return True

        try:
            left_arm_list = self._left_arm_q.tolist()
            right_arm_list = self._right_arm_q.tolist()

            logger.debug(
                f"[CMD] Sending: L={left_arm_list}, R={right_arm_list}, "
                f"LG={self._left_gripper_normalized:.2f}, RG={self._right_gripper_normalized:.2f}"
            )

            # WalkieSDK expects gripper values as 0.0-1.0, not radians
            success = self.robot.arm.set_joint_positions(
                left_arm=left_arm_list,
                right_arm=right_arm_list,
                left_gripper=self._left_gripper_normalized,
                right_gripper=self._right_gripper_normalized,
                blocking=False,
            )
            self._last_command_time = time.time()

            # Update last sent values on successful send
            if success:
                self._last_sent_left_arm_q = self._left_arm_q.copy()
                self._last_sent_right_arm_q = self._right_arm_q.copy()
                self._last_sent_left_gripper = self._left_gripper_normalized
                self._last_sent_right_gripper = self._right_gripper_normalized

            logger.debug(f"[CMD] set_joint_positions returned: {success}")

            if success is None:
                logger.warning("[CMD] set_joint_positions returned None (check SDK)")
            elif not success:
                logger.warning("[CMD] set_joint_positions returned False")

            return success
        except Exception as e:
            logger.error(f"Failed to send arm command: {e}")
            return False

    def _send_gripper_command(self, force: bool = False) -> bool:
        """Send current gripper positions to robot.

        Args:
            force: If True, send command even if positions haven't changed.

        Returns:
            True if command was sent successfully (or skipped due to no change)
        """
        # Check if grippers have changed
        if not force:
            if (
                self._last_sent_left_gripper is not None
                and self._last_sent_right_gripper is not None
            ):
                left_changed = (
                    abs(self._left_gripper_normalized - self._last_sent_left_gripper)
                    > 0.01
                )
                right_changed = (
                    abs(self._right_gripper_normalized - self._last_sent_right_gripper)
                    > 0.01
                )
                if not left_changed and not right_changed:
                    return True  # No change, skip

        if self.simulation_mode or self.robot is None:
            logger.debug(f"[SIM] Left gripper: {self._left_gripper_normalized}")
            logger.debug(f"[SIM] Right gripper: {self._right_gripper_normalized}")
            self._last_sent_left_gripper = self._left_gripper_normalized
            self._last_sent_right_gripper = self._right_gripper_normalized
            return True

        try:
            # WalkieSDK expects gripper values as 0.0-1.0, not radians
            success = self.robot.arm.set_joint_positions(
                left_gripper=self._left_gripper_normalized,
                right_gripper=self._right_gripper_normalized,
                blocking=False,
            )
            if success:
                self._last_sent_left_gripper = self._left_gripper_normalized
                self._last_sent_right_gripper = self._right_gripper_normalized
            return success
        except Exception as e:
            logger.error(f"Failed to send gripper command: {e}")
            return False

    def _get_current_arm_q(self) -> np.ndarray:
        """Get current arm joint positions."""
        return np.concatenate([self._left_arm_q, self._right_arm_q])

    def get_state(self) -> Dict[str, Any]:
        """Get current robot state.

        Returns:
            Dictionary with current joint states:
            {
                "left_arm": {"positions": [...], "velocities": [...], "torques": [...]},
                "right_arm": {"positions": [...], "velocities": [...], "torques": [...]},
                "left_gripper": float,
                "right_gripper": float,
                "timestamp": float,
            }
        """
        if self.simulation_mode or self.robot is None:
            # Return simulated state
            return {
                "left_arm": {
                    "positions": self._left_arm_q.tolist(),
                    "velocities": [0.0] * self.config.num_arm_joints,
                    "torques": [0.0] * self.config.num_arm_joints,
                },
                "right_arm": {
                    "positions": self._right_arm_q.tolist(),
                    "velocities": [0.0] * self.config.num_arm_joints,
                    "torques": [0.0] * self.config.num_arm_joints,
                },
                "left_gripper": self._left_gripper,
                "right_gripper": self._right_gripper,
                "timestamp": time.time(),
            }

        # Get real robot state
        state = self.robot.arm.get_joint_states()
        if state is None:
            logger.warning("Failed to get joint states from robot")
            return self.get_state()  # Fall back to simulated

        state["timestamp"] = time.time()

        # Update internal state from robot feedback
        if state["left_arm"]["positions"]:
            self._left_arm_q = np.array(state["left_arm"]["positions"])
        if state["right_arm"]["positions"]:
            self._right_arm_q = np.array(state["right_arm"]["positions"])
        if state["left_gripper"] is not None:
            self._left_gripper = state["left_gripper"]
        if state["right_gripper"] is not None:
            self._right_gripper = state["right_gripper"]

        return state

    def get_ee_poses(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get current end-effector poses using forward kinematics.

        Returns:
            Tuple of (left_ee_pose, right_ee_pose) as 4x4 SE3 matrices
        """
        if self.ik_solver is None:
            logger.warning("IK solver not available for FK")
            return np.eye(4), np.eye(4)

        q = self._get_current_arm_q()
        return self.ik_solver.get_forward_kinematics(q)

    def go_home(self, duration: float = 2.0) -> bool:
        """Move arms to home position.

        Args:
            duration: Time to reach home position (seconds)

        Returns:
            True if command was sent successfully
        """
        self._left_arm_q = self.config.left_arm_home.copy()
        self._right_arm_q = self.config.right_arm_home.copy()
        self._left_gripper = self.config.left_gripper_home
        self._right_gripper = self.config.right_gripper_home
        self._left_gripper_normalized = 0.0
        self._right_gripper_normalized = 0.0

        return self._send_arm_command(force=True)  # Always send home command

    def is_connected(self) -> bool:
        """Check if connected to robot."""
        if self.simulation_mode:
            return False
        if self.robot is None:
            return False
        return self.robot.is_connected

    def disconnect(self) -> None:
        """Disconnect from robot."""
        if self.robot is not None:
            try:
                self.robot.disconnect()
            except Exception as e:
                logger.error(f"Error disconnecting: {e}")
            self.robot = None
        self.simulation_mode = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()


# Unit test
if __name__ == "__main__":
    import time

    logging.basicConfig(level=logging.DEBUG)

    print("Testing WalkieArmController in simulation mode...")

    controller = WalkieArmController(simulation_mode=True)

    # Test state
    state = controller.get_state()
    print(f"Initial state: {state}")

    # Test joint control
    left_arm = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.0])
    right_arm = np.array([-0.1, -0.2, -0.3, 0.0, 0.0, 0.0, 0.0])
    controller.set_joint_positions(left_arm, right_arm)

    state = controller.get_state()
    print(f"After joint control: {state}")

    # Test gripper control
    controller.set_grippers(left=0.5, right=0.8)
    state = controller.get_state()
    print(f"After gripper control: {state}")

    # Test IK if available
    if controller.ik_solver:
        print("\nTesting IK...")
        left_pose, right_pose = controller.get_ee_poses()
        print(f"Left EE pose:\n{left_pose}")
        print(f"Right EE pose:\n{right_pose}")

        # Move left EE by 5cm
        left_target = left_pose.copy()
        left_target[0, 3] += 0.05

        q, tau = controller.set_ee_poses(left_target, right_pose, scale_to_robot=False)
        print(f"IK solution: {q}")

    # Test home
    controller.go_home()
    state = controller.get_state()
    print(f"After going home: {state}")

    print("\nTest completed!")
