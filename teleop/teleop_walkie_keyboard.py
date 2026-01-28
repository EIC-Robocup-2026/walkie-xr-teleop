# Copyright (c) 2025, Walkie Robotics. All Rights Reserved.
"""Keyboard-based teleoperation for Walkie dual-arm robot (no VR required).

This script allows testing arm control via keyboard without VR headset.
Useful for debugging, testing IK, and basic robot control verification.

Controls:
    Movement (Left Arm):
        W/S - Move forward/backward (X-axis)
        A/D - Move left/right (Y-axis)
        Q/E - Move up/down (Z-axis)

    Movement (Right Arm):
        I/K - Move forward/backward (X-axis)
        J/L - Move left/right (Y-axis)
        U/O - Move up/down (Z-axis)

    Rotation (Selected Arm):
        R/F - Roll +/-
        T/G - Pitch +/-
        Y/H - Yaw +/-

    Grippers:
        1/2 - Left gripper open/close
        9/0 - Right gripper open/close

    Mode:
        TAB - Switch between left/right arm for rotation
        HOME - Go to home position
        SPACE - Toggle IK visualization (if available)

    System:
        ESC/Q - Exit program

Usage:
    python teleop_walkie_keyboard.py --test                    # Test mode (no robot)
    python teleop_walkie_keyboard.py --robot-ip IP             # Real robot
    python teleop_walkie_keyboard.py --test --show-joints      # Debug IK joint output
    python teleop_walkie_keyboard.py --test --viz              # With visualization
"""

import argparse
import logging
import os
import sys
import time
import threading
from typing import Optional, Dict, Tuple
from dataclasses import dataclass, field

import numpy as np

# Add parent directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Import robot control modules
from teleop.robot_control.walkie_arm_controller import WalkieArmController
from teleop.robot_control.walkie_arm_config import DEFAULT_CONFIG


# =============================================================================
# Keyboard Input Handler
# =============================================================================


@dataclass
class KeyboardState:
    """Tracks which keys are currently pressed."""

    # Movement keys (left arm)
    w: bool = False  # +X
    s: bool = False  # -X
    a: bool = False  # -Y
    d: bool = False  # +Y
    q: bool = False  # +Z
    e: bool = False  # -Z

    # Movement keys (right arm)
    i: bool = False  # +X
    k: bool = False  # -X
    j: bool = False  # -Y
    l: bool = False  # +Y
    u: bool = False  # +Z
    o: bool = False  # -Z

    # Rotation keys (selected arm)
    r: bool = False  # +Roll
    f: bool = False  # -Roll
    t: bool = False  # +Pitch
    g: bool = False  # -Pitch
    y: bool = False  # +Yaw
    h: bool = False  # -Yaw

    # Gripper keys
    key_1: bool = False  # Left gripper open
    key_2: bool = False  # Left gripper close
    key_9: bool = False  # Right gripper open
    key_0: bool = False  # Right gripper close

    # Mode keys
    tab: bool = False  # Switch arm
    home: bool = False  # Go home
    space: bool = False  # Toggle viz

    # Exit
    escape: bool = False

    # State
    selected_arm: str = "left"  # "left" or "right"

    def reset_single_press(self):
        """Reset single-press keys after handling."""
        self.tab = False
        self.home = False
        self.space = False


class KeyboardController:
    """Non-blocking keyboard input handler."""

    def __init__(self, use_ssh: bool = False):
        self.state = KeyboardState()
        self.use_ssh = use_ssh
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        """Start keyboard listener."""
        self._running = True

        if self.use_ssh:
            self._start_sshkeyboard()
        else:
            try:
                self._start_pynput()
            except (ImportError, Exception) as e:
                if isinstance(e, ImportError):
                    logger.info("pynput not found, falling back to sshkeyboard")
                else:
                    logger.warning(f"pynput failed: {e}, falling back to sshkeyboard")
                self._start_sshkeyboard()

    def _start_pynput(self):
        """Start pynput listener."""
        from pynput import keyboard

        def on_press(key):
            self._handle_key(key, pressed=True)

        def on_release(key):
            self._handle_key(key, pressed=False)

        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.start()
        logger.info("Keyboard listener started (pynput)")

    def _start_sshkeyboard(self):
        """Start sshkeyboard listener."""
        try:
            from sshkeyboard import listen_keyboard

            def listener():
                listen_keyboard(
                    on_press=lambda k: self._handle_sshkey(k, True),
                    on_release=lambda k: self._handle_sshkey(k, False),
                    until=None,
                    sequential=False,
                )

            self._thread = threading.Thread(target=listener, daemon=True)
            self._thread.start()
            logger.info("Keyboard listener started (sshkeyboard)")
        except ImportError:
            logger.error(
                "No keyboard library available. Install pynput or sshkeyboard."
            )
            raise

    def _handle_key(self, key, pressed: bool):
        """Handle pynput key events."""
        try:
            from pynput import keyboard

            # Get character
            if hasattr(key, "char") and key.char:
                char = key.char.lower()
            elif key == keyboard.Key.space:
                char = "space"
            elif key == keyboard.Key.tab:
                char = "tab"
            elif key == keyboard.Key.home:
                char = "home"
            elif key == keyboard.Key.esc:
                char = "escape"
            else:
                return

            self._set_key_state(char, pressed)

        except Exception as e:
            logger.debug(f"Key handler error: {e}")

    def _handle_sshkey(self, key: str, pressed: bool):
        """Handle sshkeyboard key events."""
        self._set_key_state(key.lower(), pressed)

    def _set_key_state(self, key: str, pressed: bool):
        """Set key state based on key name."""
        state = self.state

        # Map key names to state attributes
        key_map = {
            "w": "w",
            "s": "s",
            "a": "a",
            "d": "d",
            "q": "q",
            "e": "e",
            "i": "i",
            "k": "k",
            "j": "j",
            "l": "l",
            "u": "u",
            "o": "o",
            "r": "r",
            "f": "f",
            "t": "t",
            "g": "g",
            "y": "y",
            "h": "h",
            "1": "key_1",
            "2": "key_2",
            "9": "key_9",
            "0": "key_0",
            "tab": "tab",
            "home": "home",
            "space": "space",
            "escape": "escape",
            "esc": "escape",
        }

        if key in key_map:
            setattr(state, key_map[key], pressed)

            # Handle arm switching on press
            if key == "tab" and pressed:
                state.selected_arm = "right" if state.selected_arm == "left" else "left"
                logger.info(f"Selected arm: {state.selected_arm}")

    def stop(self):
        """Stop keyboard listener."""
        self._running = False
        if hasattr(self, "_listener"):
            self._listener.stop()


# =============================================================================
# Pose Controller
# =============================================================================


class PoseController:
    """Manages end-effector poses based on keyboard input."""

    def __init__(
        self,
        translation_speed: float = 0.002,  # m per tick
        rotation_speed: float = 0.02,  # rad per tick
    ):
        self.translation_speed = translation_speed
        self.rotation_speed = rotation_speed

        # Initialize poses at home positions
        self.left_pose = np.eye(4)
        self.right_pose = np.eye(4)

        # Set initial positions (reasonable starting point)
        self.left_pose[:3, 3] = [0.3, 0.2, 0.1]  # Forward, left, up
        self.right_pose[:3, 3] = [0.3, -0.2, 0.1]  # Forward, right, up

        # Gripper values (0=open, 1=closed)
        self.left_gripper = 0.0
        self.right_gripper = 0.0

    def update(
        self, kb_state: KeyboardState
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Update poses based on keyboard state.

        Returns:
            Tuple of (left_pose, right_pose, left_gripper, right_gripper)
        """
        ts = self.translation_speed
        rs = self.rotation_speed

        # Left arm translation (WASD + QE)
        if kb_state.w:
            self.left_pose[0, 3] += ts
        if kb_state.s:
            self.left_pose[0, 3] -= ts
        if kb_state.a:
            self.left_pose[1, 3] += ts
        if kb_state.d:
            self.left_pose[1, 3] -= ts
        if kb_state.q:
            self.left_pose[2, 3] += ts
        if kb_state.e:
            self.left_pose[2, 3] -= ts

        # Right arm translation (IJKL + UO)
        if kb_state.i:
            self.right_pose[0, 3] += ts
        if kb_state.k:
            self.right_pose[0, 3] -= ts
        if kb_state.j:
            self.right_pose[1, 3] += ts
        if kb_state.l:
            self.right_pose[1, 3] -= ts
        if kb_state.u:
            self.right_pose[2, 3] += ts
        if kb_state.o:
            self.right_pose[2, 3] -= ts

        # Rotation (RTFGYH) - applies to selected arm
        pose = self.left_pose if kb_state.selected_arm == "left" else self.right_pose

        if kb_state.r or kb_state.f:
            angle = rs if kb_state.r else -rs
            pose[:3, :3] = pose[:3, :3] @ self._rotation_matrix("x", angle)
        if kb_state.t or kb_state.g:
            angle = rs if kb_state.t else -rs
            pose[:3, :3] = pose[:3, :3] @ self._rotation_matrix("y", angle)
        if kb_state.y or kb_state.h:
            angle = rs if kb_state.y else -rs
            pose[:3, :3] = pose[:3, :3] @ self._rotation_matrix("z", angle)

        # Grippers (1/2 for left, 9/0 for right)
        gripper_speed = 0.05
        if kb_state.key_1:
            self.left_gripper = max(0.0, self.left_gripper - gripper_speed)
        if kb_state.key_2:
            self.left_gripper = min(1.0, self.left_gripper + gripper_speed)
        if kb_state.key_9:
            self.right_gripper = max(0.0, self.right_gripper - gripper_speed)
        if kb_state.key_0:
            self.right_gripper = min(1.0, self.right_gripper + gripper_speed)

        return (
            self.left_pose.copy(),
            self.right_pose.copy(),
            self.left_gripper,
            self.right_gripper,
        )

    def reset_to_home(self):
        """Reset poses to home position."""
        self.left_pose = np.eye(4)
        self.right_pose = np.eye(4)
        self.left_pose[:3, 3] = [0.3, 0.2, 0.1]
        self.right_pose[:3, 3] = [0.3, -0.2, 0.1]
        self.left_gripper = 0.0
        self.right_gripper = 0.0
        logger.info("Poses reset to home")

    @staticmethod
    def _rotation_matrix(axis: str, angle: float) -> np.ndarray:
        """Create rotation matrix for given axis and angle."""
        c, s = np.cos(angle), np.sin(angle)
        if axis == "x":
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        elif axis == "y":
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        elif axis == "z":
            return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return np.eye(3)


# =============================================================================
# Main Teleop Class
# =============================================================================


class KeyboardTeleop:
    """Keyboard-based teleoperation for Walkie robot."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.frequency = args.frequency
        self.show_joints = getattr(args, "show_joints", False)
        self.ssh = getattr(args, "ssh", False)

        # Initialize components
        self.keyboard = KeyboardController(use_ssh=self.ssh)
        self.pose_ctrl = PoseController(
            translation_speed=args.translation_speed,
            rotation_speed=args.rotation_speed,
        )
        self.arm_controller: Optional[WalkieArmController] = None

        # Store last IK solution for display
        self._last_joint_q: Optional[np.ndarray] = None

        self._setup_arm_controller()

    def _setup_arm_controller(self):
        """Setup arm controller."""
        try:
            self.arm_controller = WalkieArmController(
                robot_ip=self.args.robot_ip if not self.args.test else None,
                simulation_mode=self.args.test,
                enable_ik=True,
            )
            logger.info(
                f"Arm controller initialized "
                f"(test={self.args.test}, ip={self.args.robot_ip})"
            )
        except Exception as e:
            logger.error(f"Failed to initialize arm controller: {e}")
            raise

    def _print_status(self, left_pose, right_pose, left_grip, right_grip):
        """Print current status to the update section."""
        lp = left_pose[:3, 3]
        rp = right_pose[:3, 3]
        arm = self.keyboard.state.selected_arm.upper()

        # Build status lines
        lines = []

        if self.show_joints and self._last_joint_q is not None:
            # Show joint positions
            left_q = self._last_joint_q[:7]
            right_q = self._last_joint_q[7:14]

            left_j_str = " ".join([f"{q:+.2f}" for q in left_q])
            right_j_str = " ".join([f"{q:+.2f}" for q in right_q])

            lines.append(
                f"  EE Pos   | L:[{lp[0]:+.3f},{lp[1]:+.3f},{lp[2]:+.3f}]  R:[{rp[0]:+.3f},{rp[1]:+.3f},{rp[2]:+.3f}]"
            )
            lines.append(f"  Joints L | [{left_j_str}]")
            lines.append(f"  Joints R | [{right_j_str}]")
            lines.append(
                f"  Gripper  | L:{left_grip:.2f}  R:{right_grip:.2f}  [Active: {arm}]"
            )
        else:
            lines.append(
                f"  [{arm}] L:[{lp[0]:+.3f},{lp[1]:+.3f},{lp[2]:+.3f}] G:{left_grip:.2f} | R:[{rp[0]:+.3f},{rp[1]:+.3f},{rp[2]:+.3f}] G:{right_grip:.2f}"
            )

        # Clear and reprint the status area
        num_lines = len(lines)

        # Move cursor up to overwrite previous status
        if hasattr(self, "_status_lines_count") and self._status_lines_count > 0:
            sys.stdout.write(f"\033[{self._status_lines_count}A")  # Move up
            sys.stdout.write("\033[J")  # Clear from cursor to end

        # Print new status
        for line in lines:
            print(line)

        self._status_lines_count = num_lines
        sys.stdout.flush()

    def run(self):
        """Run the main control loop."""
        logger.info("=" * 60)
        logger.info("  Walkie Keyboard Teleoperation")
        logger.info("=" * 60)
        logger.info("  Left Arm:  W/S (X), A/D (Y), Q/E (Z)")
        logger.info("  Right Arm: I/K (X), J/L (Y), U/O (Z)")
        logger.info("  Rotation:  R/F (Roll), T/G (Pitch), Y/H (Yaw)")
        logger.info("  Grippers:  1/2 (Left), 9/0 (Right)")
        logger.info("  TAB: Switch arm | HOME: Reset | ESC: Exit")
        if self.show_joints:
            logger.info("  [--show-joints] Displaying IK joint output")
        logger.info("=" * 60)

        # Print separator for status section
        print("\n--- Status (updates in place) ---")
        self._status_lines_count = 0

        self.keyboard.start()

        try:
            while True:
                loop_start = time.time()

                kb_state = self.keyboard.state

                # Check exit
                if kb_state.escape:
                    logger.info("\nExiting...")
                    break

                # Check home
                if kb_state.home:
                    self.pose_ctrl.reset_to_home()
                    if self.arm_controller:
                        self.arm_controller.go_home()
                    kb_state.reset_single_press()

                # Update poses from keyboard
                left_pose, right_pose, left_grip, right_grip = self.pose_ctrl.update(
                    kb_state
                )

                # Send to robot via IK (set_ee_poses already sends gripper too)
                if self.arm_controller:
                    try:
                        joint_q, _ = self.arm_controller.set_ee_poses(
                            left_pose=left_pose,
                            right_pose=right_pose,
                            scale_to_robot=False,  # Direct pose control
                        )
                        self._last_joint_q = joint_q
                        # Only update grippers separately if gripper keys are pressed
                        if (
                            kb_state.key_1
                            or kb_state.key_2
                            or kb_state.key_9
                            or kb_state.key_0
                        ):
                            self.arm_controller.set_grippers(
                                left=left_grip, right=right_grip
                            )
                    except Exception as e:
                        logger.debug(f"IK error: {e}")

                # Print status
                self._print_status(left_pose, right_pose, left_grip, right_grip)

                # Maintain loop frequency
                elapsed = time.time() - loop_start
                sleep_time = max(0, (1.0 / self.frequency) - elapsed)
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            logger.info("\nKeyboardInterrupt")
        finally:
            self._cleanup()

    def _cleanup(self):
        """Cleanup resources."""
        print()  # New line after status
        logger.info("Cleaning up...")

        self.keyboard.stop()

        if self.arm_controller:
            try:
                self.arm_controller.go_home()
                self.arm_controller.disconnect()
            except Exception as e:
                logger.error(f"Cleanup error: {e}")

        logger.info("Done.")


# =============================================================================
# Joint-based Control Mode
# =============================================================================


class JointKeyboardTeleop:
    """Direct joint control via keyboard (bypasses IK)."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.frequency = args.frequency
        self.ssh = getattr(args, "ssh", False)

        self.keyboard = KeyboardController(use_ssh=self.ssh)
        self.arm_controller: Optional[WalkieArmController] = None

        # Joint positions
        self.left_joints = np.zeros(7)
        self.right_joints = np.zeros(7)
        self.left_gripper = 0.0
        self.right_gripper = 0.0

        # Selected joint (0-6)
        self.selected_joint = 0
        self.selected_arm = "left"  # "left" or "right"

        self._setup_arm_controller()

    def _setup_arm_controller(self):
        """Setup arm controller."""
        self.arm_controller = WalkieArmController(
            robot_ip=self.args.robot_ip if not self.args.test else None,
            simulation_mode=self.args.test,
            enable_ik=False,  # No IK needed for direct joint control
        )
        logger.info(f"Arm controller initialized (joint mode)")

    def _print_joint_status(self):
        """Print current joint status to the update section."""
        arm_name = self.selected_arm[0].upper()

        left_str = " ".join([f"{j:+.2f}" for j in self.left_joints])
        right_str = " ".join([f"{j:+.2f}" for j in self.right_joints])

        # Highlight selected joint with marker
        lines = [
            f"  Active   | Arm: {self.selected_arm.upper()}  Joint: {self.selected_joint}",
            f"  Joints L | [{left_str}]",
            f"  Joints R | [{right_str}]",
            f"  Gripper  | L:{self.left_gripper:.2f}  R:{self.right_gripper:.2f}",
        ]

        # Clear and reprint the status area
        num_lines = len(lines)

        if hasattr(self, "_status_lines_count") and self._status_lines_count > 0:
            sys.stdout.write(f"\033[{self._status_lines_count}A")  # Move up
            sys.stdout.write("\033[J")  # Clear from cursor to end

        for line in lines:
            print(line)

        self._status_lines_count = num_lines
        sys.stdout.flush()

    def run(self):
        """Run joint control loop."""
        logger.info("=" * 60)
        logger.info("  Walkie Joint Keyboard Control")
        logger.info("=" * 60)
        logger.info("  W/S: Move selected joint +/-")
        logger.info("  A/D: Select previous/next joint (0-6)")
        logger.info("  TAB: Switch between left/right arm")
        logger.info("  1/2: Left gripper open/close")
        logger.info("  9/0: Right gripper open/close")
        logger.info("  HOME: Reset to zero | ESC: Exit")
        logger.info("=" * 60)

        # Print separator for status section
        print("\n--- Status (updates in place) ---")
        self._status_lines_count = 0

        self.keyboard.start()
        joint_speed = 0.02  # rad per tick
        gripper_speed = 0.05

        try:
            while True:
                loop_start = time.time()
                kb = self.keyboard.state

                if kb.escape:
                    break

                # Switch arm
                if kb.tab:
                    self.selected_arm = (
                        "right" if self.selected_arm == "left" else "left"
                    )
                    kb.tab = False
                    # Don't log here - it interrupts the status display

                # Select joint
                if kb.a:
                    self.selected_joint = max(0, self.selected_joint - 1)
                    kb.a = False
                if kb.d:
                    self.selected_joint = min(6, self.selected_joint + 1)
                    kb.d = False

                # Move joint
                joints = (
                    self.left_joints
                    if self.selected_arm == "left"
                    else self.right_joints
                )
                if kb.w:
                    joints[self.selected_joint] += joint_speed
                if kb.s:
                    joints[self.selected_joint] -= joint_speed

                # Clamp to limits
                joints[:] = np.clip(joints, -3.14, 3.14)

                # Grippers
                if kb.key_1:
                    self.left_gripper = max(0.0, self.left_gripper - gripper_speed)
                if kb.key_2:
                    self.left_gripper = min(1.0, self.left_gripper + gripper_speed)
                if kb.key_9:
                    self.right_gripper = max(0.0, self.right_gripper - gripper_speed)
                if kb.key_0:
                    self.right_gripper = min(1.0, self.right_gripper + gripper_speed)

                # Home
                if kb.home:
                    self.left_joints[:] = 0
                    self.right_joints[:] = 0
                    self.left_gripper = 0.0
                    self.right_gripper = 0.0
                    kb.home = False

                # Send to robot
                if self.arm_controller:
                    self.arm_controller.set_joint_positions(
                        left_arm=self.left_joints,
                        right_arm=self.right_joints,
                    )
                    self.arm_controller.set_grippers(
                        left=self.left_gripper,
                        right=self.right_gripper,
                    )

                # Status - update in place
                self._print_joint_status()

                # Maintain frequency
                elapsed = time.time() - loop_start
                time.sleep(max(0, (1.0 / self.frequency) - elapsed))

        except KeyboardInterrupt:
            pass
        finally:
            print()
            self.keyboard.stop()
            if self.arm_controller:
                self.arm_controller.go_home()
                self.arm_controller.disconnect()
            logger.info("Done.")


# =============================================================================
# Main Entry Point
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Keyboard teleoperation for Walkie robot (no VR)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Robot connection
    parser.add_argument(
        "--robot-ip",
        type=str,
        default=None,
        help="Robot IP address",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode (no robot connection, runs IK and control loop locally)",
    )

    # Control mode
    parser.add_argument(
        "--mode",
        type=str,
        choices=["cartesian", "joint"],
        default="cartesian",
        help="Control mode: cartesian (IK) or joint (direct)",
    )

    # Control parameters
    parser.add_argument(
        "--frequency",
        type=float,
        default=50.0,
        help="Control loop frequency (Hz)",
    )
    parser.add_argument(
        "--translation-speed",
        type=float,
        default=0.002,
        help="Translation speed (m per tick)",
    )
    parser.add_argument(
        "--rotation-speed",
        type=float,
        default=0.02,
        help="Rotation speed (rad per tick)",
    )

    # Debug
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--ssh",
        action="store_true",
        help="Use sshkeyboard instead of pynput (useful for remote sessions)",
    )
    parser.add_argument(
        "--show-joints",
        action="store_true",
        help="Show IK-solved joint positions instead of EE positions (cartesian mode only)",
    )

    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info(f"Configuration: {args}")

    try:
        if args.mode == "joint":
            teleop = JointKeyboardTeleop(args)
        else:
            teleop = KeyboardTeleop(args)

        teleop.run()

    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
