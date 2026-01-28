# Copyright (c) 2025, Walkie Robotics. All Rights Reserved.
"""Main teleoperation script for Walkie dual-arm robot via Quest 3 VR headset.

This script integrates:
- TeleVuer for Quest 3 VR input (wrist poses, pinch gestures)
- WalkieArmController for robot control (IK solving, motion commands)
- LeRobotDataset for dataset recording (LeRobot v3.0 format)
- MultiImageReader for camera streaming from shared memory

Usage:
    # Basic teleoperation with hand tracking
    python teleop_walkie_arm.py --robot-ip 192.168.1.100

    # With data recording
    python teleop_walkie_arm.py --robot-ip 192.168.1.100 --record --task-name pick_cube

    # Controller tracking mode
    python teleop_walkie_arm.py --robot-ip 192.168.1.100 --input-mode controller

    # Test mode (no real robot connection)
    python teleop_walkie_arm.py --test
"""

import argparse
import logging
import os
import sys
import threading
import time
from typing import Optional, Any

import numpy as np

# Add parent directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

# Add TeleVuer to path (from local televuer submodule)
televuer_path = os.path.join(parent_dir, "televuer", "src")
if os.path.exists(televuer_path):
    sys.path.insert(0, televuer_path)

# Add shared memory utils path
walkie_isaac_lab_path = os.path.join(os.path.dirname(parent_dir), "walkie-isaac-lab")
if os.path.exists(walkie_isaac_lab_path):
    sys.path.insert(0, walkie_isaac_lab_path)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Import robot control modules
from teleop.robot_control.walkie_arm_controller import WalkieArmController
from teleop.robot_control.walkie_arm_config import WalkieArmConfig, DEFAULT_CONFIG
from teleop.utils.dataset_config import create_walkie_dataset, WALKIE_CAMERA_NAMES

# Try importing LeRobotDataset
try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    HAS_LEROBOT = True
except ImportError:
    HAS_LEROBOT = False
    LeRobotDataset = None
    logger.warning("lerobot package not found. Recording will be disabled.")

# Try importing TeleVuer
try:
    from televuer.tv_wrapper import TeleVuerWrapper, TeleData

    HAS_TELEVUER = True
except ImportError as e:
    HAS_TELEVUER = False
    logger.warning(f"TeleVuer not found: {e}. VR input will be simulated.")

# Try importing shared memory camera reader
try:
    from tools.shared_memory_utils import MultiImageReader

    HAS_CAMERA_SHM = True
except ImportError:
    HAS_CAMERA_SHM = False
    logger.warning("MultiImageReader not found. Camera streaming disabled.")


# =============================================================================
# State Machine
# =============================================================================

# Global state flags
FOLLOWING = False  # Toggle: robot following VR user motion (r key toggles)
STOP = False  # Enable to begin system exit procedure
READY = False  # Ready to (1) enter FOLLOWING state, (2) enter RECORD_RUNNING state
RECORD_RUNNING = False  # True if recording is active
RECORD_TOGGLE = False  # Toggle recording state


def on_key_press(key: str) -> None:
    """Handle keyboard input for state transitions."""
    global STOP, FOLLOWING, RECORD_TOGGLE

    if key == "r":
        FOLLOWING = not FOLLOWING
        if FOLLOWING:
            logger.info("FOLLOWING enabled - robot now tracking VR motion")
        else:
            logger.info("FOLLOWING paused - robot stopped tracking")
    elif key == "q":
        FOLLOWING = False
        STOP = True
        logger.info("STOP command received - initiating shutdown")
    elif key == "s" and FOLLOWING:
        RECORD_TOGGLE = True
        logger.info("RECORD_TOGGLE command received")
    else:
        logger.debug(f"Key '{key}' pressed but no action defined")


def get_state() -> dict:
    """Return current state for IPC communication."""
    global FOLLOWING, STOP, RECORD_RUNNING, READY
    return {
        "FOLLOWING": FOLLOWING,
        "STOP": STOP,
        "READY": READY,
        "RECORD_RUNNING": RECORD_RUNNING,
    }


# =============================================================================
# Simulated TeleData for testing without VR
# =============================================================================


class SimulatedTeleData:
    """Simulated TeleData for testing without VR headset."""

    def __init__(self):
        # Initialize with identity poses
        self.head_pose = np.eye(4)
        self.left_wrist_pose = np.eye(4)
        self.right_wrist_pose = np.eye(4)

        # Set initial arm positions (similar to home pose)
        self.left_wrist_pose[:3, 3] = [0.0, 0.2, 0.0]  # Left side
        self.right_wrist_pose[:3, 3] = [0.0, -0.2, 0.0]  # Right side

        # Pinch values (0 = no pinch, 1000 = full pinch after *100 in wrapper)
        self.left_hand_pinchValue = 1000.0  # Open
        self.right_hand_pinchValue = 1000.0  # Open

        # Controller values (if using controller mode)
        self.left_ctrl_triggerValue = 10.0  # No trigger
        self.right_ctrl_triggerValue = 10.0  # No trigger


class SimulatedTeleVuerWrapper:
    """Simulated TeleVuer for testing without VR headset."""

    def __init__(self, **kwargs):
        self._data = SimulatedTeleData()
        self._start_time = time.time()
        logger.info("Using simulated TeleVuer (no VR headset)")

    def get_tele_data(self) -> SimulatedTeleData:
        """Get simulated teleop data with slight oscillation for testing."""
        t = time.time() - self._start_time

        # Add small oscillation for testing
        self._data.left_wrist_pose[0, 3] = 0.05 * np.sin(t * 0.5)
        self._data.right_wrist_pose[0, 3] = 0.05 * np.sin(t * 0.5 + np.pi)

        return self._data

    def render_to_xr(self, img: np.ndarray) -> None:
        """No-op for simulated VR."""
        pass

    def close(self) -> None:
        """No-op for simulated VR."""
        pass


# =============================================================================
# Main Teleop Class
# =============================================================================


class WalkieTeleop:
    """Main teleoperation controller for Walkie robot."""

    def __init__(self, args: argparse.Namespace):
        """Initialize teleoperation system.

        Args:
            args: Command line arguments
        """
        self.args = args
        self.frequency = args.frequency
        self.use_hand_tracking = args.input_mode == "hand"

        # Initialize components
        self.tv_wrapper: Optional[TeleVuerWrapper] = None
        self.arm_controller: Optional[WalkieArmController] = None
        self.dataset: Optional[LeRobotDataset] = None
        self.camera_reader: Optional[MultiImageReader] = None
        self._current_task: str = "teleoperation"

        self._setup_televuer()
        self._setup_arm_controller()
        self._setup_camera()
        self._setup_recorder()

        logger.info("Walkie Teleop initialized successfully")

    def _setup_televuer(self) -> None:
        """Setup TeleVuer for VR communication."""
        if not HAS_TELEVUER or self.args.no_vr:
            self.tv_wrapper = SimulatedTeleVuerWrapper()
            return

        try:
            self.tv_wrapper = TeleVuerWrapper(
                use_hand_tracking=self.use_hand_tracking,
                binocular=self.args.binocular,
                img_shape=(self.args.img_height, self.args.img_width),
                display_mode=self.args.display_mode,
                zmq=not self.args.no_zmq,
            )
            logger.info(f"TeleVuer initialized (mode: {self.args.input_mode})")
        except Exception as e:
            logger.error(f"Failed to initialize TeleVuer: {e}")
            self.tv_wrapper = SimulatedTeleVuerWrapper()

    def _setup_arm_controller(self) -> None:
        """Setup arm controller with IK solver."""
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

    def _setup_camera(self) -> None:
        """Setup camera reader from shared memory."""
        if not HAS_CAMERA_SHM or self.args.no_camera:
            self.camera_reader = None
            return

        try:
            self.camera_reader = MultiImageReader(
                camera_names=["head", "left", "right"]
            )
            logger.info("Camera reader initialized (shared memory)")
        except Exception as e:
            logger.warning(f"Failed to initialize camera reader: {e}")
            self.camera_reader = None

    def _setup_recorder(self) -> None:
        """Setup LeRobot dataset for recording."""
        if not self.args.record:
            self.dataset = None
            return

        if not HAS_LEROBOT:
            logger.error("lerobot package not installed. Recording disabled.")
            self.dataset = None
            return

        output_dir = os.path.join(self.args.task_dir, self.args.task_name)
        try:
            self.dataset = create_walkie_dataset(
                repo_id=f"walkie/{self.args.task_name}",
                root=output_dir,
                fps=int(self.frequency),
            )
            self._current_task = self.args.task_name
            logger.info(f"LeRobotDataset initialized: {output_dir}")
        except Exception as e:
            logger.error(f"Failed to initialize dataset: {e}")
            self.dataset = None

    def _create_placeholder_image(
        self, height: int = 480, width: int = 640
    ) -> np.ndarray:
        """Create a black placeholder image for missing cameras.

        Args:
            height: Image height in pixels
            width: Image width in pixels

        Returns:
            Black image array of shape (height, width, 3)
        """
        return np.zeros((height, width, 3), dtype=np.uint8)

    def _get_pinch_value(self, tele_data: Any, side: str) -> float:
        """Get normalized pinch/trigger value (0=open, 1=closed).

        Args:
            tele_data: Teleop data from VR (TeleData or SimulatedTeleData)
            side: "left" or "right"

        Returns:
            Normalized value from 0 (open) to 1 (closed)
        """
        if self.use_hand_tracking:
            # Hand tracking: pinchValue is 0-1000 (after *100 in wrapper)
            # High value = open, low value = closed
            raw_value = getattr(tele_data, f"{side}_hand_pinchValue", 1000.0)
            # Normalize: 1000 -> 0 (open), 0 -> 1 (closed)
            return 1.0 - np.clip(raw_value / 1000.0, 0.0, 1.0)
        else:
            # Controller tracking: triggerValue is 0-10
            # High value = open, low value = closed
            raw_value = getattr(tele_data, f"{side}_ctrl_triggerValue", 10.0)
            # Normalize: 10 -> 0 (open), 0 -> 1 (closed)
            return 1.0 - np.clip(raw_value / 10.0, 0.0, 1.0)

    def _build_state_vector(self) -> np.ndarray:
        """Build state vector for recording (16 dims).

        Returns:
            State vector: [left_arm(7), right_arm(7), left_gripper, right_gripper]
        """
        state = self.arm_controller.get_state()
        left_arm = np.array(state["left_arm"]["positions"])
        right_arm = np.array(state["right_arm"]["positions"])
        left_gripper = state["left_gripper"]
        right_gripper = state["right_gripper"]

        return np.concatenate(
            [left_arm, right_arm, [left_gripper, right_gripper]]
        ).astype(np.float32)

    def _build_action_vector(
        self, joint_q: np.ndarray, left_pinch: float, right_pinch: float
    ) -> np.ndarray:
        """Build action vector for recording (16 dims).

        Args:
            joint_q: Joint positions from IK (14 dims)
            left_pinch: Left gripper pinch value (0-1)
            right_pinch: Right gripper pinch value (0-1)

        Returns:
            Action vector: [left_arm(7), right_arm(7), left_gripper, right_gripper]
        """
        config = self.arm_controller.config
        left_gripper_pos = config.pinch_to_gripper_position(left_pinch)
        right_gripper_pos = config.pinch_to_gripper_position(right_pinch)

        return np.concatenate([joint_q, [left_gripper_pos, right_gripper_pos]]).astype(
            np.float32
        )

    def run(self) -> None:
        """Run the main teleoperation loop."""
        global FOLLOWING, STOP, READY, RECORD_RUNNING, RECORD_TOGGLE

        logger.info("=" * 60)
        logger.info("  Walkie XR Teleoperation System")
        logger.info("=" * 60)
        logger.info("  [r] - Toggle robot following (pause/resume)")
        logger.info("  [q] - Stop and exit")
        if self.args.record:
            logger.info("  [s] - Start/Save recording (toggle, requires following)")
        logger.info("=" * 60)
        logger.info("  WARNING: Keep your distance and stay safe!")
        logger.info("=" * 60)

        READY = True

        try:
            # Main loop - runs continuously, FOLLOWING controls robot motion
            while not STOP:
                loop_start = time.time()

                # Get VR pose data (always, for camera streaming)
                tele_data = self.tv_wrapper.get_tele_data()

                # Get camera images
                camera_images = {}
                if self.camera_reader:
                    images = self.camera_reader.read_images()
                    if images:
                        camera_images = images
                        # Stream head camera to VR
                        if "head" in images:
                            self.tv_wrapper.render_to_xr(images["head"])

                # Only control robot when FOLLOWING is enabled
                if FOLLOWING:
                    # Get pinch values for grippers
                    left_pinch = self._get_pinch_value(tele_data, "left")
                    right_pinch = self._get_pinch_value(tele_data, "right")

                    # Solve IK and send to robot
                    joint_q, _ = self.arm_controller.set_ee_poses(
                        left_pose=tele_data.left_wrist_pose,
                        right_pose=tele_data.right_wrist_pose,
                        scale_to_robot=True,
                    )

                    # Set gripper positions
                    self.arm_controller.set_grippers(left=left_pinch, right=right_pinch)

                    # Handle recording toggle
                    if self.args.record and RECORD_TOGGLE and self.dataset:
                        RECORD_TOGGLE = False
                        if not RECORD_RUNNING:
                            # Episode starts implicitly with first add_frame
                            RECORD_RUNNING = True
                            logger.info("Recording started")
                        else:
                            # Save current episode
                            self.dataset.save_episode()
                            RECORD_RUNNING = False
                            logger.info("Episode saved")

                    # Record frame if recording
                    if self.args.record and RECORD_RUNNING and self.dataset:
                        state = self._build_state_vector()
                        action = self._build_action_vector(
                            joint_q, left_pinch, right_pinch
                        )

                        # Build frame dict for LeRobotDataset
                        frame = {
                            "observation.state": state,
                            "action": action,
                            "task": self._current_task,
                        }

                        # Add camera images (use placeholders if cameras unavailable)
                        frame["observation.images.head"] = camera_images.get(
                            "head", self._create_placeholder_image()
                        )
                        frame["observation.images.left_wrist"] = camera_images.get(
                            "left", self._create_placeholder_image()
                        )
                        frame["observation.images.right_wrist"] = camera_images.get(
                            "right", self._create_placeholder_image()
                        )

                        self.dataset.add_frame(frame)

                # Maintain loop frequency
                elapsed = time.time() - loop_start
                sleep_time = max(0, (1.0 / self.frequency) - elapsed)
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received")
        except Exception as e:
            logger.error(f"Error in main loop: {e}")
            import traceback

            traceback.print_exc()
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        """Cleanup resources."""
        logger.info("Cleaning up...")

        # Go home position
        if self.arm_controller:
            try:
                logger.info("Moving arms to home position...")
                self.arm_controller.go_home()
            except Exception as e:
                logger.error(f"Failed to go home: {e}")

        # Save recording - CRITICAL: must call finalize()
        if self.dataset:
            try:
                if RECORD_RUNNING:
                    self.dataset.save_episode()
                # CRITICAL: finalize() must be called to properly close Parquet writers
                self.dataset.finalize()
                logger.info(f"Dataset finalized: {self.dataset.root}")
            except Exception as e:
                logger.error(f"Failed to finalize dataset: {e}")

        # Close camera reader
        if self.camera_reader:
            try:
                self.camera_reader.close()
            except Exception as e:
                logger.error(f"Failed to close camera reader: {e}")

        # Close TeleVuer
        if self.tv_wrapper:
            try:
                self.tv_wrapper.close()
            except Exception as e:
                logger.error(f"Failed to close TeleVuer: {e}")

        # Disconnect robot
        if self.arm_controller:
            try:
                self.arm_controller.disconnect()
            except Exception as e:
                logger.error(f"Failed to disconnect robot: {e}")

        logger.info("Cleanup complete. Exiting.")


# =============================================================================
# Keyboard Input Handler
# =============================================================================


def start_keyboard_listener() -> threading.Thread:
    """Start keyboard listener thread."""
    try:
        from sshkeyboard import listen_keyboard, stop_listening

        def listener():
            listen_keyboard(
                on_press=on_key_press,
                until=None,
                sequential=False,
            )

        thread = threading.Thread(target=listener, daemon=True)
        thread.start()
        return thread
    except ImportError:
        logger.warning("sshkeyboard not installed. Using fallback input.")
        return None


# =============================================================================
# Main Entry Point
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Walkie XR Teleoperation System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Robot connection
    parser.add_argument(
        "--robot-ip",
        type=str,
        default=None,
        help="Robot IP address (None for simulation mode)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode (no robot connection, runs IK and control loop locally)",
    )

    # Control parameters
    parser.add_argument(
        "--frequency",
        type=float,
        default=30.0,
        help="Control loop frequency in Hz",
    )
    parser.add_argument(
        "--input-mode",
        type=str,
        choices=["hand", "controller"],
        default="hand",
        help="VR input mode: hand tracking or controller",
    )

    # Display parameters
    parser.add_argument(
        "--display-mode",
        type=str,
        choices=["immersive", "ego", "pass-through"],
        default="immersive",
        help="VR display mode",
    )
    parser.add_argument(
        "--binocular",
        action="store_true",
        default=True,
        help="Use binocular (stereo) camera mode",
    )
    parser.add_argument(
        "--img-width",
        type=int,
        default=1280,
        help="Camera image width",
    )
    parser.add_argument(
        "--img-height",
        type=int,
        default=480,
        help="Camera image height",
    )

    # Recording parameters
    parser.add_argument(
        "--record",
        action="store_true",
        help="Enable data recording",
    )
    parser.add_argument(
        "--task-dir",
        type=str,
        default="./data/",
        help="Directory to save recorded data",
    )
    parser.add_argument(
        "--task-name",
        type=str,
        default="teleop_demo",
        help="Task name for recording",
    )

    # Debug/testing flags
    parser.add_argument(
        "--no-vr",
        action="store_true",
        help="Run without VR (simulated input)",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="Disable camera streaming",
    )
    parser.add_argument(
        "--no-zmq",
        action="store_true",
        help="Disable ZMQ image transmission",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    # Set log level
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    # Log configuration
    logger.info(f"Configuration: {args}")

    # Start keyboard listener
    kb_thread = start_keyboard_listener()

    # Create and run teleop
    try:
        teleop = WalkieTeleop(args)
        teleop.run()
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
