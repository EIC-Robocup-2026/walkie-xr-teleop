# Copyright (c) 2025, Walkie Robotics. All Rights Reserved.
# Based on Unitree xr_teleoperate robot_arm_ik.py
"""Inverse Kinematics solver for Walkie dual-arm robot using Pinocchio and CasADi.

This module provides IK solving for the Walkie dual-arm robot, supporting:
- Dual-arm simultaneous IK solving
- Model caching for fast startup
- Smooth motion filtering
- Optional visualization via Meshcat
"""

import os
import pickle
import logging
from typing import Optional, Tuple

import casadi
import numpy as np
import pinocchio as pin
from pinocchio import casadi as cpin

from teleop.robot_control.walkie_arm_config import WalkieArmConfig, DEFAULT_CONFIG
from teleop.utils.weighted_moving_filter import WeightedMovingFilter

logger = logging.getLogger(__name__)


class WalkieArmIK:
    """Inverse Kinematics solver for Walkie dual-arm robot.

    Uses Pinocchio for robot modeling and CasADi/IPOPT for optimization-based IK.
    Supports dual-arm simultaneous solving with smooth motion filtering.

    Example:
        ik_solver = WalkieArmIK()
        left_target = np.eye(4)  # SE3 pose
        right_target = np.eye(4)
        joint_positions, torques = ik_solver.solve_ik(left_target, right_target)
    """

    def __init__(
        self,
        config: WalkieArmConfig = None,
        unit_test: bool = False,
        visualization: bool = False,
    ):
        """Initialize the IK solver.

        Args:
            config: Robot configuration. Uses DEFAULT_CONFIG if None.
            unit_test: If True, adjusts paths for unit testing.
            visualization: If True, enables Meshcat visualization.
        """
        np.set_printoptions(precision=5, suppress=True, linewidth=200)

        self.config = config or DEFAULT_CONFIG
        self.unit_test = unit_test
        self.visualization = visualization

        # Load or build robot model
        self._load_robot_model()

        # Setup CasADi optimization
        self._setup_optimization()

        # Initialize state
        self.init_data = np.zeros(self.reduced_robot.model.nq)
        self.smooth_filter = WeightedMovingFilter(
            self.config.filter_weights, self.config.num_total_arm_joints
        )

        # Visualization
        self.vis = None
        if self.visualization:
            self._setup_visualization()

    def _load_robot_model(self) -> None:
        """Load robot model from URDF or cache."""
        cache_path = self.config.cache_path
        urdf_path = self.config.urdf_path
        model_dir = self.config.model_dir

        # Try loading from cache first (faster)
        if os.path.exists(cache_path) and not self.visualization:
            logger.info(f"Loading cached robot model: {cache_path}")
            self.robot, self.reduced_robot = self._load_cache(cache_path)
        else:
            logger.info(f"Loading URDF (slower): {urdf_path}")
            self.robot = pin.RobotWrapper.BuildFromURDF(urdf_path, model_dir)

            # Build reduced model (lock gripper joints for IK)
            self.reduced_robot = self.robot.buildReducedRobot(
                list_of_joints_to_lock=self.config.joints_to_lock,
                reference_configuration=np.zeros(self.robot.model.nq),
            )

            # Save cache for next time
            if not os.path.exists(cache_path):
                self._save_cache(cache_path)
                logger.info(f"Cache saved to {cache_path}")

        # Log model info
        logger.info(f"Model has {self.reduced_robot.model.nq} DOFs after reduction")
        self._log_frame_info()

    def _save_cache(self, cache_path: str) -> None:
        """Save robot models to cache file."""
        data = {
            "robot_model": self.robot.model,
            "reduced_model": self.reduced_robot.model,
        }
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(data, f)

    def _load_cache(self, cache_path: str) -> Tuple:
        """Load robot models from cache file."""
        with open(cache_path, "rb") as f:
            data = pickle.load(f)

        robot = pin.RobotWrapper()
        robot.model = data["robot_model"]
        robot.data = robot.model.createData()

        reduced_robot = pin.RobotWrapper()
        reduced_robot.model = data["reduced_model"]
        reduced_robot.data = reduced_robot.model.createData()

        return robot, reduced_robot

    def _log_frame_info(self) -> None:
        """Log frame information for debugging."""
        model = self.reduced_robot.model
        logger.debug(f"Number of frames: {model.nframes}")
        for i in range(model.nframes):
            frame = model.frames[i]
            logger.debug(f"Frame {i}: {frame.name}")

    def _setup_optimization(self) -> None:
        """Setup CasADi optimization problem for IK."""
        model = self.reduced_robot.model

        # Create CasADi model
        self.cmodel = cpin.Model(model)
        self.cdata = self.cmodel.createData()

        # Symbolic variables
        self.cq = casadi.SX.sym("q", model.nq, 1)
        self.cTf_l = casadi.SX.sym("tf_l", 4, 4)
        self.cTf_r = casadi.SX.sym("tf_r", 4, 4)

        # Forward kinematics
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)

        # Get end-effector frame IDs
        self.L_ee_id = model.getFrameId(self.config.left_ee_frame)
        self.R_ee_id = model.getFrameId(self.config.right_ee_frame)

        logger.info(f"Left EE frame ID: {self.L_ee_id} ({self.config.left_ee_frame})")
        logger.info(f"Right EE frame ID: {self.R_ee_id} ({self.config.right_ee_frame})")

        # Error functions
        self.translational_error = casadi.Function(
            "translational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    self.cdata.oMf[self.L_ee_id].translation - self.cTf_l[:3, 3],
                    self.cdata.oMf[self.R_ee_id].translation - self.cTf_r[:3, 3],
                )
            ],
        )

        self.rotational_error = casadi.Function(
            "rotational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    cpin.log3(
                        self.cdata.oMf[self.L_ee_id].rotation @ self.cTf_l[:3, :3].T
                    ),
                    cpin.log3(
                        self.cdata.oMf[self.R_ee_id].rotation @ self.cTf_r[:3, :3].T
                    ),
                )
            ],
        )

        # Optimization problem
        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(model.nq)
        self.var_q_last = self.opti.parameter(model.nq)  # For smooth cost
        self.param_tf_l = self.opti.parameter(4, 4)
        self.param_tf_r = self.opti.parameter(4, 4)

        # Cost function components
        self.translational_cost = casadi.sumsqr(
            self.translational_error(self.var_q, self.param_tf_l, self.param_tf_r)
        )
        self.rotation_cost = casadi.sumsqr(
            self.rotational_error(self.var_q, self.param_tf_l, self.param_tf_r)
        )
        self.regularization_cost = casadi.sumsqr(self.var_q)
        self.smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last)

        # Joint limits constraint
        self.opti.subject_to(
            self.opti.bounded(
                model.lowerPositionLimit, self.var_q, model.upperPositionLimit
            )
        )

        # Minimize weighted sum of costs
        self.opti.minimize(
            self.config.ik_translation_weight * self.translational_cost
            + self.config.ik_rotation_weight * self.rotation_cost
            + self.config.ik_regularization_weight * self.regularization_cost
            + self.config.ik_smooth_weight * self.smooth_cost
        )

        # Solver options
        opts = {
            "expand": True,
            "detect_simple_bounds": True,
            "calc_lam_p": False,
            "print_time": False,
            "ipopt.sb": "yes",
            "ipopt.print_level": 0,
            "ipopt.max_iter": self.config.ik_max_iterations,
            "ipopt.tol": self.config.ik_tolerance,
            "ipopt.acceptable_tol": self.config.ik_acceptable_tolerance,
            "ipopt.acceptable_iter": 5,
            "ipopt.warm_start_init_point": "yes",
            "ipopt.derivative_test": "none",
            "ipopt.jacobian_approximation": "exact",
        }
        self.opti.solver("ipopt", opts)

    def _setup_visualization(self) -> None:
        """Setup Meshcat visualization."""
        try:
            from pinocchio.visualize import MeshcatVisualizer
            import meshcat.geometry as mg

            self.vis = MeshcatVisualizer(
                self.reduced_robot.model,
                self.reduced_robot.collision_model,
                self.reduced_robot.visual_model,
            )
            self.vis.initViewer(open=True)
            self.vis.loadViewerModel("pinocchio")
            self.vis.displayFrames(
                True,
                frame_ids=[self.L_ee_id, self.R_ee_id],
                axis_length=0.15,
                axis_width=5,
            )
            self.vis.display(pin.neutral(self.reduced_robot.model))

            # Add target frame visualization
            self._add_target_frames()

            logger.info("Meshcat visualization initialized")
        except ImportError as e:
            logger.warning(f"Meshcat not available: {e}")
            self.vis = None

    def _add_target_frames(self) -> None:
        """Add target frame visualizers."""
        if self.vis is None:
            return

        import meshcat.geometry as mg

        frame_viz_names = ["L_ee_target", "R_ee_target"]
        FRAME_AXIS_POSITIONS = (
            np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]])
            .astype(np.float32)
            .T
        )

        FRAME_AXIS_COLORS = (
            np.array(
                [[1, 0, 0], [1, 0.6, 0], [0, 1, 0], [0.6, 1, 0], [0, 0, 1], [0, 0.6, 1]]
            )
            .astype(np.float32)
            .T
        )

        axis_length = 0.1
        axis_width = 20

        for frame_viz_name in frame_viz_names:
            self.vis.viewer[frame_viz_name].set_object(
                mg.LineSegments(
                    mg.PointsGeometry(
                        position=axis_length * FRAME_AXIS_POSITIONS,
                        color=FRAME_AXIS_COLORS,
                    ),
                    mg.LineBasicMaterial(
                        linewidth=axis_width,
                        vertexColors=True,
                    ),
                )
            )

    def scale_arms(
        self,
        human_left_pose: np.ndarray,
        human_right_pose: np.ndarray,
        human_arm_length: float = None,
        robot_arm_length: float = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Scale human arm poses to robot arm workspace.

        Args:
            human_left_pose: 4x4 SE3 pose of human left wrist
            human_right_pose: 4x4 SE3 pose of human right wrist
            human_arm_length: Human arm length (uses config default if None)
            robot_arm_length: Robot arm length (uses config default if None)

        Returns:
            Tuple of (scaled_left_pose, scaled_right_pose)
        """
        human_arm_length = human_arm_length or self.config.human_arm_length
        robot_arm_length = robot_arm_length or self.config.robot_arm_length

        scale_factor = robot_arm_length / human_arm_length

        robot_left_pose = human_left_pose.copy()
        robot_right_pose = human_right_pose.copy()
        robot_left_pose[:3, 3] *= scale_factor
        robot_right_pose[:3, 3] *= scale_factor

        return robot_left_pose, robot_right_pose

    def solve_ik(
        self,
        left_wrist: np.ndarray,
        right_wrist: np.ndarray,
        current_q: Optional[np.ndarray] = None,
        current_dq: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Solve inverse kinematics for both arms.

        Args:
            left_wrist: 4x4 SE3 target pose for left end-effector
            right_wrist: 4x4 SE3 target pose for right end-effector
            current_q: Current joint positions (for warm start)
            current_dq: Current joint velocities (for dynamics)

        Returns:
            Tuple of (joint_positions, joint_torques)
        """
        # Initialize from current state or previous solution
        if current_q is not None:
            self.init_data = current_q.copy()
        self.opti.set_initial(self.var_q, self.init_data)

        # Update visualization
        if self.vis is not None:
            self.vis.viewer["L_ee_target"].set_transform(left_wrist)
            self.vis.viewer["R_ee_target"].set_transform(right_wrist)

        # Set optimization parameters
        self.opti.set_value(self.param_tf_l, left_wrist)
        self.opti.set_value(self.param_tf_r, right_wrist)
        self.opti.set_value(self.var_q_last, self.init_data)

        try:
            # Solve optimization
            sol = self.opti.solve()
            sol_q = self.opti.value(self.var_q)

            # Apply smoothing filter
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            # Compute velocity
            if current_dq is not None:
                v = current_dq * 0.0  # Zero velocity assumption
            else:
                v = (sol_q - self.init_data) * 0.0

            # Update state
            self.init_data = sol_q.copy()

            # Compute inverse dynamics for torque feedforward
            sol_tauff = pin.rnea(
                self.reduced_robot.model,
                self.reduced_robot.data,
                sol_q,
                v,
                np.zeros(self.reduced_robot.model.nv),
            )

            # Update visualization
            if self.vis is not None:
                self.vis.display(sol_q)

            return sol_q, sol_tauff

        except Exception as e:
            logger.error(f"IK solver failed: {e}")

            # Use debug values as fallback
            sol_q = self.opti.debug.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            if current_dq is not None:
                v = current_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q.copy()

            sol_tauff = pin.rnea(
                self.reduced_robot.model,
                self.reduced_robot.data,
                sol_q,
                v,
                np.zeros(self.reduced_robot.model.nv),
            )

            if self.vis is not None:
                self.vis.display(sol_q)

            return sol_q, sol_tauff

    def get_forward_kinematics(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute forward kinematics for given joint configuration.

        Args:
            q: Joint configuration

        Returns:
            Tuple of (left_ee_pose, right_ee_pose) as 4x4 SE3 matrices
        """
        pin.forwardKinematics(self.reduced_robot.model, self.reduced_robot.data, q)
        pin.updateFramePlacements(self.reduced_robot.model, self.reduced_robot.data)

        left_pose = self.reduced_robot.data.oMf[self.L_ee_id].homogeneous
        right_pose = self.reduced_robot.data.oMf[self.R_ee_id].homogeneous

        return left_pose, right_pose

    def reset(self) -> None:
        """Reset solver state to initial configuration."""
        self.init_data = np.zeros(self.reduced_robot.model.nq)
        self.smooth_filter.reset()


# Unit test
if __name__ == "__main__":
    import time

    logging.basicConfig(level=logging.DEBUG)

    print("Testing WalkieArmIK...")

    # Create solver with visualization
    ik_solver = WalkieArmIK(visualization=True)

    # Test forward kinematics at home position
    home_q = np.zeros(ik_solver.reduced_robot.model.nq)
    left_pose, right_pose = ik_solver.get_forward_kinematics(home_q)
    print(f"Left EE at home:\n{left_pose}")
    print(f"Right EE at home:\n{right_pose}")

    # Test IK with identity targets
    print("\nTesting IK with home positions as targets...")
    for i in range(10):
        start = time.time()
        q, tau = ik_solver.solve_ik(left_pose, right_pose)
        dt = time.time() - start
        print(f"Iteration {i}: q = {q[:3]}... (solve time: {dt * 1000:.1f}ms)")

    # Test with offset targets
    print("\nTesting IK with offset targets...")
    left_target = left_pose.copy()
    left_target[0, 3] += 0.05  # Move left EE 5cm in X

    right_target = right_pose.copy()
    right_target[0, 3] -= 0.05  # Move right EE -5cm in X

    q, tau = ik_solver.solve_ik(left_target, right_target)
    print(f"Solution: {q}")

    # Verify with FK
    left_result, right_result = ik_solver.get_forward_kinematics(q)
    print(f"Left target pos: {left_target[:3, 3]}")
    print(f"Left result pos: {left_result[:3, 3]}")
    print(
        f"Left error: {np.linalg.norm(left_target[:3, 3] - left_result[:3, 3]) * 1000:.2f}mm"
    )

    print("\nDone! Check Meshcat viewer at http://127.0.0.1:7000/static/")
    input("Press Enter to exit...")
