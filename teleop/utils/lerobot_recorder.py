# Copyright (c) 2025, Walkie Robotics. All Rights Reserved.
"""
DEPRECATED: This module is deprecated and will be removed in a future version.

Please use the official LeRobot package instead:

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

Or use the Walkie helper:

    from teleop.utils.dataset_config import create_walkie_dataset

Example migration:
    # OLD (deprecated):
    from teleop.utils.lerobot_recorder import LeRobotRecorder
    recorder = LeRobotRecorder(output_dir="./data", repo_id="walkie/demo")
    recorder.start_episode()
    recorder.add_frame(state=s, action=a, images={"head": img})
    recorder.end_episode()
    recorder.save()

    # NEW (recommended):
    from teleop.utils.dataset_config import create_walkie_dataset
    dataset = create_walkie_dataset(repo_id="walkie/demo", root="./data")
    dataset.add_frame({
        "observation.state": s,
        "action": a,
        "observation.images.head": img,
        "task": "my task",
    })
    dataset.save_episode()
    dataset.finalize()  # CRITICAL!

See: https://huggingface.co/docs/lerobot/lerobot-dataset-v3
"""

import warnings

warnings.warn(
    "lerobot_recorder.py is deprecated. Use 'from lerobot.datasets.lerobot_dataset import LeRobotDataset' "
    "or 'from teleop.utils.dataset_config import create_walkie_dataset' instead.",
    DeprecationWarning,
    stacklevel=2,
)

# Original module content below (kept for backward compatibility)
# ============================================================================

"""LeRobot v3.0 dataset recorder for Walkie robot teleoperation.

This module provides recording capabilities compatible with LeRobot v3.0 format,
storing teleoperation data in Parquet + MP4 format for imitation learning.

LeRobot v3.0 Dataset Format:
- meta/info.json: Dataset metadata
- meta/episodes.jsonl: Episode information
- meta/stats.json: Dataset statistics
- data/: Parquet files with observation and action data
- videos/: MP4 video files for camera observations
"""

import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Try importing video encoding
try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# Try importing parquet
try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    HAS_PARQUET = True
except ImportError:
    HAS_PARQUET = False

logger = logging.getLogger(__name__)


@dataclass
class WalkieDatasetFeatures:
    """Feature definitions for Walkie robot dataset."""

    # State: 14 arm joints + 2 gripper positions = 16 dims
    state_dim: int = 16

    # Action: same as state
    action_dim: int = 16

    # Camera configuration
    camera_names: List[str] = field(
        default_factory=lambda: ["head", "left_wrist", "right_wrist"]
    )
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30

    def get_features(self) -> Dict[str, Any]:
        """Get LeRobot feature definitions."""
        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (self.state_dim,),
                "names": [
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
                ],
            },
            "action": {
                "dtype": "float32",
                "shape": (self.action_dim,),
                "names": [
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
                ],
            },
        }

        # Add camera features
        for cam_name in self.camera_names:
            features[f"observation.images.{cam_name}"] = {
                "dtype": "video",
                "shape": (3, self.camera_height, self.camera_width),
                "video_info": {
                    "fps": self.camera_fps,
                    "codec": "av1",
                },
            }

        return features


@dataclass
class EpisodeData:
    """Data for a single episode."""

    episode_index: int
    start_time: float
    end_time: Optional[float] = None

    # Frame data
    timestamps: List[float] = field(default_factory=list)
    states: List[np.ndarray] = field(default_factory=list)
    actions: List[np.ndarray] = field(default_factory=list)

    # Camera frames (stored as lists of numpy arrays)
    camera_frames: Dict[str, List[np.ndarray]] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return len(self.timestamps)

    @property
    def duration(self) -> float:
        if self.end_time is None:
            return 0.0
        return self.end_time - self.start_time


class LeRobotRecorder:
    """Records teleoperation data in LeRobot v3.0 format.

    Example:
        recorder = LeRobotRecorder(
            output_dir="./data/my_dataset",
            repo_id="walkie/teleop_demo"
        )

        recorder.start_episode()

        for step in teleop_loop:
            recorder.add_frame(
                state=current_state,
                action=current_action,
                images={"head": head_img, "left_wrist": left_img, "right_wrist": right_img}
            )

        recorder.end_episode()
        recorder.save()
    """

    def __init__(
        self,
        output_dir: str,
        repo_id: str = "walkie/teleop_demo",
        features: WalkieDatasetFeatures = None,
        fps: float = 30.0,
    ):
        """Initialize the recorder.

        Args:
            output_dir: Directory to save the dataset
            repo_id: HuggingFace-style repository ID
            features: Feature definitions (uses default if None)
            fps: Recording frame rate
        """
        self.output_dir = Path(output_dir)
        self.repo_id = repo_id
        self.features = features or WalkieDatasetFeatures()
        self.fps = fps

        # State
        self.episodes: List[EpisodeData] = []
        self.current_episode: Optional[EpisodeData] = None
        self.is_recording = False

        # Stats
        self.total_frames = 0
        self.start_timestamp = None

        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"LeRobotRecorder initialized: {self.output_dir}")

    def start_episode(self) -> int:
        """Start a new episode.

        Returns:
            Episode index
        """
        if self.current_episode is not None:
            logger.warning("Ending previous episode before starting new one")
            self.end_episode()

        episode_index = len(self.episodes)
        self.current_episode = EpisodeData(
            episode_index=episode_index,
            start_time=time.time(),
        )

        # Initialize camera frame buffers
        for cam_name in self.features.camera_names:
            self.current_episode.camera_frames[cam_name] = []

        self.is_recording = True

        if self.start_timestamp is None:
            self.start_timestamp = time.time()

        logger.info(f"Started episode {episode_index}")
        return episode_index

    def add_frame(
        self,
        state: np.ndarray,
        action: np.ndarray,
        images: Optional[Dict[str, np.ndarray]] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        """Add a frame to the current episode.

        Args:
            state: Current robot state (16 dims: 14 arm + 2 gripper)
            action: Current action command (16 dims)
            images: Dictionary of camera images {name: image_array}
            timestamp: Frame timestamp (uses current time if None)
        """
        if self.current_episode is None:
            logger.warning("No active episode. Call start_episode() first.")
            return

        timestamp = timestamp or time.time()

        self.current_episode.timestamps.append(timestamp)
        self.current_episode.states.append(state.astype(np.float32))
        self.current_episode.actions.append(action.astype(np.float32))

        # Add camera frames
        if images:
            for cam_name in self.features.camera_names:
                if cam_name in images and images[cam_name] is not None:
                    self.current_episode.camera_frames[cam_name].append(
                        images[cam_name].copy()
                    )
                else:
                    # Add placeholder if camera frame missing
                    placeholder = np.zeros(
                        (self.features.camera_height, self.features.camera_width, 3),
                        dtype=np.uint8,
                    )
                    self.current_episode.camera_frames[cam_name].append(placeholder)

        self.total_frames += 1

    def end_episode(self) -> Optional[EpisodeData]:
        """End the current episode.

        Returns:
            The completed episode data
        """
        if self.current_episode is None:
            logger.warning("No active episode to end")
            return None

        self.current_episode.end_time = time.time()
        episode = self.current_episode

        self.episodes.append(episode)
        self.current_episode = None
        self.is_recording = False

        logger.info(
            f"Ended episode {episode.episode_index} with {episode.num_frames} frames"
        )
        return episode

    def discard_episode(self) -> None:
        """Discard the current episode without saving."""
        if self.current_episode is not None:
            logger.info(f"Discarding episode {self.current_episode.episode_index}")
            self.total_frames -= self.current_episode.num_frames
            self.current_episode = None
            self.is_recording = False

    def save(self) -> str:
        """Save the dataset to disk.

        Returns:
            Path to saved dataset
        """
        if self.current_episode is not None:
            self.end_episode()

        if not self.episodes:
            logger.warning("No episodes to save")
            return str(self.output_dir)

        logger.info(f"Saving dataset with {len(self.episodes)} episodes...")

        # Create directory structure
        meta_dir = self.output_dir / "meta"
        data_dir = self.output_dir / "data"
        videos_dir = self.output_dir / "videos"

        meta_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        videos_dir.mkdir(parents=True, exist_ok=True)

        # Save metadata
        self._save_info(meta_dir)
        self._save_episodes_jsonl(meta_dir)
        self._save_stats(meta_dir)

        # Save data
        self._save_parquet(data_dir)

        # Save videos
        if HAS_CV2:
            self._save_videos(videos_dir)
        else:
            logger.warning("cv2 not available, skipping video encoding")

        logger.info(f"Dataset saved to {self.output_dir}")
        return str(self.output_dir)

    def _save_info(self, meta_dir: Path) -> None:
        """Save info.json metadata."""
        info = {
            "codebase_version": "v3.0",
            "robot_type": "walkie_dual_arm",
            "fps": self.fps,
            "features": self.features.get_features(),
            "repo_id": self.repo_id,
            "total_episodes": len(self.episodes),
            "total_frames": self.total_frames,
            "splits": {"train": f"0:{len(self.episodes)}"},
        }

        with open(meta_dir / "info.json", "w") as f:
            json.dump(info, f, indent=2)

    def _save_episodes_jsonl(self, meta_dir: Path) -> None:
        """Save episodes.jsonl with episode information."""
        with open(meta_dir / "episodes.jsonl", "w") as f:
            for episode in self.episodes:
                episode_info = {
                    "episode_index": episode.episode_index,
                    "length": episode.num_frames,
                    "duration": episode.duration,
                }
                f.write(json.dumps(episode_info) + "\n")

    def _save_stats(self, meta_dir: Path) -> None:
        """Save stats.json with dataset statistics."""
        # Compute statistics
        all_states = []
        all_actions = []

        for episode in self.episodes:
            all_states.extend(episode.states)
            all_actions.extend(episode.actions)

        if not all_states:
            return

        states = np.array(all_states)
        actions = np.array(all_actions)

        stats = {
            "observation.state": {
                "mean": states.mean(axis=0).tolist(),
                "std": states.std(axis=0).tolist(),
                "min": states.min(axis=0).tolist(),
                "max": states.max(axis=0).tolist(),
            },
            "action": {
                "mean": actions.mean(axis=0).tolist(),
                "std": actions.std(axis=0).tolist(),
                "min": actions.min(axis=0).tolist(),
                "max": actions.max(axis=0).tolist(),
            },
        }

        with open(meta_dir / "stats.json", "w") as f:
            json.dump(stats, f, indent=2)

    def _save_parquet(self, data_dir: Path) -> None:
        """Save observation/action data as Parquet files."""
        if not HAS_PARQUET:
            logger.warning("pyarrow not available, saving as numpy instead")
            self._save_numpy(data_dir)
            return

        # Combine all episodes
        frame_index = 0
        records = []

        for episode in self.episodes:
            for i in range(episode.num_frames):
                record = {
                    "frame_index": frame_index,
                    "episode_index": episode.episode_index,
                    "timestamp": episode.timestamps[i],
                    "state": episode.states[i].tolist(),
                    "action": episode.actions[i].tolist(),
                }
                records.append(record)
                frame_index += 1

        # Create parquet table
        df = pa.table(
            {
                "frame_index": [r["frame_index"] for r in records],
                "episode_index": [r["episode_index"] for r in records],
                "timestamp": [r["timestamp"] for r in records],
                "state": [r["state"] for r in records],
                "action": [r["action"] for r in records],
            }
        )

        pq.write_table(df, data_dir / "data.parquet")

    def _save_numpy(self, data_dir: Path) -> None:
        """Fallback: save as numpy files."""
        for episode in self.episodes:
            ep_dir = data_dir / f"episode_{episode.episode_index:06d}"
            ep_dir.mkdir(parents=True, exist_ok=True)

            np.save(ep_dir / "timestamps.npy", np.array(episode.timestamps))
            np.save(ep_dir / "states.npy", np.array(episode.states))
            np.save(ep_dir / "actions.npy", np.array(episode.actions))

    def _save_videos(self, videos_dir: Path) -> None:
        """Save camera data as MP4 videos."""
        for cam_name in self.features.camera_names:
            cam_dir = videos_dir / f"observation.images.{cam_name}"
            cam_dir.mkdir(parents=True, exist_ok=True)

            for episode in self.episodes:
                frames = episode.camera_frames.get(cam_name, [])
                if not frames:
                    continue

                video_path = cam_dir / f"episode_{episode.episode_index:06d}.mp4"
                self._write_video(video_path, frames)

    def _write_video(self, path: Path, frames: List[np.ndarray]) -> None:
        """Write frames to video file."""
        if not frames:
            return

        height, width = frames[0].shape[:2]

        # Use MP4V codec for compatibility
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, self.fps, (width, height))

        try:
            for frame in frames:
                # Ensure BGR format for OpenCV
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    writer.write(frame)
                else:
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()

        logger.debug(f"Saved video: {path} ({len(frames)} frames)")

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of recorded data."""
        return {
            "output_dir": str(self.output_dir),
            "num_episodes": len(self.episodes),
            "total_frames": self.total_frames,
            "is_recording": self.is_recording,
            "current_episode": self.current_episode.episode_index
            if self.current_episode
            else None,
        }


# Unit test
if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.DEBUG)

    print("Testing LeRobotRecorder...")

    with tempfile.TemporaryDirectory() as tmpdir:
        recorder = LeRobotRecorder(output_dir=tmpdir, repo_id="test/demo")

        # Record 2 episodes
        for ep in range(2):
            recorder.start_episode()

            for frame in range(30):  # 1 second at 30fps
                state = np.random.randn(16).astype(np.float32)
                action = np.random.randn(16).astype(np.float32)

                # Dummy camera images
                images = {
                    "head": np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
                    "left_wrist": np.random.randint(
                        0, 255, (480, 640, 3), dtype=np.uint8
                    ),
                    "right_wrist": np.random.randint(
                        0, 255, (480, 640, 3), dtype=np.uint8
                    ),
                }

                recorder.add_frame(state, action, images)

            recorder.end_episode()

        # Save
        output_path = recorder.save()
        print(f"Saved to: {output_path}")

        # Check files
        print("\nSaved files:")
        for root, dirs, files in os.walk(tmpdir):
            for f in files:
                path = os.path.join(root, f)
                size = os.path.getsize(path)
                print(f"  {os.path.relpath(path, tmpdir)}: {size} bytes")

        # Print summary
        print(f"\nSummary: {recorder.get_summary()}")

    print("\nTest completed!")
