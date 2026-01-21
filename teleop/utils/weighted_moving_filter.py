# Copyright (c) 2025, Walkie Robotics. All Rights Reserved.
# Based on Unitree xr_teleoperate weighted_moving_filter.py
"""Weighted moving average filter for smooth robot control."""

import numpy as np


class WeightedMovingFilter:
    """Weighted moving average filter for smoothing control signals.

    This filter applies a weighted moving average to reduce noise and jitter
    in robot joint commands while maintaining responsiveness.

    Example:
        filter = WeightedMovingFilter(np.array([0.4, 0.3, 0.2, 0.1]), data_size=14)
        for data in data_stream:
            filter.add_data(data)
            smoothed = filter.filtered_data
    """

    def __init__(self, weights: np.ndarray, data_size: int = 14):
        """Initialize the filter.

        Args:
            weights: Array of weights for the moving average.
                     Must sum to 1.0. First element is the most recent.
            data_size: Size of each data sample (number of joints).
        """
        self._window_size = len(weights)
        self._weights = np.array(weights)
        assert np.isclose(np.sum(self._weights), 1.0), (
            "[WeightedMovingFilter] the sum of weights must be 1.0!"
        )
        self._data_size = data_size
        self._filtered_data = np.zeros(self._data_size)
        self._data_queue = []

    def _apply_filter(self) -> np.ndarray:
        """Apply the weighted filter to queued data."""
        if len(self._data_queue) < self._window_size:
            return self._data_queue[-1]

        data_array = np.array(self._data_queue)
        temp_filtered_data = np.zeros(self._data_size)
        for i in range(self._data_size):
            temp_filtered_data[i] = np.convolve(
                data_array[:, i], self._weights, mode="valid"
            )[-1]

        return temp_filtered_data

    def add_data(self, new_data: np.ndarray) -> None:
        """Add new data sample to the filter.

        Args:
            new_data: Data sample to add (must match data_size).
        """
        assert len(new_data) == self._data_size, (
            f"Data size mismatch: expected {self._data_size}, got {len(new_data)}"
        )

        # Skip duplicate data
        if len(self._data_queue) > 0 and np.array_equal(new_data, self._data_queue[-1]):
            return

        if len(self._data_queue) >= self._window_size:
            self._data_queue.pop(0)

        self._data_queue.append(new_data.copy())
        self._filtered_data = self._apply_filter()

    def reset(self) -> None:
        """Reset the filter state."""
        self._filtered_data = np.zeros(self._data_size)
        self._data_queue = []

    @property
    def filtered_data(self) -> np.ndarray:
        """Get the current filtered output."""
        return self._filtered_data.copy()

    @property
    def is_ready(self) -> bool:
        """Check if filter has enough samples for full filtering."""
        return len(self._data_queue) >= self._window_size
