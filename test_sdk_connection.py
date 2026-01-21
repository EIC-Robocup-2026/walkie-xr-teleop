#!/usr/bin/env python3
"""Simple test script to verify WalkieSDK connection to Isaac Sim."""

import time
from walkie_sdk import WalkieRobot


def main():
    print("=" * 60)
    print("Testing WalkieSDK connection to Isaac Sim")
    print("=" * 60)

    # Connection settings (same as reference)
    ROBOT_IP = "127.0.0.1"
    ROS_PROTOCOL = "zenoh"
    ROS_PORT = 7447

    print(f"Connecting to {ROBOT_IP}:{ROS_PORT} using {ROS_PROTOCOL}...")

    try:
        bot = WalkieRobot(
            ip=ROBOT_IP,
            ros_protocol=ROS_PROTOCOL,
            ros_port=ROS_PORT,
            camera_protocol="none",
            namespace="",
            timeout=10.0,
        )
        print("✓ Connected successfully!")
    except Exception as e:
        print(f"✗ Connection failed: {e}")
        return

    print("\n" + "=" * 60)
    print("Sending test joint positions...")
    print("=" * 60)

    # Test positions - move joint 1 slightly
    test_positions = [
        # All zeros
        ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        # Move left arm joint 1
        ([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        # Move right arm joint 1
        ([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        # Back to zero
        ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]

    for i, (left_arm, right_arm) in enumerate(test_positions):
        print(f"\nTest {i + 1}: L={left_arm[:3]}..., R={right_arm[:3]}...")

        try:
            result = bot.arm.set_joint_positions(
                left_arm=left_arm,
                right_arm=right_arm,
                left_gripper=0.0,
                right_gripper=0.0,
                blocking=False,
            )
            print(f"  Result: {result} (type: {type(result)})")
        except Exception as e:
            print(f"  Error: {e}")

        time.sleep(1.0)  # Wait 1 second between commands

    print("\n" + "=" * 60)
    print("Test complete. Did the robot move in Isaac Sim?")
    print("=" * 60)

    bot.disconnect()
    print("Disconnected.")


if __name__ == "__main__":
    main()
