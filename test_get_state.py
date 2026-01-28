#!/usr/bin/env python3
"""Test script to verify WalkieSDK get_joint_states() functionality."""

import time
from walkie_sdk import WalkieRobot


def main():
    print("=" * 60)
    print("Testing WalkieSDK get_joint_states()")
    print("=" * 60)

    # Connection settings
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

    # Wait a moment for subscriptions to be established
    print("\nWaiting 2 seconds for subscriptions to establish...")
    time.sleep(2.0)

    print("\n" + "=" * 60)
    print("Testing get_joint_states()...")
    print("=" * 60)

    # Try multiple times
    for i in range(5):
        print(f"\n--- Attempt {i + 1} ---")

        try:
            state = bot.arm.get_joint_states()

            if state is None:
                print("  Result: None (no state received)")
            else:
                print(f"  Result type: {type(state)}")
                print(f"  Keys: {state.keys() if isinstance(state, dict) else 'N/A'}")

                if isinstance(state, dict):
                    if "left_arm" in state:
                        left_pos = state["left_arm"].get("positions", [])
                        print(f"  Left arm positions: {left_pos}")
                    if "right_arm" in state:
                        right_pos = state["right_arm"].get("positions", [])
                        print(f"  Right arm positions: {right_pos}")
                    if "left_gripper" in state:
                        print(f"  Left gripper: {state['left_gripper']}")
                    if "right_gripper" in state:
                        print(f"  Right gripper: {state['right_gripper']}")
                else:
                    print(f"  Raw state: {state}")

        except Exception as e:
            print(f"  Error: {e}")
            import traceback

            traceback.print_exc()

        time.sleep(0.5)

    print("\n" + "=" * 60)
    print("Testing set then get...")
    print("=" * 60)

    # Send a position, then try to read it back
    test_left = [0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0]
    test_right = [-0.3, -0.2, -0.1, 0.0, 0.0, 0.0, 0.0]

    print(f"\nSending: left={test_left[:3]}..., right={test_right[:3]}...")

    try:
        result = bot.arm.set_joint_positions(
            left_arm=test_left,
            right_arm=test_right,
            left_gripper=0.0,
            right_gripper=0.0,
            blocking=False,
        )
        print(f"  set_joint_positions result: {result}")
    except Exception as e:
        print(f"  set_joint_positions error: {e}")

    # Wait for robot to move
    time.sleep(1.0)

    # Try to read back
    print("\nReading state after set...")
    try:
        state = bot.arm.get_joint_states()
        if state is None:
            print("  Result: None")
        else:
            if isinstance(state, dict) and "left_arm" in state:
                print(f"  Left arm: {state['left_arm'].get('positions', [])}")
                print(f"  Right arm: {state['right_arm'].get('positions', [])}")
            else:
                print(f"  State: {state}")
    except Exception as e:
        print(f"  Error: {e}")

    print("\n" + "=" * 60)
    print("Checking available methods on bot.arm...")
    print("=" * 60)

    arm_methods = [m for m in dir(bot.arm) if not m.startswith("_")]
    print(f"Available methods: {arm_methods}")

    print("\n" + "=" * 60)
    print("Test complete.")
    print("=" * 60)

    bot.disconnect()
    print("Disconnected.")


if __name__ == "__main__":
    main()
