"""Sharpa Wave SDK adapter for right-hand apple rotation."""

import time
from contextlib import contextmanager
from threading import Condition

import numpy as np


def check(error, operation):
    if error.code != 0:
        raise RuntimeError(f"{operation}: {error.message} ({error.code})")


def force_magnitude(frame):
    f6 = frame["content"].get("F6") if frame else None
    if f6 is None:
        return None
    xyz = np.asarray(f6, dtype=np.float32).ravel()[:3]
    if xyz.size == 3:
        magnitude = float(np.linalg.norm(xyz))
        if np.isfinite(magnitude):
            return magnitude
    return None


class WaveHardware:
    def __init__(self, hand, tactile):
        self.hand = hand
        self.tactile = tactile
        self.condition = Condition()
        self.latest_force = [None] * 5
        self.received = [0.0] * 5

    def on_tactile(self, frame):
        channel = frame["channel"]
        if 0 <= channel < 5:
            force = force_magnitude(frame)
            if force is not None:
                with self.condition:
                    self.latest_force[channel] = force
                    self.received[channel] = time.monotonic()
                    self.condition.notify_all()

    def forces(self):
        # A missing finger is different from a measured zero contact force.
        deadline = time.monotonic() + 1.0
        if self.tactile == "host":
            with self.condition:
                while min(self.received) < time.monotonic() - 0.25 or None in self.latest_force:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Missing fresh host F6 for one or more right-hand fingers")
                    self.condition.wait(remaining)
                values = self.latest_force.copy()
        else:
            values = []
            for channel in range(5):
                while (remaining := deadline - time.monotonic()) > 0:
                    frame = self.hand.fetch_tactile_frame(channel, timeout=min(0.1, remaining))
                    force = force_magnitude(frame)
                    if force is not None:
                        values.append(force)
                        break
                else:
                    raise TimeoutError(f"Missing onboard F6 for right-hand channel {channel}")
        # SDK channels 4..0 correspond to thumb, index, middle, ring and pinky.
        scaled = np.asarray(values[::-1], dtype=np.float32) / 1.5
        scaled[scaled < 0.2] = 0
        return scaled

    def angles(self):
        return self.hand.get_states().angles

    def set_speed(self, coefficient):
        check(self.hand.set_speed_coeff(coefficient), "Set speed coefficient")

    def command(self, angles):
        check(self.hand.set_joint_position(angles), "Set joint position")


@contextmanager
def connect_right_hand(serial, tactile):
    from sharpa import ControlMode, ControlSource, DeviceType, HandSide, SharpaWaveManager

    manager = SharpaWaveManager.get_instance()
    time.sleep(1)  # Allow the SDK to discover devices.
    hands = [
        d.sn for d in manager.get_all_devices() if d.device_type == DeviceType.HAND and d.hand_side == HandSide.RIGHT
    ]
    if serial is None and len(hands) == 1:
        serial = hands[0]
    if serial not in hands:
        raise RuntimeError(f"Expected one matching right hand. Discovered {hands}. Select one with --serial.")
    hand = manager.connect(serial)
    try:
        if hand.get_device_info().hand_side != HandSide.RIGHT:
            raise RuntimeError(f"{serial} did not report a right hand after connecting")
        hardware = WaveHardware(hand, tactile)
        check(hand.set_control_mode(ControlMode.POSITION), "Set position mode")
        hardware.set_speed(0.3)
        check(hand.set_current_coeff(0.3), "Set current coefficient")
        check(hand.set_control_source(ControlSource.SDK), "Set SDK control")
        if tactile == "host":
            hand.set_tactile_callback(hardware.on_tactile)
        if not hand.start():
            raise RuntimeError(f"Could not start right hand {serial}")
        try:
            yield hardware
        finally:
            hand.stop()
    finally:
        manager.disconnect(serial)
