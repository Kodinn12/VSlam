"""Tests for OAK-D stereo output routing without camera hardware."""

import numpy as np

from src.camera.oakd_manager import OakDStereoManager


class _Message:
    def __init__(self, frame):
        self._frame = frame

    def getCvFrame(self):
        return self._frame


class _Queue:
    def __init__(self, message):
        self._message = message
        self.reads = 0

    def tryGet(self):
        self.reads += 1
        return self._message


def test_custom_sgm_receives_rectified_left_and_right_frames():
    manager = OakDStereoManager.__new__(OakDStereoManager)
    manager.depth_source = "custom_sgm"
    left = np.zeros((4, 6), dtype=np.uint8)
    right = np.ones((4, 6), dtype=np.uint8)
    manager._q_left = _Queue(_Message(left))
    manager._q_right = _Queue(_Message(right))
    manager._q_depth = _Queue(None)

    actual_left, actual_right = manager.get_frames()

    np.testing.assert_array_equal(actual_left, left)
    np.testing.assert_array_equal(actual_right, right)
    assert manager._q_depth.reads == 0
