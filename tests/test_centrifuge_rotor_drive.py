"""Regressions for the centrifuge rotor-drive observation helper.

These tests do not start the simulator and do not import pxr: they pin the
world-frame yaw measurement the native hook records when it applies the
standard angular DriveAPI to the task's ``rotor_joint``.
"""

import unittest

import numpy as np

from project_runtime_hooks import centrifuge_relative_angle_deg


def pose(position=(0.0, 0.0, 0.0), yaw_deg=0.0):
    matrix = np.eye(4)
    yaw = np.deg2rad(yaw_deg)
    matrix[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0.0],
                      [np.sin(yaw), np.cos(yaw), 0.0],
                      [0.0, 0.0, 1.0]]
    matrix[:3, 3] = position
    return matrix


class CentrifugeRotorDriveHelperTests(unittest.TestCase):
    def test_stationary_rotor_reads_zero(self):
        self.assertAlmostEqual(
            centrifuge_relative_angle_deg(pose(yaw_deg=17.0), pose(yaw_deg=17.0)), 0.0, places=9)

    def test_yaw_is_measured_relative_to_the_task_centrifuge_frame(self):
        base = pose((0.3, -0.2, 0.7), yaw_deg=35.0)
        rotor = pose((0.3, -0.2, 0.7), yaw_deg=35.0 + 90.0)
        self.assertAlmostEqual(centrifuge_relative_angle_deg(base, rotor), 90.0, places=9)

    def test_wrapped_angle_is_reported_in_the_signed_axial_range(self):
        base = pose()
        rotor = pose(yaw_deg=200.0)
        angle = centrifuge_relative_angle_deg(base, rotor)
        self.assertAlmostEqual(abs(angle), 160.0, places=9)
        self.assertLessEqual(abs(angle), 180.0)

    def test_reverse_rotation_is_negative(self):
        self.assertAlmostEqual(centrifuge_relative_angle_deg(pose(), pose(yaw_deg=-45.0)),
                               -45.0, places=9)


if __name__ == '__main__':
    unittest.main()
