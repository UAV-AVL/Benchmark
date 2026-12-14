"""Coordinate and projection regressions for the additive ENU pose API."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avl_pose import make_enu_poses


class PoseFrameTests(unittest.TestCase):
    def test_nadir_full_camera_basis(self):
        c2w, _ = make_enu_poses([10, 20, 30], [0, 0, 0])
        np.testing.assert_allclose(c2w[:3, :3], np.diag([1, -1, -1]))
        np.testing.assert_array_equal(c2w[:3, 3], [10, -20, 30])

    def test_cardinal_forward_directions(self):
        for yaw, expected in [(0, [0, 1, 0]), (90, [1, 0, 0]),
                              (180, [0, -1, 0]), (270, [-1, 0, 0])]:
            with self.subTest(yaw=yaw):
                c2w, _ = make_enu_poses([0, 0, 0], [0, 90, yaw])
                np.testing.assert_allclose(c2w[:3, 2], expected, atol=1e-14)

    def test_zero_roll_oblique_ground_center(self):
        for yaw in [0, 35, 90, 170, 270]:
            c2w, _ = make_enu_poses([25, 80, 120], [0, 40, yaw])
            d = c2w[:3, 2]
            hit_enu = c2w[:3, 3] - 120 / d[2] * d
            a = np.deg2rad(yaw)
            offset = 120 * np.tan(np.deg2rad(40))
            expected_esu = [25 + offset * np.sin(a), 80 - offset * np.cos(a), 0]
            np.testing.assert_allclose(hit_enu * [1, -1, 1], expected_esu, atol=1e-12)

    def test_nonzero_roll_axis_and_sign(self):
        # At zero tilt and yaw, positive photogrammetric roll tilts toward west.
        c2w, _ = make_enu_poses([0, 0, 0], [30, 0, 0])
        np.testing.assert_allclose(c2w[:3, 2], [-0.5, 0, -np.sqrt(3) / 2], atol=1e-14)
        c2w, _ = make_enu_poses([0, 0, 0], [-30, 0, 90])
        np.testing.assert_allclose(c2w[:3, 2], [0, -0.5, -np.sqrt(3) / 2], atol=1e-14)

    def test_proper_rotations_and_full_inverse(self):
        rng = np.random.default_rng(22)
        for _ in range(100):
            xyz = rng.uniform(-10000, 10000, 3)
            angles = rng.uniform([-30, -5, -720], [30, 95, 720])
            c2w, w2c = make_enu_poses(xyz, angles)
            R = c2w[:3, :3]
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=2e-14)
            self.assertAlmostEqual(np.linalg.det(R), 1, places=13)
            np.testing.assert_allclose(w2c @ c2w, np.eye(4), atol=1e-10)
            np.testing.assert_allclose(c2w @ w2c, np.eye(4), atol=1e-10)
            np.testing.assert_allclose(w2c @ np.r_[c2w[:3, 3], 1], [0, 0, 0, 1], atol=1e-10)

    def test_camera_world_projection_roundtrip(self):
        c2w, w2c = make_enu_poses([40, 70, 120], [13, 35, 210])
        K = np.array([[700, 0, 320], [0, 720, 240], [0, 0, 1.]])
        pixels = np.array([[100, 120, 1], [320, 240, 1], [540, 360, 1.]])
        rays = np.linalg.solve(K, pixels.T).T
        camera_points = rays * np.array([[30], [50], [80]])
        world = (c2w[:3, :3] @ camera_points.T).T + c2w[:3, 3]
        recovered = (w2c[:3, :3] @ world.T).T + w2c[:3, 3]
        projected = (K @ recovered.T).T
        projected /= projected[:, 2:3]
        np.testing.assert_allclose(projected, pixels, atol=1e-10)

    def test_camera_to_esu_is_not_so3(self):
        c2w, _ = make_enu_poses([0, 0, 10], [9, 40, 123])
        camera_to_esu = np.diag([1, -1, 1]) @ c2w[:3, :3]
        self.assertAlmostEqual(np.linalg.det(camera_to_esu), -1, places=13)

    def test_does_not_modify_inputs(self):
        xyz = np.array([1, 2, 3], dtype=np.float32)
        euler = np.array([4, 5, 6], dtype=np.float32)
        before = (xyz.copy(), euler.copy())
        make_enu_poses(xyz, euler)
        np.testing.assert_array_equal(xyz, before[0])
        np.testing.assert_array_equal(euler, before[1])

    def test_rejects_wrong_shapes(self):
        for xyz, euler in [([1, 2], [1, 2, 3]), ([1, 2, 3], [[1, 2, 3]])]:
            with self.assertRaises(ValueError):
                make_enu_poses(xyz, euler)

    def test_rejects_nonfinite_metadata(self):
        for xyz, euler in [([1, np.nan, 3], [1, 2, 3]), ([1, 2, 3], [1, np.inf, 3])]:
            with self.assertRaises(ValueError):
                make_enu_poses(xyz, euler)


if __name__ == "__main__":
    unittest.main()
