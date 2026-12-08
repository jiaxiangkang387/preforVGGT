"""Checks for dangerous pose/association mistakes before real handoff validation."""
import unittest
import numpy as np
import verify_trajectory_inputs as audit


class TrajectoryInputTests(unittest.TestCase):
    def test_world_to_camera_inverse_with_rotation(self):
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        center = np.array([2., 3., 4.])
        ext = np.column_stack((rotation, -rotation @ center))[None]
        actual, checks = audit.check_extrinsics(ext)
        np.testing.assert_allclose(actual[0], center)
        self.assertLess(checks['max_orthogonality_error'], 1e-10)

    def test_reflection_is_rejected(self):
        ext = np.column_stack((np.diag([-1., 1., 1.]), np.zeros(3)))[None]
        with self.assertRaises(ValueError):
            audit.check_extrinsics(ext)

    def test_nonorthogonal_rotation_is_rejected(self):
        ext = np.column_stack((np.diag([1.01, 1., 1.]), np.zeros(3)))[None]
        with self.assertRaises(ValueError):
            audit.check_extrinsics(ext)

    def test_greedy_nearest_is_unique_and_threshold_bounded(self):
        pairs = audit.associate_times(np.array([0.004, 0.009, 0.11]), np.array([0., 0.01]), .02)
        self.assertEqual([(x[0], x[1]) for x in pairs], [(0, 0), (1, 1)])
        self.assertTrue(all(x[2] <= .02 for x in pairs))

    def test_duplicate_time_is_rejected(self):
        with self.assertRaises(ValueError):
            audit.associate_times(np.array([1., 1.]), np.array([1.]), .02)

    def test_string_id_trailing_zero_and_timestamp_order(self):
        ids = np.array(['1305031459.091650', '1305031460.091717'])
        stamps = ids.astype(np.float64)
        rows = [{'frame_id': x, 'rgb_timestamp': x} for x in ids]
        audit.check_manifest(ids, stamps, rows)
        broken = [dict(x) for x in rows]
        broken[0]['frame_id'] = '1305031459.09165'
        with self.assertRaises(ValueError):
            audit.check_manifest(ids, stamps, broken)
        with self.assertRaises(ValueError):
            audit.check_manifest(ids, stamps, rows[::-1])


if __name__ == '__main__':
    unittest.main()
