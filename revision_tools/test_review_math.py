"""Protect calibration isolation, common support, and camera-coordinate conventions."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


def subject():
    path = Path(__file__).with_name('review_math.py')
    assert path.is_file(), 'Missing review_math implementation'
    spec = importlib.util.spec_from_file_location('review_math', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReviewMathTests(unittest.TestCase):
    def test_evaluation_depth_cannot_change_calibration_scale(self):
        m = subject()
        prediction = np.ones((10, 2, 2))
        reference = prediction * 3
        reference[[0, 4, 9]] = 2
        result = m.calibrated_metrics(prediction, reference, np.ones_like(prediction, bool),
                                      [0, 4, 9], [1, 2, 3, 5, 6, 7, 8])
        self.assertAlmostEqual(result['global_scale'], 2)
        self.assertAlmostEqual(result['rmse_m'], 1)
        self.assertAlmostEqual(result['absrel_percent'], 100 / 3)
        self.assertEqual(result['calibration_pixels'], 12)
        self.assertEqual(result['evaluation_pixels'], 28)

    def test_support_intersects_every_reference_and_prediction(self):
        m = subject()
        a = np.array([[[1., 2., 0., 4.]]])
        b = np.array([[[1., 0., 3., 4.]]])
        pred = np.array([[[1., 1., 1., np.nan]]])
        np.testing.assert_array_equal(m.common_support([a, b], [pred]),
                                      np.array([[[True, False, False, False]]]))

    def test_world_to_camera_inverse_and_frustum_project_correctly(self):
        m = subject()
        r = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        t = np.array([1., 2., 3.])
        e = np.column_stack([r, t])
        k = np.array([[2., 0., 1.], [0., 2., 1.], [0., 0., 1.]])
        vertices = m.camera_frustum(e, k, (3, 3), 2.)
        np.testing.assert_allclose(vertices[0], -r.T @ t)
        camera = vertices @ r.T + t
        np.testing.assert_allclose(camera[0], 0)
        projected = camera[1:] @ k.T
        np.testing.assert_allclose(projected[:, :2] / projected[:, 2:],
                                  [[0, 0], [2, 0], [2, 2], [0, 2]])
        np.testing.assert_allclose(camera[1:, 2], 2)


if __name__ == '__main__':
    unittest.main()
