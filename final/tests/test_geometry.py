import unittest

import numpy as np

from mot.geometry import in_roi, in_scope, project
from mot.synthetic import default_camera


class GeometryTest(unittest.TestCase):
    def test_forward_point_hits_principal_point(self):
        cam = default_camera()
        p = cam['cam_pos_ego'] + [20.0, 0.0, 0.0]
        uv, z = project(cam['K'], cam['T_cam_ego'], p[None])
        np.testing.assert_allclose(uv[0], cam['K'][:2, 2], atol=1e-9)
        self.assertAlmostEqual(z[0], 20.0)

    def test_left_is_image_left_and_up_is_image_up(self):
        cam = default_camera()
        base = cam['cam_pos_ego'] + [20.0, 0.0, 0.0]
        uv, _ = project(cam['K'], cam['T_cam_ego'], np.stack([base + [0, 2, 0], base + [0, 0, 2]]))
        self.assertLess(uv[0, 0], cam['K'][0, 2])   # +y (left) -> smaller u
        self.assertLess(uv[1, 1], cam['K'][1, 2])   # +z (up)   -> smaller v

    def test_roi_and_fov(self):
        cam = default_camera()
        pts = np.array([[20, 0, 0], [85, 0, 0], [20, 40, 0], [-3, 0, 0], [20, 0, 9], [3, 6, 0]], float)
        np.testing.assert_array_equal(in_roi(pts), [True, False, False, False, False, True])
        np.testing.assert_array_equal(in_scope(cam['K'], cam['T_cam_ego'], pts),
                                      [True, False, False, False, False, False])


if __name__ == '__main__':
    unittest.main()
