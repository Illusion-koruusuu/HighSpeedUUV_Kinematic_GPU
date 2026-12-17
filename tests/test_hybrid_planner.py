import unittest
from types import SimpleNamespace

import numpy as np

from kinematic_uuv.hybrid_planner import PlanResult, smooth_and_validate


class FlatTerrain:
    def height(self, x, y):
        x = np.asarray(x, dtype=float)
        return 60.0 * np.exp(-0.5 * ((x - 500.0) / 45.0) ** 2)


class ConstantClearanceBody:
    def __init__(self, clearance=100.0):
        self.value = clearance
        self.pitches = []

    def clearance(self, esdf, position, yaw, pitch=0.0):
        self.pitches.append(float(pitch))
        return self.value


class HybridPlannerSmoothingTests(unittest.TestCase):
    def _raw_path(self):
        x = np.linspace(0.0, 1000.0, 16)
        y = np.zeros_like(x)
        z = FlatTerrain().height(x, y) + 90.0
        return PlanResult(
            np.column_stack((x, y, z)), np.zeros_like(x),
            np.full_like(x, 100.0), True, 16,
        )

    def test_vertical_profile_is_grade_limited_and_full_body_gets_pitch(self):
        body = ConstantClearanceBody()
        result = smooth_and_validate(
            self._raw_path(), FlatTerrain(), SimpleNamespace(), body,
            follow_height=90.0, clearance_margin=12.0, samples=250,
            max_path_pitch=0.20,
        )
        self.assertTrue(result.success)
        ds = np.hypot(np.diff(result.path[:, 0]), np.diff(result.path[:, 1]))
        grade = np.abs(np.diff(result.path[:, 2])) / np.maximum(ds, 1e-9)
        self.assertLessEqual(float(grade.max()), np.tan(0.20) + 1e-3)
        self.assertGreater(float(result.path[:, 2].max()), 100.0)
        self.assertGreater(max(abs(p) for p in body.pitches), 0.01)


    def test_fixed_altitude_path_stays_in_one_horizontal_plane(self):
        raw = self._raw_path()
        fixed_altitude = 180.0
        result = smooth_and_validate(
            raw, FlatTerrain(), SimpleNamespace(), ConstantClearanceBody(),
            follow_height=90.0, clearance_margin=12.0, samples=120,
            fixed_altitude=fixed_altitude,
        )
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.path[:, 2], fixed_altitude)
        self.assertTrue(np.all(np.abs(result.yaw) <= np.pi))

    def test_clearance_failure_does_not_return_raw_polyline(self):
        raw = self._raw_path()
        result = smooth_and_validate(
            raw, FlatTerrain(), SimpleNamespace(), ConstantClearanceBody(0.0),
            follow_height=90.0, clearance_margin=12.0, samples=100,
        )
        self.assertFalse(result.success)
        self.assertEqual(len(result.path), 0)
        self.assertNotEqual(result.path.shape, raw.path.shape)


if __name__ == "__main__":
    unittest.main()
