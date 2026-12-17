import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from kinematic_uuv.mpc_teacher import DecoupledMPCTeacher


class MPCTeacherTests(unittest.TestCase):
    def test_actuator_filter_alpha_matches_environment_convention(self):
        env = SimpleNamespace(actuator_tau=0.45)
        self.assertAlmostEqual(DecoupledMPCTeacher._filter_alpha(env, 0.1), 0.1 / 0.45)
        env.actuator_tau = 0.0
        self.assertEqual(DecoupledMPCTeacher._filter_alpha(env, 0.1), 1.0)

    def test_pitch_rate_resets_when_pushes_into_pitch_stop(self):
        filtered, pitch, rate = DecoupledMPCTeacher._pitch_dynamics_step(
            pitch=-0.35, rate=-0.10, filtered_action=-1.0, command=-1.0,
            alpha=1.0, max_rate=0.20, accel_limit=1.2, dt=0.1,
            max_pitch=0.35,
        )
        self.assertEqual(filtered, -1.0)
        self.assertAlmostEqual(pitch, -0.35)
        self.assertEqual(rate, 0.0)

    def test_warm_start_shifts_previous_plan_one_step(self):
        previous = np.arange(4, dtype=float) / 4
        np.testing.assert_allclose(
            DecoupledMPCTeacher._warm_start(previous, 4), [0.25, 0.5, 0.75, 0.75]
        )

    def test_reference_search_stays_near_previous_path_progress(self):
        # The final segment passes close to the first point. A global nearest
        # search jumps back to the beginning; a local search must not.
        path = np.array([[float(i), 0.0, 20.0] for i in range(31)])
        path = np.vstack((path, [[30.0, 1.0, 20.0], [0.0, 1.0, 20.0]]))
        refs, index = DecoupledMPCTeacher._reference(
            path, np.array([0.0, 0.9, 20.0]), 10.0, 0.1, 4, np.zeros(3),
            start_index=20, return_index=True,
        )
        self.assertIsNotNone(refs)
        self.assertGreaterEqual(index, 18)
        self.assertLessEqual(index, 33)

    def test_optimizer_records_status_and_uses_shifted_solution(self):
        controller = DecoupledMPCTeacher(horizon=3)
        controller._warm_lateral = np.array([0.1, 0.2, 0.3])
        observed = {}

        def fake_minimize(cost, x0, **kwargs):
            observed["x0"] = np.array(x0)
            return SimpleNamespace(
                x=np.array([0.4, 0.5, 0.6]), fun=1.0, success=False,
                status=1, message="iteration limit", nit=30,
            )

        with patch("kinematic_uuv.mpc_teacher.minimize", side_effect=fake_minimize):
            action = controller._minimize("lateral", lambda _: 1.0)

        np.testing.assert_allclose(observed["x0"], [0.2, 0.3, 0.3])
        self.assertAlmostEqual(action, 0.4)
        self.assertFalse(controller.last_solver_status["lateral"]["success"])
        np.testing.assert_allclose(controller._warm_lateral, [0.4, 0.5, 0.6])

    def test_optimizer_restarts_when_saturated_seed_beats_flat_warm_start(self):
        controller = DecoupledMPCTeacher(horizon=3)
        calls = []

        def fake_minimize(cost, x0, **kwargs):
            x0 = np.asarray(x0, dtype=float)
            calls.append(x0.copy())
            return SimpleNamespace(
                x=x0.copy(), fun=float(cost(x0)), success=True,
                status=0, message="test", nit=0,
            )

        with patch("kinematic_uuv.mpc_teacher.minimize", side_effect=fake_minimize):
            action = controller._minimize("vertical", lambda u: float(np.sum((u - 1.0) ** 2)))

        self.assertEqual(len(calls), 2)
        np.testing.assert_allclose(calls[1], np.ones(3))
        self.assertAlmostEqual(action, 1.0)
        self.assertEqual(controller.last_solver_status["vertical"]["restarts"], 1)

    def test_optimizer_rejects_nonfinite_solution_and_falls_back(self):
        controller = DecoupledMPCTeacher(horizon=2)
        controller._warm_vertical = np.array([-0.2, -0.1])
        result = SimpleNamespace(
            x=np.array([np.nan, 0.0]), fun=np.nan, success=False,
            status=2, message="bad iterate", nit=1,
        )
        with patch("kinematic_uuv.mpc_teacher.minimize", return_value=result):
            action = controller._minimize("vertical", lambda _: 0.0)
        self.assertAlmostEqual(action, -0.1)
        np.testing.assert_allclose(controller._warm_vertical, [-0.2, -0.1])


if __name__ == "__main__":
    unittest.main()
