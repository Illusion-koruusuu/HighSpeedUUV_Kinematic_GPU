import unittest

import numpy as np

from kinematic_uuv.env import KNOT_MPS
from training.apf import ApfModel, apf_action, sonar_distances


def make_observation():
    speed_max = 50.0 * KNOT_MPS
    return {
        "sonar": np.stack(
            [np.ones((12, 48), np.float32),
             np.zeros((12, 48), np.float32)] * 3,
            axis=0,
        ),
        "target": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "motion": np.array([
            10.0, speed_max, 1.0, speed_max,
            0.0, 0.0, 0.0, 0.0,
        ], dtype=np.float32),
    }


def set_hit(obs, view, elevation_index, azimuth_index, distance_m,
            range_max=300.0):
    distance_channel = 2 * view
    hit_channel = 2 * view + 1
    normalized = (distance_m - 1.0) / (range_max - 1.0)
    obs["sonar"][distance_channel, elevation_index, azimuth_index] = normalized
    obs["sonar"][hit_channel, elevation_index, azimuth_index] = 1.0


class ApfTests(unittest.TestCase):
    def test_sonar_distance_decoding_uses_configured_range(self):
        sonar = np.full((6, 12, 48), 0.5, dtype=np.float32)
        distances, hits = sonar_distances(
            sonar, range_min=1.0, range_max=300.0
        )
        self.assertAlmostEqual(float(distances[0, 0, 0]), 150.5, places=4)
        self.assertFalse(bool(hits[0, 0, 0]))

    def test_front_obstacle_on_right_steers_left(self):
        obs = make_observation()
        baseline = apf_action(obs, range_max=300.0)
        self.assertAlmostEqual(float(baseline[1]), 0.0, places=6)
        # Azimuth +30 deg points to the vehicle's right in NED coordinates.
        set_hit(obs, view=0, elevation_index=6, azimuth_index=36,
                distance_m=40.0)
        action = apf_action(obs, range_max=300.0)
        self.assertLess(float(action[1]), -0.1)

    def test_left_side_obstacle_steers_right(self):
        obs = make_observation()
        # The "left" sonar view looks toward -90 deg; put a close return in it.
        set_hit(obs, view=1, elevation_index=6, azimuth_index=24,
                distance_m=30.0)
        action = apf_action(obs, range_max=300.0)
        self.assertGreater(float(action[1]), 0.1)

    def test_terrain_below_produces_nose_up_command(self):
        obs = make_observation()
        # Negative front elevation sees terrain below the vehicle.
        set_hit(obs, view=0, elevation_index=2, azimuth_index=24,
                distance_m=60.0)
        action = apf_action(obs, range_max=300.0)
        self.assertLess(float(action[2]), -0.1)

    def test_near_obstacle_slows_only_with_correct_range(self):
        obs = make_observation()
        baseline = apf_action(obs, range_max=300.0)
        self.assertGreater(float(baseline[0]), 0.9)
        # 120 m is inside the 150 m warning radius under the Stage-10 300 m
        # sonar range, but would decode as ~160 m with the old 400 m setting.
        set_hit(obs, view=0, elevation_index=6, azimuth_index=24,
                distance_m=120.0)
        action = apf_action(obs, range_max=300.0)
        self.assertLess(float(action[0]), 0.5)
        old_range_action = apf_action(obs, range_max=400.0)
        self.assertGreater(float(old_range_action[0]), 0.9)

    def test_model_wrapper_forwards_range_and_supports_batches(self):
        obs = make_observation()
        batched = {
            key: np.stack([value, value], axis=0)
            for key, value in obs.items()
        }
        model = ApfModel(range_min=1.0, range_max=300.0)
        actions, _ = model.predict(batched, deterministic=True)
        self.assertEqual(actions.shape, (2, 3))
        np.testing.assert_allclose(actions[0], actions[1])
        self.assertEqual(model.range_max, 300.0)


if __name__ == "__main__":
    unittest.main()
