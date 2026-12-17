import unittest

import numpy as np

from kinematic_uuv.env import KNOT_MPS, KinematicUUVEnv
from kinematic_uuv.teacher import teacher_action


def _teacher_action(env, observation):
    return teacher_action(
        env.teacher_observation(),
        path=env.teacher_path_observation(),
        sonar_range_max=env.sonar_range_max,
    )


class KinematicEnvTests(unittest.TestCase):
    def test_reset_observation_and_terrain_scene(self):
        env = KinematicUUVEnv(max_steps=20)
        observation, _ = env.reset(seed=0)
        try:
            self.assertEqual(observation["sonar"].shape, (6, 12, 48))
            self.assertEqual(observation["target"].shape, (4,))
            self.assertEqual(observation["motion"].shape, (8,))
            self.assertNotIn("path", observation)
            self.assertIsNotNone(env.terrain)
            self.assertAlmostEqual(env.uuv_length, 34.69)
            self.assertAlmostEqual(env.uuv_diameter, 2.98)
            self.assertAlmostEqual(env.uuv_radius, 1.49)
            self.assertAlmostEqual(env.uuv_displacement, 209.0)
            self.assertAlmostEqual(
                float(env.goal[2]), float(env.depth_reference)
            )
            self.assertGreater(
                env.terrain.clearance(env.state["position"]), 0.0
            )
            self.assertGreater(env.terrain.clearance(env.goal), 0.0)
        finally:
            env.close()

    def test_goal_distance_and_depth_reference(self):
        env = KinematicUUVEnv(max_steps=20, use_dijkstra=False)
        try:
            for seed in range(50):
                observation, _ = env.reset(seed=seed)
                low, high = env.goal_distance_range
                horizontal_distance = float(np.linalg.norm(
                    env.goal[:2] - env.state["position"][:2]
                ))
                self.assertGreaterEqual(horizontal_distance, low - 1e-6)
                self.assertLessEqual(horizontal_distance, high + 1e-6)
                self.assertAlmostEqual(
                    env.depth_reference,
                    float(env.goal[2]),
                )
                self.assertAlmostEqual(
                    float(env.goal[2]),
                    float(env.depth_reference),
                )
                self.assertFalse(env._outside_bounds(env.goal))
        finally:
            env.close()

    def test_kinematic_limits_are_enforced(self):
        env = KinematicUUVEnv(
            max_steps=200,
            min_turn_radius=30.0,
            max_lat_accel=4.0,
        )
        observation, _ = env.reset(seed=1)
        env.cruise_speed_override = 50.0 * KNOT_MPS
        observation, _ = env.reset(seed=1)
        max_lat_accel = 0.0
        try:
            for _ in range(100):
                observation, _, terminated, truncated, _ = env.step(
                    _teacher_action(env, observation)
                )
                max_lat_accel = max(
                    max_lat_accel,
                    env.state["speed"] * abs(env.state["yaw_rate"]),
                )
                self.assertLessEqual(
                    env.state["speed"], env.speed_max + 1e-9
                )
                self.assertLessEqual(
                    abs(env.state["pitch"]), env.max_pitch + 1e-9
                )
                self.assertLessEqual(
                    max_lat_accel, env.max_lat_accel + 0.05
                )
                if terminated or truncated:
                    break
        finally:
            env.close()

    def test_default_turn_capability_uses_updated_lateral_limit(self):
        env = KinematicUUVEnv(max_steps=20, use_dijkstra=False)
        try:
            env.cruise_speed_override = 50.0 * KNOT_MPS
            env.reset(seed=0)
            env.state["speed"] = 50.0 * KNOT_MPS
            expected = env.max_lat_accel / (50.0 * KNOT_MPS)
            self.assertAlmostEqual(env._yaw_rate_limit(), expected)
            radius = (50.0 * KNOT_MPS) / env._yaw_rate_limit()
            self.assertLess(radius, 90.0)
        finally:
            env.close()

    def test_default_scene_is_static_rugged_seabed(self):
        env = KinematicUUVEnv(max_steps=20)
        observation, _ = env.reset(seed=0)
        before = env.terrain.height_grid.copy()
        try:
            self.assertGreater(
                float(
                    env.terrain.height_grid.max()
                    - env.terrain.height_grid.min()
                ),
                20.0,
            )
            self.assertTrue(np.any(observation["sonar"][1::2] > 0.5))
            env.step(_teacher_action(env, observation))
            np.testing.assert_allclose(env.terrain.height_grid, before)
        finally:
            env.close()

    def test_depth_hold_observation_and_reward(self):
        env = KinematicUUVEnv(
            max_steps=5,
            use_dijkstra=False,
            depth_hold_weight=0.2,
            depth_hold_scale=10.0,
            goal_depth_offset=0.0,
        )
        try:
            observation, _ = env.reset(seed=0)
            # Measure the encoding around the active depth reference; the
            # sampled initial height need not coincide with goal depth.
            env.state["position"][2] = env.depth_reference
            observation = env._observe(clean=True)
            self.assertAlmostEqual(float(observation["motion"][7]), 0.0)
            env.state["position"][2] += 5.0
            observation = env._observe(clean=True)
            self.assertAlmostEqual(float(observation["motion"][7]), 0.5)
            _, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))
            self.assertGreater(info["depth_hold_error_m"], 4.0)
            self.assertGreater(info["depth_hold_penalty"], 0.0)
        finally:
            env.close()

    def test_progress_safety_soft_and_hard_zones(self):
        env = KinematicUUVEnv(
            max_steps=10,
            cruise_speed_range=(30.0 * KNOT_MPS, 30.0 * KNOT_MPS),
            use_dijkstra=False,
            build_teacher_path=False,
            terrain_peak_count_range=(0, 0),
            terrain_base_height_range=(3.0, 3.0),
            terrain_roughness_scale=0.0,
            terrain_follow_height=90.0,
            reward_mode="progress",
            speed_control_enabled=False,
            pitch_control_enabled=False,
            progress_safety_weight=0.35,
            progress_safety_distance=50.0,
            progress_safety_hard_weight=1.5,
            progress_safety_hard_distance=5.0,
            actuator_noise_std=0.0,
            current_speed_max=0.0,
            current_noise_std=0.0,
            sonar_noise_std=0.0,
            sonar_dropout=0.0,
            nav_noise_scale=0.0,
        )
        try:
            env.reset(seed=3)
            env.terrain.height_grid[...] = 87.0
            center_z = 87.0 + env.uuv_radius + 1.5
            env.state["position"] = np.array([0.0, 0.0, center_z])
            env.state["speed"] = 30.0 * KNOT_MPS
            env.goal = np.array([30.0, 0.0, center_z])
            _, reward, terminated, _, info = env.step(
                np.zeros(3, dtype=np.float32)
            )
            self.assertFalse(terminated)
            clearance = float(info["clearance_m"])
            self.assertGreater(clearance, 0.0)
            self.assertLess(clearance, 5.0)
            expected = 0.35 + 1.5 * (5.0 - clearance) / 5.0
            self.assertAlmostEqual(
                info["progress_safety_penalty"], expected, places=6
            )
            self.assertAlmostEqual(
                info["progress_safety_soft_penalty"], 0.35, places=6
            )
            self.assertAlmostEqual(
                info["progress_safety_hard_penalty"],
                1.5 * (5.0 - clearance) / 5.0,
                places=6,
            )
            self.assertLess(reward, 0.0)
        finally:
            env.close()

    def test_euclidean_distance_potential(self):
        env = KinematicUUVEnv(max_steps=20, use_dijkstra=False)
        observation, _ = env.reset(seed=0)
        previous = env.state["position"].copy()
        try:
            observation, _, _, _, info = env.step(
                _teacher_action(env, observation)
            )
            current = env.state["position"].copy()
            expected = (
                env.reward_gamma
                * (-np.linalg.norm(env.goal - current) / 250.0)
                - (-np.linalg.norm(env.goal - previous) / 250.0)
            )
            self.assertAlmostEqual(
                info["distance_shaping"], expected, places=7
            )
            self.assertIsNone(env._cost_field)
        finally:
            env.close()

    def test_dijkstra_potential_reward_uses_private_cost_field(self):
        env = KinematicUUVEnv(
            max_steps=20,
            use_dijkstra=True,
            build_teacher_path=False,
            reward_mode="dijkstra",
            dijkstra_potential_scale=100.0,
        )
        observation, _ = env.reset(seed=0)
        previous = env.state["position"].copy()
        try:
            _, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))
            current = env.state["position"].copy()
            expected = (
                env.reward_gamma
                * (-env._dijkstra_cost(current) / 100.0)
                - (-env._dijkstra_cost(previous) / 100.0)
            )
            self.assertAlmostEqual(
                info["dijkstra_shaping"], expected, places=6
            )
            self.assertEqual(info["reward_mode"], "dijkstra")
            self.assertNotIn("path", observation)
            self.assertIsNone(env._cached_path)
            self.assertIsNotNone(env._cost_field)
        finally:
            env.close()

    def test_sonar_history_supports_temporal_stride(self):
        env = KinematicUUVEnv(
            max_steps=20,
            sonar_history_length=3,
            sonar_history_stride=4,
            use_dijkstra=False,
        )
        try:
            observation, _ = env.reset(seed=0)
            sonar_sequence = [observation["sonar"].copy()]
            observation = None
            for _ in range(9):
                observation, _, terminated, truncated, _ = env.step(
                    np.zeros(3, dtype=np.float32)
                )
                sonar_sequence.append(observation["sonar"].copy())
                if terminated or truncated:
                    break
            np.testing.assert_allclose(
                observation["sonar_history"][-1], sonar_sequence[-1]
            )
            np.testing.assert_allclose(
                observation["sonar_history"][-2], sonar_sequence[-5]
            )
            np.testing.assert_allclose(
                observation["sonar_history"][-3], sonar_sequence[-9]
            )
            self.assertEqual(env._sonar_history.maxlen, 9)
        finally:
            env.close()

    def test_teacher_path_is_private(self):
        env = KinematicUUVEnv(max_steps=20, use_dijkstra=True)
        try:
            observation, _ = env.reset(seed=0)
            self.assertNotIn("path", observation)
            self.assertIsNotNone(env._cost_field)
            self.assertEqual(env.teacher_path_observation().shape, (5,))
        finally:
            env.close()

    def test_terrain_segment_collision(self):
        env = KinematicUUVEnv(max_steps=20, use_dijkstra=False)
        try:
            env.reset(seed=0)
            x = 0.5 * (
                env.terrain.x_axis[0] + env.terrain.x_axis[-1]
            )
            y = 0.5 * (
                env.terrain.y_axis[0] + env.terrain.y_axis[-1]
            )
            surface = float(env.terrain.height(x, y))
            hit, clearance = env.sonar.segment_hits_and_clearance(
                [x, y, surface + 3.0],
                [x, y, surface - 1.0],
                [x, y, surface - 1.0],
            )
            self.assertTrue(hit)
            self.assertLess(clearance, 0.0)
        finally:
            env.close()

    def test_torpedo_body_collision_differs_from_center_point(self):
        env = KinematicUUVEnv(max_steps=20, use_dijkstra=False)
        try:
            env.reset(seed=0)
            env.terrain = type(env.terrain)(
                np.zeros_like(env.terrain.height_grid),
                env.terrain.x_axis,
                env.terrain.y_axis,
            )
            env.state["position"] = np.array([0.0, 0.0, 0.35])
            env.state["yaw"] = 0.0
            env.state["pitch"] = 0.2
            hit, clearance = env._body_swept_clearance(
                env.state["position"].copy(),
                env.state["yaw"],
                env.state["pitch"],
            )
            self.assertTrue(hit)
            self.assertLess(clearance, 0.0)
            self.assertGreater(env.state["position"][2], 0.0)
        finally:
            env.close()

    def test_sonar_dropout_keeps_last_frame_without_history(self):
        env = KinematicUUVEnv(
            max_steps=4,
            use_dijkstra=False,
            sonar_history_length=0,
            sonar_dropout=0.0,
            sonar_pool_size=12,
        )
        try:
            env.reset(seed=0)
            initial = env._sonar_history[-1].copy()
            env.state["position"] = np.array([0.0, 0.0, 40.0])
            env.state["pitch"] = 0.25
            env._observe()
            previous = env._sonar_history[-1].copy()
            self.assertFalse(np.allclose(previous, initial))
            env.sonar_dropout = 1.0
            env.state["position"] = np.array([0.0, 0.0, 100.0])
            env.state["pitch"] = -0.25
            observation = env._observe()
            np.testing.assert_allclose(observation["sonar"], previous)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
