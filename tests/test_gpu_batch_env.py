import unittest

import numpy as np
import torch

from kinematic_uuv.dijkstra import interpolate_cost
from kinematic_uuv.env import KNOT_MPS, KinematicUUVEnv
from kinematic_uuv.gpu_batch_env import GpuTerrainVectorEnv


class GpuBatchEnvironmentTests(unittest.TestCase):
    def test_deadline_bootstrap_matches_single_and_batched_environments(self):
        speed_range = (50 * KNOT_MPS, 50 * KNOT_MPS)
        actions = np.zeros((2, 3), dtype=np.float32)
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            for hard in (False, True):
                with self.subTest(device=device, hard=hard):
                    kwargs = dict(
                        use_dijkstra=False,
                        terminal_timeout=hard,
                        current_speed_max=0.0,
                        current_noise_std=0.0,
                        actuator_noise_std=0.0,
                        nav_noise_scale=0.0,
                        sonar_noise_std=0.0,
                        sonar_dropout=0.0,
                    )
                    batch = GpuTerrainVectorEnv(2, 1, speed_range, device, env_kwargs=kwargs)
                    self.addCleanup(batch.close)
                    single = KinematicUUVEnv(max_steps=1, cruise_speed_range=speed_range, **kwargs)
                    self.addCleanup(single.close)
                    single.cruise_speed_override = speed_range[0]
                    batch.seed(20)
                    batch.reset()
                    # One slot reaches the goal on the exact deadline, the other expires.
                    batch.goals[1] = batch.states[1, :3]
                    _, rewards, dones, infos = batch.step(actions)
                    for i in range(2):
                        single.reset(seed=20 + i)
                        single.terrain = batch.terrain_objects[i]
                        single.state["position"] = (
                            batch.states[i, :3].numpy().copy()
                        )
                        single.goal = batch.goals[i].numpy().copy()
                        single.cruise_speed = float(batch.cruise_speed)
                        if i == 1:
                            single.goal = single.state["position"].copy()
                        _, reward, terminated, truncated, info = single.step(actions[i])
                        self.assertTrue(dones[i])
                        self.assertEqual(info["reached"], i == 1)
                        self.assertEqual(info["timeout"], i == 0)
                        self.assertEqual(terminated, i == 1 or hard)
                        self.assertEqual(truncated, not hard)
                        self.assertEqual(infos[i]["timeout"], info["timeout"])
                        self.assertEqual(infos[i]["TimeLimit.truncated"], truncated and not terminated)
                        self.assertIn("terminal_observation", infos[i])
                        # Batched rewards are float32 while the scalar env
                        # accumulates in float64; allow that rounding gap.
                        self.assertAlmostEqual(
                            rewards[i], reward, delta=2e-3
                        )
                        self.assertEqual(infos[i]["episode"]["l"], 1)
                    self.assertTrue(np.all(batch.episode_lengths == 0))

    def test_dijkstra_interpolation_matches_cpu_cost_field(self):
        common = dict(
            max_steps=5,
            use_dijkstra=True,
            build_teacher_path=False,
            reward_mode="dijkstra",
            dijkstra_potential_scale=100.0,
            terrain_peak_count_range=(2, 4),
            sonar_history_length=0,
        )
        batch = GpuTerrainVectorEnv(
            num_envs=1,
            episode_steps=5,
            cruise_speed_range=(50.0 * KNOT_MPS, 50.0 * KNOT_MPS),
            tensor_device="cpu",
            seed=321,
            env_kwargs=common,
        )
        try:
            position = batch.states[:, :3]
            gpu_cost = batch._interpolate_cost(position)[0].item()
            cpu_cost = interpolate_cost(
                batch.cost_fields[0].numpy(),
                batch.cost_origin,
                batch.dijkstra_resolution,
                position[0].numpy(),
            )
            self.assertAlmostEqual(gpu_cost, cpu_cost, places=4)
        finally:
            batch.close()

    def test_dijkstra_reward_cost_at_blocked_cells_and_boundaries(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            with self.subTest(device=device):
                batch = GpuTerrainVectorEnv(
                    2, 5, (50 * KNOT_MPS, 50 * KNOT_MPS), tensor_device=device,
                    env_kwargs=dict(use_dijkstra=True, build_teacher_path=False),
                )
                self.addCleanup(batch.close)
                single = KinematicUUVEnv(dijkstra_resolution=batch.dijkstra_resolution)
                self.addCleanup(single.close)
                single._cost_origin = batch.cost_origin
                # Leave the second field entirely unreachable. The first has a
                # zero-cost goal, one finite corner and a distinct upper face.
                fields = np.full((2, *batch.cost_shape), np.inf, dtype=np.float32)
                fields[0, 1, 1, 1] = 0
                fields[0, 2, 2, 2] = 17
                fields[0, -2:, 2, 2] = (31, 40)
                batch.cost_fields.copy_(torch.as_tensor(fields))
                nx = batch.cost_shape[0]
                grid_points = [
                    (0, 0, 0), (3.5, 3.5, 3.5), (1, 1, 1),
                    (1.5, 1.5, 1.5), (nx - 1, 2, 2), (nx + 1, -2, 2),
                ]
                for point in grid_points:
                    with self.subTest(point=point):
                        position = batch.cost_origin + np.array(point) * batch.dijkstra_resolution
                        expected = []
                        for field in fields:
                            single._cost_field = field
                            expected.append(single._dijkstra_cost(position))
                        positions = torch.tensor(position, dtype=torch.float32, device=device).repeat(2, 1)
                        actual = batch._interpolate_cost(positions).cpu().numpy()
                        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_cpu_tensor_batch_matches_single_environment(self):
        common = dict(
            max_steps=5,
            use_dijkstra=False,
            build_teacher_path=False,
            reward_mode="euclidean",
            sonar_history_length=3,
            sonar_history_stride=1,
            max_lat_accel=8.0,
            min_turn_radius=20.0,
            uuv_length=2.0,
            uuv_diameter=0.32,
            sonar_noise_std=0.0,
            sonar_dropout=0.0,
            nav_noise_scale=0.0,
            current_speed_max=0.0,
            current_noise_std=0.0,
            actuator_noise_std=0.0,
        )
        single = KinematicUUVEnv(**common)
        batch = GpuTerrainVectorEnv(
            num_envs=2,
            episode_steps=5,
            cruise_speed_range=(50.0 * KNOT_MPS, 50.0 * KNOT_MPS),
            tensor_device="cpu",
            seed=123,
            env_kwargs=common,
        )
        try:
            batch_observation = batch.reset()
            single.terrain = batch.terrain_objects[0]
            single.goal = batch.goals[0].numpy().copy()
            single.depth_reference = float(batch.depth_references[0])
            single.cruise_speed = float(batch.cruise_speed)
            single.state = {
                "position": batch.states[0, :3].numpy().copy(),
                "yaw": float(batch.states[0, 5]),
                "pitch": float(batch.states[0, 6]),
                "speed": float(batch.states[0, 3]),
                "yaw_rate": float(batch.states[0, 4]),
                "pitch_rate": float(batch.states[0, 7]),
            }
            single.steps = 0
            single._sonar_history.clear()
            single.sonar.set_scene(single.terrain)
            single_observation = single._observe()
            np.testing.assert_allclose(
                batch_observation["sonar"][0],
                single_observation["sonar"],
                rtol=1e-5,
                atol=1e-5,
            )
            np.testing.assert_allclose(
                batch_observation["target"][0],
                single_observation["target"],
                rtol=1e-5,
                atol=1e-5,
            )
            single.step(np.zeros(3, dtype=np.float32))
            batch.step_async(np.zeros((2, 3), dtype=np.float32))
            observation, rewards, dones, _ = batch.step_wait()
            self.assertEqual(observation["sonar"].shape, (2, 6, 12, 48))
            self.assertEqual(observation["sonar_history"].shape, (2, 3, 6, 12, 48))
            self.assertEqual(rewards.shape, (2,))
            self.assertEqual(dones.shape, (2,))
            self.assertTrue(
                np.allclose(
                    batch.states[0, :3].numpy(),
                    single.state["position"],
                    rtol=1e-5,
                    atol=1e-5,
                )
            )
        finally:
            single.close()
            batch.close()

    def test_progress_reward_is_bounded_and_ignores_fixed_speed_penalties(self):
        speed = 30.0 * KNOT_MPS
        common = dict(
            terrain_stage=0,
            terrain_base_height_range=(3.0, 3.0),
            terrain_roughness_scale=0.0,
            terrain_follow_height=90.0,
            goal_depth_offset=0.0,
            goal_radius=15.0,
            speed_max=50.0 * KNOT_MPS,
            use_dijkstra=False,
            build_teacher_path=False,
            reward_mode="progress",
            reached_bonus=20.0,
            timeout_penalty=20.0,
            pitch_control_enabled=False,
            actuator_noise_std=0.0,
            sonar_history_length=0,
            nav_noise_scale=0.0,
            current_speed_max=0.0,
        )

        def make_env(speed_control, terminal_brake_weight):
            kwargs = dict(
                common,
                speed_control_enabled=speed_control,
                terminal_brake_weight=terminal_brake_weight,
            )
            env = GpuTerrainVectorEnv(
                1,
                10,
                (speed, speed),
                tensor_device="cpu",
                seed=7,
                env_kwargs=kwargs,
            )
            self.addCleanup(env.close)
            env.seed(7)
            env.reset()
            z = float(env.states[0, 2])
            env.states[0, :3] = torch.tensor([0.0, 0.0, z])
            env.states[0, 3] = speed
            env.states[0, 4:] = 0.0
            env.filtered_actions.zero_()
            env.episode_lengths[:] = 0
            env.goals[0] = torch.tensor([30.0, 0.0, z])
            return env

        progress = make_env(False, 1.0)
        _, rewards, dones, infos = progress.step(
            np.zeros((1, 3), dtype=np.float32)
        )
        self.assertFalse(dones[0])
        self.assertFalse(infos[0]["timeout"])
        # One straight step of v*dt toward the goal is exactly +1.
        self.assertAlmostEqual(float(rewards[0]), 1.0, places=5)

        # In Euclidean mode, fixed-speed stages cannot brake, so terminal
        # braking weights must not alter their reward.
        fixed_without_brake = make_env(False, 0.0)
        fixed_with_brake = make_env(False, 1.0)
        for env in (fixed_without_brake, fixed_with_brake):
            env.reward_mode = "euclidean"
        _, r0, _, _ = fixed_without_brake.step(
            np.zeros((1, 3), dtype=np.float32)
        )
        _, r1, _, _ = fixed_with_brake.step(
            np.zeros((1, 3), dtype=np.float32)
        )
        self.assertAlmostEqual(float(r0[0]), float(r1[0]), places=6)

        # When speed control is enabled, the same braking penalty applies.
        speed_without_brake = make_env(True, 0.0)
        speed_with_brake = make_env(True, 1.0)
        for env in (speed_without_brake, speed_with_brake):
            env.reward_mode = "euclidean"
        _, s0, _, _ = speed_without_brake.step(
            np.zeros((1, 3), dtype=np.float32)
        )
        _, s1, _, _ = speed_with_brake.step(
            np.zeros((1, 3), dtype=np.float32)
        )
        self.assertAlmostEqual(float(s0[0] - s1[0]), 0.02, places=5)

    def test_progress_reward_matches_single_environment(self):
        speed = 30.0 * KNOT_MPS
        common = dict(
            terrain_stage=0,
            terrain_base_height_range=(3.0, 3.0),
            terrain_roughness_scale=0.0,
            terrain_follow_height=90.0,
            goal_depth_offset=0.0,
            goal_radius=15.0,
            speed_max=50.0 * KNOT_MPS,
            use_dijkstra=False,
            build_teacher_path=False,
            reward_mode="progress",
            reached_bonus=20.0,
            timeout_penalty=20.0,
            speed_control_enabled=False,
            pitch_control_enabled=False,
            actuator_noise_std=0.0,
            sonar_history_length=0,
            nav_noise_scale=0.0,
            current_speed_max=0.0,
        )
        single = KinematicUUVEnv(
            max_steps=10,
            cruise_speed_range=(speed, speed),
            **common,
        )
        self.addCleanup(single.close)
        batch = GpuTerrainVectorEnv(
            1,
            10,
            (speed, speed),
            tensor_device="cpu",
            seed=17,
            env_kwargs=common,
        )
        self.addCleanup(batch.close)
        batch.seed(17)
        batch.reset()
        z = float(batch.states[0, 2])
        batch.states[0, :3] = torch.tensor([0.0, 0.0, z])
        batch.goals[0] = torch.tensor([30.0, 0.0, z])
        single.reset(seed=17)
        single.terrain = batch.terrain_objects[0]
        single.goal = batch.goals[0].numpy().copy()
        single.depth_reference = float(batch.depth_references[0])
        single.cruise_speed = float(batch.cruise_speed)
        single.state = {
            "position": batch.states[0, :3].numpy().copy(),
            "yaw": float(batch.states[0, 5]),
            "pitch": float(batch.states[0, 6]),
            "speed": float(batch.states[0, 3]),
            "yaw_rate": float(batch.states[0, 4]),
            "pitch_rate": float(batch.states[0, 7]),
        }
        single.steps = 0
        single.filtered_action = np.zeros(3, dtype=float)
        single._sonar_history.clear()
        single.sonar.set_scene(single.terrain)
        _, single_reward, _, _, _ = single.step(
            np.zeros(3, dtype=np.float32)
        )
        _, rewards, _, _ = batch.step(np.zeros((1, 3), dtype=np.float32))
        self.assertAlmostEqual(
            float(rewards[0]), float(single_reward), places=5
        )

    def test_sonar_dropout_holds_previous_frame_without_temporal_history(self):
        speed = 30.0 * KNOT_MPS
        common = dict(
            use_dijkstra=False,
            build_teacher_path=False,
            terrain_stage=0,
            terrain_base_height_range=(3.0, 3.0),
            terrain_roughness_scale=0.0,
            terrain_follow_height=90.0,
            goal_depth_offset=0.0,
            goal_distance_range=(200.0, 400.0),
            speed_control_enabled=False,
            pitch_control_enabled=False,
            sonar_history_length=0,
            sonar_dropout=0.0,
            sonar_noise_std=0.0,
            nav_noise_scale=0.0,
            current_speed_max=0.0,
            actuator_noise_std=0.0,
        )
        env = GpuTerrainVectorEnv(
            1,
            10,
            (speed, speed),
            tensor_device="cpu",
            seed=5,
            env_kwargs=common,
        )
        self.addCleanup(env.close)
        obs0 = env.reset()
        # Move the seabed to force a different sonar return, then take one
        # ordinary step so the previous-frame buffer should update.
        env.height_values.fill_(30.0)
        obs1, _, _, _ = env.step(np.zeros((1, 3), dtype=np.float32))
        self.assertFalse(np.allclose(
            obs1["sonar"], obs0["sonar"]
        ))
        # With dropout=100% the next observation must reuse the frame from
        # the immediately preceding step, not the episode-reset frame.
        env.height_values.fill_(60.0)
        env.sonar_dropout = 1.0
        obs2, _, _, _ = env.step(np.zeros((1, 3), dtype=np.float32))
        np.testing.assert_allclose(obs2["sonar"], obs1["sonar"])

    def test_progress_reward_penalizes_low_clearance(self):
        speed = 30.0 * KNOT_MPS
        common = dict(
            use_dijkstra=False,
            build_teacher_path=False,
            terrain_stage=0,
            terrain_base_height_range=(3.0, 3.0),
            terrain_roughness_scale=0.0,
            terrain_follow_height=90.0,
            goal_depth_offset=0.0,
            goal_radius=15.0,
            speed_max=50.0 * KNOT_MPS,
            reward_mode="progress",
            progress_safety_distance=50.0,
            progress_safety_hard_distance=5.0,
            reached_bonus=20.0,
            timeout_penalty=20.0,
            speed_control_enabled=False,
            pitch_control_enabled=False,
            actuator_noise_std=0.0,
            sonar_noise_std=0.0,
            nav_noise_scale=0.0,
            current_speed_max=0.0,
            sonar_history_length=0,
        )

        def run_step(weight, target_clearance, hard_weight=0.0):
            env = GpuTerrainVectorEnv(
                1, 10, (speed, speed), tensor_device="cpu",
                seed=11, env_kwargs=dict(
                    common,
                    progress_safety_weight=weight,
                    progress_safety_hard_weight=hard_weight,
                ),
            )
            self.addCleanup(env.close)
            env.seed(11)
            env.reset()
            z = float(env.states[0, 2])
            env.states[0, :3] = torch.tensor([0.0, 0.0, z])
            env.goals[0] = torch.tensor([30.0, 0.0, z])
            env.height_values.fill_(
                z - float(env.uuv_radius) - target_clearance
            )
            env.episode_lengths[:] = 0
            _, rewards, dones, infos = env.step(
                np.zeros((1, 3), dtype=np.float32)
            )
            self.assertFalse(dones[0])
            return (
                float(rewards[0]),
                float(infos[0]["clearance_m"]),
                float(infos[0]["progress_safety_penalty"]),
            )

        reward_clean, _, _ = run_step(0.0, 33.0)
        reward_safe, clearance, soft_penalty = run_step(
            0.5, 33.0, hard_weight=1.5
        )
        soft_fraction = np.clip((50.0 - clearance) / 45.0, 0.0, 1.0)
        hard_fraction = np.clip((5.0 - clearance) / 5.0, 0.0, 1.0)
        self.assertGreater(soft_fraction, 0.1)
        self.assertEqual(hard_fraction, 0.0)
        self.assertAlmostEqual(
            reward_clean - reward_safe,
            0.5 * float(soft_fraction) ** 3,
            places=5,
        )
        self.assertAlmostEqual(
            soft_penalty,
            0.5 * float(soft_fraction) ** 3,
            places=5,
        )

        # Inside the 5 m floor, the hard barrier must outweigh a full step
        # of straight-line progress (+1.0 at cruise speed).
        reward_open, clearance_hard, hard_penalty = run_step(
            0.35, 1.5, hard_weight=1.5
        )
        reward_unsafe, _, _ = run_step(0.0, 1.5)
        self.assertGreater(clearance_hard, 0.0)
        self.assertLess(clearance_hard, 5.0)
        expected_hard = (
            0.35 + 1.5 * (5.0 - clearance_hard) / 5.0
        )
        self.assertAlmostEqual(hard_penalty, expected_hard, places=5)
        self.assertGreater(expected_hard, 1.0)
        self.assertGreater(reward_unsafe - reward_open, 1.0)


if __name__ == "__main__":
    unittest.main()
