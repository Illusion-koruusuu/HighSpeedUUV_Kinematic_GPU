import argparse
import copy
import contextlib
import io
import tempfile
import unittest

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from kinematic_uuv.env import KinematicUUVEnv
from kinematic_uuv.policy import (
    BoundedActorCriticPolicy,
    LowDimFeaturesExtractor,
)
from kinematic_uuv.ppo import ResidualPPO
from training.train_ppo_curriculum import (
    CURRICULUM_STAGES,
    CurriculumEvalCallback,
    StageCurriculumCallback,
    build_env_kwargs,
    build_policy_kwargs,
)


class _FakeRawEnv:
    def __init__(self):
        self.num_envs = 2
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1
        return {}


class _FakeModel:
    def __init__(self, env):
        self.env = env
        self.num_timesteps = 0
        self.ep_info_buffer = [{"r": 1.0}]
        self.ep_success_buffer = [1.0]

    def get_env(self):
        return self.env


class _FakeLogger:
    def record(self, *args, **kwargs):
        pass


class PlanBCurriculumConfigTests(unittest.TestCase):
    def test_stage_one_starts_with_short_progress_episodes(self):
        stage = CURRICULUM_STAGES[0]
        self.assertEqual(stage["reward_mode"], "progress")
        self.assertEqual(stage["episode_steps"], 600)
        self.assertEqual(stage["reached_bonus"], 20.0)
        self.assertEqual(stage["timeout_penalty"], 20.0)
        self.assertEqual(stage["goal_depth_offset"], 0.0)

    def test_all_stages_use_consistent_reward_and_scaled_horizons(self):
        expected_horizons = [
            600, 600, 1000, 1200, 1400, 1700, 1800, 2000, 2200, 2600,
        ]
        self.assertEqual(
            [stage["episode_steps"] for stage in CURRICULUM_STAGES],
            expected_horizons,
        )
        for stage in CURRICULUM_STAGES:
            self.assertEqual(stage["reward_mode"], "progress")
            self.assertEqual(stage["reached_bonus"], 20.0)
            self.assertEqual(stage["timeout_penalty"], 20.0)
        # Stage 2 onward keeps full 3-D control for later obstacles.
        self.assertTrue(all(
            stage["pitch_control_enabled"]
            for stage in CURRICULUM_STAGES[1:]
        ))

    def test_builders_use_plan_b_stage_one_settings(self):
        args = argparse.Namespace(
            goal_radius=15.0,
            goal_depth_offset=0.0,
            sonar_pool_size=12,
            sonar_history_length=0,
            sonar_history_stride=1,
            episode_steps=1500,
            gamma=0.99,
            log_std_init=-1.0,
        )
        env_kwargs = build_env_kwargs(args)
        self.assertEqual(env_kwargs["reward_mode"], "progress")
        self.assertEqual(env_kwargs["reward_gamma"], 0.99)
        self.assertEqual(env_kwargs["progress_safety_weight"], 0.25)
        self.assertEqual(env_kwargs["progress_safety_distance"], 50.0)
        self.assertEqual(env_kwargs["reached_bonus"], 20.0)
        self.assertEqual(env_kwargs["timeout_penalty"], 20.0)
        self.assertEqual(env_kwargs["goal_depth_offset"], 0.0)
        self.assertEqual(env_kwargs["max_steps"], 600)
        policy_kwargs = build_policy_kwargs(args)
        self.assertFalse(policy_kwargs["detach_value_features"])

    def test_stage_switch_sets_and_restores_overrides(self):
        callback = StageCurriculumCallback(
            episode_steps=1500, goal_depth_offset=0.0
        )
        env = _FakeRawEnv()
        callback.model = _FakeModel(env)
        with contextlib.redirect_stdout(io.StringIO()):
            callback._set_stage(0, reset_env=False)
            self.assertEqual(env.reward_mode, "progress")
            self.assertEqual(env.max_steps, 600)
            self.assertEqual(env.reached_bonus, 20.0)
            self.assertEqual(env.timeout_penalty, 20.0)
            self.assertEqual(env.goal_depth_offset, 0.0)

            callback._set_stage(1, reset_env=True)
            self.assertEqual(env.reward_mode, "progress")
            self.assertEqual(env.max_steps, 600)
            self.assertEqual(env.reached_bonus, 20.0)
            self.assertEqual(env.timeout_penalty, 20.0)
            self.assertEqual(env.goal_depth_offset, 0.0)
            self.assertTrue(env.pitch_control_enabled)
            self.assertEqual(env.reset_count, 1)
            self.assertEqual(callback.model.ep_info_buffer, [])
            self.assertEqual(callback.model.ep_success_buffer, [])
            np.testing.assert_array_equal(
                callback.model._last_episode_starts, [True, True]
            )

    def test_callback_can_start_from_later_stage(self):
        callback = StageCurriculumCallback(start_stage=1)
        self.assertEqual(callback.stage_index, 1)
        self.assertEqual(
            callback.active_stage["name"],
            CURRICULUM_STAGES[1]["name"],
        )
        with self.assertRaises(ValueError):
            StageCurriculumCallback(start_stage=-1)
        with self.assertRaises(ValueError):
            StageCurriculumCallback(start_stage=len(CURRICULUM_STAGES))

    def test_eval_callback_rolls_back_regressed_policy_and_lowers_lr(self):
        vec_env = DummyVecEnv([lambda: KinematicUUVEnv(
            max_steps=4,
            use_dijkstra=False,
            sonar_pool_size=12,
        )])
        model = ResidualPPO(
            BoundedActorCriticPolicy,
            vec_env,
            seed=0,
            device="cpu",
            verbose=0,
            learning_rate=3e-4,
            n_steps=8,
            batch_size=8,
            n_epochs=1,
            policy_kwargs={
                "features_extractor_class": LowDimFeaturesExtractor,
                "features_extractor_kwargs": {"features_dim": 64},
                "log_std_init": -1.0,
                "detach_value_features": False,
            },
        )
        try:
            with tempfile.TemporaryDirectory() as output:
                callback = CurriculumEvalCallback(
                    output, 4, 1, 0, 100, {}, "cpu",
                    StageCurriculumCallback(), 0.8, 8, 0.02,
                    rollback_drop=0.15, max_rollbacks=2,
                    rollback_lr_scale=0.5, min_learning_rate=5e-5,
                )
                callback.model = model
                model._logger = _FakeLogger()
                best_policy = copy.deepcopy(model.policy.state_dict())
                best_optimizer = copy.deepcopy(
                    model.policy.optimizer.state_dict()
                )
                with torch.no_grad():
                    model.policy.action_net.bias.add_(0.1)
                callback.best_policy_state = best_policy
                callback.best_optimizer_state = best_optimizer
                callback.best_stage_checkpoint_success = 0.5
                self.assertFalse(
                    callback._schedule_rollback_if_needed(0.4)
                )
                self.assertTrue(
                    callback._schedule_rollback_if_needed(0.2)
                )
                callback._on_rollout_start()
                for name, value in best_policy.items():
                    self.assertTrue(torch.equal(
                        model.policy.state_dict()[name], value
                    ))
                self.assertAlmostEqual(
                    float(model.learning_rate), 1.5e-4, places=10
                )
                self.assertAlmostEqual(
                    float(
                        model.policy.optimizer.param_groups[0]["lr"]
                    ),
                    1.5e-4,
                    places=10,
                )
        finally:
            vec_env.close()


if __name__ == "__main__":
    unittest.main()
