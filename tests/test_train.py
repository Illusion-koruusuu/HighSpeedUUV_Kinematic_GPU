import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from stable_baselines3 import PPO

from kinematic_uuv.env import KinematicUUVEnv
from kinematic_uuv.policy import BoundedActorCriticPolicy, SonarCNNFeaturesExtractor
from kinematic_uuv.ppo import ResidualPPO
from training.train import (
    BestEvalCallback,
    _configure_resumed_ppo,
    _copy_compatible_policy_state,
    _dataset_sample_weights,
    _merge_datasets,
    _selection_key,
)


class TrainDataTests(unittest.TestCase):
    def test_collision_comparison_controls_checkpoint_and_early_stop(self):
        baseline = dict.fromkeys((
            "out_of_bounds_rate", "mean_final_distance_m", "mean_depth_error_m",
            "max_depth_error_m", "mean_final_depth_error_m", "min_clearance_m",
        ), 0.0)
        baseline.update(success_rate=0.7, collision_rate=0.15)
        # Early stopping follows the component-wise selection metrics:
        # success/collision/depth/final-distance improvements all reset the
        # patience counter. Only an all-worse evaluation counts as a miss.
        cases = [
            (0.8, 0.2, 0, 0, True),
            (0.7, 0.1, 1, 0, True),
            (0.6, 0.05, 1, 0, True),
            (0.5, 0.2, 1, 1, True),
            (0.5, 0.2, 1, 2, False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            info = Path(tmp) / "best_eval.json"
            info.write_text(json.dumps(baseline))
            callback = BestEvalCallback(
                None, 1, 20, [1.0], Path(tmp) / "best.zip", info, 0,
                early_stop_patience=2, collision_baseline=baseline,
            )
            callback.model = Mock()
            for step, (success, collisions, saves, misses, keep_going) in enumerate(cases, 1):
                result = dict(baseline, success_rate=success, collision_rate=collisions)
                callback.num_timesteps = step
                with patch("training.train._evaluate", return_value=result):
                    self.assertEqual(callback._on_step(), keep_going)
                self.assertEqual(callback.model.save.call_count, saves)
                self.assertEqual(callback.evaluations_without_improvement, misses)
            self.assertEqual(json.loads(info.read_text())["timestep"], 2)

    def test_legacy_bc_backbone_transfers_to_mlp_residual_policy(self):
        env = KinematicUUVEnv(
            max_steps=4,
            sonar_history_length=3,
            use_dijkstra=False,
        )
        try:
            legacy = PPO(
                BoundedActorCriticPolicy,
                env,
                n_steps=8,
                batch_size=8,
                policy_kwargs={
                    "features_extractor_class": SonarCNNFeaturesExtractor,
                    "residual_scale": 0.30,
                },
            )
            residual = ResidualPPO(
                BoundedActorCriticPolicy,
                env,
                n_steps=8,
                batch_size=8,
                bc_anchor_weight=0.075,
                policy_kwargs={
                    "features_extractor_class": SonarCNNFeaturesExtractor,
                    "residual_scale": 0.30,
                    "residual_mlp": True,
                },
            )
            with torch.no_grad():
                legacy.policy.action_net.bias.fill_(0.125)
            copied, skipped = _copy_compatible_policy_state(
                legacy,
                residual,
            )
            self.assertGreater(len(copied), 0)
            self.assertEqual(len(skipped), 4)
            self.assertTrue(all(
                name.startswith("residual_action_net.")
                for name in skipped
            ))
            self.assertTrue(torch.equal(
                legacy.policy.action_net.bias,
                residual.policy.action_net.bias,
            ))
            self.assertTrue(torch.count_nonzero(
                residual.policy.residual_action_net[-1].weight
            ) == 0)
            self.assertTrue(torch.count_nonzero(
                residual.policy.residual_action_net[-1].bias
            ) == 0)
        finally:
            env.close()

    def test_near_goal_samples_receive_extra_weight(self):
        dataset = {
            "actions": np.zeros((3, 3), dtype=np.float32),
            "observations": {
                "target": np.array([
                    [0.0, 0.0, 0.0, 0.05],
                    [0.0, 0.0, 0.0, 0.20],
                    [0.0, 0.0, 0.0, 0.50],
                ], dtype=np.float32),
            },
        }
        weights = _dataset_sample_weights(
            dataset,
            near_goal_distance=100.0,
            near_goal_weight=2.5,
        )
        np.testing.assert_allclose(weights, [2.5, 1.0, 1.0])

    def test_resumed_ppo_uses_new_rollout_budget(self):
        env = KinematicUUVEnv(max_steps=4, use_dijkstra=False)
        try:
            model = PPO(
                BoundedActorCriticPolicy,
                env,
                n_steps=8,
                batch_size=8,
                policy_kwargs={
                    "features_extractor_class": SonarCNNFeaturesExtractor
                },
            )
            args = SimpleNamespace(
                n_steps=16,
                batch_size=16,
                n_epochs=4,
                gamma=0.995,
                gae_lambda=0.98,
                ent_coef=0.001,
                target_kl=0.02,
                learning_rate=1e-4,
            )
            _configure_resumed_ppo(model, args)
            self.assertEqual(model.n_steps, 16)
            self.assertEqual(model.batch_size, 16)
            self.assertEqual(model.rollout_buffer.buffer_size, 16)
            self.assertEqual(model.gamma, 0.995)
            self.assertEqual(model.ent_coef, 0.001)
            self.assertEqual(model.target_kl, 0.02)
        finally:
            env.close()

    def test_checkpoint_ranking_prefers_safety_and_depth_hold(self):
        baseline = {
            "success_rate": 0.60,
            "collision_rate": 0.10,
            "mean_depth_error_m": 4.0,
            "mean_final_depth_error_m": 3.0,
            "mean_final_distance_m": 20.0,
        }
        safer = {**baseline, "collision_rate": 0.05}
        steadier = {**baseline, "mean_depth_error_m": 2.0}
        recovered = {**baseline, "mean_final_depth_error_m": 1.0}
        closer = {**baseline, "mean_final_distance_m": 10.0}
        self.assertGreater(_selection_key(safer), _selection_key(baseline))
        self.assertGreater(_selection_key(steadier), _selection_key(baseline))
        self.assertGreater(_selection_key(recovered), _selection_key(baseline))
        self.assertGreater(_selection_key(recovered), _selection_key(closer))

    def test_merged_dataset_indexes_without_copying_arrays(self):
        first = {
            "observations": {
                "value": np.arange(6, dtype=np.float32).reshape(2, 3),
                "target": np.array([
                    [0, 0, 0, 0.1],
                    [0, 0, 0, 0.2],
                ], dtype=np.float32),
            },
            "actions": np.zeros((2, 3), dtype=np.float32),
            "steps": 2,
        }
        second = {
            "observations": {
                "value": np.arange(9, dtype=np.float32).reshape(3, 3),
                "target": np.array([
                    [0, 0, 0, 0.3],
                    [0, 0, 0, 0.4],
                    [0, 0, 0, 0.5],
                ], dtype=np.float32),
            },
            "actions": np.ones((3, 3), dtype=np.float32),
            "steps": 3,
        }
        merged = _merge_datasets(first, second)
        self.assertEqual(merged["steps"], 5)
        np.testing.assert_array_equal(
            merged["observations"]["value"][np.array([0, 2, 4])],
            np.array([[0, 1, 2], [0, 1, 2], [6, 7, 8]], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            merged["actions"][2:],
            np.ones((3, 3), dtype=np.float32),
        )
        np.testing.assert_array_equal(
            merged["observations"]["target"][:, 3],
            np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            merged["observations"]["target"][1:4, 3],
            np.array([0.2, 0.3, 0.4], dtype=np.float32),
        )


if __name__ == "__main__":
    unittest.main()
