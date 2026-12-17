import unittest

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.distributions import DiagGaussianDistribution

from kinematic_uuv.env import KinematicUUVEnv
from kinematic_uuv.policy import BoundedActorCriticPolicy, SonarCNNFeaturesExtractor
from training.train import _policy_action_mse


class PolicyTests(unittest.TestCase):
    def test_bounded_policy_outputs_valid_actions(self):
        env = KinematicUUVEnv(max_steps=4, sonar_pool_size=12)
        try:
            model = PPO(
                BoundedActorCriticPolicy, env, n_steps=8, batch_size=8,
                policy_kwargs={"features_extractor_class": SonarCNNFeaturesExtractor},
            )
            self.assertIsInstance(
                model.policy.action_dist, DiagGaussianDistribution
            )
            observation, _ = env.reset(seed=0)
            action, _ = model.predict(observation, deterministic=False)
            self.assertTrue(np.all(action >= -1.0))
            self.assertTrue(np.all(action <= 1.0))
        finally:
            env.close()

    def test_lstm_and_residual_policy_shapes(self):
        env = KinematicUUVEnv(
            max_steps=4,
            sonar_history_length=3,
            use_dijkstra=False,
            sonar_pool_size=12,
        )
        try:
            model = PPO(
                BoundedActorCriticPolicy, env, n_steps=8, batch_size=8,
                policy_kwargs={
                    "features_extractor_class": SonarCNNFeaturesExtractor,
                    "residual_scale": 0.15,
                    "residual_mlp": True,
                },
            )
            self.assertIsNotNone(
                model.policy.features_extractor.temporal_lstm
            )
            self.assertIsNotNone(model.policy.residual_action_net)
            observation, _ = env.reset(seed=0)
            self.assertNotIn("path", observation)
            action, _ = model.predict(observation, deterministic=True)
            self.assertEqual(action.shape, (3,))
            model.policy.prepare_residual_ppo()
            self.assertFalse(
                model.policy.residual_action_net[-1].weight.requires_grad
            )
            self.assertFalse(model.policy.log_std.requires_grad)
            self.assertFalse(
                model.policy.mlp_extractor.policy_net[0].weight.requires_grad
            )
            self.assertFalse(model.policy.action_net.weight.requires_grad)
            self.assertTrue(
                model.policy.mlp_extractor.value_net[0].weight.requires_grad
            )
            self.assertTrue(model.policy.value_net.weight.requires_grad)
            policy_before = (
                model.policy.mlp_extractor.policy_net[0]
                .weight.detach().clone()
            )
            action_before = model.policy.action_net.weight.detach().clone()
            value_before = model.policy.value_net.weight.detach().clone()
            observation_tensor, _ = model.policy.obs_to_tensor(observation)
            model.policy.optimizer.zero_grad()
            model.policy.predict_values(observation_tensor).mean().backward()
            model.policy.optimizer.step()
            self.assertTrue(torch.equal(
                model.policy.mlp_extractor.policy_net[0].weight, policy_before,
            ))
            self.assertTrue(torch.equal(model.policy.action_net.weight, action_before))
            self.assertFalse(torch.equal(model.policy.value_net.weight, value_before))
            model.policy.enable_residual_updates()
            self.assertTrue(
                model.policy.residual_action_net[-1].weight.requires_grad
            )
            self.assertTrue(model.policy.log_std.requires_grad)
        finally:
            env.close()

    def test_legacy_linear_residual_head_remains_loadable(self):
        env = KinematicUUVEnv(
            max_steps=4,
            sonar_history_length=3,
            use_dijkstra=False,
            sonar_pool_size=12,
        )
        try:
            model = PPO(
                BoundedActorCriticPolicy,
                env,
                n_steps=8,
                batch_size=8,
                policy_kwargs={
                    "features_extractor_class": SonarCNNFeaturesExtractor,
                    "residual_scale": 0.15,
                },
            )
            self.assertFalse(model.policy.residual_mlp)
            self.assertEqual(
                model.policy.residual_action_net.out_features,
                3,
            )
        finally:
            env.close()

    def test_residual_evaluate_actions_reports_bc_anchor(self):
        env = KinematicUUVEnv(
            max_steps=4,
            sonar_history_length=3,
            use_dijkstra=False,
            sonar_pool_size=12,
        )
        try:
            model = PPO(
                BoundedActorCriticPolicy,
                env,
                n_steps=8,
                batch_size=8,
                policy_kwargs={
                    "features_extractor_class": SonarCNNFeaturesExtractor,
                    "residual_scale": 0.15,
                    "residual_mlp": True,
                },
            )
            observation, _ = env.reset(seed=0)
            observation_tensor, _ = model.policy.obs_to_tensor(observation)
            actions = torch.zeros((1, 3), dtype=torch.float32, device=model.device)
            values, log_prob, entropy = model.policy.evaluate_actions(
                observation_tensor,
                actions,
            )
            self.assertEqual(tuple(values.shape), (1, 1))
            self.assertEqual(tuple(log_prob.shape), (1,))
            self.assertIsNotNone(entropy)
            self.assertTrue(torch.isfinite(entropy).all())
            self.assertTrue(torch.isfinite(log_prob).all())
            self.assertAlmostEqual(
                float(model.policy._last_bc_anchor_loss),
                0.0,
                places=7,
            )
        finally:
            env.close()

    def test_policy_action_mse_restores_training_mode(self):
        env = KinematicUUVEnv(
            max_steps=4,
            sonar_history_length=3,
            sonar_pool_size=12,
        )
        try:
            model = PPO(
                BoundedActorCriticPolicy, env, n_steps=8, batch_size=8,
                policy_kwargs={
                    "features_extractor_class": SonarCNNFeaturesExtractor,
                },
            )
            observation, _ = env.reset(seed=0)
            dataset = {
                "observations": {
                    key: np.asarray([value], dtype=np.float32)
                    for key, value in observation.items()
                },
                "actions": np.zeros((1, 3), dtype=np.float32),
            }

            model.policy.set_training_mode(True)
            _policy_action_mse(model, dataset, batch_size=1)
            self.assertTrue(model.policy.training)
            self.assertTrue(model.policy.features_extractor.temporal_lstm.training)

            model.policy.set_training_mode(False)
            _policy_action_mse(model, dataset, batch_size=1)
            self.assertFalse(model.policy.training)
            self.assertFalse(model.policy.features_extractor.temporal_lstm.training)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
