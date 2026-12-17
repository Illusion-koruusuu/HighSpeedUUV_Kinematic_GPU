"""CNN feature extractor and bounded Gaussian PPO policy."""
import copy

import torch
from torch import nn
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class SonarCNNFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        history_space = observation_space.spaces.get("sonar_history")
        sonar_shape = (
            history_space.shape[1:]
            if history_space is not None
            else observation_space.spaces["sonar"].shape
        )
        self.sonar_cnn = nn.Sequential(
            nn.Conv2d(sonar_shape[0], 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            sonar_features = self.sonar_cnn(
                torch.zeros(1, *sonar_shape)
            ).shape[1]
        self.temporal_lstm = None
        if history_space is not None:
            self.temporal_lstm = nn.LSTM(
                input_size=sonar_features,
                hidden_size=128,
                batch_first=True,
            )
            sonar_features = 128
        self.state_keys = ("target", "motion", "sonar_gap")
        state_dim = sum(observation_space.spaces[key].shape[0]
                        for key in self.state_keys)
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(sonar_features + 128, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        if self.temporal_lstm is None:
            sonar_features = self.sonar_cnn(observations["sonar"])
        else:
            history = observations["sonar_history"]
            batch_size, history_length = history.shape[:2]
            frames = history.reshape(
                batch_size * history_length, *history.shape[2:]
            )
            frame_features = self.sonar_cnn(frames).reshape(
                batch_size, history_length, -1
            )
            _, (hidden_state, _) = self.temporal_lstm(frame_features)
            sonar_features = hidden_state[-1]
        state = torch.cat(tuple(observations[key] for key in self.state_keys), dim=1)
        return self.fusion(torch.cat(
            (sonar_features, self.state_mlp(state)), dim=1
        ))


class LowDimFeaturesExtractor(BaseFeaturesExtractor):
    """Pooled-sonar MLP; no CNN, no LSTM.

    The sonar image is min-pooled to a small grid (default 12x12) and
    concatenated with target/motion/sonar_gap.  The static seabed makes
    temporal memory unnecessary for the Plan-B PPO curriculum.
    """

    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        sonar_space = observation_space.spaces["sonar_pooled"]
        sonar_dim = int(sonar_space.shape[0] * sonar_space.shape[1])
        self.sonar_key = "sonar_pooled"
        self.state_keys = ("target", "motion", "sonar_gap")
        state_dim = sum(
            observation_space.spaces[key].shape[0]
            for key in self.state_keys
        )
        self.sonar_mlp = nn.Sequential(
            nn.Linear(sonar_dim, 256),
            nn.ReLU(),
        )
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 128, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        sonar = observations[self.sonar_key].flatten(start_dim=1)
        target = observations["target"].clone()
        motion = observations["motion"].clone()
        # Keep heterogeneous navigation units on comparable scales. Sonar,
        # normalized distance, depth error, and sonar_gap are already bounded.
        target[:, 0:2] /= 3.14159265
        target[:, 2] /= 25.7222  # 50 kt in m/s
        motion[:, 0:4] /= 25.7222
        motion[:, 4] /= 0.8       # yaw rate (rad/s)
        motion[:, 5] /= 0.35      # pitch (rad)
        motion[:, 6] /= 0.20      # pitch rate (rad/s)
        state = torch.cat((target, motion, observations["sonar_gap"]), dim=1)
        return self.fusion(torch.cat(
            (self.sonar_mlp(sonar), self.state_mlp(state)), dim=1
        ))


class BoundedActorCriticPolicy(ActorCriticPolicy):
    """PPO policy with an unbounded Gaussian and clipped normalized actions.

    Standard PPO uses a Gaussian log-density and clips sampled actions to the
    Box bounds in the environment.  Avoiding tanh squashing keeps log-probs
    and KL well-conditioned when a control saturates at +/-1.
    """

    def __init__(
        self,
        *args,
        residual_scale=None,
        residual_mlp=False,
        detach_value_features=True,
        **kwargs,
    ):
        self.residual_scale = (
            None if residual_scale is None else float(residual_scale)
        )
        self.residual_mlp = bool(residual_mlp)
        self.detach_value_features = bool(detach_value_features)
        # Kept out of the module tree so the frozen reference never enters the
        # optimizer or the saved state dict.
        self.__dict__["_bc_reference"] = None
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        self.action_dist = DiagGaussianDistribution(
            get_action_dim(self.action_space)
        )
        super()._build(lr_schedule)
        # Privileged critic: the actor path ignores this key, the value head
        # receives a separate embedding of the true goal/clearance/current/cost.
        self.privileged_net = None
        privileged_space = self.observation_space.spaces.get("privileged")
        if privileged_space is not None:
            privileged_dim = 1
            for size in privileged_space.shape:
                privileged_dim *= int(size)
            self.privileged_net = nn.Sequential(
                nn.Linear(privileged_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
            )
            latent_dim_vf = self.mlp_extractor.latent_dim_vf
            self.value_net = nn.Linear(latent_dim_vf + 64, 1)
            base_lr = self.optimizer.param_groups[0]["lr"]
            self.optimizer.add_param_group({
                "params": self.value_net.parameters(),
                "lr": base_lr,
            })
            self.optimizer.add_param_group({
                "params": self.privileged_net.parameters(),
                "lr": base_lr,
            })
        self.residual_action_net = None
        if self.residual_scale is not None:
            action_dim = get_action_dim(self.action_space)
            latent_dim = self.mlp_extractor.latent_dim_pi
            if self.residual_mlp:
                self.residual_action_net = nn.Sequential(
                    nn.Linear(latent_dim, 128),
                    nn.Tanh(),
                    nn.Linear(128, action_dim),
                )
                output_layer = self.residual_action_net[-1]
            else:
                self.residual_action_net = nn.Linear(
                    latent_dim,
                    action_dim,
                )
                output_layer = self.residual_action_net
            nn.init.zeros_(output_layer.weight)
            nn.init.zeros_(output_layer.bias)
            self.optimizer.add_param_group({
                "params": self.residual_action_net.parameters(),
                "lr": self.optimizer.param_groups[0]["lr"],
            })
            self.residual_action_net.requires_grad_(False)

    def _get_action_dist_from_latent(self, latent_pi):
        mean_actions = self.action_net(latent_pi)
        if self.residual_action_net is not None:
            mean_actions = mean_actions + (
                self.residual_scale
                * self.residual_action_net(latent_pi)
            )
        return self.action_dist.proba_distribution(
            mean_actions, self.log_std
        )

    def _values_from_latent(self, latent_vf, observations):
        if self.privileged_net is not None:
            latent_vf = torch.cat((
                latent_vf,
                self.privileged_net(observations["privileged"]),
            ), dim=1)
        return self.value_net(latent_vf)

    def predict_values(self, obs):
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_vf = self.mlp_extractor.value_net(features)
        else:
            _, vf_features = features
            latent_vf = self.mlp_extractor.value_net(vf_features)
        return self._values_from_latent(latent_vf, obs)

    def forward(self, observations, deterministic=False,
                episode_start=None):
        features = self.extract_features(observations)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.policy_net(pi_features)
            latent_vf = self.mlp_extractor.value_net(vf_features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        values = self._values_from_latent(latent_vf, observations)
        return actions, values, log_prob

    def evaluate_actions(self, observations, actions):
        features = self.extract_features(observations)
        latent_pi = self.mlp_extractor.policy_net(features)
        value_features = (
            features.detach() if self.detach_value_features else features
        )
        latent_vf = self.mlp_extractor.value_net(value_features)
        base_mean = self.action_net(latent_pi)
        final_mean = base_mean
        if self.residual_action_net is not None:
            final_mean = base_mean + (
                self.residual_scale
                * self.residual_action_net(latent_pi)
            )
        distribution = self.action_dist.proba_distribution(
            final_mean,
            self.log_std,
        )
        log_prob = distribution.log_prob(actions)
        values = self._values_from_latent(latent_vf, observations)
        entropy = distribution.entropy()
        reference = self.__dict__.get("_bc_reference")
        if reference is None:
            target_mean = base_mean
        else:
            with torch.no_grad():
                reference_features = reference.extract_features(observations)
                reference_latent = reference.mlp_extractor.policy_net(
                    reference_features
                )
                target_mean = reference.action_net(reference_latent)
        self._last_bc_anchor_loss = torch.mean(
            (torch.tanh(final_mean) - torch.tanh(target_mean)) ** 2
        )
        return values, log_prob, entropy

    def set_bc_reference(self):
        """Snapshot the current policy as a frozen anchor for PPO."""
        reference = copy.deepcopy(self)
        reference.set_training_mode(False)
        reference.requires_grad_(False)
        self.__dict__["_bc_reference"] = reference
        return reference

    def set_bc_mode(self, enabled):
        self.features_extractor.requires_grad_(enabled)
        self.mlp_extractor.policy_net.requires_grad_(enabled)
        self.mlp_extractor.value_net.requires_grad_(enabled)
        self.action_net.requires_grad_(enabled)
        self.value_net.requires_grad_(enabled)
        self.log_std.requires_grad_(False)
        if self.privileged_net is not None:
            self.privileged_net.requires_grad_(False)
        if self.residual_action_net is not None:
            self.residual_action_net.requires_grad_(False)

    def prepare_residual_ppo(self):
        if self.residual_action_net is None:
            return
        self.features_extractor.requires_grad_(False)
        self.mlp_extractor.policy_net.requires_grad_(False)
        self.action_net.requires_grad_(False)
        self.log_std.requires_grad_(False)
        self.residual_action_net.requires_grad_(False)
        self.mlp_extractor.value_net.requires_grad_(True)
        self.value_net.requires_grad_(True)
        if self.privileged_net is not None:
            self.privileged_net.requires_grad_(True)

    def enable_residual_updates(self):
        if self.residual_action_net is not None:
            self.residual_action_net.requires_grad_(True)
            self.log_std.requires_grad_(True)

    def prepare_full_ppo_warmup(self):
        """Freeze the BC actor while the critic catches up."""
        self.features_extractor.requires_grad_(False)
        self.mlp_extractor.policy_net.requires_grad_(False)
        self.action_net.requires_grad_(False)
        self.log_std.requires_grad_(False)
        if self.residual_action_net is not None:
            self.residual_action_net.requires_grad_(False)
        self.mlp_extractor.value_net.requires_grad_(True)
        self.value_net.requires_grad_(True)
        if self.privileged_net is not None:
            self.privileged_net.requires_grad_(True)

    def enable_full_updates(self):
        """Unfreeze the whole actor after critic warmup."""
        self.features_extractor.requires_grad_(True)
        self.mlp_extractor.policy_net.requires_grad_(True)
        self.action_net.requires_grad_(True)
        self.log_std.requires_grad_(True)
        if self.residual_action_net is not None:
            self.residual_action_net.requires_grad_(True)
        self.mlp_extractor.value_net.requires_grad_(True)
        self.value_net.requires_grad_(True)
