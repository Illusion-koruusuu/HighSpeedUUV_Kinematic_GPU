"""PPO with an optional action-space anchor to the frozen BC policy."""
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance
from torch.nn import functional as F


class ResidualPPO(PPO):
    def __init__(self, *args, bc_anchor_weight=0.0,
                 bc_anchor_final_weight=None, bc_anchor_decay_steps=0,
                 **kwargs):
        self.bc_anchor_weight = float(bc_anchor_weight)
        self.bc_anchor_final_weight = (
            None if bc_anchor_final_weight is None
            else float(bc_anchor_final_weight)
        )
        self.bc_anchor_decay_steps = max(0, int(bc_anchor_decay_steps))
        super().__init__(*args, **kwargs)

    def anchor_weight(self):
        """Linearly decay the BC anchor so PPO can take over early in training."""
        if self.bc_anchor_final_weight is None:
            return self.bc_anchor_weight
        if self.bc_anchor_decay_steps > 0:
            fraction = min(
                1.0, float(self.num_timesteps) / self.bc_anchor_decay_steps
            )
        else:
            fraction = 1.0 - float(self._current_progress_remaining)
        return self.bc_anchor_weight + fraction * (
            self.bc_anchor_final_weight - self.bc_anchor_weight
        )

    def _update_learning_rate(self, optimizers):
        """Honour per-parameter-group base learning rates."""
        schedule_lr = float(self.lr_schedule(self._current_progress_remaining))
        self.logger.record("train/learning_rate", schedule_lr)
        if not isinstance(optimizers, list):
            optimizers = [optimizers]
        base_lr = (
            float(self.learning_rate)
            if isinstance(self.learning_rate, (int, float)) else None
        )
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group_base = group.get("base_lr")
                if group_base is None or base_lr is None:
                    group["lr"] = schedule_lr
                else:
                    group["lr"] = float(group_base) * (
                        schedule_lr / base_lr if base_lr else 1.0
                    )
        critic_lr = None
        for group in self.policy.optimizer.param_groups:
            if group.get("base_lr", self.learning_rate) != self.learning_rate:
                critic_lr = group["lr"]
                break
        if critic_lr is not None:
            self.logger.record("train/critic_learning_rate", critic_lr)

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        anchor_weight = self.anchor_weight()
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(
                self._current_progress_remaining
            )

        entropy_losses = []
        pg_losses = []
        value_losses = []
        clip_fractions = []
        anchor_losses = []
        continue_training = True
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations, actions
                )
                values = values.flatten()
                bc_anchor_loss = getattr(
                    self.policy,
                    "_last_bc_anchor_loss",
                    th.zeros((), device=self.device),
                )
                anchor_losses.append(float(bc_anchor_loss.detach()))
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (
                        advantages - advantages.mean()
                    ) / (advantages.std() + 1e-8)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(
                    ratio,
                    1 - clip_range,
                    1 + clip_range,
                )
                policy_loss = -th.min(
                    policy_loss_1, policy_loss_2
                ).mean()
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean(
                    (th.abs(ratio - 1) > clip_range).float()
                ).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values,
                        -clip_range_vf,
                        clip_range_vf,
                    )
                value_loss = F.mse_loss(
                    rollout_data.returns,
                    values_pred,
                )
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                    + anchor_weight * bc_anchor_loss
                )

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean(
                        (th.exp(log_ratio) - 1) - log_ratio
                    ).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)
                if (
                    self.target_kl is not None
                    and approx_kl_div > 1.5 * self.target_kl
                ):
                    continue_training = False
                    if self.verbose >= 1:
                        print(
                            f"Early stopping at step {epoch} due to "
                            f"reaching max kl: {approx_kl_div:.2f}"
                        )
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.max_grad_norm,
                )
                self.policy.optimizer.step()
            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(),
            self.rollout_buffer.returns.flatten(),
        )
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record(
            "train/policy_gradient_loss", np.mean(pg_losses)
        )
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record(
            "train/clip_fraction", np.mean(clip_fractions)
        )
        self.logger.record("train/bc_anchor_loss", np.mean(anchor_losses))
        self.logger.record("train/bc_anchor_weight", anchor_weight)
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record(
                "train/std",
                th.exp(self.policy.log_std).mean().item(),
            )
        self.logger.record(
            "train/n_updates",
            self._n_updates,
            exclude="tensorboard",
        )
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record(
                "train/clip_range_vf",
                clip_range_vf,
            )
