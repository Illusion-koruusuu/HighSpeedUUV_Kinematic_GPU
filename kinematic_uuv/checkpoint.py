"""Load policy checkpoints saved with split actor/critic optimizer groups."""
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.save_util import load_from_zip_file


def split_actor_critic_optimizer(policy, actor_lr, critic_lr):
    """Rebuild the policy optimizer with separate actor and critic groups.

    The groups must stay in this order: the loader maps saved optimizer state
    onto them positionally.
    """
    actor_params = []
    actor_ids = set()

    def collect(module):
        if module is None:
            return
        for parameter in module.parameters():
            if id(parameter) in actor_ids:
                continue
            actor_ids.add(id(parameter))
            actor_params.append(parameter)

    collect(policy.features_extractor)
    collect(policy.mlp_extractor.policy_net)
    collect(policy.action_net)
    collect(getattr(policy, "residual_action_net", None))
    actor_params.append(policy.log_std)
    actor_ids.add(id(policy.log_std))
    critic_params = [
        parameter for parameter in policy.parameters()
        if id(parameter) not in actor_ids
    ]
    policy.optimizer = policy.optimizer_class(
        [
            {"params": actor_params, "lr": float(actor_lr),
             "base_lr": float(actor_lr)},
            {"params": critic_params, "lr": float(critic_lr),
             "base_lr": float(critic_lr)},
        ],
        **(policy.optimizer_kwargs or {}),
    )
    return policy.optimizer


def _load_with_matching_groups(path, device):
    data, params, _ = load_from_zip_file(str(path), device=device)
    if "policy_kwargs" in data and "device" in data["policy_kwargs"]:
        del data["policy_kwargs"]["device"]
    saved_groups = params["policy.optimizer"]["param_groups"]
    model = PPO(
        policy=data["policy_class"],
        env=None,
        device=device,
        _init_setup_model=False,
    )
    model.__dict__.update(data)
    model._setup_model()
    policy = model.policy
    if len(policy.optimizer.param_groups) != len(saved_groups):
        if len(saved_groups) != 2:
            raise ValueError(
                f"cannot rebuild {len(saved_groups)} optimizer groups"
            )
        learning_rates = [float(group["lr"]) for group in saved_groups]
        split_actor_critic_optimizer(policy, *learning_rates)
    model.set_parameters(params, exact_match=True, device=device)
    return model


def load_ppo(path, device="auto", env=None):
    """PPO.load that also accepts checkpoints with split optimizer groups."""
    try:
        return PPO.load(str(path), device=device, env=env)
    except ValueError as error:
        if "parameter groups" not in str(error):
            raise
    model = _load_with_matching_groups(path, device)
    if env is not None:
        from stable_baselines3.common.utils import check_for_correct_spaces
        check_for_correct_spaces(env, model.observation_space,
                                 model.action_space)
    return model
