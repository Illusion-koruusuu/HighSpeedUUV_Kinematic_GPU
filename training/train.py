"""Train a speed-constrained kinematic UUV with BC initialization and PPO."""
import argparse
import gc
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from kinematic_uuv.checkpoint import load_ppo
from kinematic_uuv.env import KNOT_MPS, KinematicUUVEnv
from kinematic_uuv.gpu_batch_env import GpuTerrainVectorEnv
from kinematic_uuv.policy import (
    BoundedActorCriticPolicy, LowDimFeaturesExtractor,
)
from kinematic_uuv.ppo import ResidualPPO
from kinematic_uuv.runtime import configure_torch, resolve_device
from training.dagger import (
    collect_dagger_dataset,
    collect_dagger_dataset_batched,
)
from training.teacher_data import collect_teacher_dataset


ACTION_DISTRIBUTION = "squashed_diag_gaussian"
OBSERVATION_TYPE_LSTM_SEABED = "kinematic_sonar_lstm_seabed_v4"
DEFAULT_ACTION_WEIGHTS = (1.0, 2.0, 4.0)


def knots(values):
    return tuple(float(value) * KNOT_MPS for value in values)


def _environment(cruise_speed_range, **kwargs):
    return KinematicUUVEnv(cruise_speed_range=cruise_speed_range, **kwargs)


def _run_metadata(args, env, full_speed_range, device):
    return {
        "algorithm": "PPO",
        "plan_name": "A",
        "planner_mode": env.planner_mode,
        "teacher_mode": env.teacher_mode,
        "policy_mode": (
            "resumed_ppo" if args.resume_model is not None
            else "static_terrain_bc_to_residual_ppo"
            if args.bc_steps and args.residual_policy
            else "static_terrain_bc_to_ppo" if args.bc_steps
            else "pure_ppo"
        ),
        "policy_action_distribution": ACTION_DISTRIBUTION,
        "observation_type": OBSERVATION_TYPE_LSTM_SEABED,
        "training_status": "running",
        "ppo_uses_dijkstra": env.use_dijkstra,
        "ppo_reward_mode": env.reward_mode,
        "dijkstra_potential_scale": env.dijkstra_potential_scale,
        "distance_potential_scale": env.distance_potential_scale,
        "training_args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "timesteps": args.timesteps,
        "timesteps_after_run": 0,
        "num_envs": args.num_envs,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "bc_action_weights": [
            args.bc_speed_weight,
            args.bc_yaw_weight,
            args.bc_pitch_weight,
        ],
        "bc_near_goal_weight": args.bc_near_goal_weight,
        "bc_near_goal_distance_m": args.bc_near_goal_distance,
        "episode_steps": args.episode_steps,
        "terminal_timeout": args.terminal_timeout,
        "dt": env.dt,
        "speed_min_mps": env.speed_min,
        "speed_max_mps": env.speed_max,
        "cruise_speed_range_mps": list(full_speed_range),
        "max_accel_mps2": env.max_accel,
        "max_decel_mps2": env.max_decel,
        "max_yaw_rate_rad_s": env.max_yaw_rate,
        "max_yaw_accel_rad_s2": env.max_yaw_accel,
        "max_lat_accel_mps2": env.max_lat_accel,
        "min_turn_radius_m": env.min_turn_radius,
        "max_pitch_rate_rad_s": env.max_pitch_rate,
        "max_pitch_rad": env.max_pitch,
        "uuv_length_m": env.uuv_length,
        "uuv_diameter_m": env.uuv_diameter,
        "uuv_displacement_m3": env.uuv_displacement,
        "uuv_collision_radius_m": env.uuv_radius,
        "collision_margin_m": args.collision_margin,
        "goal_radius_m": env.goal_radius,
        "terminal_speed_weight": env.terminal_speed_weight,
        "terminal_alignment_weight": env.terminal_alignment_weight,
        "terminal_potential_scale": env.terminal_potential_scale,
        "current_speed_max_mps": env.current_speed_max,
        "sonar_noise_std": env.sonar_noise_std,
        "sonar_range_max_m": env.sonar_range_max,
        "use_privileged": env.use_privileged,
        "actuator_tau_s": env.actuator_tau,
        "actuator_noise_std": env.actuator_noise_std,
        "collision_penalty": env.collision_penalty,
        "timeout_penalty": env.timeout_penalty,
        "nav_noise_scale": env.nav_noise_scale,
        "sonar_dropout": env.sonar_dropout,
        "reward_clip": args.reward_clip,
        "terrain_resolution_m": env.terrain_resolution,
        "terrain_peak_count_range": [
            env.terrain_peak_count_min, env.terrain_peak_count_max
        ],
        "terrain_base_height_range_m": list(env.terrain_base_height_range),
        "terrain_peak_sigma_range": list(env.terrain_peak_sigma_range),
        "terrain_peak_amplitude_range": list(
            env.terrain_peak_amplitude_range
        ),
        "terrain_roughness_scale": env.terrain_roughness_scale,
        "goal_depth_offset_m": env.goal_depth_offset,
        "terrain_max_height_m": env.terrain_max_height,
        "terrain_safety_margin_m": env.terrain_safety_margin,
        "terrain_goal_clearance_m": env.terrain_goal_clearance,
        "terrain_cruise_height_m": env.terrain_cruise_height,
        "terrain_follow_height_m": env.terrain_follow_height,
        "planner_mode": env.planner_mode,
        "depth_hold_weight": env.depth_hold_weight,
        "depth_hold_scale_m": env.depth_hold_scale,
        "sonar_pool_size": env.sonar_pool_size,
        "sonar_history_length": env.sonar_history_length,
        "sonar_history_stride": env.sonar_history_stride,
        "residual_policy": args.residual_policy,
        "residual_scale": args.residual_scale,
        "residual_head": "mlp" if args.residual_policy else None,
        "bc_anchor_weight": args.bc_anchor_weight,
        "bc_anchor_final_weight": args.bc_anchor_final_weight,
        "bc_anchor_decay_steps": args.bc_anchor_decay_steps,
        "critic_learning_rate": args.critic_learning_rate,
        "critic_warmup_steps": args.critic_warmup_steps,
        "critic_warmup_ev": args.critic_warmup_ev,
        "critic_warmup_max_steps": args.critic_warmup_max_steps,
        "resume_model": (
            str(args.resume_model) if args.resume_model is not None else None
        ),
        "resume_log_std": args.resume_log_std,
        "sensor_backend": args.sensor_backend,
        "sensor_device": args.sensor_device,
        "goal_distance_range_m": list(env.goal_distance_range),
        "planning_bounds_m": [env.planning_bounds[0].tolist(),
                              env.planning_bounds[1].tolist()],
        "dijkstra_resolution_m": env.dijkstra_resolution,
        "reward_gamma": env.reward_gamma,
        "gamma": args.gamma,
        "target_speed_knots": args.target_speed_knots,
        "dagger_rounds": args.dagger_rounds,
        "dagger_max_data_steps": args.dagger_max_data_steps,
        "dagger_steps": args.dagger_steps,
        "dagger_epochs": args.dagger_epochs,
        "dagger_gpu": args.dagger_gpu,
        "dagger_envs": args.dagger_envs,
        "eval_seed": args.eval_seed,
        "eval_speeds_knots": args.eval_speeds_knots,
        "eval_episodes_per_speed": args.eval_episodes,
        "ppo_early_stop_start_step": args.ppo_early_stop_start_step,
        "ppo_early_stop_patience": args.ppo_early_stop_patience,
        "device": str(device),
        "torch_threads": args.torch_threads,
        "batched_gpu_env": args.batched_gpu_env,
        "prefetch_workers": args.prefetch_workers,
        "curriculum_steps": args.curriculum_steps,
        "csv_dir": "csv",
    }


def _monitored_environment(cruise_speed_range, episode_steps, monitor_path,
                           env_kwargs=None):
    return Monitor(
        _environment(cruise_speed_range, max_steps=episode_steps,
                     **(env_kwargs or {})),
        filename=monitor_path,
    )


def _stack_observations(observations):
    return {
        key: torch.as_tensor(
            observations[key],
            dtype=torch.float32,
        )
        for key in observations
    }


def _initialize_action_bias(model, speed_action):
    preactivation = math.atanh(float(np.clip(speed_action, -0.95, 0.95)))
    with torch.no_grad():
        model.policy.action_net.bias.zero_()
        model.policy.action_net.bias[0] = preactivation


def _configure_resumed_ppo(model, args):
    """Apply the new experiment's PPO budget to a loaded BC checkpoint."""
    model.n_steps = int(args.n_steps)
    model.batch_size = int(args.batch_size)
    model.n_epochs = int(args.n_epochs)
    model.gamma = float(args.gamma)
    model.gae_lambda = float(args.gae_lambda)
    model.ent_coef = float(args.ent_coef)
    model.max_grad_norm = 0.5
    model.target_kl = float(args.target_kl)
    model.learning_rate = float(args.learning_rate)
    model._setup_lr_schedule()
    model.rollout_buffer = model.rollout_buffer_class(
        model.n_steps,
        model.observation_space,
        model.action_space,
        device=model.device,
        gamma=model.gamma,
        gae_lambda=model.gae_lambda,
        n_envs=model.n_envs,
        **model.rollout_buffer_kwargs,
    )


def _configure_parameter_groups(model, actor_lr, critic_lr):
    """Give the actor and critic independent Adam learning rates."""
    policy = model.policy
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
            {
                "params": actor_params,
                "lr": float(actor_lr),
                "base_lr": float(actor_lr),
            },
            {
                "params": critic_params,
                "lr": float(critic_lr),
                "base_lr": float(critic_lr),
            },
        ],
        **(policy.optimizer_kwargs or {}),
    )
    model.learning_rate = float(actor_lr)
    model._setup_lr_schedule()


def _copy_compatible_policy_state(source_model, target_model):
    """Copy BC backbone weights while leaving a new residual head at zero."""
    source_state = source_model.policy.state_dict()
    target_state = target_model.policy.state_dict()
    copied = []
    skipped = []
    with torch.no_grad():
        for name, target_value in target_state.items():
            source_value = source_state.get(name)
            if source_value is None or source_value.shape != target_value.shape:
                skipped.append(name)
                continue
            target_value.copy_(source_value)
            copied.append(name)
    return copied, skipped


class _ConcatObservationView:
    """Index several observation arrays without copying their contents."""

    def __init__(self, parts):
        self.parts = tuple(parts)
        self.lengths = np.asarray([len(part) for part in self.parts])
        self.ends = np.cumsum(self.lengths)
        self.dtype = np.result_type(*(part.dtype for part in self.parts))
        self.shape = (int(self.ends[-1]),) + tuple(self.parts[0].shape[1:])

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, indices):
        trailing = ()
        if isinstance(indices, tuple):
            if not indices:
                raise IndexError("empty index tuple")
            indices, *remaining = indices
            trailing = tuple(remaining)
        if isinstance(indices, slice):
            indices = np.arange(len(self))[indices]
        scalar = np.ndim(indices) == 0
        flat = np.asarray(indices, dtype=np.intp).reshape(-1)
        output = np.empty((flat.size,) + self.shape[1:], dtype=self.dtype)
        start = 0
        for part, end in zip(self.parts, self.ends):
            selected = (flat >= start) & (flat < end)
            if selected.any():
                output[selected] = part[flat[selected] - start]
            start = int(end)
        if scalar:
            result = output[0]
            return result[trailing] if trailing else result
        result = output.reshape(np.shape(indices) + self.shape[1:])
        return result[(slice(None),) + trailing] if trailing else result


class _ConcatDataset:
    """Lightweight union of BC/DAgger datasets."""

    def __init__(self, datasets):
        flattened = []
        for dataset in datasets:
            if isinstance(dataset, _ConcatDataset):
                flattened.extend(dataset.datasets)
            else:
                flattened.append(dataset)
        self.datasets = tuple(flattened)
        keys = tuple(self.datasets[0]["observations"])
        if any(tuple(dataset["observations"]) != keys
               for dataset in self.datasets[1:]):
            raise ValueError("datasets have different observation keys")
        self.observations = {
            key: _ConcatObservationView([
                dataset["observations"][key] for dataset in self.datasets
            ])
            for key in keys
        }
        self.actions = np.concatenate([
            dataset["actions"] for dataset in self.datasets
        ])
        self.steps = int(len(self.actions))

    def __getitem__(self, key):
        return getattr(self, key)


def _merge_datasets(*datasets):
    if len(datasets) == 1:
        return datasets[0]
    return _ConcatDataset(datasets)


def _copy_policy_state(model):
    return {
        name: value.detach().cpu().clone()
        for name, value in model.policy.state_dict().items()
    }


def _selection_key(result):
    return (
        float(result["success_rate"]),
        -float(result["collision_rate"]),
        -float(result["mean_depth_error_m"]),
        -float(result["mean_final_depth_error_m"]),
        -float(result["mean_final_distance_m"]),
    )


def _evaluate(model, eval_env, episodes, seed, speeds_knots):
    model.policy.set_training_mode(False)
    vec_env = eval_env.venv if isinstance(eval_env, VecNormalize) else eval_env
    base_env = vec_env.envs[0].unwrapped
    rows = []
    for speed_index, speed_knots in enumerate(speeds_knots):
        for episode in range(episodes):
            base_env.cruise_speed_override = float(speed_knots) * KNOT_MPS
            episode_seed = seed + episode
            eval_env.seed(episode_seed)
            observation = eval_env.reset()
            min_distance = float(np.linalg.norm(base_env.goal - base_env.state["position"]))
            steps = 0
            info = {}
            speed_values = []
            depth_errors = []
            clearances = []
            while True:
                action, _ = model.predict(observation, deterministic=True)
                observation, _, dones, infos = eval_env.step(action)
                info = infos[0]
                min_distance = min(min_distance, float(info["distance_to_goal"]))
                speed_values.append(float(info.get("speed_mps", np.nan)))
                depth_errors.append(float(
                    info.get("depth_hold_error_m", np.nan)
                ))
                clearances.append(float(info.get("clearance_m", np.nan)))
                steps += 1
                if bool(dones[0]):
                    break
            rows.append({
                "speed_index": speed_index,
                "episode": episode,
                "seed": episode_seed,
                "target_speed_knots": float(speed_knots),
                "success": int(bool(info.get("reached", False))),
                "collision": int(bool(info.get("collision", False))),
                "out_of_bounds": int(bool(info.get("out_of_bounds", False))),
                "timeout": int(info["timeout"]),
                "steps": steps,
                "min_distance_m": min_distance,
                "final_distance_m": float(info.get("distance_to_goal", np.nan)),
                "mean_speed_mps": float(np.nanmean(speed_values)),
                "mean_depth_error_m": float(np.nanmean(depth_errors)),
                "max_depth_error_m": float(np.nanmax(depth_errors)),
                "final_depth_error_m": float(
                    info.get("depth_hold_error_m", np.nan)
                ),
                "min_clearance_m": float(np.nanmin(clearances)),
            })
    model.policy.set_training_mode(True)
    base_env.cruise_speed_override = None
    return _evaluation_summary(rows, episodes, speeds_knots)


def _evaluation_summary(rows, episodes, speeds_knots):
    return {
        "episodes_per_speed": episodes,
        "speeds_knots": list(speeds_knots),
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "collision_rate": float(np.mean([row["collision"] for row in rows])),
        "out_of_bounds_rate": float(np.mean([row["out_of_bounds"] for row in rows])),
        "timeout_rate": float(np.mean([row["timeout"] for row in rows])),
        "mean_final_distance_m": float(np.mean([row["final_distance_m"] for row in rows])),
        "mean_depth_error_m": float(np.mean([
            row["mean_depth_error_m"] for row in rows
        ])),
        "max_depth_error_m": float(np.max([
            row["max_depth_error_m"] for row in rows
        ])),
        "mean_final_depth_error_m": float(np.mean([
            row["final_depth_error_m"] for row in rows
        ])),
        "min_clearance_m": float(np.min([
            row["min_clearance_m"] for row in rows
        ])),
        "mean_steps": float(np.mean([row["steps"] for row in rows])),
        "rows": rows,
    }


def _evaluate_gpu(model, episodes, seed, speeds_knots, episode_steps,
                  env_kwargs, device):
    """Evaluate every episode in parallel on one batched GPU environment."""
    model.policy.set_training_mode(False)
    rows = []
    eval_kwargs = dict(env_kwargs)
    eval_kwargs.update(
        use_dijkstra=False,
        build_teacher_path=False,
        reward_mode="euclidean",
        sensor_backend="gpu",
        sensor_device=str(device),
    )
    num_envs = max(1, int(episodes))
    try:
        for speed_index, speed_knots in enumerate(speeds_knots):
            env = GpuTerrainVectorEnv(
                num_envs,
                episode_steps,
                (float(speed_knots) * KNOT_MPS,) * 2,
                tensor_device=str(device),
                seed=int(seed),
                env_kwargs=eval_kwargs,
            )
            try:
                env.seed(int(seed))
                observation = env.reset()
                start = env.states[:, :3].cpu().numpy().copy()
                goals = env.goals.cpu().numpy().copy()
                min_distance = np.linalg.norm(start - goals, axis=1)
                steps = np.zeros(num_envs, dtype=np.int64)
                speed_sum = np.zeros(num_envs)
                depth_sum = np.zeros(num_envs)
                depth_max = np.full(num_envs, -np.inf)
                clearance_min = np.full(num_envs, np.inf)
                outcomes = [None] * num_envs
                finished = np.zeros(num_envs, dtype=bool)
                while not finished.all():
                    action, _ = model.predict(observation, deterministic=True)
                    observation, _, dones, infos = env.step(action)
                    for index in range(num_envs):
                        if finished[index]:
                            continue
                        info = infos[index]
                        distance = float(info["distance_to_goal"])
                        min_distance[index] = min(
                            min_distance[index], distance
                        )
                        speed_sum[index] += float(info["speed_mps"])
                        depth_error = float(info["depth_hold_error_m"])
                        depth_sum[index] += depth_error
                        depth_max[index] = max(depth_max[index], depth_error)
                        clearance_min[index] = min(
                            clearance_min[index],
                            float(info["clearance_m"]),
                        )
                        steps[index] += 1
                        if not dones[index]:
                            continue
                        finished[index] = True
                        outcomes[index] = {
                            "success": int(bool(info.get("reached", False))),
                            "collision": int(bool(info.get("collision", False))),
                            "out_of_bounds": int(bool(
                                info.get("out_of_bounds", False)
                            )),
                            "timeout": int(bool(info.get("timeout", False))),
                            "final_distance_m": float(
                                info.get("distance_to_goal", np.nan)
                            ),
                            "final_depth_error_m": float(
                                info.get("depth_hold_error_m", np.nan)
                            ),
                            "terminal_x_m": float(
                                info.get("position_x_m", np.nan)
                            ),
                            "terminal_y_m": float(
                                info.get("position_y_m", np.nan)
                            ),
                            "terminal_z_m": float(
                                info.get("position_z_m", np.nan)
                            ),
                            "goal_x_m": float(info.get("goal_x_m", np.nan)),
                            "goal_y_m": float(info.get("goal_y_m", np.nan)),
                            "goal_z_m": float(info.get("goal_z_m", np.nan)),
                            "terminal_pitch_rad": float(
                                info.get("pitch_rad", np.nan)
                            ),
                        }
                for index in range(num_envs):
                    outcome = outcomes[index]
                    if outcome is None:  # pragma: no cover - defensive
                        outcome = {
                            "success": 0, "collision": 0,
                            "out_of_bounds": 0, "timeout": 1,
                            "final_distance_m": float("nan"),
                            "final_depth_error_m": float("nan"),
                            "terminal_x_m": float("nan"),
                            "terminal_y_m": float("nan"),
                            "terminal_z_m": float("nan"),
                            "goal_x_m": float("nan"),
                            "goal_y_m": float("nan"),
                            "goal_z_m": float("nan"),
                            "terminal_pitch_rad": float("nan"),
                        }
                    steps_taken = max(int(steps[index]), 1)
                    rows.append({
                        "speed_index": speed_index,
                        "episode": index,
                        "seed": int(seed) + index,
                        "target_speed_knots": float(speed_knots),
                        **outcome,
                        "steps": int(steps[index]),
                        "min_distance_m": float(min_distance[index]),
                        "mean_speed_mps": float(
                            speed_sum[index] / steps_taken
                        ),
                        "mean_depth_error_m": float(
                            depth_sum[index] / steps_taken
                        ),
                        "max_depth_error_m": float(depth_max[index]),
                        "min_clearance_m": float(clearance_min[index]),
                    })
            finally:
                env.close()
    finally:
        model.policy.set_training_mode(True)
    return _evaluation_summary(rows, episodes, speeds_knots)


def _cache_bc_observations(observations, device, chunk_size):
    """Keep compact inputs on CUDA across epochs if the dataset fits comfortably."""
    if device.type != "cuda":
        return observations
    size = sum(math.prod(array.shape) * array.dtype.itemsize
               for array in observations.values())
    free, _ = torch.cuda.mem_get_info(device)
    if size > free // 5:
        return observations
    cached = {}
    try:
        for key, array in observations.items():
            tensor = torch.empty(array.shape, device=device,
                                 dtype=torch.from_numpy(np.empty((), dtype=array.dtype)).dtype)
            cached[key] = tensor
            for start in range(0, len(array), chunk_size):
                block = slice(start, start + chunk_size)
                tensor[block].copy_(torch.from_numpy(array[block]))
    except torch.cuda.OutOfMemoryError:
        return observations
    print(f"BC CUDA observation cache: {size / (1024**3):.2f} GiB", flush=True)
    return cached


def _policy_action_mse(model, dataset, batch_size,
                       action_weights=DEFAULT_ACTION_WEIGHTS, observations=None):
    policy_device = next(model.policy.parameters()).device
    action_weights = torch.as_tensor(
        action_weights, dtype=torch.float32, device=policy_device
    )
    if observations is None:
        observations = dataset["observations"]
    targets = torch.as_tensor(dataset["actions"], device=policy_device)
    losses = []
    was_training = model.policy.training
    model.policy.set_training_mode(False)
    try:
        with torch.no_grad():
            for start in range(0, len(targets), batch_size):
                stop = min(start + batch_size, len(targets))
                batch = {
                    key: torch.as_tensor(
                        observations[key][start:stop],
                        dtype=torch.float32,
                        device=policy_device,
                    )
                    for key in observations
                }
                mean = model.policy.get_distribution(batch).distribution.mean
                prediction = torch.tanh(mean)
                losses.append(float(torch.mean(
                    action_weights * (prediction - targets[start:stop]) ** 2
                )))
        return float(np.mean(losses))
    finally:
        model.policy.set_training_mode(was_training)


def _dataset_sample_weights(dataset, near_goal_distance,
                            near_goal_weight,
                            collision_near_distance=0.0,
                            collision_near_weight=1.0):
    """Increase imitation weight near the goal and near terrain."""
    steps = len(dataset["actions"])
    weights = np.ones(steps, dtype=np.float32)
    if near_goal_weight != 1.0:
        target = dataset["observations"]["target"]
        distance = np.asarray(target[:, 3], dtype=np.float32) * 1000.0
        near_goal = distance <= float(near_goal_distance)
        weights[near_goal] = float(near_goal_weight)
    if (
        collision_near_weight > 1.0
        and collision_near_distance > 0.0
        and "clearance_m" in dataset
    ):
        clearance = np.asarray(dataset["clearance_m"], dtype=np.float32)
        near_terrain = clearance <= float(collision_near_distance)
        weights[near_terrain] = np.maximum(
            weights[near_terrain], float(collision_near_weight)
        )
    return weights


def behavior_clone(model, train_data, val_data, chunk_size, epochs,
                   learning_rate, seed, eval_env, eval_speeds_knots,
                   eval_episodes, eval_interval, patience,
                   eval_seed=None, action_weights=DEFAULT_ACTION_WEIGHTS,
                   near_goal_distance=100.0, near_goal_weight=1.0,
                   sample_weight_multiplier=None, evaluator=None,
                   collision_near_distance=0.0,
                   collision_near_weight=1.0):
    if hasattr(model.policy, "set_bc_mode"):
        model.policy.set_bc_mode(True)
    optimizer = torch.optim.AdamW(
        model.policy.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    policy_device = next(model.policy.parameters()).device
    steps = len(train_data["actions"])
    targets = torch.as_tensor(
        train_data["actions"], dtype=torch.float32, device=policy_device
    )
    action_weights = torch.as_tensor(
        action_weights, dtype=torch.float32, device=policy_device
    )
    sample_weights = _dataset_sample_weights(
        train_data,
        near_goal_distance,
        near_goal_weight,
        collision_near_distance=collision_near_distance,
        collision_near_weight=collision_near_weight,
    )
    near_goal_sample_ratio = float(np.mean(sample_weights > 1.0))
    if sample_weight_multiplier is not None:
        multiplier = np.asarray(sample_weight_multiplier, dtype=np.float32)
        if (multiplier.shape != sample_weights.shape
                or not np.all(np.isfinite(multiplier) & (multiplier > 0))):
            raise ValueError("sample weight multipliers must be positive and match training steps")
        sample_weights *= multiplier
    train_obs = _cache_bc_observations(train_data["observations"], policy_device, chunk_size)
    val_obs = _cache_bc_observations(val_data["observations"], policy_device, chunk_size)
    weights = torch.as_tensor(sample_weights, device=policy_device)
    cached_train = torch.is_tensor(next(iter(train_obs.values())))
    best_evaluation = None
    evaluation_seed = seed if eval_seed is None else int(eval_seed)
    random = np.random.default_rng(seed)
    best_key = None
    best_state = None
    best_epoch = 0
    best_val_mse = float("inf")
    evaluations_without_improvement = 0
    last_success = None
    model.policy.set_training_mode(True)
    for epoch in range(epochs):
        model.policy.set_training_mode(True)
        permutation = random.permutation(steps)
        device_order = torch.as_tensor(permutation, device=policy_device)
        train_losses = []
        for start in range(0, steps, chunk_size):
            batch_indices = device_order[start:start + chunk_size]
            indices = batch_indices if cached_train else permutation[start:start + chunk_size]
            shuffled = {
                key: torch.as_tensor(
                    train_obs[key][indices],
                    dtype=torch.float32,
                    device=policy_device,
                )
                for key in train_obs
            }
            batch_weights = weights[batch_indices]
            mean = model.policy.get_distribution(shuffled).distribution.mean
            prediction = torch.tanh(mean)
            squared_error = (
                action_weights * (prediction - targets[batch_indices]) ** 2
            )
            loss = (
                squared_error * batch_weights[:, None]
            ).sum() / (
                batch_weights.sum() * squared_error.shape[1]
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach()))

        val_mse = _policy_action_mse(
            model,
            val_data,
            chunk_size,
            action_weights=action_weights, observations=val_obs,
        )
        evaluated = (
            (epoch + 1) % eval_interval == 0
            or epoch + 1 == epochs
        )
        if evaluated:
            if evaluator is not None:
                evaluation = evaluator(model)
            else:
                evaluation = _evaluate(
                    model,
                    eval_env,
                    eval_episodes,
                    evaluation_seed,
                    eval_speeds_knots,
                )
            last_success = evaluation["success_rate"]
            key = (last_success, -val_mse)
            if best_key is None or key > best_key:
                best_key = key
                best_evaluation = evaluation
                best_epoch = epoch + 1
                best_val_mse = val_mse
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.policy.state_dict().items()
                }
                evaluations_without_improvement = 0
            else:
                evaluations_without_improvement += 1
        success_text = (
            f"{last_success:.0%}" if evaluated else "not evaluated"
        )
        print(
            f"BC epoch {epoch + 1}/{epochs}: "
            f"train MSE={np.mean(train_losses):.6f}, "
            f"val MSE={val_mse:.6f}, success={success_text}",
            flush=True,
        )
        if evaluations_without_improvement >= patience:
            print(f"BC early stopping at epoch {epoch + 1}", flush=True)
            break

    if best_state is not None:
        model.policy.load_state_dict(best_state)
    model.policy.set_training_mode(True)
    return {
        "steps": steps,
        "epochs_completed": epoch + 1,
        "selected_evaluation": best_evaluation,
        "best_epoch": best_epoch,
        "best_success_rate": (
            None if best_key is None else best_key[0]
        ),
        "train_action_mse": float(np.mean(train_losses)),
        "validation_action_mse": best_val_mse,
        "action_weights": {
            "speed": float(action_weights[0]),
            "yaw": float(action_weights[1]),
            "pitch": float(action_weights[2]),
        },
        "near_goal_distance_m": float(near_goal_distance),
        "near_goal_weight": float(near_goal_weight),
        "near_goal_sample_ratio": near_goal_sample_ratio,
    }


def _progress_scores(result):
    """Higher-is-better metrics for the early-stop patience counter."""
    return {
        "success": float(result["success_rate"]),
        "collision": -float(result["collision_rate"]),
        "mean_depth": -float(result["mean_depth_error_m"]),
        "final_depth": -float(result["mean_final_depth_error_m"]),
        "final_distance": -float(result["mean_final_distance_m"]),
    }


class BestEvalCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq, episodes, speeds_knots,
                 best_model_path, best_info_path, seed,
                 early_stop_start_step=0, early_stop_patience=0,
                 collision_baseline=None, evaluator=None,
                 vecnormalize_env=None, vecnormalize_path=None):
        super().__init__()
        self.eval_env = eval_env
        self.evaluator = evaluator
        self.vecnormalize_env = vecnormalize_env
        self.vecnormalize_path = vecnormalize_path
        self.eval_freq = int(eval_freq)
        self.episodes = int(episodes)
        self.speeds_knots = tuple(speeds_knots)
        self.best_model_path = best_model_path
        self.best_info_path = best_info_path
        self.history_path = best_info_path.with_name("ppo_eval_history.jsonl")
        self.seed = int(seed)
        self.last_eval_step = 0
        self.best_key = None
        self.best_success_rate = None
        self.early_stop_start_step = max(0, int(early_stop_start_step))
        self.early_stop_patience = max(0, int(early_stop_patience))
        self.evaluations_without_improvement = 0
        self.collision_baseline = collision_baseline
        self.progress_metric = "metric"
        self.best_collision_rate = (
            collision_baseline["collision_rate"] if collision_baseline is not None else None
        )
        self.stopped_early = False
        self.progress_best = None
        if best_info_path.is_file():
            try:
                previous = json.loads(best_info_path.read_text(encoding="utf-8"))
                self.best_key = _selection_key(previous)
                self.progress_best = _progress_scores(previous)
                self.best_success_rate = float(previous["success_rate"])
                if collision_baseline is not None:
                    self.best_collision_rate = min(
                        self.best_collision_rate, previous["collision_rate"]
                    )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                self.best_key = None

    def _on_step(self):
        if self.num_timesteps - self.last_eval_step < self.eval_freq:
            return True
        self.last_eval_step = self.num_timesteps
        if self.evaluator is not None:
            result = self.evaluator(self.model)
        else:
            result = _evaluate(
                self.model, self.eval_env, self.episodes, self.seed,
                self.speeds_knots,
            )
        result["timestep"] = int(self.num_timesteps)
        if self.vecnormalize_env is not None:
            self.vecnormalize_env.save(str(self.vecnormalize_path))
        with self.history_path.open("a", encoding="utf-8") as history:
            history.write(json.dumps(result) + "\n")
        self.logger.record("eval/success_rate", result["success_rate"])
        self.logger.record("eval/collision_rate", result["collision_rate"])
        self.logger.record("eval/out_of_bounds_rate", result["out_of_bounds_rate"])
        self.logger.record("eval/mean_final_distance_m", result["mean_final_distance_m"])
        self.logger.record("eval/mean_depth_error_m", result["mean_depth_error_m"])
        self.logger.record("eval/max_depth_error_m", result["max_depth_error_m"])
        self.logger.record(
            "eval/mean_final_depth_error_m",
            result["mean_final_depth_error_m"],
        )
        self.logger.record("eval/min_clearance_m", result["min_clearance_m"])
        success_improved = (
            self.best_success_rate is None
            or result["success_rate"] > self.best_success_rate + 1e-9
        )
        if success_improved:
            self.best_success_rate = result["success_rate"]
        key = _selection_key(result)
        scores = _progress_scores(result)
        # Any improvement of success, collision, depth or final distance
        # resets the patience counter. Previously only success did, which
        # stopped runs while collision/depth were still improving.
        progress = (
            self.progress_best is None
            or any(
                scores[name] > self.progress_best.get(name, -float("inf"))
                + 1e-9
                for name in scores
            )
        )
        if self.progress_best is None:
            self.progress_best = dict(scores)
        else:
            for name, value in scores.items():
                self.progress_best[name] = max(
                    self.progress_best.get(name, -float("inf")), value
                )
        key_improved = self.best_key is None or key > self.best_key
        if self.collision_baseline is None:
            save_best = key_improved
        else:
            save_best = (
                result["success_rate"] >= self.collision_baseline["success_rate"]
                and result["collision_rate"] < self.best_collision_rate
            )
            if save_best:
                self.best_collision_rate = result["collision_rate"]
        if key_improved:
            self.best_key = key
        if self.num_timesteps >= self.early_stop_start_step:
            if progress:
                self.evaluations_without_improvement = 0
            else:
                self.evaluations_without_improvement += 1
        self.logger.record(
            f"eval/evaluations_without_{self.progress_metric}_improvement",
            self.evaluations_without_improvement,
        )
        if save_best:
            self.best_key = key
            self.model.save(str(self.best_model_path.with_suffix("")))
            self.best_info_path.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print(f"New best checkpoint at {self.num_timesteps}: "
                  f"success={result['success_rate']:.0%}, "
                  f"collisions={result['collision_rate']:.0%}", flush=True)
        if (
            self.early_stop_patience > 0
            and self.num_timesteps >= self.early_stop_start_step
            and self.evaluations_without_improvement
            >= self.early_stop_patience
        ):
            self.stopped_early = True
            print(
                "PPO early stopping after "
                f"{self.evaluations_without_improvement} "
                f"evaluations without {self.progress_metric} improvement",
                flush=True,
            )
            return False
        return True


class CurriculumCallback(BaseCallback):
    """Anneal terrain difficulty, disturbances and the collision buffer."""

    def __init__(self, env, total_steps, start, end, collision_margin=0.0):
        super().__init__()
        self.env = env
        self.total_steps = max(1, int(total_steps))
        self.start = dict(start)
        self.end = dict(end)
        self.collision_margin = max(0.0, float(collision_margin))
        self.base_radius = float(env.uuv_radius) - self.collision_margin
        self.last_step = -1

    def _on_step(self):
        if self.num_timesteps == self.last_step:
            return True
        self.last_step = self.num_timesteps
        fraction = min(1.0, self.num_timesteps / self.total_steps)

        def lerp(name):
            return (
                self.start[name]
                + (self.end[name] - self.start[name]) * fraction
            )

        def lerp_range(name):
            a = self.start[name]
            b = self.end[name]
            return (
                a[0] + (b[0] - a[0]) * fraction,
                a[1] + (b[1] - a[1]) * fraction,
            )

        self.env.terrain_peak_count_min = int(round(lerp("peak_min")))
        self.env.terrain_peak_count_max = max(
            self.env.terrain_peak_count_min,
            int(round(lerp("peak_max"))),
        )
        self.env.terrain_max_height = lerp("max_height")
        self.env.terrain_peak_sigma_range = lerp_range("sigma")
        self.env.terrain_peak_amplitude_range = lerp_range("amplitude")
        self.env.terrain_roughness_scale = lerp("roughness")
        self.env.current_speed_max = lerp("current")
        self.env.sonar_noise_std = lerp("sonar_noise")
        self.env.nav_noise_scale = lerp("nav_noise")
        self.env.sonar_dropout = lerp("dropout")
        self.env.terrain_corridor_ridge_height = lerp(
            "corridor_ridge_height"
        )
        self.env.terrain_corridor_wall_height = lerp(
            "corridor_wall_height"
        )
        self.env.uuv_radius = (
            self.base_radius + self.collision_margin * (1.0 - fraction)
        )
        return True


class CriticWarmupCallback(BaseCallback):
    """Train only Critic parameters, then release the actor.

    The actor is released after ``warmup_steps`` and once the value function
    reaches ``explained_variance``; ``max_steps`` keeps a stuck critic from
    blocking PPO forever.
    """

    def __init__(self, warmup_steps, enable_method,
                 explained_variance=0.0, max_steps=0):
        super().__init__()
        self.warmup_steps = max(0, int(warmup_steps))
        self.enable_method = str(enable_method)
        self.explained_variance = float(explained_variance)
        self.max_steps = max(0, int(max_steps))
        self.enabled = False

    def _on_step(self):
        if self.enabled:
            return True
        if self.num_timesteps < self.warmup_steps:
            return True
        if self.explained_variance > 0.0:
            value = self.model.logger.name_to_value.get(
                "train/explained_variance"
            )
            if value is None or float(value) < self.explained_variance:
                if self.max_steps <= 0 or self.num_timesteps < self.max_steps:
                    return True
                print(
                    "Critic warmup reached max steps without "
                    f"explained_variance {self.explained_variance}; "
                    "releasing the actor anyway",
                    flush=True,
                )
        method = getattr(self.model.policy, self.enable_method, None)
        if method is not None:
            method()
        self.enabled = True
        print(
            f"Critic warmup complete at {self.num_timesteps} steps",
            flush=True,
        )
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--episode-steps", type=int, default=1500)
    parser.add_argument(
        "--terminal-timeout", action="store_true",
        help="treat the episode deadline as terminal for the PPO value target",
    )
    parser.add_argument(
        "--n-steps", type=int, default=None,
        help="rollout steps per worker; default targets 8192 total steps",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="PPO minibatch size; default is 2048 when the rollout permits it",
    )
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--terrain-resolution", type=float, default=10.0)
    parser.add_argument("--min-terrain-peaks", type=int, default=60)
    parser.add_argument("--max-terrain-peaks", type=int, default=90)
    parser.add_argument("--terrain-base-height-min", type=float, default=2.0)
    parser.add_argument("--terrain-base-height-max", type=float, default=15.0)
    parser.add_argument("--terrain-max-height", type=float, default=280.0)
    parser.add_argument("--terrain-safety-margin", type=float, default=20.0)
    parser.add_argument("--terrain-goal-clearance", type=float, default=40.0)
    parser.add_argument("--terrain-cruise-height", type=float, default=60.0)
    parser.add_argument("--terrain-follow-height", type=float, default=0.0,
                        help="fixed height above seabed; 0 disables")
    parser.add_argument("--planner-mode", default="hybrid",
                        choices=("dijkstra", "hybrid"))
    parser.add_argument("--teacher-mode", default="local_nmpc",
                        choices=("p", "mpc", "local_nmpc"))
    parser.add_argument("--terrain-peak-sigma-min", type=float, default=30.0)
    parser.add_argument("--terrain-peak-sigma-max", type=float, default=120.0)
    parser.add_argument("--terrain-peak-amplitude-min", type=float, default=0.45)
    parser.add_argument("--terrain-peak-amplitude-max", type=float, default=1.0)
    parser.add_argument("--terrain-roughness-scale", type=float, default=3.2)
    parser.add_argument("--goal-depth-offset", type=float, default=0.0,
                        help="sample goal depth uniformly within +/- this offset")
    parser.add_argument(
        "--curriculum-steps", type=int, default=0,
        help="anneal easy->full task over this many steps; 0 disables",
    )
    parser.add_argument("--depth-hold-weight", type=float, default=0.2)
    parser.add_argument("--depth-hold-scale", type=float, default=30.0)
    parser.add_argument("--sonar-pool-size", type=int, default=12)
    parser.add_argument("--sonar-history-length", type=int, default=0)
    parser.add_argument("--sonar-history-stride", type=int, default=1)
    parser.add_argument(
        "--residual-policy", action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--residual-scale", type=float, default=0.50)
    parser.add_argument(
        "--bc-anchor-weight",
        type=float,
        default=0.3,
        help="initial weight of the frozen-BC action anchor",
    )
    parser.add_argument(
        "--bc-anchor-final-weight",
        type=float,
        default=0.02,
        help="final anchor weight after the linear decay",
    )
    parser.add_argument(
        "--bc-anchor-decay-steps",
        type=int,
        default=300_000,
        help="reach the final anchor weight after this many steps; "
             "0 decays over the whole run",
    )
    parser.add_argument(
        "--critic-warmup-steps", type=int, default=50_000,
        help="minimum steps that only the critic trains",
    )
    parser.add_argument(
        "--critic-warmup-ev", type=float, default=0.5,
        help="release the actor once explained variance reaches this value",
    )
    parser.add_argument(
        "--critic-warmup-max-steps", type=int, default=150_000,
        help="release the actor even without the EV target; 0 disables",
    )
    parser.add_argument(
        "--resume-model", type=Path,
        help="initialize PPO from an existing policy and skip BC/DAgger",
    )
    parser.add_argument(
        "--resume-log-std", type=float, default=-1.7,
        help="log standard deviation to reset after loading a BC model; "
             "set to 0 to keep the saved value",
    )
    parser.add_argument("--target-speed-knots", type=float, default=70.0)
    parser.add_argument("--max-yaw-rate", type=float, default=1.2)
    parser.add_argument("--max-yaw-accel", type=float, default=1.2)
    parser.add_argument("--max-lat-accel", type=float, default=20.0)
    parser.add_argument("--min-turn-radius", type=float, default=20.0)
    # Large AUV (水动力系数综合版本-给控制-2023.12.21.docx):
    # 209 m^3 displacement, 34.69 m length, 2.98 m beam/height.
    parser.add_argument("--uuv-length", type=float, default=34.69)
    parser.add_argument("--uuv-diameter", type=float, default=2.98)
    parser.add_argument(
        "--goal-radius", type=float, default=15.0,
        help="capture radius; scaled to the 34.69 m hull",
    )
    parser.add_argument(
        "--terminal-speed-weight", type=float, default=1.0,
        help="weight on the terminal braking-speed error",
    )
    parser.add_argument(
        "--terminal-alignment-weight", type=float, default=0.4,
        help="weight on the terminal heading-alignment error",
    )
    parser.add_argument(
        "--terminal-potential-scale", type=float, default=40.0,
        help="distance scale of the final-50 m potential",
    )
    parser.add_argument(
        "--current-speed-max", type=float, default=2.8,
        help="per-episode random ocean current magnitude (m/s)",
    )
    parser.add_argument(
        "--sonar-noise-std", type=float, default=0.055,
        help="Gaussian noise on normalized sonar range channels",
    )
    parser.add_argument(
        "--sonar-range-max", type=float, default=300.0,
        help="maximum sonar range (m) for the large-AUV domain",
    )
    parser.add_argument(
        "--use-privileged", action=argparse.BooleanOptionalAction,
        default=False,
        help="expose the privileged critic observation (P2); off for v25",
    )
    parser.add_argument(
        "--actuator-tau", type=float, default=0.45,
        help="first-order actuator lag time constant (s)",
    )
    parser.add_argument(
        "--actuator-noise-std", type=float, default=0.018,
        help="Gaussian command noise on normalized actions",
    )
    parser.add_argument(
        "--collision-penalty", type=float, default=200.0,
        help="terminal reward subtracted on collision",
    )
    parser.add_argument(
        "--timeout-penalty", type=float, default=150.0,
        help="terminal reward subtracted on timeout",
    )
    parser.add_argument(
        "--reward-clip", type=float, default=10.0,
        help="VecNormalize reward clipping bound",
    )
    parser.add_argument(
        "--nav-noise-scale", type=float, default=1.75,
        help="scale for target/motion navigation observation noise",
    )
    parser.add_argument(
        "--sonar-dropout", type=float, default=0.18,
        help="probability of reusing the previous sonar scan",
    )
    parser.add_argument(
        "--collision-margin", type=float, default=0.0,
        help="training-only hull inflation (m); evaluation keeps the true radius",
    )
    parser.add_argument(
        "--reward-mode",
        choices=("dijkstra", "euclidean"),
        default="dijkstra",
    )
    parser.add_argument("--dijkstra-potential-scale", type=float, default=100.0)
    parser.add_argument("--distance-potential-scale", type=float,
                        default=250.0)
    parser.add_argument("--sensor-backend", choices=("cpu", "gpu"),
                        default="gpu")
    parser.add_argument("--sensor-device", default="cuda",
                        help="device for GPU sensor backend: cuda, cuda:0, cpu")
    parser.add_argument(
        "--batched-gpu-env",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="batch training simulation tensors on one GPU",
    )
    parser.add_argument(
        "--prefetch-workers", type=int, default=8,
        help="background processes that pre-build Dijkstra cost fields; "
             "0 builds them in the training process",
    )
    parser.add_argument("--device", default="cuda",
                        help="PyTorch device: cuda, cuda:0, cpu, or auto")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--critic-learning-rate", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--log-std-init", type=float, default=-1.0)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae-lambda", type=float, default=0.995)
    parser.add_argument("--target-kl", type=float, default=0.01)
    parser.add_argument("--initial-speed-action", type=float, default=0.2)
    parser.add_argument("--bc-steps", type=int, default=200_000)
    parser.add_argument("--bc-val-steps", type=int, default=15_000)
    parser.add_argument("--bc-workers", type=int, default=8)
    parser.add_argument("--bc-chunk-size", type=int, default=8_192)
    parser.add_argument("--bc-epochs", type=int, default=20)
    parser.add_argument("--bc-learning-rate", type=float, default=3e-4)
    parser.add_argument("--bc-speed-weight", type=float, default=1.0)
    parser.add_argument("--bc-yaw-weight", type=float, default=2.0)
    parser.add_argument("--bc-pitch-weight", type=float, default=4.0)
    parser.add_argument("--bc-near-goal-weight", type=float, default=2.5)
    parser.add_argument("--bc-near-goal-distance", type=float, default=100.0)
    parser.add_argument("--bc-eval-interval", type=int, default=5)
    parser.add_argument("--bc-eval-episodes", type=int, default=100)
    parser.add_argument("--bc-patience", type=int, default=5)
    parser.add_argument("--bc-min-success-rate", type=float, default=0.40)
    parser.add_argument("--dagger-rounds", type=int, default=6)
    parser.add_argument(
        "--dagger-round-patience",
        type=int,
        default=2,
        help="stop DAgger after this many rounds without a better model; "
             "0 disables this early stop",
    )
    parser.add_argument("--dagger-steps", type=int, default=30_000)
    parser.add_argument(
        "--dagger-max-data-steps",
        type=int,
        default=60_000,
        help="keep at most this many recent correction steps; 0 keeps all",
    )
    parser.add_argument("--dagger-workers", type=int, default=4)
    parser.add_argument(
        "--dagger-gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="batch DAgger student inference on the training device",
    )
    parser.add_argument(
        "--dagger-envs",
        type=int,
        default=None,
        help="parallel environments for batched inference (default: --dagger-workers)",
    )
    parser.add_argument("--dagger-epochs", type=int, default=5)
    parser.add_argument("--dagger-learning-rate", type=float, default=1e-4)
    parser.add_argument("--dagger-eval-interval", type=int, default=2)
    parser.add_argument("--dagger-patience", type=int, default=2)
    parser.add_argument("--dagger-deterministic",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bc-only", action="store_true",
                        help="collect/train/evaluate BC, then exit without PPO")
    parser.add_argument("--allow-low-bc", action="store_true")
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument(
        "--ppo-require-fewer-collisions", action="store_true",
        help="on matched evaluations, require fewer collisions and at least the starting success rate",
    )
    parser.add_argument(
        "--ppo-early-stop-start-step",
        type=int,
        default=500_000,
    )
    parser.add_argument(
        "--ppo-early-stop-patience",
        type=int,
        default=10,
        help="stop after this many evaluations without higher success; "
             "0 disables PPO early stopping",
    )
    parser.add_argument("--eval-speeds-knots", type=float, nargs="+",
                        default=[70.0])
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument(
        "--eval-seed", type=int, default=500_000,
        help="first validation terrain seed for BC/DAgger/PPO selection; "
             "keep 4000-4159 as the untouched test set",
    )
    parser.add_argument("--output", type=Path,
                        default=Path("output_model/kinematic_ppo"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.dagger_envs is None:
        args.dagger_envs = args.dagger_workers
    if args.dagger_envs <= 0:
        parser.error("dagger-envs must be positive")
    if args.eval_seed < 0:
        parser.error("eval-seed must be nonnegative")
    if args.n_steps is None:
        args.n_steps = max(1, 8192 // args.num_envs)
    if args.batch_size is None:
        rollout_steps = args.num_envs * args.n_steps
        args.batch_size = next(
            size for size in (2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
            if rollout_steps % size == 0
        )
    if min(args.timesteps, args.episode_steps, args.n_steps,
           args.batch_size, args.num_envs, args.bc_chunk_size, args.bc_epochs,
           args.eval_freq, args.eval_episodes) <= 0:
        parser.error("step counts and evaluation parameters must be positive")
    rollout_steps = args.num_envs * args.n_steps
    if rollout_steps % args.batch_size:
        parser.error("batch-size must divide num-envs * n-steps")
    if args.bc_steps < 0:
        parser.error("bc-steps must be nonnegative")
    if args.terrain_resolution <= 0.0:
        parser.error("terrain-resolution must be positive")
    if (args.min_terrain_peaks < 0
            or args.max_terrain_peaks < args.min_terrain_peaks):
        parser.error("invalid terrain peak count range")
    if (args.terrain_base_height_min < 0.0
            or args.terrain_base_height_max < args.terrain_base_height_min):
        parser.error("invalid terrain base height range")
    if args.terrain_max_height <= args.terrain_base_height_max:
        parser.error("terrain-max-height must exceed the base height")
    if args.terrain_safety_margin < 0.0:
        parser.error("terrain-safety-margin must be nonnegative")
    if args.terrain_goal_clearance <= 0.0:
        parser.error("terrain-goal-clearance must be positive")
    if args.terrain_cruise_height <= 0.0:
        parser.error("terrain-cruise-height must be positive")
    if not 0.0 < args.terrain_peak_sigma_min <= args.terrain_peak_sigma_max:
        parser.error("invalid terrain peak sigma range")
    if not 0.0 < args.terrain_peak_amplitude_min <= args.terrain_peak_amplitude_max:
        parser.error("invalid terrain peak amplitude range")
    if args.terrain_roughness_scale <= 0.0:
        parser.error("terrain-roughness-scale must be positive")
    if args.goal_depth_offset < 0.0:
        parser.error("goal-depth-offset must be nonnegative")
    if args.curriculum_steps < 0:
        parser.error("curriculum-steps must be nonnegative")
    if args.depth_hold_weight < 0.0:
        parser.error("depth-hold-weight must be nonnegative")
    if args.depth_hold_scale <= 0.0:
        parser.error("depth-hold-scale must be positive")
    if args.sonar_history_length < 0:
        parser.error("sonar-history-length must be nonnegative")
    if args.sonar_history_stride <= 0:
        parser.error("sonar-history-stride must be positive")
    if not 0.0 < args.residual_scale <= 1.0:
        parser.error("residual-scale must be in (0, 1]")
    if args.bc_anchor_weight < 0.0 or args.bc_anchor_final_weight < 0.0:
        parser.error("bc anchor weights must be nonnegative")
    if args.bc_anchor_decay_steps < 0:
        parser.error("bc-anchor-decay-steps must be nonnegative")
    if args.critic_warmup_steps < 0:
        parser.error("critic-warmup-steps must be nonnegative")
    if args.critic_warmup_max_steps < 0:
        parser.error("critic-warmup-max-steps must be nonnegative")
    if not 0.0 <= args.critic_warmup_ev <= 1.0:
        parser.error("critic-warmup-ev must be between 0 and 1")
    if args.critic_learning_rate <= 0.0:
        parser.error("critic-learning-rate must be positive")
    if args.resume_model is not None and not args.resume_model.is_file():
        parser.error(f"resume model does not exist: {args.resume_model}")
    if args.resume_model is not None and args.bc_only:
        parser.error("--bc-only cannot be combined with --resume-model")
    if args.resume_model is not None:
        args.bc_steps = 0
        args.dagger_rounds = 0
    if args.ppo_require_fewer_collisions and (
        args.bc_only or (args.resume_model is None and not args.bc_steps)
    ):
        parser.error("collision comparison requires a starting BC policy and PPO evaluation")
    if args.ppo_early_stop_start_step < 0:
        parser.error("ppo-early-stop-start-step must be nonnegative")
    if args.ppo_early_stop_patience < 0:
        parser.error("ppo-early-stop-patience must be nonnegative")
    if args.bc_steps > 0 and min(
        args.bc_val_steps, args.bc_workers, args.bc_eval_interval,
        args.bc_eval_episodes, args.bc_patience,
    ) <= 0:
        parser.error("BC validation and collection parameters must be positive")
    if not 0.0 <= args.bc_min_success_rate <= 1.0:
        parser.error("bc-min-success-rate must be between 0 and 1")
    if min(
        args.bc_speed_weight,
        args.bc_yaw_weight,
        args.bc_pitch_weight,
    ) < 0.0:
        parser.error("BC action weights must be nonnegative")
    if args.bc_near_goal_weight < 0.0:
        parser.error("bc-near-goal-weight must be nonnegative")
    if args.bc_near_goal_distance <= 0.0:
        parser.error("bc-near-goal-distance must be positive")
    if not 0.0 < args.target_speed_knots <= 70.0:
        parser.error("target-speed-knots must be in (0, 70]")
    if min(
        args.max_yaw_rate,
        args.max_yaw_accel,
        args.max_lat_accel,
        args.min_turn_radius,
        args.uuv_length,
        args.uuv_diameter,
        args.goal_radius,
    ) <= 0.0:
        parser.error(
            "motion limits and UUV dimensions must be positive"
        )
    if args.collision_margin < 0.0:
        parser.error("collision-margin must be nonnegative")
    if args.current_speed_max < 0.0:
        parser.error("current-speed-max must be nonnegative")
    if not 0.0 <= args.sonar_noise_std < 1.0:
        parser.error("sonar-noise-std must be in [0, 1)")
    if args.sonar_range_max <= 1.0:
        parser.error("sonar-range-max must exceed 1 m")
    if args.actuator_tau < 0.0 or args.actuator_noise_std < 0.0:
        parser.error("actuator parameters must be nonnegative")
    if args.collision_penalty < 0.0 or args.timeout_penalty < 0.0:
        parser.error("terminal penalties must be nonnegative")
    if args.reward_clip <= 0.0:
        parser.error("reward-clip must be positive")
    if args.nav_noise_scale < 0.0:
        parser.error("nav-noise-scale must be nonnegative")
    if not 0.0 <= args.sonar_dropout < 1.0:
        parser.error("sonar-dropout must be in [0, 1)")
    if args.dijkstra_potential_scale <= 0.0:
        parser.error("dijkstra-potential-scale must be positive")
    if args.distance_potential_scale <= 0.0:
        parser.error("distance-potential-scale must be positive")
    if args.dagger_rounds < 0:
        parser.error("dagger-rounds must be nonnegative")
    if args.dagger_round_patience < 0:
        parser.error("dagger-round-patience must be nonnegative")
    if args.dagger_max_data_steps < 0:
        parser.error("dagger-max-data-steps must be nonnegative")
    if args.dagger_rounds > 0 and min(
        args.dagger_steps, args.dagger_workers, args.dagger_epochs,
        args.dagger_eval_interval, args.dagger_patience,
    ) <= 0:
        parser.error("DAgger parameters must be positive")

    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "ppo_kinematic.zip"
    final_model_path = args.output / "ppo_kinematic_final.zip"
    best_model_path = args.output / "best_model.zip"
    best_info_path = args.output / "best_eval.json"
    if model_path.exists() and not args.overwrite:
        parser.error(f"model exists: {model_path}; use --overwrite")
    for stale in (model_path, final_model_path, best_model_path, best_info_path,
                  args.output / "vecnormalize.pkl",
                  args.output / "bc_gate_failure.json"):
        if stale.exists():
            stale.unlink()
    for stale in args.output.glob("dagger_round_*"):
        if stale.is_file():
            stale.unlink()

    torch.set_num_threads(max(1, args.torch_threads))
    device = resolve_device(args.device)
    csv_dir = args.output / "csv"
    monitor_dir = csv_dir / "monitors"
    monitor_dir.mkdir(parents=True, exist_ok=True)
    logger = configure(str(csv_dir), ["stdout", "csv"])
    full_speed_range = knots((args.target_speed_knots, args.target_speed_knots))
    env_kwargs = {
        "terrain_resolution": args.terrain_resolution,
        "terrain_stage": 0,
        "terrain_corridor": True,
        "terrain_peak_count_range": (
            args.min_terrain_peaks, args.max_terrain_peaks
        ),
        "terrain_base_height_range": (
            args.terrain_base_height_min, args.terrain_base_height_max
        ),
        "terrain_max_height": args.terrain_max_height,
        "terrain_safety_margin": args.terrain_safety_margin,
        "terrain_goal_clearance": args.terrain_goal_clearance,
        "terrain_cruise_height": args.terrain_cruise_height,
        "terrain_follow_height": args.terrain_follow_height,
        "planner_mode": args.planner_mode,
        "teacher_mode": args.teacher_mode,
        "terrain_peak_sigma_range": (
            args.terrain_peak_sigma_min, args.terrain_peak_sigma_max
        ),
        "terrain_peak_amplitude_range": (
            args.terrain_peak_amplitude_min,
            args.terrain_peak_amplitude_max,
        ),
        "terrain_roughness_scale": args.terrain_roughness_scale,
        "goal_depth_offset": args.goal_depth_offset,
        "depth_hold_weight": args.depth_hold_weight,
        "depth_hold_scale": args.depth_hold_scale,
        "max_yaw_rate": args.max_yaw_rate,
        "max_yaw_accel": args.max_yaw_accel,
        "max_lat_accel": args.max_lat_accel,
        "min_turn_radius": args.min_turn_radius,
        "uuv_length": args.uuv_length,
        "uuv_diameter": args.uuv_diameter,
        "goal_radius": args.goal_radius,
        "terminal_speed_weight": args.terminal_speed_weight,
        "terminal_alignment_weight": args.terminal_alignment_weight,
        "terminal_potential_scale": args.terminal_potential_scale,
        "speed_max": args.target_speed_knots * KNOT_MPS,
        "current_speed_max": args.current_speed_max,
        "sonar_noise_std": args.sonar_noise_std,
        "sonar_range_max": args.sonar_range_max,
        "use_privileged": args.use_privileged,
        "actuator_tau": args.actuator_tau,
        "actuator_noise_std": args.actuator_noise_std,
        "collision_penalty": args.collision_penalty,
        "timeout_penalty": args.timeout_penalty,
        "nav_noise_scale": args.nav_noise_scale,
        "sonar_dropout": args.sonar_dropout,
        "sonar_pool_size": args.sonar_pool_size,
        "sonar_history_length": args.sonar_history_length,
        "sonar_history_stride": args.sonar_history_stride,
        "sensor_backend": args.sensor_backend,
        "sensor_device": args.sensor_device,
        "use_dijkstra": args.reward_mode == "dijkstra",
        "build_teacher_path": False,
        "reward_mode": args.reward_mode,
        "dijkstra_potential_scale": args.dijkstra_potential_scale,
        "distance_potential_scale": args.distance_potential_scale,
        "reward_gamma": args.gamma,
        "terminal_timeout": args.terminal_timeout,
    }
    gpu_evaluator = None
    bc_evaluator = None
    if args.batched_gpu_env and args.sensor_backend == "gpu":
        def gpu_evaluator(model):
            return _evaluate_gpu(
                model,
                args.eval_episodes,
                args.eval_seed,
                args.eval_speeds_knots,
                args.episode_steps,
                env_kwargs,
                device,
            )

        def bc_evaluator(model):
            return _evaluate_gpu(
                model,
                args.bc_eval_episodes,
                args.eval_seed,
                args.eval_speeds_knots,
                args.episode_steps,
                env_kwargs,
                device,
            )
    bc_env_kwargs = {
        **env_kwargs,
        "use_dijkstra": True,
        "build_teacher_path": True,
        "reward_mode": "euclidean",
    }
    bc_eval_kwargs = {
        **env_kwargs,
        "use_dijkstra": False,
        "build_teacher_path": False,
        "reward_mode": "euclidean",
    }
    probe = _environment(
        full_speed_range, max_steps=args.episode_steps,
        **{**env_kwargs, "sensor_backend": "cpu", "sensor_device": "cpu"},
    )
    try:
        run = _run_metadata(args, probe, full_speed_range, device)
    finally:
        probe.close()
    run_path = args.output / "run.json"
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    train_env_fns = [
        lambda index=index: _monitored_environment(
            full_speed_range,
            args.episode_steps,
            str(monitor_dir / f"monitor_{index}"),
            env_kwargs,
        )
        for index in range(args.num_envs)
    ]
    if args.batched_gpu_env:
        if args.sensor_backend != "gpu":
            parser.error("batched-gpu-env requires --sensor-backend gpu")
        train_raw = GpuTerrainVectorEnv(
            args.num_envs,
            args.episode_steps,
            full_speed_range,
            tensor_device=args.sensor_device,
            seed=args.seed,
            env_kwargs=env_kwargs,
            prefetch_workers=args.prefetch_workers,
            collision_margin=args.collision_margin,
        )
    else:
        train_raw = (
            SubprocVecEnv(
                train_env_fns,
                start_method="spawn" if args.sensor_backend == "gpu" else None,
            )
            if args.num_envs > 1
            else DummyVecEnv(train_env_fns)
        )
    env = VecNormalize(train_raw, training=True, norm_obs=False,
                       norm_reward=True, gamma=args.gamma,
                       clip_reward=args.reward_clip)
    if args.resume_model is not None:
        for name in ("vecnormalize.pkl", "vecnormalize_final.pkl",
                     "vecnormalize_interrupted.pkl"):
            path = args.resume_model.parent / name
            if not path.is_file():
                continue
            try:
                env = VecNormalize.load(str(path), train_raw)
            except AssertionError as error:
                print(
                    f"VecNormalize at {path} has incompatible observation "
                    f"keys; starting fresh ({error})",
                    flush=True,
                )
                continue
            env.training = True
            env.norm_reward = True
            env.clip_reward = args.reward_clip
            print(f"Loaded VecNormalize statistics from {path}", flush=True)
            break
    eval_raw = DummyVecEnv([lambda: _environment(
        full_speed_range, max_steps=args.episode_steps, **env_kwargs
    )])
    bc_eval_raw = DummyVecEnv([lambda: _environment(
        full_speed_range, max_steps=args.episode_steps, **bc_eval_kwargs
    )])
    base_env = env.get_attr("unwrapped")[0]
    run = _run_metadata(args, base_env, full_speed_range, device)
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    configure_torch(device)
    try:
        model = ResidualPPO(
            BoundedActorCriticPolicy, env,
            seed=args.seed, device=str(device), verbose=1,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps, batch_size=args.batch_size,
            n_epochs=args.n_epochs, gae_lambda=args.gae_lambda,
            gamma=args.gamma, ent_coef=args.ent_coef, vf_coef=1.0,
            max_grad_norm=0.5, target_kl=args.target_kl,
            bc_anchor_weight=args.bc_anchor_weight,
            bc_anchor_final_weight=args.bc_anchor_final_weight,
            bc_anchor_decay_steps=args.bc_anchor_decay_steps,
            policy_kwargs={
                "net_arch": [256, 256],
                "features_extractor_class": LowDimFeaturesExtractor,
                "features_extractor_kwargs": {"features_dim": 256},
                "log_std_init": args.log_std_init,
                "residual_scale": (
                    args.residual_scale if args.residual_policy else None
                ),
                "residual_mlp": bool(args.residual_policy),
                "detach_value_features": True,
            },
        )
        if args.resume_model is not None:
            source_model = load_ppo(
                str(args.resume_model),
                device="cpu",
            )
            source_space = source_model.observation_space
            target_space = env.observation_space
            if source_space != target_space:
                compatible = (
                    hasattr(source_space, "spaces")
                    and hasattr(target_space, "spaces")
                    and set(target_space.spaces) - set(source_space.spaces)
                    == {"privileged"}
                    and all(
                        source_space.spaces[key] == target_space.spaces[key]
                        for key in source_space.spaces
                    )
                )
                if not compatible:
                    raise ValueError(
                        "resume model observation space differs from terrain "
                        "environment; use a seabed-v4 checkpoint"
                    )
            if source_model.action_space != env.action_space:
                raise ValueError(
                    "resume model action space differs from the environment"
                )
            copied, skipped = _copy_compatible_policy_state(
                source_model,
                model,
            )
            print(
                f"Loaded BC backbone from {args.resume_model}: "
                f"{len(copied)} tensors copied, "
                f"{len(skipped)} new/incompatible tensors initialized",
                flush=True,
            )
            del source_model
            _configure_resumed_ppo(model, args)
            if (
                args.residual_policy
                and model.policy.residual_action_net is None
            ):
                raise ValueError(
                    "resume checkpoint has no residual action head"
                )
        model.set_logger(logger)
        model.bc_anchor_weight = float(args.bc_anchor_weight)
        model.bc_anchor_final_weight = float(args.bc_anchor_final_weight)
        if args.resume_model is None:
            _initialize_action_bias(model, args.initial_speed_action)

        bc_steps_actual = 0
        bc_loss = None
        bc_eval = None
        bc_info = None
        bc_data_stats = None
        ppo_initial_eval = None
        train_data = None
        val_data = None
        dagger_train_data = None
        combined_data = None
        dagger_data = None

        if args.resume_model is not None:
            model.learning_rate = args.learning_rate
            model._setup_lr_schedule()
            if args.resume_log_std is not None:
                with torch.no_grad():
                    model.policy.log_std.data.fill_(args.resume_log_std)
            bc_eval = (
                gpu_evaluator(model) if gpu_evaluator is not None
                else _evaluate(
                    model, eval_raw, args.eval_episodes, args.eval_seed,
                    args.eval_speeds_knots,
                )
            )
            bc_eval["timestep"] = 0
            model.save(str(
                (args.output / "resume_initial_model").with_suffix("")
            ))
            model.save(str(best_model_path.with_suffix("")))
            best_info_path.write_text(
                json.dumps(bc_eval, indent=2) + "\n", encoding="utf-8"
            )
            bc_info = {
                "mode": "resumed_policy",
                "source": str(args.resume_model),
            }
            ppo_initial_eval = bc_eval
            print(
                f"Resumed model evaluation: "
                f"success={bc_eval['success_rate']:.0%}",
                flush=True,
            )
        elif args.bc_steps > 0:
            train_data = collect_teacher_dataset(
                args.bc_steps,
                seed_start=10_000 + args.seed * 1_000_000,
                speeds_knots=args.eval_speeds_knots,
                episode_steps=args.episode_steps,
                workers=args.bc_workers,
                env_kwargs=bc_env_kwargs,
            )
            val_data = collect_teacher_dataset(
                args.bc_val_steps,
                seed_start=100_000_000 + args.seed * 1_000_000,
                speeds_knots=args.eval_speeds_knots,
                episode_steps=args.episode_steps,
                workers=args.bc_workers,
                env_kwargs=bc_env_kwargs,
            )
            bc_data_stats = {
                "train": {key: value for key, value in train_data.items()
                          if key not in {"observations", "actions"}},
                "validation": {key: value for key, value in val_data.items()
                               if key not in {"observations", "actions"}},
            }
            (args.output / "bc_data_stats.json").write_text(
                json.dumps(bc_data_stats, indent=2) + "\n", encoding="utf-8"
            )
            bc_info = behavior_clone(
                model, train_data, val_data, args.bc_chunk_size,
                args.bc_epochs, args.bc_learning_rate, args.seed,
                bc_eval_raw, args.eval_speeds_knots, args.bc_eval_episodes,
                args.bc_eval_interval, args.bc_patience,
                eval_seed=args.eval_seed,
                action_weights=(
                    args.bc_speed_weight,
                    args.bc_yaw_weight,
                    args.bc_pitch_weight,
                ),
                near_goal_distance=args.bc_near_goal_distance,
                near_goal_weight=args.bc_near_goal_weight,
                evaluator=bc_evaluator,
            )
            bc_steps_actual = bc_info["steps"]
            bc_loss = bc_info["validation_action_mse"]
            model.save(str((args.output / "bc_initial_model").with_suffix("")))
            initial_eval = bc_info.pop("selected_evaluation")
            initial_eval["timestep"] = 0
            best_bc_key = _selection_key(initial_eval)
            best_bc_state = _copy_policy_state(model)
            best_bc_eval = initial_eval
            best_bc_info = dict(bc_info)
            best_bc_epoch = "initial"
            print(
                f"Initial BC evaluation: "
                f"success={initial_eval['success_rate']:.0%}",
                flush=True,
            )

            dagger_stats = []
            dagger_datasets = []
            rounds_without_improvement = 0
            if args.dagger_rounds > 0:
                for dagger_round in range(1, args.dagger_rounds + 1):
                    if dagger_round > 1:
                        model.policy.load_state_dict(best_bc_state)
                    student_path = (
                        (args.output / f"dagger_round_{dagger_round}_student.zip")
                        .resolve()
                    )
                    model.save(str(student_path.with_suffix("")))
                    dagger_seed = (
                        300_000_000
                        + args.seed * 1_000_000
                        + dagger_round * 10_000_000
                    )
                    batched_inference = args.dagger_gpu and device.type == "cuda"
                    if batched_inference:
                        dagger_data = collect_dagger_dataset_batched(
                            model,
                            args.dagger_steps,
                            seed_start=dagger_seed,
                            speeds_knots=args.eval_speeds_knots,
                            episode_steps=args.episode_steps,
                            envs=args.dagger_envs,
                            env_kwargs=bc_env_kwargs,
                            deterministic=args.dagger_deterministic,
                        )
                    else:
                        dagger_data = collect_dagger_dataset(
                            student_path,
                            args.dagger_steps,
                            seed_start=dagger_seed,
                            speeds_knots=args.eval_speeds_knots,
                            episode_steps=args.episode_steps,
                            workers=args.dagger_workers,
                            env_kwargs=bc_env_kwargs,
                            deterministic=args.dagger_deterministic,
                        )
                    dagger_datasets.append(dagger_data)
                    if args.dagger_max_data_steps > 0:
                        while (
                            len(dagger_datasets) > 1
                            and sum(
                                dataset["steps"]
                                for dataset in dagger_datasets
                            ) > args.dagger_max_data_steps
                        ):
                            dagger_datasets.pop(0)
                    dagger_train_data = _merge_datasets(*dagger_datasets)
                    combined_data = _merge_datasets(
                        train_data, dagger_train_data
                    )
                    round_info = behavior_clone(
                        model, combined_data, val_data, args.bc_chunk_size,
                        args.dagger_epochs, args.dagger_learning_rate,
                        args.seed + dagger_round, bc_eval_raw,
                        args.eval_speeds_knots, args.bc_eval_episodes,
                        args.dagger_eval_interval, args.dagger_patience,
                        eval_seed=args.eval_seed,
                        action_weights=(
                            args.bc_speed_weight,
                            args.bc_yaw_weight,
                            args.bc_pitch_weight,
                        ),
                        near_goal_distance=args.bc_near_goal_distance,
                        near_goal_weight=args.bc_near_goal_weight,
                        evaluator=bc_evaluator,
                    )
                    round_eval = round_info.pop("selected_evaluation")
                    round_eval["timestep"] = 0
                    round_info["evaluation"] = {
                        key: value for key, value in round_eval.items()
                        if key != "rows"
                    }
                    dagger_stats.append({
                        "round": dagger_round,
                        "seed_start": dagger_seed,
                        "seed_stop_exclusive": dagger_seed + dagger_data["attempts"],
                        "student_inference": (
                            "batched" if batched_inference else "single_episode"
                        ),
                        "student_device": str(model.device) if batched_inference else "cpu",
                        "collected": {
                            key: value for key, value in dagger_data.items()
                            if key not in {"observations", "actions"}
                        },
                        "correction_buffer_steps":
                            dagger_train_data["steps"],
                        "training": round_info,
                    })
                    model.save(str(
                        (args.output / f"dagger_round_{dagger_round}_model")
                        .with_suffix("")
                    ))
                    print(
                        f"DAgger round {dagger_round}: "
                        f"success={round_eval['success_rate']:.0%}",
                        flush=True,
                    )
                    round_key = _selection_key(round_eval)
                    if round_key > best_bc_key:
                        best_bc_key = round_key
                        best_bc_state = _copy_policy_state(model)
                        best_bc_eval = round_eval
                        best_bc_info = round_info
                        best_bc_epoch = f"dagger_{dagger_round}"
                        rounds_without_improvement = 0
                    else:
                        rounds_without_improvement += 1
                    bc_data_stats["dagger"] = dagger_stats
                    stop_rounds_early = (
                        args.dagger_round_patience > 0
                        and rounds_without_improvement
                        >= args.dagger_round_patience
                    )
                    if stop_rounds_early:
                        bc_data_stats["dagger_round_stop"] = {
                            "round": dagger_round,
                            "rounds_without_improvement":
                                rounds_without_improvement,
                            "selected_round": best_bc_epoch,
                        }
                    (args.output / "bc_data_stats.json").write_text(
                        json.dumps(bc_data_stats, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    if stop_rounds_early:
                        print(
                            "DAgger round-level early stopping after "
                            f"{rounds_without_improvement} rounds without "
                            "a better checkpoint",
                            flush=True,
                        )
                        break

            model.policy.load_state_dict(best_bc_state)
            model.save(str((args.output / "bc_model").with_suffix("")))
            bc_eval = best_bc_eval
            bc_info = best_bc_info
            bc_loss = best_bc_info.get(
                "validation_action_mse", bc_loss
            )
            print(
                f"Final BC evaluation: success={bc_eval['success_rate']:.0%} "
                f"(selected={best_bc_epoch})",
                flush=True,
            )
            if args.bc_only:
                shutil.copyfile(args.output / "bc_model.zip", model_path)
                run.update({
                    "algorithm": "BC",
                    "policy_mode": "bc_only",
                    "training_status": "completed",
                    "ppo_uses_dijkstra": bc_eval_kwargs["use_dijkstra"],
                    "ppo_reward_mode": bc_eval_kwargs["reward_mode"],
                    "eval_episodes_per_speed": args.bc_eval_episodes,
                    "selected_checkpoint": "bc_model.zip",
                    "selected_bc_round": best_bc_epoch,
                    "bc_steps": bc_steps_actual,
                    "bc_final_action_mse": bc_loss,
                    "bc_eval": bc_eval,
                    "bc_info": bc_info,
                    "bc_data_stats": bc_data_stats,
                })
                run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
                print(f"Saved BC-only model {model_path}")
                return
            if (bc_eval["success_rate"] < args.bc_min_success_rate
                    and not args.allow_low_bc):
                shutil.copyfile(
                    args.output / "bc_model.zip",
                    model_path,
                )
                gate = {
                    "required_success_rate": args.bc_min_success_rate,
                    "bc_eval": bc_eval,
                    "bc_info": bc_info,
                    "bc_data_stats": bc_data_stats,
                }
                (args.output / "bc_gate_failure.json").write_text(
                    json.dumps(gate, indent=2) + "\n", encoding="utf-8"
                )
                print(
                    "BC gate failed: "
                    f"{bc_eval['success_rate']:.0%} < "
                    f"{args.bc_min_success_rate:.0%}; PPO was not started. "
                    "Use --allow-low-bc to override.",
                    flush=True,
                )
                return
            ppo_initial_eval = (
                gpu_evaluator(model) if gpu_evaluator is not None
                else _evaluate(
                    model, eval_raw, args.eval_episodes, args.eval_seed,
                    args.eval_speeds_knots,
                )
            )
            ppo_initial_eval["timestep"] = 0
            model.save(str(best_model_path.with_suffix("")))
            best_info_path.write_text(
                json.dumps(ppo_initial_eval, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"PPO baseline: "
                f"success={ppo_initial_eval['success_rate']:.0%}",
                flush=True,
            )
            train_data = None
            val_data = None
            dagger_train_data = None
            combined_data = None
            dagger_data = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model.learning_rate = args.learning_rate
            model._setup_lr_schedule()

        if args.resume_model is not None or args.bc_steps > 0:
            model.policy.set_bc_reference()
        _configure_parameter_groups(
            model, args.learning_rate, args.critic_learning_rate
        )
        if args.residual_policy:
            model.policy.prepare_residual_ppo()
            if args.critic_warmup_steps == 0:
                model.policy.enable_residual_updates()
            warmup_method = "enable_residual_updates"
        else:
            if args.critic_warmup_steps > 0:
                model.policy.prepare_full_ppo_warmup()
            warmup_method = "enable_full_updates"

        callbacks = []
        if args.curriculum_steps > 0:
            if not args.batched_gpu_env:
                raise ValueError(
                    "curriculum requires --batched-gpu-env"
                )
            curriculum_start = dict(
                peak_min=18, peak_max=30, max_height=62.0,
                sigma=(38.0, 135.0), amplitude=(0.20, 0.92),
                roughness=1.0, current=0.0, sonar_noise=0.0,
                nav_noise=0.0, dropout=0.0,
                corridor_ridge_height=0.0, corridor_wall_height=0.0,
            )
            curriculum_end = dict(
                peak_min=args.min_terrain_peaks,
                peak_max=args.max_terrain_peaks,
                max_height=args.terrain_max_height,
                sigma=(
                    args.terrain_peak_sigma_min,
                    args.terrain_peak_sigma_max,
                ),
                amplitude=(
                    args.terrain_peak_amplitude_min,
                    args.terrain_peak_amplitude_max,
                ),
                roughness=args.terrain_roughness_scale,
                current=args.current_speed_max,
                sonar_noise=args.sonar_noise_std,
                nav_noise=args.nav_noise_scale,
                dropout=args.sonar_dropout,
                corridor_ridge_height=150.0,
                corridor_wall_height=120.0,
            )
            callbacks.append(CurriculumCallback(
                train_raw,
                args.curriculum_steps,
                curriculum_start,
                curriculum_end,
                collision_margin=args.collision_margin,
            ))

        if args.critic_warmup_steps > 0:
            callbacks.append(CriticWarmupCallback(
                args.critic_warmup_steps,
                warmup_method,
                explained_variance=args.critic_warmup_ev,
                max_steps=args.critic_warmup_max_steps,
            ))
        best_callback = BestEvalCallback(
            eval_raw, args.eval_freq, args.eval_episodes,
            args.eval_speeds_knots, best_model_path, best_info_path, args.eval_seed,
            early_stop_start_step=args.ppo_early_stop_start_step,
            early_stop_patience=args.ppo_early_stop_patience,
            collision_baseline=ppo_initial_eval if args.ppo_require_fewer_collisions else None,
            evaluator=gpu_evaluator,
            vecnormalize_env=env,
            vecnormalize_path=args.output / "vecnormalize.pkl",
        )
        best_callback.history_path.write_text(
            json.dumps(ppo_initial_eval) + "\n" if ppo_initial_eval is not None else "",
            encoding="utf-8",
        )
        callbacks.append(best_callback)
        model.learn(
            total_timesteps=args.timesteps,
            callback=CallbackList(callbacks),
            reset_num_timesteps=True,
        )
        model.save(str(final_model_path.with_suffix("")))
        env.save(str(args.output / "vecnormalize_final.pkl"))
        if best_model_path.is_file():
            shutil.copyfile(best_model_path, model_path)
            selected = "best_model.zip"
        else:
            shutil.copyfile(final_model_path, model_path)
            selected = "ppo_kinematic_final.zip"
        env.save(str(args.output / "vecnormalize.pkl"))

        best = None
        if best_info_path.is_file():
            best = json.loads(best_info_path.read_text(encoding="utf-8"))
        run.update({
            "training_status": "completed",
            "timesteps_after_run": model.num_timesteps,
            "ppo_stopped_early": best_callback.stopped_early,
            f"ppo_evaluations_without_{best_callback.progress_metric}_improvement":
                best_callback.evaluations_without_improvement,
            "selected_checkpoint": selected,
            "best_eval": best,
            "bc_steps": bc_steps_actual,
            "bc_final_action_mse": bc_loss,
            "bc_eval": bc_eval,
            "ppo_initial_eval": ppo_initial_eval,
            "bc_info": bc_info,
            "bc_data_stats": bc_data_stats,
        })
        run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

        history = []
        if best_callback.history_path.is_file():
            for line in best_callback.history_path.read_text(
                encoding="utf-8"
            ).splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    history.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        peak = max(
            history, key=lambda row: float(row.get("success_rate", -1.0))
        ) if history else best
        final_eval = history[-1] if history else None
        summary = {
            "peak_success_rate": (
                float(peak.get("success_rate", 0.0)) if peak else None
            ),
            "peak_timestep": peak.get("timestep") if peak else None,
            "peak_collision_rate": (
                float(peak.get("collision_rate", 0.0)) if peak else None
            ),
            "peak_timeout_rate": (
                float(peak.get("timeout_rate", 0.0)) if peak else None
            ),
            "peak_mean_depth_error_m": (
                float(peak.get("mean_depth_error_m", 0.0)) if peak else None
            ),
            "selected_best_success_rate": (
                float(best.get("success_rate", 0.0)) if best else None
            ),
            "selected_best_timestep": best.get("timestep") if best else None,
            "final_success_rate": (
                float(final_eval.get("success_rate", 0.0))
                if final_eval else None
            ),
            "final_timestep": final_eval.get("timestep") if final_eval else None,
            "bc_success_rate": (
                float(bc_eval.get("success_rate", 0.0)) if bc_eval else None
            ),
            "selected_checkpoint": selected,
        }
        (args.output / "training_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        if summary["peak_success_rate"] is not None:
            print(
                "Peak evaluation success: "
                f"{summary['peak_success_rate']:.1%} "
                f"at timestep {summary['peak_timestep']}",
                flush=True,
            )
        print(f"Saved {model_path} ({selected})")
    except KeyboardInterrupt:
        run["training_status"] = "interrupted"
        if "model" in locals():
            run["timesteps_after_run"] = model.num_timesteps
            run["interrupted_checkpoint"] = "ppo_kinematic_interrupted.zip"
        run_path.write_text(json.dumps(run, indent=2) + "\n",
                            encoding="utf-8")
        if "model" in locals():
            model.save(str(args.output / "ppo_kinematic_interrupted"))
            env.save(str(args.output / "vecnormalize_interrupted.pkl"))
        print(f"Interrupted; saved config and checkpoint in {args.output}",
              flush=True)
    finally:
        eval_raw.close()
        bc_eval_raw.close()
        env.close()


if __name__ == "__main__":
    main()
