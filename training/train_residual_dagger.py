"""Train a frozen-BC residual policy from mixed BC and DAgger data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from kinematic_uuv.env import KNOT_MPS
from kinematic_uuv.policy import BoundedActorCriticPolicy, SonarCNNFeaturesExtractor
from kinematic_uuv.ppo import ResidualPPO
from training.dagger import collect_dagger_episode
from training.evaluate import (
    _environment_kwargs, _load_config, _make_env, paired_outcomes,
    run_episode, write_metrics,
)
from training.teacher_data import collect_teacher_dataset
from training.train import _copy_compatible_policy_state, _merge_datasets
from training.train import _evaluate


def _collect_dagger_job(job):
    return collect_dagger_episode(job, record_clearance=True)


def _episodes_to_dataset(episodes):
    return {
        "observations": {
            key: np.concatenate([episode["observations"][key] for episode in episodes])
            for key in episodes[0]["observations"]
        },
        "actions": np.concatenate([episode["actions"] for episode in episodes]),
    }


def _danger_samples(clearance, threshold, lookahead_steps):
    indices = np.arange(len(clearance))
    future = np.where(
        clearance < threshold,
        indices,
        len(clearance) + lookahead_steps,
    )
    nearest = np.minimum.accumulate(future[::-1])[::-1]
    return nearest - indices <= lookahead_steps


def _collect_dagger_episodes(model_path, target_steps, seed_start, episode_steps,
                             env_kwargs, workers):
    episodes = []
    collected = 0
    attempts = 0
    batch_size = max(4, workers * 2)
    max_attempts = max(100, (target_steps // 20) * 4)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while collected < target_steps:
            if attempts >= max_attempts:
                raise RuntimeError(
                    "DAgger collection could not reach its target after scene retries"
                )
            jobs = [
                (
                    str(model_path), 50.0, seed_start + attempts + index,
                    episode_steps, env_kwargs, True,
                )
                for index in range(batch_size)
            ]
            batch = list(pool.map(_collect_dagger_job, jobs))
            attempts += len(jobs)
            for episode in batch:
                if episode is None:
                    continue
                episodes.append(episode)
                collected += len(episode["actions"])
            print(
                f"DAgger collection: {collected}/{target_steps} steps, "
                f"{len(episodes)} episodes, {attempts} attempts",
                flush=True,
            )
    return episodes


def _make_residual_model(source, env, residual_scale):
    model = ResidualPPO(
        BoundedActorCriticPolicy,
        env,
        device="cpu",
        seed=17,
        verbose=0,
        n_steps=8,
        batch_size=8,
        policy_kwargs={
            "net_arch": [256, 256],
            "features_extractor_class": SonarCNNFeaturesExtractor,
            "features_extractor_kwargs": {"features_dim": 256},
            "log_std_init": float(source.policy.log_std.detach().mean().cpu()),
            "residual_scale": residual_scale,
            "residual_mlp": True,
        },
    )
    copied, skipped = _copy_compatible_policy_state(source, model)
    if not all(name.startswith("residual_action_net.") for name in skipped):
        raise RuntimeError(f"unexpected policy tensors skipped while copying BC: {skipped}")
    with torch.no_grad():
        output_layer = model.policy.residual_action_net[-1]
        output_layer.weight.zero_()
        output_layer.bias.zero_()
    model.policy.set_bc_mode(False)
    for parameter in model.policy.parameters():
        parameter.requires_grad_(False)
    model.policy.residual_action_net.requires_grad_(True)
    return model, copied


def _fit_residual(model, train_data, val_data, sample_weights, epochs,
                  batch_size, learning_rate, action_weights, eval_env,
                  eval_episodes, eval_seed, eval_speed):
    policy = model.policy
    device = next(policy.parameters()).device
    targets = torch.as_tensor(train_data["actions"], dtype=torch.float32, device=device)
    weights = torch.as_tensor(sample_weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(
        policy.residual_action_net.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    action_weights = torch.as_tensor(action_weights, dtype=torch.float32, device=device)
    random = np.random.default_rng(17)
    best_state = None
    best_eval = None
    best_key = None
    history = []
    policy.set_training_mode(True)
    for epoch in range(epochs):
        permutation = random.permutation(len(targets))
        losses = []
        for start in range(0, len(permutation), batch_size):
            indices = permutation[start:start + batch_size]
            observations = {
                key: torch.as_tensor(
                    train_data["observations"][key][indices],
                    dtype=torch.float32,
                    device=device,
                )
                for key in train_data["observations"]
            }
            batch_indices = torch.as_tensor(indices, dtype=torch.long, device=device)
            mean = policy.get_distribution(observations).distribution.mean
            prediction = torch.tanh(mean)
            squared_error = action_weights * (prediction - targets[batch_indices]) ** 2
            loss = (squared_error * weights[batch_indices, None]).sum() / (
                weights[batch_indices].sum() * squared_error.shape[1]
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.residual_action_net.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        policy.set_training_mode(False)
        with torch.no_grad():
            val_losses = []
            for start in range(0, len(val_data["actions"]), batch_size):
                stop = start + batch_size
                observations = {
                    key: torch.as_tensor(
                        val_data["observations"][key][start:stop],
                        dtype=torch.float32,
                        device=device,
                    )
                    for key in val_data["observations"]
                }
                target = torch.as_tensor(val_data["actions"][start:stop], device=device)
                prediction = torch.tanh(policy.get_distribution(observations).distribution.mean)
                val_losses.append(float(torch.mean(
                    action_weights * (prediction - target) ** 2
                ).cpu()))
        policy.set_training_mode(True)
        evaluation = _evaluate(model, eval_env, eval_episodes, eval_seed, (eval_speed,))
        key = (evaluation["success_rate"], -evaluation["collision_rate"], -float(np.mean(val_losses)))
        if best_key is None or key > best_key:
            best_key = key
            best_eval = evaluation
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in policy.state_dict().items()
            }
        history.append({
            "epoch": epoch + 1,
            "train_action_mse": float(np.mean(losses)),
            "validation_action_mse": float(np.mean(val_losses)),
            "evaluation": evaluation,
        })
        print(
            f"Residual epoch {epoch + 1}/{epochs}: "
            f"train MSE={np.mean(losses):.6f}, "
            f"val MSE={np.mean(val_losses):.6f}, "
            f"success={evaluation['success_rate']:.0%}, "
            f"collision={evaluation['collision_rate']:.0%}",
            flush=True,
        )
    if best_state is not None:
        policy.load_state_dict(best_state)
    policy.set_training_mode(True)
    return {
        "epochs": epochs,
        "best_evaluation": best_eval,
        "history": history,
        "best_success_rate": best_key[0] if best_key else None,
    }


def _init_evaluation(config, paths):
    global _eval_env, _eval_models
    _eval_env = _make_env(config, config["episode_steps"])
    _eval_models = {name: PPO.load(path, device="cpu") for name, path in paths.items()}


def _evaluate_seed(seed):
    rows = {}
    for name, model in _eval_models.items():
        rows[name] = run_episode(_eval_env, model, seed, 50.0, 5.0)[0]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--bc-steps", type=int, default=100_000)
    parser.add_argument("--dagger-steps", type=int, default=20_000)
    parser.add_argument("--dagger-weight", type=float, default=4.0)
    parser.add_argument("--danger-multiplier", type=float, default=3.0)
    parser.add_argument("--residual-scale", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--eval-episodes", type=int, default=40)
    args = parser.parse_args()
    if args.workers < 1 or args.bc_steps < 1 or args.dagger_steps < 1:
        parser.error("workers, bc-steps, and dagger-steps must be positive")

    cfg = _load_config(args.source_model)
    args.output.mkdir(parents=True, exist_ok=False)
    run_path = args.output / "run.json"
    run = {
        "algorithm": "residual_bc_dagger",
        "training_status": "collecting_bc",
        "source_model": str(args.source_model.resolve()),
        "settings": vars(args),
    }
    run_path.write_text(json.dumps(run, indent=2, default=str) + "\n")

    env_kwargs = _environment_kwargs(cfg, cfg["episode_steps"])
    env_kwargs.pop("max_steps")
    env_kwargs.update(use_dijkstra=True, build_teacher_path=True)
    bc_data = collect_teacher_dataset(
        args.bc_steps, 520_000_000, (50.0,), cfg["episode_steps"],
        workers=args.workers, env_kwargs=env_kwargs,
    )
    val_data = collect_teacher_dataset(
        max(10_000, args.bc_steps // 5), 520_100_000, (50.0,), cfg["episode_steps"],
        workers=args.workers, env_kwargs=env_kwargs,
    )
    run["bc_steps_collected"] = bc_data["steps"]
    run["validation_steps_collected"] = val_data["steps"]
    run["training_status"] = "collecting_dagger"
    run_path.write_text(json.dumps(run, indent=2, default=str) + "\n")

    episodes = _collect_dagger_episodes(
        args.source_model, args.dagger_steps, 520_200_000,
        cfg["episode_steps"], env_kwargs, args.workers,
    )
    dagger_data = _episodes_to_dataset(episodes)
    lookahead_steps = round(4.0 / cfg["dt"])
    danger = np.concatenate([
        _danger_samples(ep["clearance_m"], 5.0, lookahead_steps)
        for ep in episodes
    ])
    if len(dagger_data["actions"]) > args.dagger_steps:
        keep = np.arange(args.dagger_steps)
        dagger_data = {
            "observations": {key: value[keep] for key, value in dagger_data["observations"].items()},
            "actions": dagger_data["actions"][keep],
        }
        danger = danger[keep]
    run["dagger_steps_collected"] = len(dagger_data["actions"])
    run["dagger_danger_steps"] = int(danger.sum())
    run["training_status"] = "training_residual_head"
    run_path.write_text(json.dumps(run, indent=2, default=str) + "\n")

    train_data = _merge_datasets(bc_data, dagger_data)
    sample_weights = np.concatenate([
        np.ones(len(bc_data["actions"]), dtype=np.float32),
        args.dagger_weight * np.where(danger, args.danger_multiplier, 1.0),
    ])
    eval_env = DummyVecEnv([partial(_make_env, cfg, cfg["episode_steps"])])
    source = PPO.load(args.source_model, device="cpu")
    model, copied = _make_residual_model(source, eval_env, args.residual_scale)
    stats = _fit_residual(
        model, train_data, val_data, sample_weights, args.epochs, args.batch_size,
        args.learning_rate, (1.0, 2.0, 4.0), eval_env, args.eval_episodes, 1_030_000_000, 50.0,
    )
    residual_path = args.output / "residual_model.zip"
    model.save(residual_path.with_suffix(""))
    source_path = args.output / "source_v2.zip"
    source.save(source_path.with_suffix(""))
    run["copied_policy_tensors"] = len(copied)
    run["training"] = stats
    run["training_status"] = "evaluating"
    run_path.write_text(json.dumps(run, indent=2, default=str) + "\n")
    eval_env.close()

    paths = {"v2": source_path, "residual": residual_path}
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_evaluation,
        initargs=(cfg, paths),
    ) as pool:
        paired = list(pool.map(_evaluate_seed, range(1_030_100_000, 1_030_100_120)))
    summary = {}
    for name in paths:
        summary[name] = write_metrics(
            args.output / "test" / f"{name}.csv",
            [row[name] for row in paired],
        )[0]
    summary["residual_vs_v2"] = paired_outcomes(
        (row["v2"], row["residual"]) for row in paired
    )[0]
    (args.output / "test" / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    run["test_summary"] = summary
    run["training_status"] = "completed"
    run_path.write_text(json.dumps(run, indent=2, default=str) + "\n")
    print("Residual training completed", summary, flush=True)


if __name__ == "__main__":
    main()
