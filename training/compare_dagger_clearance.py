"""Run one paired DAgger experiment from a trained seabed BC policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from training.dagger import collect_dagger_episode
from training.evaluate import (
    _environment_kwargs, _load_config, _make_env, paired_outcomes, run_episode, write_metrics,
)
from training.train import behavior_clone


def _collect_job(job):
    return collect_dagger_episode(job, record_clearance=True)


def _dataset(episodes):
    return {
        "observations": {
            key: np.concatenate([episode["observations"][key] for episode in episodes])
            for key in episodes[0]["observations"]
        },
        "actions": np.concatenate([episode["actions"] for episode in episodes]),
    }


def _danger_samples(clearance, threshold, lookahead_steps):
    """Mark actions leading to low clearance within the lookahead window."""
    indices = np.arange(len(clearance))
    nearest = np.minimum.accumulate(
        np.where(clearance < threshold, indices, len(clearance) + lookahead_steps)[::-1]
    )[::-1]
    return nearest - indices <= lookahead_steps


def _init_evaluation(config, model_paths):
    global eval_env, eval_models
    torch.set_num_threads(1)
    eval_env = _make_env(config, config["episode_steps"])
    eval_models = {name: PPO.load(path, device="cpu") for name, path in model_paths.items()}


def _evaluate_seed(seed):
    rows = {}
    for name, model in eval_models.items():
        row, trajectory = run_episode(eval_env, model, seed, 50.0, 5.0)
        distance = np.linalg.norm(np.asarray(trajectory["position"]) - trajectory["goal"], axis=1)
        row["timeout_within20"] = int(bool(row["timeout"]) and distance.min() <= 20.0)
        rows[name] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    cfg = _load_config(args.model)
    bc_info = cfg.get("bc_info", {})
    cfg.update(sensor_backend="cpu", sensor_device="cpu", ppo_uses_dijkstra=False,
               ppo_reward_mode="euclidean")
    settings = {
        "train_seeds": [510_000_000, 510_000_036],
        "validation_seeds": [510_100_000, 510_100_008],
        "development_seeds": [1_010_000_000, 1_010_000_040],
        "test_seeds": [1_020_000_000, 1_020_000_120],
        "near_goal_distance_m": bc_info["near_goal_distance_m"],
        "near_goal_weight": bc_info["near_goal_weight"],
        "action_weights": [
            bc_info["action_weights"][key] for key in ("speed", "yaw", "pitch")
        ],
        "clearance_threshold_m": 5.0,
        "lookahead_s": 4.0,
        "danger_multiplier": 3.0,
        "epochs": 2,
        "batch_size": 128,
        "learning_rate": 0.0001,
        "seed": 17,
        "training_device": args.device,
        "source_model": str(args.model.resolve()),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    run_path = args.output / "run.json"
    run = {**cfg, "training_status": "collecting", "dagger_clearance_experiment": settings}
    run_path.write_text(json.dumps(run, indent=2) + "\n")

    env_kwargs = _environment_kwargs(cfg, cfg["episode_steps"])
    env_kwargs.pop("max_steps")
    env_kwargs.update(use_dijkstra=True, build_teacher_path=True)
    seed_ranges = [range(*settings[key]) for key in ("train_seeds", "validation_seeds")]
    jobs = [(args.model, 50.0, seed, cfg["episode_steps"], env_kwargs, True)
            for seeds in seed_ranges for seed in seeds]
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        episodes = list(pool.map(_collect_job, jobs))
    train_episodes = episodes[:len(seed_ranges[0])]
    train_data = _dataset(train_episodes)
    val_data = _dataset(episodes[len(seed_ranges[0]):])
    lookahead_steps = round(settings["lookahead_s"] / cfg["dt"])
    danger = np.concatenate([
        _danger_samples(ep["clearance_m"], settings["clearance_threshold_m"], lookahead_steps)
        for ep in train_episodes
    ])
    del episodes, train_episodes
    multiplier = np.where(danger, settings["danger_multiplier"], 1.0)
    run["train_steps"] = len(danger)
    run["danger_steps"] = int(danger.sum())
    run["validation_steps"] = len(val_data["actions"])
    run["training_status"] = "training"
    run_path.write_text(json.dumps(run, indent=2) + "\n")
    print(f"Collected {len(danger)} transitions, {danger.sum()} marked for extra weight", flush=True)

    paths = {"v2": args.model}
    run["training"] = {}
    torch.set_num_threads(min(6, args.workers))
    for name, weights in (("control", None), ("weighted", multiplier)):
        print(f"Training {name}", flush=True)
        model = PPO.load(args.model, device=args.device)
        dev_env = DummyVecEnv([partial(_make_env, cfg, cfg["episode_steps"])])
        try:
            stats = behavior_clone(
                model, train_data, val_data, chunk_size=settings["batch_size"],
                epochs=settings["epochs"], learning_rate=settings["learning_rate"],
                seed=settings["seed"], eval_env=dev_env, eval_speeds_knots=(50.0,),
                eval_episodes=40, eval_interval=settings["epochs"], patience=1,
                eval_seed=settings["development_seeds"][0], action_weights=settings["action_weights"],
                near_goal_distance=settings["near_goal_distance_m"],
                near_goal_weight=settings["near_goal_weight"], sample_weight_multiplier=weights,
            )
        finally:
            dev_env.close()
        paths[name] = args.output / f"{name}.zip"
        model.save(paths[name])
        run["training"][name] = stats
        run_path.write_text(json.dumps(run, indent=2) + "\n")
    del train_data, val_data
    torch.set_num_threads(1)

    for split in ("development", "test"):
        print(f"Running paired {split} evaluation", flush=True)
        # Spawn fresh subprocesses after running multithreaded PyTorch training.
        from multiprocessing import get_context
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                 initializer=_init_evaluation, initargs=(cfg, paths)) as pool:
            paired = list(pool.map(_evaluate_seed, range(*settings[f"{split}_seeds"])))
        summary = {}
        for name in paths:
            metrics = write_metrics(args.output / split / f"{name}.csv", [pair[name] for pair in paired])[0]
            metrics["near_goal_timeouts"] = sum(pair[name]["timeout_within20"] for pair in paired)
            summary[name] = metrics
        for reference in ("v2", "control"):
            summary[f"weighted_vs_{reference}"] = paired_outcomes(
                (pair[reference], pair["weighted"]) for pair in paired
            )[0]
        (args.output / split / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(split, {name: [summary[name][key] for key in ("success_rate", "collision_rate", "timeout_rate")]
                      for name in paths}, flush=True)
    run["training_status"] = "completed"
    run_path.write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    main()
