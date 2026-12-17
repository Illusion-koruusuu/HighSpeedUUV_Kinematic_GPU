"""Failure-replay DAgger: retrain BC on states where the PPO policy collides.

Usage:
  python -m training.collision_replay --student-model <v30 best_model.zip> \
      --bc-model <extreme bc_model.zip> --config-run <v30 run.json> \
      --output output_model/seabed_bc_70_replay
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from kinematic_uuv.checkpoint import load_ppo
from kinematic_uuv.env import KNOT_MPS, KinematicUUVEnv
from training.dagger import collect_dagger_dataset
from training.evaluate import _environment_kwargs
from training.train import _evaluate_gpu, behavior_clone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-model", type=Path, required=True)
    parser.add_argument("--bc-model", type=Path, required=True)
    parser.add_argument("--config-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--val-steps", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--eval-seed", type=int, default=500000)
    parser.add_argument("--speed-knots", type=float, default=70.0)
    parser.add_argument("--collision-near-distance", type=float, default=15.0)
    parser.add_argument("--collision-near-weight", type=float, default=4.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = json.loads(args.config_run.read_text(encoding="utf-8"))
    env_kwargs = _environment_kwargs(config, 800)
    # KinematicUUVEnv takes max_steps explicitly in the DAgger workers and
    # GpuTerrainVectorEnv takes cruise_speed_range explicitly in the evaluator.
    evaluator_kwargs = dict(env_kwargs)
    evaluator_kwargs.pop("cruise_speed_range", None)
    evaluator_kwargs.pop("max_steps", None)
    eval_kwargs = dict(env_kwargs)
    eval_kwargs["sensor_backend"] = "cpu"
    eval_kwargs["sensor_device"] = "cpu"

    bc_kwargs = dict(env_kwargs)
    bc_kwargs.pop("max_steps", None)
    bc_kwargs.update(
        use_dijkstra=True,
        build_teacher_path=True,
        reward_mode="euclidean",
        sensor_backend="cpu",
        sensor_device="cpu",
    )

    print("Collecting failure-replay train data...", flush=True)
    train_data = collect_dagger_dataset(
        args.student_model,
        args.steps,
        seed_start=30_000_000,
        speeds_knots=[args.speed_knots],
        episode_steps=800,
        workers=args.workers,
        env_kwargs=bc_kwargs,
        deterministic=True,
        record_clearance=True,
    )
    print("Collecting failure-replay validation data...", flush=True)
    val_data = collect_dagger_dataset(
        args.student_model,
        args.val_steps,
        seed_start=40_000_000,
        speeds_knots=[args.speed_knots],
        episode_steps=800,
        workers=args.workers,
        env_kwargs=bc_kwargs,
        deterministic=True,
        record_clearance=True,
    )
    clearance = train_data.get("clearance_m")
    if clearance is not None:
        print(
            f"Collected clearance: mean={clearance.mean():.1f} m, "
            f"<{args.collision_near_distance:.0f} m ratio="
            f"{np.mean(clearance <= args.collision_near_distance):.1%}",
            flush=True,
        )

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.config_run, output / "run.json")

    device = torch.device(args.device)
    model = load_ppo(args.bc_model, device=str(device))
    eval_env = DummyVecEnv([lambda: KinematicUUVEnv(**eval_kwargs)])

    def evaluator(candidate):
        return _evaluate_gpu(
            candidate,
            args.eval_episodes,
            args.eval_seed,
            [args.speed_knots],
            800,
            evaluator_kwargs,
            device,
        )

    info = behavior_clone(
        model,
        train_data,
        val_data,
        chunk_size=2048,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=2026,
        eval_env=eval_env,
        eval_speeds_knots=[args.speed_knots],
        eval_episodes=args.eval_episodes,
        eval_interval=2,
        patience=2,
        eval_seed=args.eval_seed,
        action_weights=(1.0, 2.0, 4.0),
        near_goal_distance=100.0,
        near_goal_weight=2.5,
        evaluator=evaluator,
        collision_near_distance=args.collision_near_distance,
        collision_near_weight=args.collision_near_weight,
    )
    eval_env.close()
    model.save(str(output / "bc_model"))
    evaluation = info.get("selected_evaluation", {})
    print(
        "Failure-replay BC: success="
        f"{evaluation.get('success_rate', float('nan')):.1%}, "
        f"collision={evaluation.get('collision_rate', float('nan')):.1%}, "
        f"best_epoch={info.get('best_epoch')}",
        flush=True,
    )
    (output / "bc_replay_info.json").write_text(
        json.dumps(
            {
                "student_model": str(args.student_model),
                "bc_model": str(args.bc_model),
                "config_run": str(args.config_run),
                "steps": args.steps,
                "val_steps": args.val_steps,
                "collision_near_distance": args.collision_near_distance,
                "collision_near_weight": args.collision_near_weight,
                "evaluation": evaluation,
                "info": info,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
