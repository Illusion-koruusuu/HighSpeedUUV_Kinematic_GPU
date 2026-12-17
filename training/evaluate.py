"""Evaluate seabed-terrain UUV policies with depth-hold metrics."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from kinematic_uuv.checkpoint import load_ppo
from kinematic_uuv.env import KNOT_MPS, KinematicUUVEnv
from kinematic_uuv.runtime import configure_torch, resolve_device


SUPPORTED_OBSERVATION = "kinematic_sonar_lstm_seabed_v4"


def _load_config(model_path):
    path = model_path.parent / "run.json"
    if not path.is_file():
        raise FileNotFoundError(f"run.json not found next to model: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _environment_kwargs(config, episode_steps):
    bounds = config.get("planning_bounds_m")
    train_args = config.get("training_args", {})

    def _scalar(flat_key, arg_key, default):
        if flat_key in config:
            return config[flat_key]
        return train_args.get(arg_key, default)

    def _range(flat_key, min_key, max_key, default):
        if flat_key in config:
            return tuple(config[flat_key])
        return (
            train_args.get(min_key, default[0]),
            train_args.get(max_key, default[1]),
        )

    kwargs = dict(
        terrain_resolution=config.get("terrain_resolution_m", 10.0),
        terrain_peak_count_range=tuple(
            config.get("terrain_peak_count_range", [60, 90])
        ),
        terrain_base_height_range=tuple(
            config.get("terrain_base_height_range_m", [2.0, 15.0])
        ),
        terrain_max_height=config.get("terrain_max_height_m", 280.0),
        terrain_safety_margin=config.get("terrain_safety_margin_m", 20.0),
        terrain_goal_clearance=config.get(
            "terrain_goal_clearance_m", 40.0
        ),
        terrain_cruise_height=config.get(
            "terrain_cruise_height_m", 60.0
        ),
        terrain_follow_height=config.get(
            "terrain_follow_height_m", 0.0
        ),
        planner_mode=config.get("planner_mode", "hybrid"),
        terrain_peak_sigma_range=_range(
            "terrain_peak_sigma_range",
            "terrain_peak_sigma_min",
            "terrain_peak_sigma_max",
            (30.0, 120.0),
        ),
        terrain_peak_amplitude_range=_range(
            "terrain_peak_amplitude_range",
            "terrain_peak_amplitude_min",
            "terrain_peak_amplitude_max",
            (0.45, 1.0),
        ),
        terrain_roughness_scale=_scalar(
            "terrain_roughness_scale", "terrain_roughness_scale", 3.2
        ),
        goal_depth_offset=_scalar(
            "goal_depth_offset_m", "goal_depth_offset", 40.0
        ),
        current_speed_max=_scalar(
            "current_speed_max_mps", "current_speed_max", 2.8
        ),
        sonar_noise_std=_scalar(
            "sonar_noise_std", "sonar_noise_std", 0.055
        ),
        sonar_range_max=_scalar(
            "sonar_range_max_m", "sonar_range_max", 300.0
        ),
        use_privileged=config.get("use_privileged", False),
        actuator_tau=_scalar("actuator_tau_s", "actuator_tau", 0.45),
        actuator_noise_std=_scalar(
            "actuator_noise_std", "actuator_noise_std", 0.018
        ),
        nav_noise_scale=_scalar(
            "nav_noise_scale", "nav_noise_scale", 1.75
        ),
        sonar_dropout=_scalar(
            "sonar_dropout", "sonar_dropout", 0.18
        ),
        collision_penalty=_scalar(
            "collision_penalty", "collision_penalty", 200.0
        ),
        timeout_penalty=_scalar(
            "timeout_penalty", "timeout_penalty", 150.0
        ),
        depth_hold_weight=config.get("depth_hold_weight", 0.2),
        depth_hold_scale=config.get("depth_hold_scale_m", 30.0),
        dt=config.get("dt", 0.1),
        max_steps=episode_steps,
        terminal_timeout=config.get("terminal_timeout", False),
        speed_min=config.get("speed_min_mps", 1.0),
        speed_max=config.get("speed_max_mps", 70.0 * KNOT_MPS),
        cruise_speed_range=tuple(config.get(
            "cruise_speed_range_mps", [5.0 * KNOT_MPS, 50.0 * KNOT_MPS]
        )),
        max_accel=config.get("max_accel_mps2", 2.5),
        max_decel=config.get("max_decel_mps2", 3.0),
        max_yaw_rate=config.get("max_yaw_rate_rad_s", 1.2),
        max_yaw_accel=config.get("max_yaw_accel_rad_s2", 1.2),
        max_lat_accel=config.get("max_lat_accel_mps2", 20.0),
        min_turn_radius=config.get("min_turn_radius_m", 25.0),
        max_pitch_rate=config.get("max_pitch_rate_rad_s", 0.20),
        max_pitch=config.get("max_pitch_rad", 0.35),
        uuv_length=config.get("uuv_length_m", 34.69),
        uuv_diameter=config.get("uuv_diameter_m", 2.98),
        uuv_displacement=config.get("uuv_displacement_m3", 209.0),
        goal_radius=config.get("goal_radius_m", 15.0),
        terminal_speed_weight=config.get("terminal_speed_weight", 1.0),
        terminal_alignment_weight=config.get(
            "terminal_alignment_weight", 0.4
        ),
        terminal_potential_scale=config.get(
            "terminal_potential_scale", 40.0
        ),
        sensor_backend=config.get("sensor_backend", "cpu"),
        sensor_device=config.get("sensor_device", "cuda"),
        goal_distance_range=tuple(config.get(
            "goal_distance_range_m", [2200.0, 3400.0]
        )),
        dijkstra_resolution=config.get("dijkstra_resolution_m", 20.0),
        use_dijkstra=config.get(
            "ppo_uses_dijkstra", config.get("use_dijkstra", False)
        ),
        build_teacher_path=False,
        reward_mode=config.get("ppo_reward_mode", "euclidean"),
        dijkstra_potential_scale=config.get(
            "dijkstra_potential_scale", 100.0
        ),
        distance_potential_scale=config.get(
            "distance_potential_scale", 250.0
        ),
        reward_gamma=config.get("gamma", 0.999),
        sonar_pool_size=config.get("sonar_pool_size", 0),
        sonar_history_length=config.get("sonar_history_length", 0),
        sonar_history_stride=config.get("sonar_history_stride", 1),
    )
    if bounds is not None:
        kwargs["planning_bounds"] = (bounds[0], bounds[1])
    return kwargs


def _make_env(config, episode_steps):
    return KinematicUUVEnv(**_environment_kwargs(config, episode_steps))


def _save_trajectory(path, record):
    np.savez_compressed(
        path,
        position=np.asarray(record["position"]),
        roll_pitch_yaw=np.asarray(record["roll_pitch_yaw"]),
        speed=np.asarray(record["speed"]),
        actions=np.asarray(record["actions"]),
        yaw_rate=np.asarray(record["yaw_rate"]),
        clearance_m=np.asarray(record["clearance_m"]),
        goal=np.asarray(record["goal"]),
        goal_radius_m=np.asarray(record["goal_radius_m"]),
        uuv_length_m=np.asarray(record["uuv_length_m"]),
        uuv_diameter_m=np.asarray(record["uuv_diameter_m"]),
        uuv_collision_radius_m=np.asarray(
            record["uuv_collision_radius_m"]
        ),
        depth_reference_m=np.asarray(record["depth_reference_m"]),
        cruise_speed_mps=np.asarray(record["cruise_speed_mps"]),
        success=np.asarray(record["success"]),
        seed=np.asarray(record["seed"]),
        target_speed_knots=np.asarray(record["target_speed_knots"]),
        dt=np.asarray(record["dt"]),
        terrain_height=np.asarray(record["terrain_height"]),
        terrain_x=np.asarray(record["terrain_x"]),
        terrain_y=np.asarray(record["terrain_y"]),
    )


def run_episode(env, model, seed, speed_knots, depth_tolerance):
    env.cruise_speed_override = speed_knots * KNOT_MPS
    observation, _ = env.reset(seed=seed)
    position = [env.state["position"].copy()]
    rotation = [[0.0, env.state["pitch"], env.state["yaw"]]]
    speed = [env.state["speed"]]
    actions = []
    yaw_rate = [env.state["yaw_rate"]]
    clearances = [env._body_pose_clearance()]
    depth_errors = []
    max_lat_accel = 0.0
    total_reward = 0.0
    steps = 0
    info = {}
    while True:
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        actions.append(np.asarray(action, dtype=float))
        position.append(env.state["position"].copy())
        rotation.append([0.0, env.state["pitch"], env.state["yaw"]])
        speed.append(env.state["speed"])
        yaw_rate.append(env.state["yaw_rate"])
        clearances.append(float(info["clearance_m"]))
        depth_errors.append(float(info["depth_hold_error_m"]))
        max_lat_accel = max(
            max_lat_accel,
            float(info["speed_mps"]) * abs(float(info["yaw_rate_rad_s"])),
        )
        total_reward += reward
        steps += 1
        if terminated or truncated:
            break

    depth_errors = np.asarray(depth_errors, dtype=float)
    clearances = np.asarray(clearances, dtype=float)
    speed_values = np.asarray(speed, dtype=float)
    result = {
        "target_speed_knots": float(speed_knots),
        "seed": int(seed),
        "success": int(bool(info.get("reached", False))),
        "collision": int(bool(info.get("collision", False))),
        "out_of_bounds": int(bool(info.get("out_of_bounds", False))),
        "timeout": int(info["timeout"]),
        "steps": steps,
        "time_s": steps * env.dt,
        "reward": float(total_reward),
        "final_distance_m": float(
            info.get("distance_to_goal", np.nan)
        ),
        "mean_speed_mps": float(speed_values[1:].mean()),
        "max_speed_mps": float(speed_values.max()),
        "min_clearance_m": float(clearances.min()),
        "mean_depth_error_m": float(depth_errors.mean()),
        "max_depth_error_m": float(depth_errors.max()),
        "final_depth_error_m": float(
            info.get("depth_hold_error_m", np.nan)
        ),
        "depth_rms_m": float(np.sqrt(np.mean(depth_errors ** 2))),
        "depth_band_ratio": float(np.mean(
            depth_errors <= depth_tolerance
        )),
        "max_abs_yaw_rate_rad_s": float(np.max(np.abs(yaw_rate))),
        "max_lat_accel_mps2": max_lat_accel,
        "max_abs_pitch_rad": float(np.max(
            np.abs(np.asarray(rotation)[:, 1])
        )),
        "path_length_m": float(np.linalg.norm(
            np.diff(np.asarray(position), axis=0), axis=1
        ).sum()),
    }
    trajectory = {
        "position": position,
        "roll_pitch_yaw": rotation,
        "speed": speed,
        "actions": actions,
        "yaw_rate": yaw_rate,
        "clearance_m": clearances,
        "goal": env.goal.copy(),
        "goal_radius_m": env.goal_radius,
        "uuv_length_m": env.uuv_length,
        "uuv_diameter_m": env.uuv_diameter,
        "uuv_collision_radius_m": env.uuv_radius,
        "depth_reference_m": env.depth_reference,
        "cruise_speed_mps": env.cruise_speed,
        "success": bool(info.get("reached", False)),
        "seed": seed,
        "target_speed_knots": speed_knots,
        "dt": env.dt,
        **env.terrain.metadata(),
    }
    return result, trajectory


def write_metrics(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    speeds = sorted(set(row["target_speed_knots"] for row in rows))
    summary = []
    for speed in speeds:
        subset = [row for row in rows if row["target_speed_knots"] == speed]
        summary.append({
            "target_speed_knots": speed,
            "episodes": len(subset),
            "success_rate": float(np.mean([row["success"] for row in subset])),
            "collision_rate": float(np.mean([
                row["collision"] for row in subset
            ])),
            "out_of_bounds_rate": float(np.mean([
                row["out_of_bounds"] for row in subset
            ])),
            "timeout_rate": float(np.mean([
                row["timeout"] for row in subset
            ])),
            "mean_time_s": float(np.mean([
                row["time_s"] for row in subset
            ])),
            "mean_speed_mps": float(np.mean([
                row["mean_speed_mps"] for row in subset
            ])),
            "mean_depth_error_m": float(np.mean([
                row["mean_depth_error_m"] for row in subset
            ])),
            "max_depth_error_m": float(np.max([
                row["max_depth_error_m"] for row in subset
            ])),
            "mean_final_depth_error_m": float(np.mean([
                row["final_depth_error_m"] for row in subset
            ])),
            "mean_depth_band_ratio": float(np.mean([
                row["depth_band_ratio"] for row in subset
            ])),
            "min_clearance_m": float(np.min([
                row["min_clearance_m"] for row in subset
            ])),
            "max_lat_accel_mps2": float(np.max([
                row["max_lat_accel_mps2"] for row in subset
            ])),
        })
    return summary


def write_summary(path, summary):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def paired_outcomes(pairs):
    """Count changes on matched terrains separately for each cruise speed."""
    groups = {}
    for baseline, candidate in pairs:
        speed = candidate["target_speed_knots"]
        if (baseline["target_speed_knots"], baseline["seed"]) != (speed, candidate["seed"]):
            raise ValueError("paired episodes must have the same speed and seed")
        counts = groups.setdefault(speed, {
            "target_speed_knots": speed, "episodes": 0,
            "gained_successes": 0, "lost_successes": 0,
            "new_collisions": 0, "avoided_collisions": 0,
        })
        counts["episodes"] += 1
        counts["gained_successes"] += candidate["success"] > baseline["success"]
        counts["lost_successes"] += candidate["success"] < baseline["success"]
        counts["new_collisions"] += candidate["collision"] > baseline["collision"]
        counts["avoided_collisions"] += candidate["collision"] < baseline["collision"]
    return [groups[speed] for speed in sorted(groups)]


def plot_summary(summary, output):
    speeds = [row["target_speed_knots"] for row in summary]
    fig, (success_ax, depth_ax) = plt.subplots(1, 2, figsize=(11, 4.5))
    success_ax.bar(
        speeds,
        [100.0 * row["success_rate"] for row in summary],
        width=0.55,
    )
    success_ax.set_ylim(0, 105)
    success_ax.set_xlabel("Target speed (knots)")
    success_ax.set_ylabel("Success rate (%)")
    success_ax.set_title("Terrain navigation success")
    success_ax.grid(axis="y", alpha=0.25)
    depth_ax.bar(
        speeds,
        [row["mean_depth_error_m"] for row in summary],
        width=0.55,
        color="#d97706",
    )
    depth_ax.set_xlabel("Target speed (knots)")
    depth_ax.set_ylabel("Mean depth error (m)")
    depth_ax.set_title("Depth-hold deviation")
    depth_ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = output / "evaluation.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--baseline-model", type=Path,
                        help="evaluate a reference checkpoint on the same terrains and device")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output_model/terrain_eval"),
    )
    parser.add_argument("--episode-steps", type=int, default=1500)
    parser.add_argument("--episodes-per-speed", type=int, default=100)
    parser.add_argument("--speeds-knots", type=float, nargs="+",
                        default=[50.0])
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument(
        "--save-trajectories",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--depth-tolerance", type=float, default=5.0)
    parser.add_argument(
        "--hybrid-terminal-distance", type=float, default=0.0,
        help="if >0, switch from PPO to a terminal PID inside this distance",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.episodes_per_speed <= 0 or args.episode_steps <= 0:
        parser.error("episode counts must be positive")
    if args.depth_tolerance <= 0.0:
        parser.error("depth-tolerance must be positive")

    config = _load_config(args.model)
    if config.get("observation_type") != SUPPORTED_OBSERVATION:
        parser.error("model is not a seabed-v4 terrain checkpoint")
    device = resolve_device(args.device)
    configure_torch(device)
    env = _make_env(config, args.episode_steps)
    def _spaces_compatible(source, target):
        if source == target:
            return True
        if not (hasattr(source, "spaces") and hasattr(target, "spaces")):
            return False
        return (
            set(target.spaces) - set(source.spaces) == {"privileged"}
            and all(
                source.spaces[key] == target.spaces[key]
                for key in source.spaces
            )
        )

    model = load_ppo(str(args.model), device=str(device))
    if not _spaces_compatible(model.observation_space, env.observation_space):
        raise ValueError("model observation space differs from environment")
    if args.hybrid_terminal_distance > 0.0:
        from training.hybrid_policy import HybridModel
        model = HybridModel(
            model,
            terminal_distance=args.hybrid_terminal_distance,
            goal_radius=env.goal_radius,
            max_decel=env.max_decel,
        )
    baseline = None
    if args.baseline_model is not None:
        baseline = load_ppo(str(args.baseline_model), device=str(device))
        if (not _spaces_compatible(
                baseline.observation_space, env.observation_space)
                or baseline.action_space != env.action_space):
            raise ValueError("baseline observation or action space differs from environment")
        if baseline.observation_space != env.observation_space:
            # Actor-only checkpoints predate the privileged critic field.
            # SB3's obs_to_tensor still validates every env key, so expose the
            # wider space on the loader without feeding it to the actor.
            baseline.observation_space = env.observation_space
            baseline.policy.observation_space = env.observation_space
    args.output.mkdir(parents=True, exist_ok=True)
    csv_dir = args.output / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    trajectory_dir = args.output / "trajectories"
    if args.save_trajectories:
        trajectory_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    baseline_rows = []
    try:
        for speed in args.speeds_knots:
            for episode in range(args.episodes_per_speed):
                seed = args.seed + episode
                result, trajectory = run_episode(
                    env,
                    model,
                    seed,
                    speed,
                    args.depth_tolerance,
                )
                rows.append(result)
                if args.save_trajectories:
                    _save_trajectory(
                        trajectory_dir / f"speed{int(speed)}_seed{seed}.npz",
                        trajectory,
                    )
                if baseline is not None:
                    reference, _ = run_episode(env, baseline, seed, speed, args.depth_tolerance)
                    baseline_rows.append(reference)
                print(
                    f"speed={speed:g} kn seed={seed} "
                    f"success={result['success']} "
                    f"collision={result['collision']} "
                    f"depth={result['mean_depth_error_m']:.2f}m "
                    f"time={result['time_s']:.1f}s "
                    f"final={result['final_distance_m']:.1f}m",
                    flush=True,
                )
    finally:
        env.close()

    csv_path = csv_dir / "evaluation_metrics.csv"
    summary = write_metrics(csv_path, rows)
    write_summary(csv_dir / "evaluation_summary.csv", summary)
    if baseline is not None:
        write_metrics(csv_dir / "baseline_metrics.csv", baseline_rows)
        comparison = paired_outcomes(zip(baseline_rows, rows, strict=True))
        report = {"model": str(args.model), "baseline": str(args.baseline_model),
                  "device": str(device), "sensor_backend": env.sensor_backend,
                  "episode_steps": args.episode_steps, "by_speed": comparison}
        (args.output / "paired_comparison.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        for group in comparison:
            print(f"speed={group['target_speed_knots']:g} kn paired with baseline: "
                  f"gained/lost successes={group['gained_successes']}/{group['lost_successes']}, "
                  f"new/avoided collisions={group['new_collisions']}/{group['avoided_collisions']}")
    (args.output / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    png_path = plot_summary(summary, args.output)
    for row in summary:
        print(
            f"speed={row['target_speed_knots']:g} kn: "
            f"success={row['success_rate']:.0%}, "
            f"collisions={row['collision_rate']:.0%}, "
            f"depth={row['mean_depth_error_m']:.2f}m, "
            f"oob={row['out_of_bounds_rate']:.0%}, "
            f"timeout={row['timeout_rate']:.0%}"
        )
    print(f"Saved {csv_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
