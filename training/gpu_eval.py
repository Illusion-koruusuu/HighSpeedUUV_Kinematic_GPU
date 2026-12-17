"""Shared batched-GPU evaluation utility (Plan A/Plan B core only)."""
import numpy as np

from kinematic_uuv.env import KNOT_MPS
from kinematic_uuv.gpu_batch_env import GpuTerrainVectorEnv


def _evaluation_summary(rows, episodes, speeds_knots,
                        near_miss_threshold=5.0):
    min_clearances = np.asarray([
        row["min_clearance_m"] for row in rows
    ], dtype=np.float64)
    success_mask = np.asarray([bool(row["success"]) for row in rows])
    collision_mask = np.asarray([bool(row["collision"]) for row in rows])
    threshold = float(near_miss_threshold)
    near_miss_mask = (
        (min_clearances > 0.0) & (min_clearances <= threshold)
    )
    success_min = min_clearances[success_mask]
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
        "clearance_safety_distance_m": threshold,
        "mean_min_clearance_m": float(np.mean(min_clearances)),
        "median_min_clearance_m": float(np.median(min_clearances)),
        "min_clearance_p25_m": float(np.quantile(min_clearances, 0.25)),
        "near_miss_rate": float(np.mean(near_miss_mask)),
        "near_miss_count": int(np.sum(near_miss_mask)),
        "success_near_miss_rate": (
            float(np.mean(success_min <= threshold))
            if success_min.size else None
        ),
        "success_mean_min_clearance_m": (
            float(np.mean(success_min)) if success_min.size else None
        ),
        "success_min_clearance_p25_m": (
            float(np.quantile(success_min, 0.25))
            if success_min.size else None
        ),
        "collision_min_clearance_m": (
            float(np.min(min_clearances[collision_mask]))
            if np.any(collision_mask) else None
        ),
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
    return _evaluation_summary(
        rows,
        episodes,
        speeds_knots,
        near_miss_threshold=float(
            env_kwargs.get("progress_safety_hard_distance", 5.0)
        ),
    )

