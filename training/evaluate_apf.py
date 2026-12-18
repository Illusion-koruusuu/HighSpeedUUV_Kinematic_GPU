"""Evaluate the classic APF baseline on the same 500 test terrains."""
import json
from pathlib import Path

import numpy as np

from kinematic_uuv.env import KNOT_MPS, KinematicUUVEnv
from training.apf import ApfModel
from training.evaluate import _environment_kwargs, _load_config

CONFIG = Path("output_model/seabed_largeauv_ppo_v5/run.json")
OUTPUT = Path("output_model/apf_baseline_v1")
EPISODES = 500
SEED = 4000
SPEED_KNOTS = 70.0
EPISODE_STEPS = 1000


def main():
    config = _load_config(CONFIG)
    env_kwargs = _environment_kwargs(config, EPISODE_STEPS)
    env_kwargs.update(
        use_dijkstra=False,
        build_teacher_path=False,
        reward_mode="euclidean",
        sensor_backend="cpu",
        sensor_device="cpu",
    )
    model = ApfModel(
        range_min=1.0,
        range_max=float(env_kwargs.get("sonar_range_max", 300.0)),
    )
    rows = []
    for seed in range(SEED, SEED + EPISODES):
        env = KinematicUUVEnv(**env_kwargs)
        env.cruise_speed_override = SPEED_KNOTS * KNOT_MPS
        try:
            observation, _ = env.reset(seed=seed)
            depth_errors = []
            while True:
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, info = env.step(action)
                depth_errors.append(float(
                    info.get("depth_hold_error_m", 0.0)
                ))
                if terminated or truncated:
                    break
            success = bool(info["reached"])
            collision = bool(info["collision"])
            out_of_bounds = bool(info["out_of_bounds"])
            timeout = not (success or collision or out_of_bounds)
            rows.append({
                "seed": seed,
                "success": int(success),
                "collision": int(collision),
                "out_of_bounds": int(out_of_bounds),
                "timeout": int(timeout),
                "final_distance_m": float(info.get("distance_to_goal", 0.0)),
                "mean_depth_error_m": float(np.mean(depth_errors)),
            })
        finally:
            env.close()
        if (seed - SEED + 1) % 50 == 0:
            print(f"APF eval {seed - SEED + 1}/{EPISODES}", flush=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": "APF",
        "episodes": EPISODES,
        "seed_start": SEED,
        "target_speed_knots": SPEED_KNOTS,
        "episode_steps": EPISODE_STEPS,
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "collision_rate": float(np.mean([r["collision"] for r in rows])),
        "out_of_bounds_rate": float(np.mean([r["out_of_bounds"] for r in rows])),
        "timeout_rate": float(np.mean([r["timeout"] for r in rows])),
        "mean_final_distance_m": float(np.mean([r["final_distance_m"] for r in rows])),
        "mean_depth_error_m": float(np.mean([r["mean_depth_error_m"] for r in rows])),
        "rows": rows,
    }
    (OUTPUT / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
