"""Compare CPU and GPU sensor backends using identical kinematic scenes."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from kinematic_uuv.env import KinematicUUVEnv
from kinematic_uuv.teacher import teacher_action


def benchmark_backend(backend, sensor_device, steps, warmup, seed,
                      terrain_resolution=20.0, min_terrain_peaks=18,
                      max_terrain_peaks=30):
    env = KinematicUUVEnv(
        max_steps=steps + warmup + 10,
        terrain_resolution=terrain_resolution,
        terrain_peak_count_range=(
            min_terrain_peaks,
            max_terrain_peaks,
        ),
        sensor_backend=backend,
        sensor_device=sensor_device,
    )
    try:
        observation, _ = env.reset(seed=seed)
        for _ in range(warmup):
            observation, _, terminated, truncated, _ = env.step(
                teacher_action(
                    env.teacher_observation(),
                    env.teacher_path_observation(),
                    sonar_range_max=env.sonar_range_max,
                )
            )
            if terminated or truncated:
                observation, _ = env.reset(seed=seed)
        use_cuda = backend == "gpu" and torch.device(sensor_device).type == "cuda"
        if use_cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        completed = 0
        for _ in range(steps):
            observation, _, terminated, truncated, _ = env.step(
                teacher_action(
                    env.teacher_observation(),
                    env.teacher_path_observation(),
                    sonar_range_max=env.sonar_range_max,
                )
            )
            completed += 1
            if terminated or truncated:
                observation, _ = env.reset(seed=seed)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
    finally:
        env.close()
    return {
        "sensor_backend": backend,
        "sensor_device": sensor_device if backend == "gpu" else "cpu",
        "terrain_resolution_m": terrain_resolution,
        "terrain_peak_range": [min_terrain_peaks, max_terrain_peaks],
        "steps": completed,
        "elapsed_s": elapsed,
        "steps_per_s": completed / max(elapsed, 1e-9),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain-resolution", type=float, default=20.0)
    parser.add_argument("--min-terrain-peaks", type=int, default=18)
    parser.add_argument("--max-terrain-peaks", type=int, default=30)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--sensor-device", default="cuda")
    parser.add_argument("--output", type=Path,
                        default=Path("runs/sensor_benchmark"))
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.min_terrain_peaks) < 0:
        parser.error("steps, warmup and terrain peaks must be nonnegative")
    if args.max_terrain_peaks < args.min_terrain_peaks:
        parser.error("invalid terrain peak range")
    if args.terrain_resolution <= 0.0:
        parser.error("terrain-resolution must be positive")

    results = []
    for backend in ("cpu", "gpu"):
        print(f"Benchmarking sensor backend: {backend}", flush=True)
        results.append(benchmark_backend(
            backend,
            args.sensor_device,
            args.steps,
            args.warmup,
            args.seed,
            terrain_resolution=args.terrain_resolution,
            min_terrain_peaks=args.min_terrain_peaks,
            max_terrain_peaks=args.max_terrain_peaks,
        ))
    cpu_fps = results[0]["steps_per_s"]
    for result in results:
        result["speedup_vs_cpu"] = result["steps_per_s"] / max(cpu_fps, 1e-9)
    args.output.mkdir(parents=True, exist_ok=True)
    json_path = args.output / "sensor_benchmark.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    csv_path = args.output / "sensor_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for result in results:
        print(
            f"{result['sensor_backend']}: {result['steps_per_s']:.2f} steps/s, "
            f"speedup={result['speedup_vs_cpu']:.2f}x"
        )
    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()

