"""Collect teacher corrections on states visited by the current BC policy."""
import functools
import multiprocessing as mp
from contextlib import ExitStack
from traceback import format_exc

import numpy as np
import torch
from stable_baselines3 import PPO

from kinematic_uuv.checkpoint import load_ppo
from kinematic_uuv.env import KNOT_MPS, KinematicUUVEnv
from kinematic_uuv.teacher import teacher_action
from training.teacher_data import compact_student_observation
from training.teacher_data import _is_transient_scene_error


def collect_dagger_episode(job, *, record_clearance=False):
    model_path, speed_knots, seed, episode_steps, env_kwargs, deterministic = job
    torch.set_num_threads(1)
    model = load_ppo(model_path, device="cpu")
    env = KinematicUUVEnv(
        max_steps=episode_steps,
        **(env_kwargs or {}),
    )
    env.cruise_speed_override = float(speed_knots) * KNOT_MPS
    observations = []
    actions = []
    clearances = []
    info = {}
    try:
        observation, _ = env.reset(seed=int(seed))
        while True:
            teacher = teacher_action(
                env.teacher_observation(),
                path=env.teacher_path_observation(),
                sonar_range_max=env.sonar_range_max,
            )
            observations.append(compact_student_observation(observation))
            actions.append(np.asarray(teacher, dtype=np.float32).copy())
            student, _ = model.predict(observation, deterministic=deterministic)
            observation, _, terminated, truncated, info = env.step(student)
            if record_clearance:
                clearances.append(info["clearance_m"])
            if terminated or truncated:
                break
    except RuntimeError as error:
        if _is_transient_scene_error(error):
            return None
        raise
    finally:
        env.close()
    result = {
        "observations": {
            key: np.stack([row[key] for row in observations])
            for key in observations[0]
        },
        "actions": np.asarray(actions, dtype=np.float32),
        "success": bool(info.get("reached", False)),
        "collision": bool(info.get("collision", False)),
        "out_of_bounds": bool(info.get("out_of_bounds", False)),
        "timeout": bool(
            not info.get("reached", False)
            and not info.get("collision", False)
            and not info.get("out_of_bounds", False)
        ),
    }
    if record_clearance:
        result["clearance_m"] = np.asarray(clearances, dtype=np.float32)
    return result


def collect_dagger_dataset(model_path, target_steps, seed_start, speeds_knots,
                           episode_steps=800, workers=4, env_kwargs=None,
                           deterministic=True, record_clearance=False):
    speeds_knots = tuple(float(value) for value in speeds_knots)
    if not speeds_knots:
        raise ValueError("at least one DAgger speed is required")
    workers = max(1, int(workers))
    batch_size = max(4, workers * 2)
    results = []
    collected = 0
    attempts = 0
    max_attempts = max(100, (target_steps // 20) * 4)
    outcomes = {"success": 0, "collision": 0, "out_of_bounds": 0, "timeout": 0}
    context = mp.get_context("spawn")
    pool = context.Pool(workers) if workers > 1 else None
    episode_fn = (
        functools.partial(collect_dagger_episode, record_clearance=True)
        if record_clearance else collect_dagger_episode
    )
    try:
        while collected < target_steps:
            if attempts >= max_attempts:
                raise RuntimeError(
                    "DAgger collection could not reach its target"
                )
            jobs = [
                (
                    str(model_path),
                    speeds_knots[(attempts + index) % len(speeds_knots)],
                    seed_start + attempts + index,
                    episode_steps,
                    env_kwargs or {},
                    bool(deterministic),
                )
                for index in range(batch_size)
            ]
            if pool is None:
                batch = [episode_fn(job) for job in jobs]
            else:
                batch = pool.map(episode_fn, jobs)
            attempts += len(jobs)
            for episode in batch:
                if episode is None:
                    continue
                results.append(episode)
                collected += len(episode["actions"])
                for key in outcomes:
                    outcomes[key] += int(episode[key])
            print(
                f"DAgger collection: {collected}/{target_steps} steps, "
                f"{len(results)} episodes, {attempts} attempts",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return _merge_dagger_results(results, collected, attempts, outcomes)


def _merge_dagger_results(results, collected, attempts, outcomes):
    merged = {
        "observations": {
            key: np.concatenate([episode["observations"][key] for episode in results])
            for key in results[0]["observations"]
        },
        "actions": np.concatenate([episode["actions"] for episode in results]),
        "steps": collected,
        "episodes": len(results),
        "attempts": attempts,
        "outcomes": outcomes,
    }
    if "clearance_m" in results[0]:
        merged["clearance_m"] = np.concatenate(
            [episode["clearance_m"] for episode in results]
        )
    return merged


def _rollout_worker(connection, episode_steps, env_kwargs):
    """Run one environment. The parent owns the student's GPU model."""
    try:
        with connection, ExitStack() as stack:
            env = KinematicUUVEnv(max_steps=episode_steps, **env_kwargs)
            stack.callback(env.close)
            try:
                while True:
                    seed, speed = connection.recv()
                    env.cruise_speed_override = speed * KNOT_MPS
                    observation, _ = env.reset(seed=seed)
                    while True:
                        teacher = teacher_action(
                            env.teacher_observation(),
                            env.teacher_path_observation(),
                            sonar_range_max=env.sonar_range_max,
                        )
                        connection.send(("step", (observation, teacher)))
                        action = connection.recv()
                        observation, _, terminated, truncated, info = env.step(action)
                        if terminated or truncated:
                            connection.send(("done", info))
                            break
            except EOFError:
                return
            except Exception:
                connection.send(("error", format_exc()))
    except (BrokenPipeError, ConnectionResetError):
        return


def _close_worker(connection, process):
    connection.close()
    process.join(timeout=2)
    if process.is_alive():
        process.terminate()
        process.join()


def collect_dagger_dataset_batched(model, target_steps, seed_start, speeds_knots,
                                   episode_steps=800, envs=4, env_kwargs=None,
                                   deterministic=True):
    """Run complete episodes in parallel and batch inference on the policy device."""
    speeds = tuple(speeds_knots)
    if not speeds or min(target_steps, envs, episode_steps) < 1:
        raise ValueError("DAgger needs speeds, positive steps and at least one environment")
    context = mp.get_context("spawn")
    workers = []
    episodes = []
    outcomes = dict.fromkeys(("success", "collision", "out_of_bounds", "timeout"), 0)
    collected = attempts = 0
    # Match the CPU collector's complete groups of jobs and seed order.
    group_size = max(4, envs * 2)
    with ExitStack() as stack:
        for _ in range(envs):
            parent, child = context.Pipe()
            process = context.Process(target=_rollout_worker,
                                      args=(child, episode_steps, env_kwargs or {}))
            process.start()
            child.close()
            stack.callback(_close_worker, parent, process)
            workers.append(parent)
        while collected < target_steps:
            for offset in range(0, group_size, envs):
                active = workers[:min(envs, group_size - offset)]
                rows = {worker: [] for worker in active}
                labels = {worker: [] for worker in active}
                for worker in active:
                    worker.send((seed_start + attempts, speeds[attempts % len(speeds)]))
                    attempts += 1
                while active:
                    observations = []
                    ready = []
                    for worker in active:
                        kind, data = worker.recv()
                        if kind == "error":
                            raise RuntimeError(data)
                        if kind == "done":
                            outcomes["success"] += int(data["reached"])
                            for key in ("collision", "out_of_bounds", "timeout"):
                                outcomes[key] += int(data[key])
                            continue
                        obs, teacher = data
                        observations.append(obs)
                        ready.append(worker)
                        rows[worker].append(compact_student_observation(obs))
                        labels[worker].append(teacher)
                    if ready:
                        batch = {key: np.stack([obs[key] for obs in observations])
                                 for key in observations[0]}
                        actions, _ = model.predict(batch, deterministic=deterministic)
                        for worker, action in zip(ready, actions):
                            worker.send(action)
                    active = ready
                for worker, records in rows.items():
                    episodes.append({
                        "observations": {key: np.stack([r[key] for r in records])
                                         for key in records[0]},
                        "actions": np.asarray(labels[worker], dtype=np.float32),
                    })
                    collected += len(records)
            print(f"DAgger batched collection: {collected}/{target_steps} steps, "
                  f"{attempts} complete episodes", flush=True)
    return _merge_dagger_results(episodes, collected, attempts, outcomes)
