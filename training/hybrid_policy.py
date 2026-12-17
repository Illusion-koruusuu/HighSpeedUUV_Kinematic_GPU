"""Hybrid terminal controller: PPO for long range, PID/pursuit inside 30 m."""
import numpy as np


class HybridModel:
    def __init__(self, model, terminal_distance=30.0, goal_radius=15.0,
                 max_decel=3.0):
        self.model = model
        self.policy = model.policy
        self.terminal_distance = float(terminal_distance)
        self.goal_radius = float(goal_radius)
        self.max_decel = float(max_decel)

    def predict(self, observation, state=None, episode_start=None,
                deterministic=True):
        action, _ = self.model.predict(
            observation, state=state, episode_start=episode_start,
            deterministic=deterministic,
        )
        target = np.asarray(observation["target"], dtype=np.float32)
        motion = np.asarray(observation["motion"], dtype=np.float32)
        distance = float(target[3]) * 1000.0
        if distance > self.terminal_distance:
            return action, None

        speed = float(motion[0])
        cruise = float(motion[1])
        speed_min = float(motion[2])
        speed_max = float(motion[3])
        yaw_rate = float(motion[4])
        pitch_rate = float(motion[6])
        yaw_error = float(target[1])
        pitch_error = float(target[0])

        yaw = np.clip(2.5 * yaw_error - 0.30 * yaw_rate, -1.0, 1.0)
        pitch = np.clip(3.0 * pitch_error - 0.35 * pitch_rate, -1.0, 1.0)
        brake = np.sqrt(max(
            2.0 * self.max_decel * (distance - self.goal_radius), 0.0
        ))
        desired = min(cruise, brake)
        desired = float(np.clip(desired, speed_min, speed_max))
        speed_action = (
            2.0 * (desired - speed_min)
            / max(speed_max - speed_min, 1e-6) - 1.0
        )
        action = np.array([
            np.clip(speed_action, -1.0, 1.0), yaw, pitch,
        ], dtype=np.float32)
        return action, None
