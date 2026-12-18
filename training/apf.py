"""Classic artificial potential field baseline using only onboard observations.

The APF sees the same noisy dict as the student policy:
  sonar: (B, 6, 12, 48) = front d/hit, left d/hit, right d/hit
  target: (B, 4) = target pitch/yaw error, cruise-speed error, distance/1000
  motion: (B, 8) = speed, cruise, speed_min, speed_max, yaw_rate,
                   pitch, pitch_rate, depth_error/scale
It has no global map and no privileged field.
"""
import numpy as np

RANGE_MIN = 1.0
# Plan B curriculum Stage 10 uses a 300 m sonar range.  Older 70-knot
# experiments used 400 m, so callers must pass the matching range explicitly.
RANGE_MAX = 300.0
D0 = 150.0
GOAL_RADIUS = 15.0
MAX_DECEL = 3.0


def _batch(x):
    return x.ndim > 1


def sonar_distances(sonar, *, range_min=RANGE_MIN, range_max=RANGE_MAX):
    """Decode normalized distance/hit channels into metres."""
    range_min = float(range_min)
    range_max = float(range_max)
    if range_max <= range_min:
        raise ValueError("range_max must exceed range_min")
    sonar = np.asarray(sonar, dtype=np.float32)
    distances = (
        sonar[..., 0::2, :, :] * (range_max - range_min) + range_min
    )
    hits = sonar[..., 1::2, :, :] > 0.5
    return distances, hits


def apf_action(observation, *, range_min=RANGE_MIN, range_max=RANGE_MAX):
    """Compute a classic APF action from one or more observations.

    Coordinates follow the environment's NED convention: positive yaw is a
    turn to the right, positive pitch is nose-down (dive), and positive front
    sonar azimuth points to the vehicle's right.
    """
    range_min = float(range_min)
    range_max = float(range_max)
    if range_max <= range_min:
        raise ValueError("range_max must exceed range_min")
    sonar = np.asarray(observation["sonar"], dtype=np.float32)
    target = np.asarray(observation["target"], dtype=np.float32)
    motion = np.asarray(observation["motion"], dtype=np.float32)
    single = sonar.ndim == 3
    if single:
        sonar = sonar[None]
        target = target[None]
        motion = motion[None]

    d, hit = sonar_distances(
        sonar, range_min=range_min, range_max=range_max
    )
    front_d, left_d, right_d = d[:, 0], d[:, 1], d[:, 2]
    front_hit, left_hit, right_hit = hit[:, 0], hit[:, 1], hit[:, 2]

    elevation = np.deg2rad(np.linspace(-15.0, 15.0, 12))[:, None]
    azimuth = np.deg2rad(np.linspace(-60.0, 60.0, 48))[None, :]
    w = np.clip((D0 - front_d) / D0, 0.0, 1.0) * front_hit
    wsum = w.sum(axis=(1, 2)) + 1e-6
    rep_yaw = -np.sum(w * azimuth, axis=(1, 2)) / wsum
    rep_pitch = -np.sum(w * elevation, axis=(1, 2)) / wsum

    side_w = np.clip((D0 - np.stack([left_d, right_d], axis=1)) / D0,
                     0.0, 1.0)
    side_hit = np.stack([left_hit, right_hit], axis=1)
    side_w = side_w * side_hit
    left_sum = side_w[:, 0].sum(axis=(1, 2))
    right_sum = side_w[:, 1].sum(axis=(1, 2))
    rep_yaw = rep_yaw + 0.8 * (left_sum - right_sum) / (
        left_sum + right_sum + 1e-6
    )

    speed = motion[:, 0]
    cruise = motion[:, 1]
    speed_min = motion[:, 2]
    speed_max = motion[:, 3]
    yaw_rate = motion[:, 4]
    pitch_rate = motion[:, 6]
    distance = target[:, 3] * 1000.0
    target_yaw = target[:, 1]
    target_pitch = target[:, 0]

    # rep_yaw is the desired *repulsive* steering direction: an obstacle to
    # the right (+azimuth) gives a negative (left-turn) repulsive yaw.  Add
    # it to the goal-yaw error; subtracting it would steer into the hazard.
    yaw = 2.0 * target_yaw + 2.0 * rep_yaw - 0.25 * yaw_rate
    pitch = 2.0 * target_pitch - 2.0 * rep_pitch - 0.25 * pitch_rate

    brake = np.sqrt(np.maximum(2.0 * MAX_DECEL * (distance - GOAL_RADIUS), 0.0))
    desired = np.minimum(cruise, brake)
    near = front_d.min(axis=(1, 2))
    desired = np.where(near < D0, desired * 0.65, desired)
    desired = np.clip(desired, speed_min, speed_max)
    speed_action = 2.0 * (desired - speed_min) / np.maximum(
        speed_max - speed_min, 1e-6
    ) - 1.0
    actions = np.stack([speed_action, yaw, pitch], axis=1)
    actions = np.clip(actions, -1.0, 1.0).astype(np.float32)
    return actions[0] if single else actions


class _Policy:
    def set_training_mode(self, mode):
        pass


class ApfModel:
    """Minimal model-like wrapper so the existing evaluator can drive the APF."""

    def __init__(self, *, range_min=RANGE_MIN, range_max=RANGE_MAX):
        self.range_min = float(range_min)
        self.range_max = float(range_max)
        self.policy = _Policy()

    def predict(self, observation, state=None, episode_start=None,
                deterministic=True):
        return apf_action(
            observation,
            range_min=self.range_min,
            range_max=self.range_max,
        ), None
