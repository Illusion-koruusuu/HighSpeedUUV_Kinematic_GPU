"""Path-following teacher used only for behavior-cloning initialization."""
import numpy as np


def teacher_action(observation, path, sonar_range_max=150.0):
    """Generate a teacher action from noise-free observations and a private path.

    ``sonar_range_max`` is required because the sonar observations are
    normalized to that range; the old code hard-coded 150 m.
    """
    path_observation = np.asarray(path, dtype=np.float32)
    path_yaw = float(path_observation[1])
    path_pitch = float(path_observation[0])
    cross_track = float(path_observation[4])
    target_pitch = float(observation["target"][0])
    target_yaw = float(observation["target"][1])
    remaining_distance = float(observation["target"][3]) * 1000.0
    motion = observation["motion"]
    speed, cruise, speed_min, speed_max = map(float, motion[:4])
    yaw_rate = float(motion[4])
    pitch_rate = float(motion[6])

    terminal_distance = max(100.0, 4.0 * speed)
    terminal_weight = float(np.clip(
        (terminal_distance - remaining_distance) / terminal_distance,
        0.0, 1.0,
    ))
    yaw_error = (
        (1.0 - terminal_weight) * path_yaw
        + terminal_weight * target_yaw
    )
    pitch_error = (
        (1.0 - terminal_weight) * path_pitch
        + terminal_weight * target_pitch
    )
    turn_factor = max(0.35, float(np.cos(path_yaw)))
    sonar = observation["sonar"]
    front_hits = sonar[1] > 0.5
    front_distance = sonar[0]
    sonar_range = max(float(sonar_range_max), 1e-6)
    near_front = bool(np.any(front_hits[:, 16:32]
                             & (front_distance[:, 16:32]
                                < 40.0 / sonar_range)))
    side_hits = (sonar[[3, 5]] > 0.5) & (
        sonar[[2, 4]] < 20.0 / sonar_range
    )
    if near_front or np.any(side_hits):
        turn_factor *= 0.55
    # Slow the teacher in difficult terrain; a 70 kn cruise is too fast
    # to track tight terrain-following paths with a 34.69 m hull.
    desired_speed = min(cruise * turn_factor, 55.0 * 0.514444)

    # Start reducing speed early enough for the environment's 3 m/s^2 braking
    # limit, then converge on the actual goal point in the terminal phase.
    stopping_distance = speed * speed / 6.0 + 10.0
    if remaining_distance < stopping_distance:
        stopping_speed = np.sqrt(max(
            0.0, 6.0 * max(0.0, remaining_distance - 5.0)
        ))
        desired_speed = min(desired_speed, stopping_speed)
    desired_speed = float(np.clip(
        desired_speed, speed_min, speed_max
    ))
    speed_action = 2.0 * (desired_speed - speed_min) / max(
        speed_max - speed_min, 1e-6
    ) - 1.0
    return np.array([
        np.clip(speed_action, -1.0, 1.0),
        np.clip(
            2.0 * yaw_error
            - 1.2 * (1.0 - terminal_weight) * cross_track
            - 0.25 * yaw_rate,
            -1.0, 1.0,
        ),
        np.clip(3.0 * pitch_error - 0.35 * pitch_rate, -1.0, 1.0),
    ], dtype=np.float32)
