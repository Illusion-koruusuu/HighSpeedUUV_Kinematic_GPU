"""Speed-constrained UUV navigation over static seabed terrain."""
import math
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .dijkstra import build_cost_field, interpolate_cost
from .sensors import SonarArray, TorchSonarArray
from .terrain import SeabedTerrain


KNOT_MPS = 0.5144444444


class KinematicUUVEnv(gym.Env):
    """Kinematic UUV with terrain avoidance and fixed-depth cruising."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        dt=0.1,
        max_steps=800,
        speed_min=1.0,
        speed_max=50.0 * KNOT_MPS,
        cruise_speed_range=(5.0 * KNOT_MPS, 50.0 * KNOT_MPS),
        max_accel=2.5,
        max_decel=3.0,
        max_yaw_rate=0.8,
        max_yaw_accel=1.2,
        min_yaw_rate=0.08,
        max_lat_accel=8.0,
        min_turn_radius=20.0,
        max_pitch_rate=0.20,
        max_pitch=0.35,
        uuv_length=2.0,
        uuv_diameter=0.32,
        goal_distance_range=(650.0, 900.0),
        terrain_resolution=20.0,
        terrain_peak_count_range=(18, 30),
        terrain_base_height_range=(1.0, 7.0),
        terrain_max_height=62.0,
        terrain_safety_margin=8.0,
        terrain_goal_clearance=12.0,
        terrain_cruise_height=30.0,
        depth_hold_weight=0.2,
        depth_hold_scale=10.0,
        goal_radius=8.0,
        planning_bounds=((-100.0, -750.0, 0.0), (1100.0, 750.0, 100.0)),
        dijkstra_resolution=8.0,
        vertical_cost_scale=2.0,
        use_dijkstra=True,
        build_teacher_path=True,
        reward_mode="euclidean",
        dijkstra_potential_scale=100.0,
        distance_potential_scale=250.0,
        reward_gamma=0.999,
        sonar_history_length=0,
        sonar_history_stride=1,
        sensor_backend="cpu",
        sensor_device="cuda",
        terminal_timeout=False,
        current_speed_max=0.0,
        sonar_noise_std=0.0,
    ):
        super().__init__()
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.terminal_timeout = bool(terminal_timeout)
        self.speed_min = float(speed_min)
        self.speed_max = float(speed_max)
        self.cruise_speed_range = tuple(float(v) for v in cruise_speed_range)
        self.max_accel = float(max_accel)
        self.max_decel = float(max_decel)
        self.max_yaw_rate = float(max_yaw_rate)
        self.max_yaw_accel = float(max_yaw_accel)
        self.min_yaw_rate = float(min_yaw_rate)
        self.max_lat_accel = float(max_lat_accel)
        self.min_turn_radius = float(min_turn_radius)
        self.max_pitch_rate = float(max_pitch_rate)
        self.max_pitch = float(max_pitch)
        self.uuv_length = float(uuv_length)
        self.uuv_diameter = float(uuv_diameter)
        self.uuv_radius = 0.5 * self.uuv_diameter
        if self.uuv_length <= 0.0 or self.uuv_diameter <= 0.0:
            raise ValueError("UUV length and diameter must be positive")
        self.goal_distance_range = tuple(
            float(v) for v in goal_distance_range
        )

        self.terrain_resolution = float(terrain_resolution)
        self.terrain_peak_count_min, self.terrain_peak_count_max = map(
            int, terrain_peak_count_range
        )
        self.terrain_base_height_range = tuple(
            float(v) for v in terrain_base_height_range
        )
        self.terrain_max_height = float(terrain_max_height)
        self.terrain_safety_margin = float(terrain_safety_margin)
        self.terrain_goal_clearance = float(terrain_goal_clearance)
        self.terrain_cruise_height = float(terrain_cruise_height)
        self.depth_hold_weight = float(depth_hold_weight)
        self.depth_hold_scale = float(depth_hold_scale)
        if self.terrain_resolution <= 0.0:
            raise ValueError("terrain_resolution must be positive")
        if (
            self.terrain_peak_count_min < 0
            or self.terrain_peak_count_max < self.terrain_peak_count_min
        ):
            raise ValueError("invalid terrain peak count range")
        if self.terrain_max_height <= 0.0:
            raise ValueError("terrain_max_height must be positive")
        if (
            self.terrain_safety_margin < 0.0
            or self.terrain_goal_clearance <= 0.0
        ):
            raise ValueError("invalid terrain clearance parameters")
        if self.depth_hold_weight < 0.0:
            raise ValueError("depth_hold_weight must be nonnegative")
        if self.depth_hold_scale <= 0.0:
            raise ValueError("depth_hold_scale must be positive")

        self.goal_radius = float(goal_radius)
        self.current_speed_max = max(0.0, float(current_speed_max))
        self.sonar_noise_std = max(0.0, float(sonar_noise_std))
        self.current = np.zeros(3, dtype=float)
        self.planning_bounds = (
            np.asarray(planning_bounds[0], dtype=float),
            np.asarray(planning_bounds[1], dtype=float),
        )
        self.dijkstra_resolution = float(dijkstra_resolution)
        self.vertical_cost_scale = float(vertical_cost_scale)
        self.use_dijkstra = bool(use_dijkstra)
        self.build_teacher_path = bool(build_teacher_path)
        self.reward_mode = str(reward_mode)
        if self.reward_mode not in {"dijkstra", "euclidean"}:
            raise ValueError("reward_mode must be 'dijkstra' or 'euclidean'")
        if self.reward_mode == "dijkstra" and not self.use_dijkstra:
            raise ValueError("Dijkstra reward requires use_dijkstra=True")
        self.dijkstra_potential_scale = float(dijkstra_potential_scale)
        if self.dijkstra_potential_scale <= 0.0:
            raise ValueError("dijkstra_potential_scale must be positive")
        self.distance_potential_scale = float(distance_potential_scale)
        self.reward_gamma = float(reward_gamma)
        if self.distance_potential_scale <= 0.0:
            raise ValueError("distance_potential_scale must be positive")
        if not 0.0 < self.reward_gamma <= 1.0:
            raise ValueError("reward_gamma must be in (0, 1]")

        self.sonar_history_length = int(sonar_history_length)
        self.sonar_history_stride = int(sonar_history_stride)
        if self.sonar_history_length < 0:
            raise ValueError("sonar_history_length must be nonnegative")
        if self.sonar_history_stride < 1:
            raise ValueError("sonar_history_stride must be positive")
        self.sensor_backend = str(sensor_backend)
        self.sensor_device = str(sensor_device)
        if self.sensor_backend == "gpu":
            self.sonar = TorchSonarArray(device=self.sensor_device)
        elif self.sensor_backend == "cpu":
            self.sonar = SonarArray()
        else:
            raise ValueError("sensor_backend must be 'cpu' or 'gpu'")

        self.state = {
            "position": np.zeros(3, dtype=float),
            "yaw": 0.0,
            "pitch": 0.0,
            "speed": 0.0,
            "yaw_rate": 0.0,
            "pitch_rate": 0.0,
        }
        self.goal = np.zeros(3, dtype=float)
        self.terrain = None
        self.depth_reference = None
        self.cruise_speed = float(np.mean(self.cruise_speed_range))
        self.cruise_speed_override = None
        self.steps = 0
        history_buffer_length = (
            (self.sonar_history_length - 1) * self.sonar_history_stride + 1
            if self.sonar_history_length > 0
            else 1
        )
        self._sonar_history = deque(maxlen=history_buffer_length)
        self._cost_field = None
        self._cost_origin = None
        self._cost_occupancy = None
        self._cached_path = None

        self.action_space = spaces.Box(
            -1.0, 1.0, shape=(3,), dtype=np.float32
        )
        observation_spaces = {
            "sonar": spaces.Box(
                0.0,
                1.0,
                shape=self.sonar.observation_shape,
                dtype=np.float32,
            ),
            "target": spaces.Box(
                -np.inf, np.inf, shape=(4,), dtype=np.float32
            ),
            "motion": spaces.Box(
                -np.inf, np.inf, shape=(8,), dtype=np.float32
            ),
        }
        if self.sonar_history_length > 0:
            observation_spaces["sonar_history"] = spaces.Box(
                0.0,
                1.0,
                shape=(
                    self.sonar_history_length,
                    *self.sonar.observation_shape,
                ),
                dtype=np.float32,
            )
        self.observation_space = spaces.Dict(observation_spaces)

    @staticmethod
    def _wrap_angle(angle):
        return np.arctan2(np.sin(angle), np.cos(angle))

    @staticmethod
    def _segment_distance(point, start, end):
        segment = end - start
        length_squared = float(np.dot(segment, segment))
        if length_squared <= 1e-12:
            return float(np.linalg.norm(point - start))
        fraction = float(np.clip(
            np.dot(point - start, segment) / length_squared, 0.0, 1.0
        ))
        return float(np.linalg.norm(point - (start + fraction * segment)))

    @staticmethod
    def _body_axis(yaw, pitch):
        cos_pitch = float(np.cos(pitch))
        return np.array([
            cos_pitch * np.cos(yaw),
            cos_pitch * np.sin(yaw),
            -np.sin(pitch),
        ])

    def _body_offsets(self):
        samples = max(2, int(np.ceil(self.uuv_length / 0.20)) + 1)
        return np.linspace(
            -0.5 * self.uuv_length,
            0.5 * self.uuv_length,
            samples,
        )

    def _sensor_origin(self):
        axis = self._body_axis(
            self.state["yaw"],
            self.state["pitch"],
        )
        return self.state["position"] + 0.5 * self.uuv_length * axis

    def _body_pose_clearance(self):
        axis = self._body_axis(
            self.state["yaw"],
            self.state["pitch"],
        )
        points = (
            self.state["position"][None, :]
            + self._body_offsets()[:, None] * axis[None, :]
        )
        clearance = (
            points[:, 2]
            - self.terrain.height(points[:, 0], points[:, 1])
            - self.uuv_radius
        )
        return float(np.min(clearance))

    def _body_swept_clearance(self, previous_position, previous_yaw,
                              previous_pitch):
        previous_axis = self._body_axis(previous_yaw, previous_pitch)
        current_axis = self._body_axis(
            self.state["yaw"],
            self.state["pitch"],
        )
        minimum = float("inf")
        for offset in self._body_offsets():
            start = previous_position + offset * previous_axis
            end = self.state["position"] + offset * current_axis
            _, clearance = self.terrain.segment_clearance(
                start,
                end,
                max_spacing=0.25,
            )
            minimum = min(minimum, clearance)
        clearance = minimum - self.uuv_radius
        return bool(clearance <= 0.0), float(clearance)

    def _outside_bounds(self, position):
        lower, upper = self.planning_bounds
        return bool(np.any(position < lower) or np.any(position > upper))

    def _body_outside_bounds(self):
        axis = self._body_axis(
            self.state["yaw"],
            self.state["pitch"],
        )
        offsets = self._body_offsets()
        points = (
            self.state["position"][None, :]
            + offsets[:, None] * axis[None, :]
        )
        lower, upper = self.planning_bounds
        return bool(
            np.any(points < lower + self.uuv_radius)
            or np.any(points > upper - self.uuv_radius)
        )

    def _sample_scene(self):
        if self.cruise_speed_override is None:
            self.cruise_speed = float(self.np_random.uniform(
                *self.cruise_speed_range
            ))
        else:
            self.cruise_speed = float(self.cruise_speed_override)

        self.terrain = SeabedTerrain.sample(
            self.np_random,
            self.planning_bounds,
            resolution=self.terrain_resolution,
            peak_count_range=(
                self.terrain_peak_count_min,
                self.terrain_peak_count_max,
            ),
            base_height_range=self.terrain_base_height_range,
            max_height=self.terrain_max_height,
            start_xy=(0.0, 0.0),
        )
        start_height = float(self.terrain.height(0.0, 0.0))
        start_z = max(
            self.terrain_cruise_height,
            start_height + self.terrain_goal_clearance,
        )
        self.state["position"] = np.array(
            [0.0, 0.0, start_z], dtype=float
        )
        upper = self.planning_bounds[1]
        best_goal = None
        best_height = float("inf")
        for _attempt in range(200):
            distance = float(self.np_random.uniform(
                *self.goal_distance_range
            ))
            yaw = float(self.np_random.uniform(-np.pi / 4.0, np.pi / 4.0))
            goal_xy = np.array([
                distance * np.cos(yaw),
                distance * np.sin(yaw),
            ])
            goal_height = float(self.terrain.height(
                goal_xy[0], goal_xy[1]
            ))
            if (
                goal_height + self.terrain_goal_clearance <= start_z
                and start_z <= upper[2] - 2.0
            ):
                self.goal = np.array([
                    goal_xy[0], goal_xy[1], start_z
                ], dtype=float)
                self.current = self.current_speed_max * np.array([
                    self.np_random.uniform(-1.0, 1.0),
                    self.np_random.uniform(-1.0, 1.0),
                    self.np_random.uniform(-0.3, 0.3),
                ])
                return
            if goal_height < best_height and goal_height < start_z:
                best_height = goal_height
                best_goal = np.array([
                    goal_xy[0], goal_xy[1], start_z
                ], dtype=float)
        if best_goal is not None:
            self.goal = best_goal
            self.current = self.current_speed_max * np.array([
                self.np_random.uniform(-1.0, 1.0),
                self.np_random.uniform(-1.0, 1.0),
                self.np_random.uniform(-0.3, 0.3),
            ])
            return
        raise RuntimeError("failed to generate a valid seabed scene")

    def _build_cost_field(self):
        self._cost_field, self._cost_origin, self.dijkstra_resolution, \
            self._cost_occupancy = build_cost_field(
                self.goal,
                self.terrain.height,
                resolution=self.dijkstra_resolution,
                terrain_margin=self.terrain_safety_margin,
                planning_bounds=self.planning_bounds,
                vertical_cost_scale=self.vertical_cost_scale,
            )

    def _dijkstra_cost(self, position):
        if self._cost_field is None:
            return float("inf")
        cost = interpolate_cost(
            self._cost_field,
            self._cost_origin,
            self.dijkstra_resolution,
            position,
        )
        if np.isfinite(cost):
            return cost
        finite = self._cost_field[np.isfinite(self._cost_field)]
        max_cost = float(finite.max()) if finite.size else 0.0
        upper = self._cost_origin + (
            np.asarray(self._cost_field.shape) - 1.0
        ) * self.dijkstra_resolution
        outside = np.maximum(self._cost_origin - position, 0.0)
        outside += np.maximum(position - upper, 0.0)
        return max_cost + float(np.linalg.norm(outside))

    def _plan_path(self, start, max_points=500):
        if self._cost_field is None:
            return np.empty((0, 3), dtype=float)
        shape = np.asarray(self._cost_field.shape, dtype=int)
        current = tuple(np.rint(
            (np.asarray(start) - self._cost_origin)
            / self.dijkstra_resolution
        ).astype(int).clip(0, shape - 1))
        path = [
            self._cost_origin
            + np.asarray(current) * self.dijkstra_resolution
        ]
        offsets = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if (dx, dy, dz) != (0, 0, 0)
        ]
        for _ in range(max_points):
            current_cost = float(self._cost_field[current])
            if not np.isfinite(current_cost) or current_cost <= 1e-5:
                break
            candidates = []
            for offset in offsets:
                neighbor = tuple(
                    current[i] + offset[i] for i in range(3)
                )
                if any(
                    index < 0 or index >= shape[axis]
                    for axis, index in enumerate(neighbor)
                ):
                    continue
                if self._cost_occupancy[neighbor]:
                    continue
                neighbor_cost = float(self._cost_field[neighbor])
                if np.isfinite(neighbor_cost):
                    candidates.append((neighbor_cost, neighbor))
            if not candidates:
                break
            next_cost, next_index = min(
                candidates, key=lambda item: item[0]
            )
            if next_cost >= current_cost - 1e-6:
                break
            current = next_index
            path.append(
                self._cost_origin
                + np.asarray(current) * self.dijkstra_resolution
            )
        return np.asarray(path, dtype=float)

    def _path_observation(self, path):
        if len(path) < 2:
            return np.zeros(5, dtype=np.float32)
        point = self.state["position"]
        best_error = float("inf")
        closest = path[0]
        tangent = path[1] - path[0]
        start = 0
        for index, (segment_start, segment_end) in enumerate(
            zip(path[:-1], path[1:])
        ):
            segment = segment_end - segment_start
            length_squared = float(np.dot(segment, segment))
            if length_squared <= 1e-12:
                continue
            fraction = float(np.clip(
                np.dot(point - segment_start, segment) / length_squared,
                0.0,
                1.0,
            ))
            candidate = segment_start + fraction * segment
            error = float(np.linalg.norm(point - candidate))
            if error < best_error:
                best_error = error
                closest = candidate
                tangent = segment
                start = index
        tangent_norm = float(np.linalg.norm(tangent))
        if tangent_norm > 1e-9:
            tangent = tangent / tangent_norm
        lookahead = path[-1]
        lookahead_distance = 25.0 + 2.0 * self.state["speed"]
        for candidate in path[start:]:
            if np.linalg.norm(candidate - point) >= lookahead_distance:
                lookahead = candidate
                break
        delta = lookahead - point
        horizontal = float(np.hypot(delta[0], delta[1]))
        pitch = float(
            np.arctan2(-delta[2], max(horizontal, 1e-6))
            - self.state["pitch"]
        )
        yaw = float(self._wrap_angle(
            np.arctan2(delta[1], delta[0]) - self.state["yaw"]
        ))
        remaining = self._dijkstra_cost(point)
        right = np.array([
            -np.sin(self.state["yaw"]),
            np.cos(self.state["yaw"]),
            0.0,
        ])
        cross_track = float(np.dot(point - closest, right))
        return np.array([
            pitch,
            yaw,
            float(np.linalg.norm(delta)) / 100.0,
            float(np.clip(remaining / 500.0, 0.0, 2.0)),
            float(np.clip(cross_track / 30.0, -1.0, 1.0)),
        ], dtype=np.float32)

    def teacher_path_observation(self):
        """Return the privileged path feature used only for teacher labels."""
        if not self.use_dijkstra or not self.build_teacher_path:
            return np.zeros(5, dtype=np.float32)
        return self._path_observation(self._current_path())

    def _current_path(self):
        if self._cached_path is None:
            self._cached_path = self._plan_path(self.state["position"])
        return self._cached_path

    def _observe(self):
        sensor_origin = self._sensor_origin()
        eta = np.array([
            *sensor_origin,
            0.0,
            self.state["pitch"],
            self.state["yaw"],
        ])
        sonar = self.sonar.observe(eta, self.terrain)
        if self.sonar_noise_std > 0.0:
            sonar = sonar.copy()
            noise = self.np_random.normal(
                0.0, self.sonar_noise_std, size=sonar[0::2].shape
            )
            sonar[0::2] = np.clip(sonar[0::2] + noise, 0.0, 1.0)
        if self.sonar_history_length > 0:
            self._sonar_history.append(sonar.copy())
            frames = list(self._sonar_history)
            frames = [frames[0]] * (
                self._sonar_history.maxlen - len(frames)
            ) + frames
            frames = frames[::self.sonar_history_stride]

        delta = self.goal - self.state["position"]
        distance = float(np.linalg.norm(delta))
        horizontal = float(np.hypot(delta[0], delta[1]))
        target_pitch = float(
            np.arctan2(-delta[2], max(horizontal, 1e-6))
            - self.state["pitch"]
        )
        target_yaw = float(self._wrap_angle(
            np.arctan2(delta[1], delta[0]) - self.state["yaw"]
        ))
        target = np.array([
            target_pitch,
            target_yaw,
            self.cruise_speed - self.state["speed"],
            float(np.clip(distance / 1000.0, 0.0, 1.0)),
        ], dtype=np.float32)
        depth_reference = (
            self.state["position"][2]
            if self.depth_reference is None
            else self.depth_reference
        )
        motion = np.array([
            self.state["speed"],
            self.cruise_speed,
            self.speed_min,
            self.speed_max,
            self.state["yaw_rate"],
            self.state["pitch"],
            self.state["pitch_rate"],
            (self.state["position"][2] - depth_reference)
            / self.depth_hold_scale,
        ], dtype=np.float32)
        observation = {
            "sonar": sonar,
            "target": target,
            "motion": motion,
        }
        if self.sonar_history_length > 0:
            observation["sonar_history"] = np.stack(frames)
        return observation

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = {
            "position": np.array([0.0, 0.0, 10.0], dtype=float),
            "yaw": 0.0,
            "pitch": 0.0,
            "speed": self.speed_min,
            "yaw_rate": 0.0,
            "pitch_rate": 0.0,
        }
        self.steps = 0
        self._sonar_history.clear()
        for _attempt in range(10):
            try:
                self._sample_scene()
            except RuntimeError:
                continue
            self.depth_reference = float(self.state["position"][2])
            if self.use_dijkstra:
                self._build_cost_field()
                reachable = np.isfinite(self._dijkstra_cost(
                    self.state["position"]
                ))
                if not reachable:
                    continue
                self._cached_path = (
                    self._plan_path(self.state["position"])
                    if self.build_teacher_path else None
                )
            else:
                self._cost_field = None
                self._cost_origin = None
                self._cost_occupancy = None
                self._cached_path = None
            self.sonar.set_scene(self.terrain)
            return self._observe(), {}
        raise RuntimeError("failed to generate a reachable seabed scene")

    def _yaw_rate_limit(self):
        speed = max(self.state["speed"], 1.0)
        return min(
            self.max_yaw_rate,
            self.max_lat_accel / speed,
            max(
                self.min_yaw_rate,
                self.state["speed"] / self.min_turn_radius,
            ),
        )

    def _desired_speed(self, path, distance):
        if path is None or len(path) < 2:
            turn_factor = 1.0
        else:
            yaw_error = abs(self._path_observation(path)[1])
            turn_factor = max(0.35, float(np.cos(yaw_error)))
        desired = self.cruise_speed * turn_factor
        brake_distance = 40.0 + self.state["speed"]
        if distance < brake_distance:
            desired = min(
                desired,
                max(
                    self.speed_min,
                    self.cruise_speed * distance / brake_distance,
                ),
            )
        return float(np.clip(desired, self.speed_min, self.speed_max))

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        previous_position = self.state["position"].copy()
        previous_yaw = float(self.state["yaw"])
        previous_pitch = float(self.state["pitch"])
        old_distance = float(np.linalg.norm(
            self.goal - previous_position
        ))
        path = (
            self._current_path()
            if self.use_dijkstra and self.build_teacher_path else None
        )

        desired_speed = self.speed_min + 0.5 * (action[0] + 1.0) * (
            self.speed_max - self.speed_min
        )
        acceleration = float(np.clip(
            (desired_speed - self.state["speed"]) / self.dt,
            -self.max_decel,
            self.max_accel,
        ))
        self.state["speed"] = float(np.clip(
            self.state["speed"] + acceleration * self.dt,
            self.speed_min,
            self.speed_max,
        ))

        yaw_limit = self._yaw_rate_limit()
        target_yaw_rate = float(action[1] * yaw_limit)
        self.state["yaw_rate"] = float(np.clip(
            target_yaw_rate,
            self.state["yaw_rate"] - self.max_yaw_accel * self.dt,
            self.state["yaw_rate"] + self.max_yaw_accel * self.dt,
        ))
        self.state["yaw"] = float(self._wrap_angle(
            self.state["yaw"] + self.state["yaw_rate"] * self.dt
        ))

        target_pitch_rate = float(action[2] * self.max_pitch_rate)
        self.state["pitch_rate"] = float(np.clip(
            target_pitch_rate,
            self.state["pitch_rate"] - self.max_yaw_accel * self.dt,
            self.state["pitch_rate"] + self.max_yaw_accel * self.dt,
        ))
        self.state["pitch"] = float(np.clip(
            self.state["pitch"] + self.state["pitch_rate"] * self.dt,
            -self.max_pitch,
            self.max_pitch,
        ))
        if abs(self.state["pitch"]) >= self.max_pitch and np.sign(
            self.state["pitch_rate"]
        ) == np.sign(self.state["pitch"]):
            self.state["pitch_rate"] = 0.0

        cos_pitch = float(np.cos(self.state["pitch"]))
        displacement = self.state["speed"] * self.dt * np.array([
            cos_pitch * np.cos(self.state["yaw"]),
            cos_pitch * np.sin(self.state["yaw"]),
            -np.sin(self.state["pitch"]),
        ])
        self.state["position"] += displacement + self.current * self.dt
        self.steps += 1

        position = self.state["position"]
        distance = float(np.linalg.norm(self.goal - position))
        collided, clearance = self._body_swept_clearance(
            previous_position,
            previous_yaw,
            previous_pitch,
        )
        reached = self._segment_distance(
            self.goal, previous_position, position
        ) <= self.goal_radius
        out_of_bounds = self._body_outside_bounds()

        if self.reward_mode == "dijkstra":
            cost_previous = self._dijkstra_cost(previous_position)
            cost_current = self._dijkstra_cost(position)
            dijkstra_potential = (
                -cost_current / self.dijkstra_potential_scale
            )
            dijkstra_previous_potential = (
                -cost_previous / self.dijkstra_potential_scale
            )
            dijkstra_shaping = (
                self.reward_gamma * dijkstra_potential
                - dijkstra_previous_potential
            )
            distance_potential = -distance / self.distance_potential_scale
            distance_shaping = 0.0
            navigation_shaping = dijkstra_shaping
        else:
            dijkstra_potential = 0.0
            dijkstra_shaping = 0.0
            distance_potential = -distance / self.distance_potential_scale
            previous_potential = (
                -old_distance / self.distance_potential_scale
            )
            distance_shaping = (
                self.reward_gamma * distance_potential
                - previous_potential
            )
            navigation_shaping = distance_shaping
        observation = self._observe()
        speed = float(self.state["speed"])
        brake_speed = math.sqrt(max(
            2.0 * self.max_decel * (distance - self.goal_radius), 0.0
        ))
        terminal_speed = min(
            self.cruise_speed, max(self.speed_min, brake_speed)
        )
        cruise_error = abs(speed - self.cruise_speed) / max(
            self.cruise_speed, 1.0
        )
        terminal_error = abs(speed - terminal_speed) / max(
            self.cruise_speed, 1.0
        )
        braking = distance < (
            self.cruise_speed * self.cruise_speed
            / (2.0 * self.max_decel) + self.goal_radius
        )
        speed_penalty = 0.8 * (
            terminal_error if braking else cruise_error
        )
        target_heading = math.atan2(
            self.goal[1] - self.state["position"][1],
            self.goal[0] - self.state["position"][0],
        )
        heading_error = abs(self._wrap_angle(
            target_heading - self.state["yaw"]
        ))
        alignment_penalty = (
            0.3 * heading_error / math.pi if distance < 100.0 else 0.0
        )
        # Extra Euclidean potential in the last 50 m gives PPO a terminal
        # gradient without changing behaviour outside the capture region.
        near_goal_shaping = self.reward_gamma * (
            -min(distance, 50.0) / 50.0
        ) - (-min(old_distance, 50.0) / 50.0)
        safety_penalty = max(0.0, 15.0 - clearance) / 15.0
        depth_reference = (
            self.state["position"][2]
            if self.depth_reference is None
            else self.depth_reference
        )
        depth_error = abs(position[2] - depth_reference)
        depth_hold_penalty = self.depth_hold_weight * min(
            (depth_error / self.depth_hold_scale) ** 2,
            1.0,
        )
        reward = (
            navigation_shaping
            + near_goal_shaping
            - speed_penalty
            - alignment_penalty
            - 0.2 * safety_penalty
            - depth_hold_penalty
            - 0.02
        )
        if reached:
            reward += 100.0
        if collided:
            reward -= 200.0
        if out_of_bounds:
            reward -= 200.0

        info = {
            "distance_to_goal": distance,
            "collision": bool(collided),
            "reached": bool(reached),
            "out_of_bounds": bool(out_of_bounds),
            "speed_mps": self.state["speed"],
            "cruise_speed_mps": self.cruise_speed,
            "yaw_rate_rad_s": self.state["yaw_rate"],
            "pitch_rad": self.state["pitch"],
            "terrain_clearance_m": float(clearance),
            "clearance_m": float(clearance),
            "distance_shaping": float(distance_shaping),
            "distance_potential": float(distance_potential),
            "dijkstra_shaping": float(dijkstra_shaping),
            "dijkstra_potential": float(dijkstra_potential),
            "depth_reference_m": float(depth_reference),
            "depth_hold_error_m": float(depth_error),
            "depth_hold_penalty": float(depth_hold_penalty),
            "reward_mode": self.reward_mode,
        }
        terminated = bool(collided or reached or out_of_bounds)
        at_limit = self.steps >= self.max_steps
        info["timeout"] = at_limit and not terminated
        if info["timeout"]:
            reward -= 150.0
            terminated = self.terminal_timeout
        truncated = at_limit and not self.terminal_timeout
        return observation, float(reward), terminated, truncated, info

    def close(self):
        pass
