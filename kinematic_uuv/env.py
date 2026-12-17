"""Speed-constrained UUV navigation over static seabed terrain."""
import math
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .dijkstra import build_cost_field, interpolate_cost
from .sensors import SonarArray, TorchSonarArray
from .terrain import SeabedTerrain
from .terrain_curriculum import sample_curriculum_terrain


KNOT_MPS = 0.5144444444


class KinematicUUVEnv(gym.Env):
    """Kinematic UUV with terrain avoidance and fixed-depth cruising."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        dt=0.1,
        max_steps=1500,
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
        pitch_control_enabled=True,
        speed_control_enabled=True,
        # Large AUV from 水动力系数综合版本-给控制-2023.12.21.docx:
        # displacement 209 m^3, length 34.69 m, beam/height 2.98 m.
        uuv_length=34.69,
        uuv_diameter=2.98,
        uuv_displacement=209.0,
        goal_distance_range=(2200.0, 3400.0),
        terrain_resolution=10.0,
        terrain_peak_count_range=(60, 90),
        terrain_base_height_range=(2.0, 15.0),
        terrain_max_height=280.0,
        terrain_safety_margin=20.0,
        terrain_goal_clearance=40.0,
        terrain_cruise_height=60.0,
        terrain_follow_height=0.0,
        terrain_stage=0,
        terrain_peak_sigma_range=(30.0, 120.0),
        terrain_peak_amplitude_range=(0.45, 1.0),
        terrain_roughness_scale=3.2,
        terrain_corridor=True,
        terrain_corridor_ridge_count=4,
        terrain_corridor_ridge_height=150.0,
        terrain_corridor_gap_width=100.0,
        terrain_corridor_wall_height=120.0,
        terrain_corridor_half_width=260.0,
        goal_depth_offset=0.0,
        depth_hold_weight=0.2,
        depth_hold_scale=30.0,
        goal_radius=15.0,
        reached_bonus=100.0,
        terminal_speed_weight=1.0,
        terminal_alignment_weight=0.4,
        terminal_potential_scale=40.0,
        terminal_brake_weight=1.0,
        terminal_slow_weight=0.3,
        terminal_pitch_alignment_weight=0.2,
        planning_bounds=((-500.0, -2500.0, 0.0), (4000.0, 2500.0, 300.0)),
        dijkstra_resolution=20.0,
        vertical_cost_scale=2.0,
        use_dijkstra=True,
        build_teacher_path=True,
        planner_mode="dijkstra",
        teacher_mode="local_nmpc",
        reward_mode="euclidean",
        dijkstra_potential_scale=100.0,
        distance_potential_scale=250.0,
        yaw_alignment_weight=0.0,
        reward_gamma=0.999,
        progress_safety_weight=0.0,
        progress_safety_distance=50.0,
        progress_safety_hard_weight=0.0,
        progress_safety_hard_distance=5.0,
        sonar_history_length=0,
        sonar_history_stride=1,
        sonar_pool_size=0,
        current_tau=20.0,
        current_noise_std=0.2,
        sensor_backend="cpu",
        sensor_device="cuda",
        terminal_timeout=False,
        current_speed_max=2.8,
        sonar_noise_std=0.055,
        sonar_range_max=300.0,
        use_privileged=False,
        actuator_tau=0.45,
        actuator_noise_std=0.018,
        collision_penalty=200.0,
        timeout_penalty=150.0,
        nav_noise_scale=1.75,
        sonar_dropout=0.18,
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
        self.pitch_control_enabled = bool(pitch_control_enabled)
        self.speed_control_enabled = bool(speed_control_enabled)
        self.uuv_length = float(uuv_length)
        self.uuv_diameter = float(uuv_diameter)
        self.uuv_displacement = float(uuv_displacement)
        self.uuv_radius = 0.5 * self.uuv_diameter
        if self.uuv_length <= 0.0 or self.uuv_diameter <= 0.0:
            raise ValueError("UUV length and diameter must be positive")
        if self.uuv_displacement <= 0.0:
            raise ValueError("UUV displacement must be positive")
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
        self.terrain_follow_height = max(0.0, float(terrain_follow_height))
        self.terrain_stage = int(terrain_stage)
        self.terrain_peak_sigma_range = tuple(
            float(v) for v in terrain_peak_sigma_range
        )
        self.terrain_peak_amplitude_range = tuple(
            float(v) for v in terrain_peak_amplitude_range
        )
        self.terrain_roughness_scale = float(terrain_roughness_scale)
        self.terrain_corridor = bool(terrain_corridor)
        self.terrain_corridor_ridge_count = int(terrain_corridor_ridge_count)
        self.terrain_corridor_ridge_height = float(terrain_corridor_ridge_height)
        self.terrain_corridor_gap_width = float(terrain_corridor_gap_width)
        self.terrain_corridor_wall_height = float(terrain_corridor_wall_height)
        self.terrain_corridor_half_width = float(terrain_corridor_half_width)
        self.goal_depth_offset = max(0.0, float(goal_depth_offset))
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
        self.reached_bonus = float(reached_bonus)
        self.terminal_speed_weight = float(terminal_speed_weight)
        self.terminal_alignment_weight = float(terminal_alignment_weight)
        self.terminal_potential_scale = float(terminal_potential_scale)
        self.terminal_brake_weight = float(terminal_brake_weight)
        self.terminal_slow_weight = float(terminal_slow_weight)
        self.terminal_pitch_alignment_weight = float(
            terminal_pitch_alignment_weight
        )
        if self.terminal_potential_scale <= 0.0:
            raise ValueError("terminal_potential_scale must be positive")
        if self.reached_bonus < 0.0:
            raise ValueError("reached_bonus must be nonnegative")
        self.current_speed_max = max(0.0, float(current_speed_max))
        self.sonar_noise_std = max(0.0, float(sonar_noise_std))
        self.sonar_range_max = float(sonar_range_max)
        if self.sonar_range_max <= 1.0:
            raise ValueError("sonar_range_max must exceed 1 m")
        self.use_privileged = bool(use_privileged)
        self.actuator_tau = max(0.0, float(actuator_tau))
        self.actuator_noise_std = max(0.0, float(actuator_noise_std))
        self.collision_penalty = max(0.0, float(collision_penalty))
        self.timeout_penalty = max(0.0, float(timeout_penalty))
        self.nav_noise_scale = max(0.0, float(nav_noise_scale))
        self.sonar_dropout = min(1.0, max(0.0, float(sonar_dropout)))
        self.current = np.zeros(3, dtype=float)
        self.filtered_action = np.zeros(3, dtype=float)
        self.planning_bounds = (
            np.asarray(planning_bounds[0], dtype=float),
            np.asarray(planning_bounds[1], dtype=float),
        )
        self.dijkstra_resolution = float(dijkstra_resolution)
        self.vertical_cost_scale = float(vertical_cost_scale)
        self.use_dijkstra = bool(use_dijkstra)
        self.build_teacher_path = bool(build_teacher_path)
        self.planner_mode = str(planner_mode)
        self.teacher_mode = str(teacher_mode)
        self.reward_mode = str(reward_mode)
        if self.reward_mode not in {"dijkstra", "euclidean", "progress"}:
            raise ValueError(
                "reward_mode must be 'dijkstra', 'euclidean', or 'progress'"
            )
        if self.reward_mode == "dijkstra" and not self.use_dijkstra:
            raise ValueError("Dijkstra reward requires use_dijkstra=True")
        self.dijkstra_potential_scale = float(dijkstra_potential_scale)
        if self.dijkstra_potential_scale <= 0.0:
            raise ValueError("dijkstra_potential_scale must be positive")
        self.distance_potential_scale = float(distance_potential_scale)
        self.yaw_alignment_weight = max(0.0, float(yaw_alignment_weight))
        self.reward_gamma = float(reward_gamma)
        self.progress_safety_weight = max(
            0.0, float(progress_safety_weight)
        )
        self.progress_safety_distance = float(progress_safety_distance)
        self.progress_safety_hard_weight = max(
            0.0, float(progress_safety_hard_weight)
        )
        self.progress_safety_hard_distance = float(
            progress_safety_hard_distance
        )
        if self.distance_potential_scale <= 0.0:
            raise ValueError("distance_potential_scale must be positive")
        if not 0.0 < self.reward_gamma <= 1.0:
            raise ValueError("reward_gamma must be in (0, 1]")
        if self.progress_safety_distance <= 0.0:
            raise ValueError("progress_safety_distance must be positive")
        if self.progress_safety_hard_distance <= 0.0:
            raise ValueError(
                "progress_safety_hard_distance must be positive"
            )
        if (
            self.progress_safety_distance
            <= self.progress_safety_hard_distance
        ):
            raise ValueError(
                "progress_safety_distance must exceed "
                "progress_safety_hard_distance"
            )

        self.sonar_history_length = int(sonar_history_length)
        self.sonar_history_stride = int(sonar_history_stride)
        self.sonar_pool_size = int(sonar_pool_size)
        self.current_tau = max(0.1, float(current_tau))
        self.current_noise_std = max(0.0, float(current_noise_std))
        if self.sonar_history_length < 0:
            raise ValueError("sonar_history_length must be nonnegative")
        if self.sonar_history_stride < 1:
            raise ValueError("sonar_history_stride must be positive")
        self.sensor_backend = str(sensor_backend)
        self.sensor_device = str(sensor_device)
        if self.sensor_backend == "gpu":
            self.sonar = TorchSonarArray(
                range_max=self.sonar_range_max,
                device=self.sensor_device,
            )
        elif self.sensor_backend == "cpu":
            self.sonar = SonarArray(range_max=self.sonar_range_max)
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
        self._hybrid_path = None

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
            # Local free-space/gap descriptor computed from the current
            # (student-noisy) sonar fan only.  It contains no map or path.
            "sonar_gap": spaces.Box(
                -1.0, 1.0, shape=(6,), dtype=np.float32
            ),
        }
        if self.sonar_pool_size > 0:
            observation_spaces["sonar_pooled"] = spaces.Box(
                0.0, 1.0,
                shape=(self.sonar_pool_size, self.sonar_pool_size),
                dtype=np.float32,
            )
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
        # Privileged training signal for the critic only. The actor branch
        # never reads this key.  v25-style runs disable it entirely.
        if self.use_privileged:
            observation_spaces["privileged"] = spaces.Box(
                -np.inf, np.inf, shape=(8,), dtype=np.float32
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
        # 0.5 m sampling keeps the 34.69 m hull manageable on the CPU while
        # remaining fine relative to the 5 m terrain grid.
        samples = max(2, int(np.ceil(self.uuv_length / 0.50)) + 1)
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
                max_spacing=0.50,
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

        provisional_distance = float(self.np_random.uniform(
            *self.goal_distance_range
        ))
        provisional_yaw = float(self.np_random.uniform(
            -np.pi / 4.0, np.pi / 4.0
        ))
        provisional_goal_xy = np.array([
            provisional_distance * np.cos(provisional_yaw),
            provisional_distance * np.sin(provisional_yaw),
        ])
        corridor = (
            ((0.0, 0.0), provisional_goal_xy)
            if self.terrain_corridor else None
        )
        if self.terrain_stage > 0:
            self.terrain = sample_curriculum_terrain(
                self.np_random,
                self.terrain_stage,
                self.planning_bounds,
                resolution=self.terrain_resolution,
                max_height=self.terrain_max_height,
                start_xy=(0.0, 0.0),
                goal_xy=provisional_goal_xy,
                peak_sigma_range=self.terrain_peak_sigma_range,
                peak_amplitude_range=self.terrain_peak_amplitude_range,
            )
        else:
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
                peak_sigma_range=self.terrain_peak_sigma_range,
                peak_amplitude_range=self.terrain_peak_amplitude_range,
                roughness_scale=self.terrain_roughness_scale,
                corridor=corridor,
                corridor_ridge_count=self.terrain_corridor_ridge_count,
                corridor_ridge_height=self.terrain_corridor_ridge_height,
                corridor_gap_width=self.terrain_corridor_gap_width,
                corridor_wall_height=self.terrain_corridor_wall_height,
                corridor_half_width=self.terrain_corridor_half_width,
            )
        start_height = float(self.terrain.height(0.0, 0.0))
        if self.terrain_follow_height > 0.0:
            start_z = start_height + self.terrain_follow_height
        else:
            start_z = max(
                self.terrain_cruise_height,
                start_height + self.terrain_goal_clearance,
            )
        self.state["position"] = np.array(
            [0.0, 0.0, start_z], dtype=float
        )
        upper = self.planning_bounds[1]
        depth_offset = self.goal_depth_offset
        for _attempt in range(200):
            distance = provisional_distance
            yaw = provisional_yaw
            goal_xy = provisional_goal_xy
            goal_height = float(self.terrain.height(
                goal_xy[0], goal_xy[1]
            ))
            goal_z_min = goal_height + self.terrain_goal_clearance
            goal_z_max = upper[2] - 2.0
            if self.terrain_follow_height > 0.0:
                goal_z = float(np.clip(
                    goal_height + self.terrain_follow_height,
                    goal_z_min,
                    goal_z_max,
                ))
            elif depth_offset > 0.0:
                goal_z = float(np.clip(
                    start_z + self.np_random.uniform(
                        -depth_offset, depth_offset
                    ),
                    goal_z_min,
                    goal_z_max,
                ))
            else:
                goal_z = start_z
            if goal_z_min <= goal_z <= goal_z_max:
                self.goal = np.array([
                    goal_xy[0], goal_xy[1], goal_z
                ], dtype=float)
                speed = self.current_speed_max * self.np_random.uniform(
                    0.25, 1.0
                )
                direction = self.np_random.uniform(0.0, 2.0 * np.pi)
                self.current = speed * np.array([
                    np.cos(direction),
                    np.sin(direction),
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
        if self.planner_mode == "hybrid":
            # A failed smooth/clearance validation is not permission to track
            # an unrelated unvalidated Dijkstra polyline.
            if self._hybrid_path is None:
                return np.empty((0, 3), dtype=float)
            return self._hybrid_path
        # DAgger labels must be re-planned from the student's current
        # position; a stale reset-time path can point through a mountain.
        return self._plan_path(self.state["position"])

    def _plan_hybrid_path(self):
        from .hybrid_planner import (
            build_esdf, UUVBody, HybridAStar, smooth_and_validate,
        )
        try:
            esdf = build_esdf(self.terrain, resolution=10.0)
            body = UUVBody(self.uuv_length, self.uuv_radius, spheres=7)
            follow = self.terrain_follow_height
            fixed_altitude = (
                float(self.state["position"][2]) if follow <= 0.0 else None
            )
            planner = HybridAStar(
                self.terrain, esdf, body, follow_height=follow,
                fixed_altitude=fixed_altitude,
                resolution=20.0, heading_bins=36, step=40.0,
                # At 70 kn (36 m/s) and 20 m/s^2 lateral accel the
                # kinematically feasible turn radius is ~65 m.
                turn_radius=65.0, goal_tolerance=30.0,
                clearance_margin=10.0, max_expansions=30000,
            )
            start = self.state["position"][:2]
            goal = self.goal[:2]
            result = planner.plan(start, goal)
            smoothed = smooth_and_validate(
                result, self.terrain, esdf, body, follow_height=follow,
                clearance_margin=12.0, samples=250,
                fixed_altitude=fixed_altitude,
            )
            if not smoothed.success:
                # Do not silently fall back to an unvalidated path when the
                # fixed-plane hull clearance or dynamic-profile check fails.
                self._hybrid_path = None
                return False
            result = smoothed
            if result.success and len(result.path) >= 2:
                self._hybrid_path = np.asarray(result.path, dtype=float)
                return True
        except Exception as error:
            print(f"Hybrid A* planning failed: {error}", flush=True)
        self._hybrid_path = None
        return False

    def teacher_observation(self):
        """Noise-free observation for the privileged teacher.

        The student receives sonar/nav noise and dropout; the teacher must see
        the true geometry, otherwise its action labels are corrupted by the
        very disturbances the student is supposed to learn to reject.
        """
        return self._observe(clean=True)

    @staticmethod
    def _sonar_gap(sonar):
        """Extract a local gap descriptor from the forward sonar fan.

        Features (all normalized): gap bearing, gap width, left clearance,
        right clearance, center offset, minimum clearance.  Only the current
        sonar image is used; no global path/map enters this feature.
        """
        front_range = np.asarray(sonar[0], dtype=np.float32)
        front_hit = np.asarray(sonar[1], dtype=np.float32)
        mid = slice(3, 9)
        distances = front_range[mid].min(axis=0)
        hits = front_hit[mid].max(axis=0)
        bins = int(distances.shape[-1])
        free = (distances >= 0.10) & (hits < 0.5)
        best_start = 0
        best_end = -1
        index = 0
        while index < bins:
            if not free[index]:
                index += 1
                continue
            end = index
            while end + 1 < bins and free[end + 1]:
                end += 1
            if end - index > best_end - best_start:
                best_start, best_end = index, end
            index = end + 1
        half = max(bins / 2.0, 1.0)
        if best_end >= best_start:
            center = 0.5 * (best_start + best_end)
            width = (best_end - best_start + 1) / bins
        else:
            center = float(np.argmax(distances))
            width = 0.0
        bearing = float(np.clip((center - half) / half, -1.0, 1.0))
        left = float(np.max(distances[: bins // 2])) if bins > 1 else 0.0
        right = float(np.max(distances[bins // 2:])) if bins > 1 else 0.0
        center_index = int(np.clip(round(center), 0, bins - 1))
        return np.array([
            bearing,
            float(np.clip(width, 0.0, 1.0)),
            float(np.clip(left, 0.0, 1.0)),
            float(np.clip(right, 0.0, 1.0)),
            float(np.clip(distances[center_index], 0.0, 1.0)),
            float(np.clip(np.min(distances), 0.0, 1.0)),
        ], dtype=np.float32)

    @staticmethod
    def _min_pool_2d(values, size):
        height, width = values.shape
        ys = np.linspace(0, height, size + 1).astype(int)
        xs = np.linspace(0, width, size + 1).astype(int)
        pooled = np.ones((size, size), dtype=np.float32)
        for row in range(size):
            for col in range(size):
                block = values[ys[row]:ys[row + 1], xs[col]:xs[col + 1]]
                if block.size:
                    pooled[row, col] = float(block.min())
        return pooled

    def _pooled_sonar(self, sonar):
        return self._min_pool_2d(
            np.asarray(sonar[0], dtype=np.float32), self.sonar_pool_size
        )

    def _depth_reference_now(self):
        if self.terrain_follow_height > 0.0:
            x, y = self.state["position"][:2]
            return float(self.terrain.height(x, y)) + self.terrain_follow_height
        return (
            self.state["position"][2]
            if self.depth_reference is None
            else self.depth_reference
        )

    def _observe(self, clean=False):
        sensor_origin = self._sensor_origin()
        eta = np.array([
            *sensor_origin,
            0.0,
            self.state["pitch"],
            self.state["yaw"],
        ])
        sonar = self.sonar.observe(eta, self.terrain)
        if not clean and self.sonar_noise_std > 0.0:
            sonar = sonar.copy()
            noise = self.np_random.normal(
                0.0, self.sonar_noise_std, size=sonar[0::2].shape
            )
            sonar[0::2] = np.clip(sonar[0::2] + noise, 0.0, 1.0)
        if (
            not clean
            and self.sonar_dropout > 0.0
            and len(self._sonar_history) > 0
            and self.np_random.random() < self.sonar_dropout
        ):
            sonar = self._sonar_history[-1].copy()
        if not clean:
            self._sonar_history.append(sonar.copy())
            if self.sonar_history_length > 0:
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
        if not clean and self.nav_noise_scale > 0.0:
            target = target + self.np_random.normal(
                0.0, 1.0, size=4
            ).astype(np.float32) * (
                np.array([0.02, 0.02, 0.2, 0.001], dtype=np.float32)
                * self.nav_noise_scale
            )
        depth_reference = self._depth_reference_now()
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
        if not clean and self.nav_noise_scale > 0.0:
            motion = motion + self.np_random.normal(
                0.0, 1.0, size=8
            ).astype(np.float32) * (
                np.array(
                    [0.2, 0.0, 0.0, 0.0, 0.01, 0.005, 0.005, 0.05],
                    dtype=np.float32,
                ) * self.nav_noise_scale
            )
        observation = {
            "sonar": sonar,
            "sonar_gap": self._sonar_gap(sonar),
            "sonar_pooled": self._pooled_sonar(sonar)
            if self.sonar_pool_size > 0 else np.zeros((0,), dtype=np.float32),
            "target": target,
            "motion": motion,
        }
        if self.use_privileged:
            position = self.state["position"]
            goal_delta = self.goal - position
            if self.terrain is not None:
                ground = float(self.terrain.height(position[0], position[1]))
            else:
                ground = 0.0
            clearance = position[2] - ground - self.uuv_radius
            if self.use_dijkstra and self._cost_field is not None:
                cost = float(self._dijkstra_cost(position))
                if not np.isfinite(cost):
                    cost = 5000.0
            else:
                cost = float(np.linalg.norm(goal_delta))
            observation["privileged"] = np.array([
                goal_delta[0] / 1000.0,
                goal_delta[1] / 1000.0,
                goal_delta[2] / 1000.0,
                clearance / 15.0,
                self.current[0],
                self.current[1],
                self.current[2],
                min(cost, 5000.0) / 1000.0,
            ], dtype=np.float32)
        if not clean and self.sonar_history_length > 0:
            observation["sonar_history"] = np.stack(frames)
        return observation

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = {
            "position": np.array([0.0, 0.0, 10.0], dtype=float),
            "yaw": 0.0,
            "pitch": 0.0,
            "speed": (
                self.cruise_speed
                if not self.speed_control_enabled else self.speed_min
            ),
            "yaw_rate": 0.0,
            "pitch_rate": 0.0,
        }
        self.steps = 0
        self.filtered_action = np.zeros(3, dtype=float)
        self._sonar_history.clear()
        for _attempt in range(10):
            try:
                self._sample_scene()
            except RuntimeError:
                continue
            self.depth_reference = float(self.goal[2])
            if self.planner_mode == "hybrid":
                self._plan_hybrid_path()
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

    def step(self, action):
        if self.current_speed_max > 0.0:
            alpha = min(1.0, self.dt / self.current_tau)
            self.current += -alpha * self.current
            self.current += self.np_random.normal(
                0.0, self.current_noise_std * np.sqrt(self.dt), size=3
            )
            speed = float(np.linalg.norm(self.current))
            if speed > self.current_speed_max:
                self.current *= self.current_speed_max / speed
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if self.actuator_tau > 0.0:
            alpha = min(1.0, self.dt / self.actuator_tau)
            self.filtered_action += alpha * (action - self.filtered_action)
            action = self.filtered_action.copy()
        if self.actuator_noise_std > 0.0:
            action = np.clip(
                action + self.np_random.normal(
                    0.0, self.actuator_noise_std, size=3
                ),
                -1.0,
                1.0,
            )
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

        if self.speed_control_enabled:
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
        else:
            self.state["speed"] = float(self.cruise_speed)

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

        target_pitch_rate = (
            float(action[2] * self.max_pitch_rate)
            if self.pitch_control_enabled else 0.0
        )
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

        if self.reward_mode == "progress":
            # Dense, bounded progress signal: one step straight toward the
            # goal is +1 regardless of episode distance or cruise speed.
            navigation_shaping = (
                old_distance - distance
            ) / max(self.cruise_speed * self.dt, 1e-6)
            distance_shaping = navigation_shaping
            distance_potential = -distance / self.distance_potential_scale
            dijkstra_potential = 0.0
            dijkstra_shaping = 0.0
        elif self.reward_mode == "dijkstra":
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
        braking = distance < (
            self.cruise_speed * self.cruise_speed
            / (2.0 * self.max_decel) + self.goal_radius
        )
        if self.speed_control_enabled:
            brake_speed = math.sqrt(max(
                2.0 * self.max_decel * (distance - self.goal_radius), 0.0
            ))
            terminal_speed = min(
                self.cruise_speed, max(self.speed_min, brake_speed)
            )
            cruise_error = abs(speed - self.cruise_speed) / max(
                self.cruise_speed, 1.0
            )
            slow_reward = 0.0
            if braking:
                overspeed = max(0.0, speed - terminal_speed)
                speed_penalty = min(
                    self.terminal_brake_weight * overspeed / max(
                        self.cruise_speed, 1.0
                    ),
                    0.02,
                )
                slow_reward = self.terminal_slow_weight * max(
                    0.0, min(1.0, (terminal_speed - speed) / max(
                        self.cruise_speed, 1.0
                    ))
                )
            else:
                speed_penalty = min(
                    self.terminal_speed_weight * cruise_error, 0.02
                )
        else:
            # No speed/braking authority in fixed-speed stages.
            speed_penalty = 0.0
            slow_reward = 0.0
        target_heading = math.atan2(
            self.goal[1] - self.state["position"][1],
            self.goal[0] - self.state["position"][0],
        )
        heading_error = abs(self._wrap_angle(
            target_heading - self.state["yaw"]
        ))
        previous_target_heading = math.atan2(
            self.goal[1] - previous_position[1],
            self.goal[0] - previous_position[0],
        )
        previous_heading_error = abs(self._wrap_angle(
            previous_target_heading - previous_yaw
        ))
        # Potential-based shaping rewards improvement in yaw alignment without
        # paying a constant bonus for merely staying alive or facing the goal.
        yaw_alignment_shaping = self.yaw_alignment_weight * (
            self.reward_gamma * math.cos(heading_error)
            - math.cos(previous_heading_error)
        )
        target_pitch_error = abs(
            math.atan2(
                -(self.goal[2] - self.state["position"][2]),
                max(float(np.hypot(
                    self.goal[0] - self.state["position"][0],
                    self.goal[1] - self.state["position"][1],
                )), 1e-6),
            ) - self.state["pitch"]
        )
        alignment_distance = max(100.0, 4.0 * speed)
        alignment_penalty = (
            self.terminal_alignment_weight * heading_error / math.pi
            + self.terminal_pitch_alignment_weight
            * target_pitch_error / math.pi
            if distance < alignment_distance else 0.0
        )
        # Extra Euclidean potential in the last 50 m gives PPO a terminal
        # gradient without changing behaviour outside the capture region.
        near_goal_shaping = self.reward_gamma * (
            -min(distance, 50.0) / self.terminal_potential_scale
        ) - (
            -min(old_distance, 50.0) / self.terminal_potential_scale
        )
        safety_penalty = min(max(0.0, 15.0 - clearance) / 15.0, 0.02)
        depth_reference = self._depth_reference_now()
        depth_error = abs(position[2] - depth_reference)
        depth_hold_penalty = min(
            self.depth_hold_weight * min(
                (depth_error / self.depth_hold_scale) ** 2,
                1.0,
            ),
            0.02,
        )
        if self.reward_mode == "progress":
            # Two-stage safety shaping on true swept hull clearance:
            #   * cubic warning from soft_distance down to hard_distance
            #   * linear barrier inside hard_distance
            # The cubic term is negligible far away and steep near peaks;
            # the hard barrier exceeds the maximum +1 progress reward before
            # the hull enters the 5 m safety floor.
            soft_distance = self.progress_safety_distance
            hard_distance = self.progress_safety_hard_distance
            soft_span = max(soft_distance - hard_distance, 1e-6)
            soft_fraction = min(
                1.0,
                max(0.0, (soft_distance - clearance) / soft_span),
            )
            hard_fraction = min(
                1.0,
                max(0.0, (hard_distance - clearance) / hard_distance),
            )
            progress_safety_soft = (
                self.progress_safety_weight * soft_fraction ** 3
            )
            progress_safety_hard = (
                self.progress_safety_hard_weight * hard_fraction
            )
            progress_safety_penalty = (
                progress_safety_soft + progress_safety_hard
            )
            reward = (
                navigation_shaping
                - progress_safety_penalty
            )
        else:
            progress_safety_soft = 0.0
            progress_safety_hard = 0.0
            progress_safety_penalty = 0.0
            reward = (
                navigation_shaping
                + yaw_alignment_shaping
                + near_goal_shaping
                - speed_penalty
                - alignment_penalty
                - 0.2 * safety_penalty
                - depth_hold_penalty
                - 0.02
                + slow_reward
            )
        if reached:
            reward += self.reached_bonus
        if collided:
            reward -= self.collision_penalty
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
            "progress_safety_penalty": float(progress_safety_penalty),
            "progress_safety_soft_penalty": float(progress_safety_soft),
            "progress_safety_hard_penalty": float(progress_safety_hard),
            "reward_mode": self.reward_mode,
        }
        terminated = bool(collided or reached or out_of_bounds)
        at_limit = self.steps >= self.max_steps
        info["timeout"] = at_limit and not terminated
        if info["timeout"]:
            reward -= self.timeout_penalty
            terminated = self.terminal_timeout
        truncated = at_limit and not self.terminal_timeout
        return observation, float(reward), terminated, truncated, info

    def close(self):
        pass
