"""Batched GPU environment for static seabed PPO training."""
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv

from .cost_pool import build_cost_field_task
from .dijkstra import build_cost_field
from .env import KNOT_MPS, KinematicUUVEnv
from .terrain import SeabedTerrain


class GpuTerrainVectorEnv(VecEnv):
    """Run kinematic integration, sonar, collision and reward on one GPU."""

    def __init__(
        self,
        num_envs,
        episode_steps,
        cruise_speed_range,
        tensor_device="cuda",
        seed=0,
        env_kwargs=None,
        prefetch_workers=0,
        collision_margin=0.0,
    ):
        self.num_envs = int(num_envs)
        self.tensor_device = torch.device(tensor_device)
        if self.tensor_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "GPU batch environment requested, but CUDA is unavailable"
            )
        kwargs = dict(env_kwargs or {})
        reported_backend = kwargs.get("sensor_backend", "gpu")
        reported_device = kwargs.get("sensor_device", "cuda")
        kwargs.pop("max_steps", None)
        kwargs["sensor_backend"] = "cpu"
        kwargs["sensor_device"] = "cpu"
        template = KinematicUUVEnv(
            cruise_speed_range=cruise_speed_range,
            max_steps=episode_steps,
            **kwargs,
        )
        self.render_mode = None
        super().__init__(
            self.num_envs,
            template.observation_space,
            template.action_space,
        )
        self._copy_template(
            template,
            sensor_backend=reported_backend,
            sensor_device=reported_device,
        )
        # Training-only safety buffer: the evaluator keeps the true hull radius.
        self.uuv_radius = float(self.uuv_radius) + max(
            0.0, float(collision_margin)
        )
        template.close()
        self.base_seed = int(seed)
        self._rngs = [
            np.random.default_rng(self.base_seed + index)
            for index in range(self.num_envs)
        ]
        self._current_rngs = [
            np.random.default_rng(self.base_seed + 1_000_000 + index)
            for index in range(self.num_envs)
        ]
        self._closed = False

        lower, upper = self.planning_bounds
        self.x_axis = np.arange(
            lower[0],
            upper[0] + 0.5 * self.terrain_resolution,
            self.terrain_resolution,
        )
        self.y_axis = np.arange(
            lower[1],
            upper[1] + 0.5 * self.terrain_resolution,
            self.terrain_resolution,
        )
        self.terrain_x0 = float(self.x_axis[0])
        self.terrain_y0 = float(self.y_axis[0])
        self.terrain_dx = float(self.x_axis[1] - self.x_axis[0])
        self.terrain_dy = float(self.y_axis[1] - self.y_axis[0])
        self.height_values = torch.zeros(
            (
                self.num_envs,
                len(self.y_axis),
                len(self.x_axis),
            ),
            dtype=torch.float32,
            device=self.tensor_device,
        )

        self.states = torch.zeros(
            (self.num_envs, 8),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self.goals = torch.zeros(
            (self.num_envs, 3),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self.depth_references = torch.zeros(
            self.num_envs,
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self.currents = torch.zeros(
            (self.num_envs, 3),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self.episode_rewards = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_lengths = np.zeros(self.num_envs, dtype=np.int64)

        history_buffer_length = (
            (self.sonar_history_length - 1) * self.sonar_history_stride + 1
            if self.sonar_history_length > 0 else 1
        )
        self.history_buffer_length = history_buffer_length
        self.sonar_history = torch.zeros(
            (
                self.num_envs,
                history_buffer_length,
                *self.sonar_shape,
            ),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self._prepare_sonar_geometry()
        self._prepare_body_geometry()
        self._sweep_fraction = torch.linspace(
            0.0, 1.0, self.body_sweep_samples,
            device=self.tensor_device,
        )
        radius = self.uuv_radius
        self._body_lower = torch.as_tensor(
            self.planning_bounds[0] + radius,
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self._body_upper = torch.as_tensor(
            self.planning_bounds[1] - radius,
            dtype=torch.float32,
            device=self.tensor_device,
        )

        if self.use_dijkstra:
            cost_lower = (
                np.floor(lower / self.dijkstra_resolution)
                * self.dijkstra_resolution
            )
            cost_upper = (
                np.ceil(upper / self.dijkstra_resolution)
                * self.dijkstra_resolution
            )
            self.cost_origin = cost_lower
            self.cost_shape = tuple(
                np.floor(
                    (cost_upper - cost_lower) / self.dijkstra_resolution
                ).astype(int) + 1
            )
            self.cost_fields = torch.full(
                (self.num_envs, *self.cost_shape),
                float("inf"),
                dtype=torch.float32,
                device=self.tensor_device,
            )
            self._cost_origin_t = torch.as_tensor(
                cost_lower,
                dtype=torch.float32,
                device=self.tensor_device,
            )
            self._cost_shape_t = torch.as_tensor(
                self.cost_shape,
                dtype=torch.long,
                device=self.tensor_device,
            )
            self._cost_strides_t = torch.tensor(
                (
                    self.cost_shape[1] * self.cost_shape[2],
                    self.cost_shape[2],
                    1,
                ),
                dtype=torch.long,
                device=self.tensor_device,
            )
            self._cost_lower_t = self._cost_origin_t
            self._cost_upper_t = self._cost_origin_t + (
                self._cost_shape_t.float() - 1.0
            ) * self.dijkstra_resolution
            self._cost_corners = tuple(
                (
                    torch.tensor(
                        (dx, dy, dz),
                        dtype=torch.long,
                        device=self.tensor_device,
                    ),
                    dx, dy, dz,
                )
                for dx in (0, 1)
                for dy in (0, 1)
                for dz in (0, 1)
            )
        else:
            self.cost_origin = None
            self.cost_shape = None
            self.cost_fields = None
            self._cost_origin_t = None
            self._cost_shape_t = None
            self._cost_strides_t = None
            self._cost_lower_t = None
            self._cost_upper_t = None
            self._cost_corners = ()

        self.prefetch_workers = max(0, int(prefetch_workers))
        self._cost_executor = None
        self._pending_episodes = [None] * self.num_envs
        if self.prefetch_workers > 0 and self.use_dijkstra:
            self._cost_executor = ProcessPoolExecutor(
                max_workers=self.prefetch_workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
        self.terrain_objects = [None] * self.num_envs
        if self._cost_executor is not None:
            for index in range(self.num_envs):
                self._prefetch_episode(index)
        self._reset_all()

    def _copy_template(self, env, sensor_backend, sensor_device):
        attributes = (
            "dt", "max_steps", "terminal_timeout", "speed_min", "speed_max",
            "cruise_speed_range",
            "max_accel", "max_decel", "max_yaw_rate", "max_yaw_accel",
            "min_yaw_rate", "max_lat_accel", "min_turn_radius",
            "max_pitch_rate", "max_pitch", "uuv_length", "uuv_diameter",
            "uuv_radius", "goal_distance_range", "terrain_resolution",
            "terrain_peak_count_min", "terrain_peak_count_max",
            "terrain_base_height_range", "terrain_max_height",
            "terrain_safety_margin", "terrain_goal_clearance",
            "terrain_cruise_height", "depth_hold_weight",
            "depth_hold_scale", "goal_radius", "planning_bounds",
            "dijkstra_resolution", "vertical_cost_scale", "use_dijkstra",
            "build_teacher_path", "reward_mode",
            "dijkstra_potential_scale", "distance_potential_scale",
            "reward_gamma", "sonar_history_length",
            "sonar_history_stride", "sensor_backend", "sensor_device",
            "cruise_speed", "current_speed_max", "sonar_noise_std",
        )
        for name in attributes:
            setattr(self, name, getattr(env, name))
        self.sensor_backend = str(sensor_backend)
        self.sensor_device = str(sensor_device)
        self.batched_gpu_env = True
        self.sonar_shape = env.sonar.observation_shape
        self._views = env.sonar._views
        self._angles = env.sonar._angles

    def _prepare_sonar_geometry(self):
        self.sonar_range_min = 1.0
        self.sonar_range_max = 150.0
        self.sonar_samples = 64
        self.view_order = ("front", "left", "right")
        local = []
        for name in self.view_order:
            elevation, azimuth = self._angles[name]
            elevation_grid, azimuth_grid = np.meshgrid(
                elevation, azimuth, indexing="ij"
            )
            cos_elevation = np.cos(elevation_grid)
            directions = np.stack((
                cos_elevation * np.cos(azimuth_grid),
                cos_elevation * np.sin(azimuth_grid),
                np.sin(elevation_grid),
            ), axis=-1).reshape(-1, 3)
            local.append(directions)
        self.local_directions = torch.as_tensor(
            np.stack(local),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self.sonar_sample_distances = torch.linspace(
            self.sonar_range_min,
            self.sonar_range_max,
            self.sonar_samples,
            device=self.tensor_device,
        )

    def _prepare_body_geometry(self):
        body_samples = max(2, int(np.ceil(self.uuv_length / 0.20)) + 1)
        self.body_offsets = torch.linspace(
            -0.5 * self.uuv_length,
            0.5 * self.uuv_length,
            body_samples,
            device=self.tensor_device,
        )
        self.body_sweep_samples = max(
            4,
            int(np.ceil(self.speed_max * self.dt / 0.25)) + 4,
        )

    @staticmethod
    def _wrap_angle(angle):
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    def _terrain_height(self, x, y):
        height, width = self.height_values.shape[1:]
        original_shape = x.shape
        x = x.reshape(self.num_envs, -1)
        y = y.reshape(self.num_envs, -1)
        x_fraction = torch.clamp(
            (x - self.terrain_x0) / self.terrain_dx,
            0.0,
            width - 1.0,
        )
        y_fraction = torch.clamp(
            (y - self.terrain_y0) / self.terrain_dy,
            0.0,
            height - 1.0,
        )
        x0 = torch.floor(x_fraction).long()
        y0 = torch.floor(y_fraction).long()
        x1 = torch.clamp(x0 + 1, max=width - 1)
        y1 = torch.clamp(y0 + 1, max=height - 1)
        fx = x_fraction - x0
        fy = y_fraction - y0
        flat = self.height_values.reshape(self.num_envs, -1)
        row_stride = width
        index00 = y0 * row_stride + x0
        index10 = y0 * row_stride + x1
        index01 = y1 * row_stride + x0
        index11 = y1 * row_stride + x1
        value = (
            flat.gather(1, index00) * (1.0 - fx) * (1.0 - fy)
            + flat.gather(1, index10) * fx * (1.0 - fy)
            + flat.gather(1, index01) * (1.0 - fx) * fy
            + flat.gather(1, index11) * fx * fy
        )
        return value.reshape(original_shape)

    def _rotation_matrices(self, pitch, yaw):
        sp, cp = torch.sin(pitch), torch.cos(pitch)
        sy, cy = torch.sin(yaw), torch.cos(yaw)
        zero = torch.zeros_like(sy)
        return torch.stack((
            torch.stack((cp * cy, -sy, zero), dim=-1),
            torch.stack((cp * sy, cy, zero), dim=-1),
            torch.stack((-sp, zero, cp), dim=-1),
        ), dim=-2)

    def _body_axes(self, yaw, pitch):
        cp = torch.cos(pitch)
        return torch.stack((
            cp * torch.cos(yaw),
            cp * torch.sin(yaw),
            -torch.sin(pitch),
        ), dim=-1)

    def _sensor_origins(self):
        axis = self._body_axes(self.states[:, 5], self.states[:, 6])
        return self.states[:, :3] + 0.5 * self.uuv_length * axis

    def _sonar(self):
        origins = self._sensor_origins()
        rotations = self._rotation_matrices(
            self.states[:, 6],
            self.states[:, 5],
        )
        channels = []
        for view_index in range(len(self.view_order)):
            directions = torch.einsum(
                "vj,nij->nvi",
                self.local_directions[view_index],
                rotations,
            )
            points = (
                origins[:, None, None, :]
                + self.sonar_sample_distances[None, None, :, None]
                * directions[:, :, None, :]
            )
            heights = self._terrain_height(
                points[..., 0],
                points[..., 1],
            )
            inside = (
                (points[..., 0] >= self.x_axis[0])
                & (points[..., 0] <= self.x_axis[-1])
                & (points[..., 1] >= self.y_axis[0])
                & (points[..., 1] <= self.y_axis[-1])
            )
            below = inside & (points[..., 2] <= heights)
            has_hit = below.any(dim=2)
            first = torch.argmax(below.to(torch.int8), dim=2)
            nearest = torch.where(
                has_hit,
                self.sonar_sample_distances[first],
                torch.full_like(
                    first,
                    self.sonar_range_max,
                    dtype=torch.float32,
                ),
            )
            hit = has_hit.to(torch.float32)
            normalized = torch.clamp(
                (nearest - self.sonar_range_min)
                / (self.sonar_range_max - self.sonar_range_min),
                0.0,
                1.0,
            ).reshape(
                self.num_envs,
                *self.sonar_shape[1:],
            )
            if self.sonar_noise_std > 0.0:
                normalized = torch.clamp(
                    normalized
                    + torch.randn_like(normalized) * self.sonar_noise_std,
                    0.0,
                    1.0,
                )
            channels.extend((
                normalized,
                hit.reshape_as(normalized),
            ))
        return torch.stack(channels, dim=1)

    def _body_swept_clearance(self, previous_position, previous_yaw,
                              previous_pitch):
        previous_axis = self._body_axes(previous_yaw, previous_pitch)
        current_axis = self._body_axes(self.states[:, 5], self.states[:, 6])
        previous_points = (
            previous_position[:, None, :]
            + self.body_offsets[None, :, None] * previous_axis[:, None, :]
        )
        current_points = (
            self.states[:, :3].unsqueeze(1)
            + self.body_offsets[None, :, None] * current_axis[:, None, :]
        )
        points = (
            previous_points[:, :, None, :]
            + self._sweep_fraction[None, None, :, None]
            * (current_points - previous_points)[:, :, None, :]
        )
        clearance = (
            points[..., 2]
            - self._terrain_height(points[..., 0], points[..., 1])
            - self.uuv_radius
        )
        minimum = clearance.amin(dim=(1, 2))
        return minimum <= 0.0, minimum

    def _body_outside_bounds(self):
        axis = self._body_axes(self.states[:, 5], self.states[:, 6])
        points = (
            self.states[:, None, :3]
            + self.body_offsets[None, :, None] * axis[:, None, :]
        )
        return (
            (points < self._body_lower) | (points > self._body_upper)
        ).any(dim=(1, 2))

    def _max_cost(self):
        finite = torch.isfinite(self.cost_fields)
        maximum = torch.where(
            finite,
            self.cost_fields,
            torch.full_like(self.cost_fields, -float("inf")),
        ).amax(dim=(1, 2, 3))
        return torch.where(
            torch.isfinite(maximum),
            maximum,
            torch.zeros_like(maximum),
        )

    def _interpolate_cost(self, positions, max_cost=None):
        coordinate = (
            positions - self._cost_origin_t
        ) / self.dijkstra_resolution
        base = torch.floor(coordinate).long()
        base = torch.minimum(base, self._cost_shape_t - 2).clamp_min(0)
        # An exact upper face belongs to the last cell with fraction one.
        fraction = (coordinate - base).clamp(0.0, 1.0)
        value = torch.zeros(self.num_envs, device=self.tensor_device)
        weight_sum = torch.zeros_like(value)
        flat_cost = self.cost_fields.reshape(self.num_envs, -1)
        for offset, dx, dy, dz in self._cost_corners:
            index = base + offset
            flat_index = (index * self._cost_strides_t).sum(dim=1)
            cost = flat_cost.gather(1, flat_index[:, None])[:, 0]
            wx = fraction[:, 0] if dx else 1.0 - fraction[:, 0]
            wy = fraction[:, 1] if dy else 1.0 - fraction[:, 1]
            wz = fraction[:, 2] if dz else 1.0 - fraction[:, 2]
            weight = wx * wy * wz
            finite = torch.isfinite(cost)
            value = value + torch.where(
                finite, weight * cost, torch.zeros_like(cost)
            )
            weight_sum = weight_sum + torch.where(
                finite, weight, torch.zeros_like(weight)
            )
        if max_cost is None:
            max_cost = self._max_cost()
        outside = coordinate < 0.0
        outside |= coordinate > self._cost_shape_t.float() - 1.0
        outside = outside.any(dim=1)
        # Zero cost is valid at the goal. Only positive interpolation weight
        # distinguishes a usable neighborhood from an unreachable cell.
        has_weight = weight_sum > 0.0
        cost = value / torch.where(has_weight, weight_sum, 1.0)
        cost = torch.where(has_weight, cost, max_cost)
        outside_distance = (
            (self._cost_lower_t - positions).clamp_min(0.0)
            + (positions - self._cost_upper_t).clamp_min(0.0)
        ).norm(dim=1)
        return torch.where(outside, max_cost + outside_distance, cost)

    def _sample_episode_terrain(self, index):
        rng = self._rngs[index]
        terrain = SeabedTerrain.sample(
            rng,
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
        start_height = float(terrain.height(0.0, 0.0))
        start_z = max(
            self.terrain_cruise_height,
            start_height + self.terrain_goal_clearance,
        )
        best_goal = None
        best_height = float("inf")
        for _ in range(200):
            distance = float(rng.uniform(*self.goal_distance_range))
            yaw = float(rng.uniform(-np.pi / 4.0, np.pi / 4.0))
            goal_xy = np.array([
                distance * np.cos(yaw),
                distance * np.sin(yaw),
            ])
            goal_height = float(terrain.height(goal_xy[0], goal_xy[1]))
            if goal_height + self.terrain_goal_clearance <= start_z:
                goal = np.array([goal_xy[0], goal_xy[1], start_z])
                break
            if goal_height < best_height and goal_height < start_z:
                best_height = goal_height
                best_goal = np.array([goal_xy[0], goal_xy[1], start_z])
        else:
            if best_goal is None:
                raise RuntimeError("failed to sample a valid seabed episode")
            goal = best_goal
        return terrain, start_z, goal

    def _build_cost_field(self, goal, terrain):
        cost, _, _, _ = build_cost_field(
            goal,
            terrain.height,
            resolution=self.dijkstra_resolution,
            terrain_margin=self.terrain_safety_margin,
            planning_bounds=self.planning_bounds,
            vertical_cost_scale=self.vertical_cost_scale,
        )
        return cost

    def _submit_cost_field(self, goal, terrain):
        return self._cost_executor.submit(
            build_cost_field_task,
            np.asarray(goal, dtype=np.float64),
            terrain.height_grid,
            terrain.x_axis,
            terrain.y_axis,
            self.dijkstra_resolution,
            self.terrain_safety_margin,
            self.planning_bounds,
            self.vertical_cost_scale,
        )

    def _prefetch_episode(self, index):
        """Sample the next episode now and build its cost field off-process."""
        terrain, start_z, goal = self._sample_episode_terrain(index)
        future = (
            self._submit_cost_field(goal, terrain)
            if self._cost_executor is not None else None
        )
        self._pending_episodes[index] = (terrain, start_z, goal, future)

    def _take_episode(self, index):
        pending = self._pending_episodes[index]
        self._pending_episodes[index] = None
        if pending is None:
            terrain, start_z, goal = self._sample_episode_terrain(index)
            future = None
        else:
            terrain, start_z, goal, future = pending
        cost = None
        if self.use_dijkstra:
            if future is not None:
                try:
                    cost = future.result()
                except Exception as error:  # pragma: no cover - defensive
                    print(
                        f"cost-field worker failed ({error}); "
                        "building synchronously",
                        flush=True,
                    )
                    cost = self._build_cost_field(goal, terrain)
            else:
                cost = self._build_cost_field(goal, terrain)
        if self._cost_executor is not None:
            self._prefetch_episode(index)
        return terrain, start_z, goal, cost

    def _discard_pending_episodes(self):
        for index, pending in enumerate(self._pending_episodes):
            if pending is not None and pending[3] is not None:
                pending[3].cancel()
            self._pending_episodes[index] = None

    def _reset_indices(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            return
        heights = []
        goals = []
        depths = []
        costs = []
        currents = []
        for index in indices.tolist():
            terrain, start_z, goal, cost = self._take_episode(index)
            self.terrain_objects[index] = terrain
            heights.append(terrain.height_grid)
            goals.append(goal)
            depths.append(start_z)
            if cost is not None:
                costs.append(cost)
            rng = self._current_rngs[index]
            currents.append(self.current_speed_max * np.array([
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-0.3, 0.3),
            ]))
        index_tensor = torch.as_tensor(
            indices, dtype=torch.long, device=self.tensor_device
        )
        self.height_values[index_tensor] = torch.as_tensor(
            np.stack(heights),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self.goals[index_tensor] = torch.as_tensor(
            np.stack(goals),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self.depth_references[index_tensor] = torch.as_tensor(
            depths,
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self.currents[index_tensor] = torch.as_tensor(
            np.stack(currents),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        reset_states = torch.zeros(
            (len(indices), 8),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        reset_states[:, 0] = 0.0
        reset_states[:, 1] = 0.0
        reset_states[:, 2] = self.depth_references[index_tensor]
        reset_states[:, 3] = self.speed_min
        reset_states[:, 4] = 0.0
        reset_states[:, 5] = 0.0
        reset_states[:, 6] = 0.0
        reset_states[:, 7] = 0.0
        self.states[index_tensor] = reset_states
        self.episode_rewards[indices] = 0.0
        self.episode_lengths[indices] = 0
        if self.use_dijkstra:
            self.cost_fields[index_tensor] = torch.as_tensor(
                np.stack(costs),
                dtype=torch.float32,
                device=self.tensor_device,
            )

    def _reset_all(self):
        self._reset_indices(np.arange(self.num_envs))
        sonar = self._sonar()
        self.sonar_history[:] = sonar[:, None, :, :, :]
        return self._build_observation(sonar)

    def _build_observation(self, sonar, indices=None):
        states = self.states if indices is None else self.states[indices]
        goals = self.goals if indices is None else self.goals[indices]
        depth_references = (
            self.depth_references if indices is None
            else self.depth_references[indices]
        )
        if indices is not None:
            sonar = sonar[indices]
        delta = goals - states[:, :3]
        distance = delta.norm(dim=1).clamp_min(1e-6)
        horizontal = torch.hypot(delta[:, 0], delta[:, 1])
        target_pitch = (
            torch.atan2(-delta[:, 2], horizontal.clamp_min(1e-6))
            - states[:, 6]
        )
        target_yaw = self._wrap_angle(
            torch.atan2(delta[:, 1], delta[:, 0]) - states[:, 5]
        )
        target = torch.stack((
            target_pitch,
            target_yaw,
            self.cruise_speed - states[:, 3],
            (distance / 1000.0).clamp(0.0, 1.0),
        ), dim=1)
        motion = torch.stack((
            states[:, 3],
            torch.full_like(states[:, 3], self.cruise_speed),
            torch.full_like(states[:, 3], self.speed_min),
            torch.full_like(states[:, 3], self.speed_max),
            states[:, 4],
            states[:, 6],
            states[:, 7],
            (states[:, 2] - depth_references)
            / self.depth_hold_scale,
        ), dim=1)
        observation = {
            "sonar": sonar.cpu().numpy(),
            "target": target.cpu().numpy(),
            "motion": motion.cpu().numpy(),
        }
        if self.sonar_history_length > 0:
            history = (
                self.sonar_history if indices is None
                else self.sonar_history[indices]
            )
            observation["sonar_history"] = history[
                :, ::self.sonar_history_stride
            ].cpu().numpy()
        return observation

    def reset(self):
        return self._reset_all()

    def step_async(self, actions):
        self._actions = torch.as_tensor(
            actions,
            dtype=torch.float32,
            device=self.tensor_device,
        ).clamp(-1.0, 1.0)

    def step_wait(self):
        actions = self._actions
        previous_states = self.states.clone()
        previous_position = previous_states[:, :3].clone()
        previous_yaw = previous_states[:, 5].clone()
        previous_pitch = previous_states[:, 6].clone()
        old_distance = (self.goals - previous_position).norm(dim=1)

        desired_speed = self.speed_min + 0.5 * (actions[:, 0] + 1.0) * (
            self.speed_max - self.speed_min
        )
        acceleration = (
            (desired_speed - self.states[:, 3]) / self.dt
        ).clamp(-self.max_decel, self.max_accel)
        self.states[:, 3] = (
            self.states[:, 3] + acceleration * self.dt
        ).clamp(self.speed_min, self.speed_max)

        speed = self.states[:, 3].clamp_min(1.0)
        yaw_limit = torch.minimum(
            torch.full_like(speed, self.max_yaw_rate),
            torch.minimum(
                torch.full_like(speed, self.max_lat_accel) / speed,
                torch.maximum(
                    torch.full_like(speed, self.min_yaw_rate),
                    speed / self.min_turn_radius,
                ),
            ),
        )
        target_yaw_rate = actions[:, 1] * yaw_limit
        self.states[:, 4] = torch.clamp(
            target_yaw_rate,
            self.states[:, 4] - self.max_yaw_accel * self.dt,
            self.states[:, 4] + self.max_yaw_accel * self.dt,
        )
        self.states[:, 5] = self._wrap_angle(
            self.states[:, 5] + self.states[:, 4] * self.dt
        )
        target_pitch_rate = actions[:, 2] * self.max_pitch_rate
        self.states[:, 7] = torch.clamp(
            target_pitch_rate,
            self.states[:, 7] - self.max_yaw_accel * self.dt,
            self.states[:, 7] + self.max_yaw_accel * self.dt,
        )
        self.states[:, 6] = torch.clamp(
            self.states[:, 6] + self.states[:, 7] * self.dt,
            -self.max_pitch,
            self.max_pitch,
        )
        at_pitch_limit = (
            self.states[:, 6].abs() >= self.max_pitch
        ) & (
            torch.sign(self.states[:, 7])
            == torch.sign(self.states[:, 6])
        )
        self.states[:, 7] = torch.where(
            at_pitch_limit,
            torch.zeros_like(self.states[:, 7]),
            self.states[:, 7],
        )
        cos_pitch = torch.cos(self.states[:, 6])
        displacement = self.states[:, 3:4] * self.dt * torch.stack((
            cos_pitch * torch.cos(self.states[:, 5]),
            cos_pitch * torch.sin(self.states[:, 5]),
            -torch.sin(self.states[:, 6]),
        ), dim=1)
        self.states[:, :3] += displacement + self.currents * self.dt

        distance = (self.goals - self.states[:, :3]).norm(dim=1)
        collided, clearance = self._body_swept_clearance(
            previous_position,
            previous_yaw,
            previous_pitch,
        )
        segment = self.states[:, :3] - previous_position
        segment_length_squared = segment.square().sum(dim=1)
        fraction = (
            ((self.goals - previous_position) * segment).sum(dim=1)
            / segment_length_squared.clamp_min(1e-12)
        ).clamp(0.0, 1.0)
        closest = previous_position + fraction[:, None] * segment
        reached = (self.goals - closest).norm(dim=1) <= self.goal_radius
        out_of_bounds = self._body_outside_bounds()

        if self.reward_mode == "dijkstra":
            max_cost = self._max_cost()
            cost_previous = self._interpolate_cost(
                previous_position, max_cost
            )
            cost_current = self._interpolate_cost(
                self.states[:, :3], max_cost
            )
            potential_previous = -cost_previous / self.dijkstra_potential_scale
            potential_current = -cost_current / self.dijkstra_potential_scale
            navigation_shaping = (
                self.reward_gamma * potential_current
                - potential_previous
            )
        else:
            potential_current = -distance / self.distance_potential_scale
            previous_potential = (
                -old_distance / self.distance_potential_scale
            )
            navigation_shaping = (
                self.reward_gamma * potential_current
                - previous_potential
            )

        speed = self.states[:, 3]
        brake_speed = torch.sqrt(torch.clamp(
            2.0 * self.max_decel * (distance - self.goal_radius),
            min=0.0,
        ))
        terminal_speed = torch.clamp(
            brake_speed, self.speed_min, self.cruise_speed
        )
        cruise_error = (
            (speed - self.cruise_speed).abs()
            / max(self.cruise_speed, 1.0)
        )
        terminal_error = (
            (speed - terminal_speed).abs()
            / max(self.cruise_speed, 1.0)
        )
        braking = distance < (
            self.cruise_speed * self.cruise_speed
            / (2.0 * self.max_decel) + self.goal_radius
        )
        speed_penalty = torch.where(
            braking, 0.8 * terminal_error, 0.8 * cruise_error
        )
        target_heading = torch.atan2(
            self.goals[:, 1] - self.states[:, 1],
            self.goals[:, 0] - self.states[:, 0],
        )
        heading_error = self._wrap_angle(
            target_heading - self.states[:, 5]
        ).abs()
        alignment_penalty = torch.where(
            distance < 100.0,
            0.3 * heading_error / math.pi,
            torch.zeros_like(heading_error),
        )
        near_goal_shaping = self.reward_gamma * (
            -torch.clamp(distance, max=50.0) / 50.0
        ) - (-torch.clamp(old_distance, max=50.0) / 50.0)
        safety_penalty = (15.0 - clearance).clamp_min(0.0) / 15.0
        depth_error = (
            self.states[:, 2] - self.depth_references
        ).abs()
        depth_penalty = self.depth_hold_weight * torch.clamp(
            (depth_error / self.depth_hold_scale).square(),
            0.0,
            1.0,
        )
        reward = (
            navigation_shaping
            + near_goal_shaping
            - speed_penalty
            - alignment_penalty
            - 0.2 * safety_penalty
            - depth_penalty
            - 0.02
        )
        reward = reward + reached.float() * 100.0
        reward = reward - collided.float() * 200.0
        reward = reward - out_of_bounds.float() * 200.0
        at_limit = torch.as_tensor(
            self.episode_lengths + 1 >= self.max_steps,
            dtype=torch.bool,
            device=self.tensor_device,
        )
        terminated = collided | reached | out_of_bounds
        timeout = at_limit & ~terminated
        done = terminated | at_limit
        reward = torch.where(timeout, reward - 150.0, reward)
        sonar = self._sonar()
        if self.sonar_history_length > 0:
            self.sonar_history[:, :-1] = self.sonar_history[:, 1:].clone()
            self.sonar_history[:, -1] = sonar
        # One bulk device-to-host transfer keeps the Python info loop from
        # triggering hundreds of per-scalar CUDA synchronisations.
        values = torch.stack((
            distance,
            self.states[:, 3],
            self.states[:, 4],
            self.states[:, 6],
            clearance,
            depth_error,
            depth_penalty,
            potential_current,
        ), dim=1).detach().cpu().numpy()
        flags = torch.stack((
            collided, reached, out_of_bounds, timeout,
        ), dim=1).to(torch.uint8).cpu().numpy().astype(bool)
        rewards_np = reward.detach().cpu().numpy().astype(np.float32)
        self.episode_rewards += rewards_np
        self.episode_lengths += 1
        dones_np = flags[:, :3].any(axis=1) | flags[:, 3]
        timeouts_np = flags[:, 3]
        reset_indices = np.flatnonzero(dones_np)
        terminal_observation = (
            self._build_observation(sonar, reset_indices)
            if reset_indices.size else None
        )
        terminal_positions = {
            int(index): position
            for position, index in enumerate(reset_indices)
        }
        infos = []
        for index in range(self.num_envs):
            terminal = bool(dones_np[index])
            info = {
                "distance_to_goal": float(values[index, 0]),
                "collision": bool(flags[index, 0]),
                "reached": bool(flags[index, 1]),
                "out_of_bounds": bool(flags[index, 2]),
                "speed_mps": float(values[index, 1]),
                "cruise_speed_mps": float(self.cruise_speed),
                "yaw_rate_rad_s": float(values[index, 2]),
                "pitch_rad": float(values[index, 3]),
                "clearance_m": float(values[index, 4]),
                "depth_hold_error_m": float(values[index, 5]),
                "depth_hold_penalty": float(values[index, 6]),
                "dijkstra_potential": float(values[index, 7]),
                "reward_mode": self.reward_mode,
                "timeout": bool(timeouts_np[index]),
                "TimeLimit.truncated": bool(timeouts_np[index]) and not self.terminal_timeout,
            }
            if terminal:
                position = terminal_positions[index]
                info["episode"] = {
                    "r": float(self.episode_rewards[index]),
                    "l": int(self.episode_lengths[index]),
                    "t": float(self.episode_lengths[index] * self.dt),
                }
                info["is_success"] = float(flags[index, 1])
                info["terminal_observation"] = {
                    key: value[position].copy()
                    for key, value in terminal_observation.items()
                }
            infos.append(info)

        if reset_indices.size:
            self._reset_indices(reset_indices)
            reset_sonar = self._sonar()
            if self.sonar_history_length > 0:
                for index in reset_indices.tolist():
                    self.sonar_history[index] = reset_sonar[index]
            sonar = reset_sonar
            self.episode_rewards[reset_indices] = 0.0
            self.episode_lengths[reset_indices] = 0

        observation = self._build_observation(sonar)
        return observation, rewards_np, dones_np, infos

    def seed(self, seed=None):
        if seed is not None:
            self.base_seed = int(seed)
        self._rngs = [
            np.random.default_rng(self.base_seed + index)
            for index in range(self.num_envs)
        ]
        self._current_rngs = [
            np.random.default_rng(self.base_seed + 1_000_000 + index)
            for index in range(self.num_envs)
        ]
        self._discard_pending_episodes()
        if self._cost_executor is not None:
            for index in range(self.num_envs):
                self._prefetch_episode(index)
        return list(range(self.base_seed, self.base_seed + self.num_envs))

    def get_attr(self, attr_name, indices=None):
        if attr_name == "unwrapped":
            values = [self] * self.num_envs
        else:
            value = getattr(self, attr_name)
            values = [value] * self.num_envs
        if indices is None:
            return values
        return [values[index] for index in indices]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None,
                   **method_kwargs):
        values = []
        for _ in range(self.num_envs):
            target = getattr(self, method_name, None)
            if target is None:
                raise AttributeError(method_name)
            values.append(target(*method_args, **method_kwargs))
        if indices is not None:
            return [values[index] for index in indices]
        return values

    def env_is_wrapped(self, wrapper_class, indices=None):
        count = self.num_envs if indices is None else len(indices)
        return [False] * count

    def render(self, mode=None):
        return None

    def close(self):
        self._closed = True
        self._discard_pending_episodes()
        if self._cost_executor is not None:
            self._cost_executor.shutdown(wait=False, cancel_futures=True)
            self._cost_executor = None
