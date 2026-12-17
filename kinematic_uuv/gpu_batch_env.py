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
        # Environment noise uses its own stream so ablations are independent
        # of the policy sampling RNG.
        self._noise_generator = torch.Generator(device=self.tensor_device)
        self._noise_generator.manual_seed(self.base_seed + 7_000_000)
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
        
        # Pre-calculate terrain grid for faster resets
        x_t = torch.from_numpy(self.x_axis).to(device=self.tensor_device, dtype=torch.float32)
        y_t = torch.from_numpy(self.y_axis).to(device=self.tensor_device, dtype=torch.float32)
        self.grid_y, self.grid_x = torch.meshgrid(y_t, x_t, indexing="ij")

        self.height_values = torch.zeros(
            (
                self.num_envs,
                len(self.y_axis),
                len(self.x_axis),
            ),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self._flat_curriculum_terrain = None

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
        self.filtered_actions = torch.zeros(
            (self.num_envs, 3),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self._target_noise_scale = torch.tensor(
            (0.02, 0.02, 0.2, 0.001),
            dtype=torch.float32,
            device=self.tensor_device,
        )
        self._motion_noise_scale = torch.tensor(
            (0.2, 0.0, 0.0, 0.0, 0.01, 0.005, 0.005, 0.05),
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
            "pitch_control_enabled", "speed_control_enabled",
            "uuv_displacement", "uuv_radius", "goal_distance_range",
            "terrain_resolution",
            "terrain_peak_count_min", "terrain_peak_count_max",
            "terrain_base_height_range", "terrain_max_height",
            "terrain_safety_margin", "terrain_goal_clearance",
            "terrain_cruise_height", "terrain_peak_sigma_range",
            "terrain_peak_amplitude_range", "terrain_roughness_scale",
            "terrain_corridor", "terrain_corridor_ridge_count",
            "terrain_corridor_ridge_height", "terrain_corridor_gap_width",
            "terrain_corridor_wall_height", "terrain_corridor_half_width",
            "terrain_follow_height", "terrain_stage",
            "goal_depth_offset", "depth_hold_weight",
            "depth_hold_scale", "goal_radius", "reached_bonus",
            "terminal_speed_weight", "terminal_alignment_weight",
            "terminal_potential_scale", "terminal_brake_weight",
            "terminal_slow_weight", "terminal_pitch_alignment_weight",
            "planning_bounds",
            "dijkstra_resolution", "vertical_cost_scale", "use_dijkstra",
            "build_teacher_path", "reward_mode",
            "dijkstra_potential_scale", "distance_potential_scale",
            "reward_gamma", "yaw_alignment_weight",
            "progress_safety_weight", "progress_safety_distance",
            "progress_safety_hard_weight",
            "progress_safety_hard_distance",
            "sonar_history_length",
            "sonar_history_stride", "sonar_pool_size",
            "current_tau", "current_noise_std",
            "sensor_backend", "sensor_device",
            "cruise_speed", "current_speed_max", "sonar_noise_std",
            "sonar_range_max", "use_privileged", "actuator_tau",
            "actuator_noise_std",
            "collision_penalty", "timeout_penalty",
            "nav_noise_scale", "sonar_dropout",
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
        if not hasattr(self, "sonar_range_max"):
            self.sonar_range_max = 400.0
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
        body_samples = max(2, int(np.ceil(self.uuv_length / 0.50)) + 1)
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

    def _terrain_height(self, x, y, height_values=None):
        if height_values is None:
            height_values = self.height_values
        height, width = height_values.shape[1:]
        original_shape = x.shape
        batch = height_values.shape[0]
        x = x.reshape(batch, -1)
        y = y.reshape(batch, -1)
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
        flat = height_values.reshape(batch, -1)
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
                    + torch.randn(
                        normalized.shape,
                        generator=self._noise_generator,
                        device=self.tensor_device,
                        dtype=normalized.dtype,
                    ) * self.sonar_noise_std,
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
        for _scene in range(10):
            provisional_distance = float(rng.uniform(*self.goal_distance_range))
            provisional_yaw = float(rng.uniform(-np.pi / 4.0, np.pi / 4.0))
            provisional_goal_xy = np.array([
                provisional_distance * np.cos(provisional_yaw),
                provisional_distance * np.sin(provisional_yaw),
            ])
            corridor = (
                ((0.0, 0.0), provisional_goal_xy)
                if self.terrain_corridor else None
            )
            if self.terrain_stage == 0:
                # Curriculum warm-up: a truly flat, obstacle-free seabed.
                # Cache the immutable scene so reset does not recopy the same
                # full terrain raster from GPU to CPU on every episode.
                if self._flat_curriculum_terrain is None:
                    flat_height = torch.full_like(self.grid_x, 3.0)
                    self._flat_curriculum_terrain = SeabedTerrain(
                        flat_height.detach().cpu().numpy(),
                        self.x_axis,
                        self.y_axis,
                        height_tensor=flat_height,
                    )
                terrain = self._flat_curriculum_terrain
            elif self.terrain_stage > 0:
                from kinematic_uuv.terrain_curriculum import (
                    sample_curriculum_terrain,
                )
                terrain = sample_curriculum_terrain(
                    rng,
                    self.terrain_stage,
                    self.planning_bounds,
                    resolution=self.terrain_resolution,
                    max_height=self.terrain_max_height,
                    start_xy=(0.0, 0.0),
                    goal_xy=provisional_goal_xy,
                    peak_sigma_range=self.terrain_peak_sigma_range,
                    peak_amplitude_range=self.terrain_peak_amplitude_range,
                    device=self.tensor_device,
                    grid_x=self.grid_x,
                    grid_y=self.grid_y,
                )
            else:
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
            start_height = float(terrain.height(0.0, 0.0))
            if self.terrain_follow_height > 0.0:
                start_z = start_height + self.terrain_follow_height
            else:
                start_z = max(
                    self.terrain_cruise_height,
                    start_height + self.terrain_goal_clearance,
                )
            for _ in range(200):
                distance = provisional_distance
                yaw = provisional_yaw
                goal_xy = provisional_goal_xy
                goal_height = float(terrain.height(goal_xy[0], goal_xy[1]))
                goal_z_min = goal_height + self.terrain_goal_clearance
                goal_z_max = float(self.planning_bounds[1][2] - 2.0)
                if self.terrain_follow_height > 0.0:
                    goal_z = float(np.clip(
                        goal_height + self.terrain_follow_height,
                        goal_z_min,
                        goal_z_max,
                    ))
                elif self.goal_depth_offset > 0.0:
                    goal_z = float(np.clip(
                        start_z + rng.uniform(
                            -self.goal_depth_offset,
                            self.goal_depth_offset,
                        ),
                        goal_z_min,
                        goal_z_max,
                    ))
                else:
                    goal_z = start_z
                if goal_z_min <= goal_z <= goal_z_max:
                    return (
                        terrain,
                        start_z,
                        np.array([goal_xy[0], goal_xy[1], goal_z]),
                    )
        raise RuntimeError("failed to sample a valid seabed episode")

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
        goals = []
        starts = []
        depths = []
        costs = []
        currents = []
        reset_indices_list = indices.tolist()
        for i, index in enumerate(reset_indices_list):
            terrain, start_z, goal, cost = self._take_episode(index)
            self.terrain_objects[index] = terrain
            
            if terrain.height_tensor is not None:
                self.height_values[index] = terrain.height_tensor
            else:
                self.height_values[index] = torch.as_tensor(
                    terrain.height_grid,
                    dtype=torch.float32,
                    device=self.tensor_device,
                )
            
            goals.append(goal)
            starts.append(start_z)
            depths.append(goal[2])
            if cost is not None:
                costs.append(cost)
            rng = self._current_rngs[index]
            current_speed = self.current_speed_max * rng.uniform(0.25, 1.0)
            current_direction = rng.uniform(0.0, 2.0 * np.pi)
            currents.append(current_speed * np.array([
                np.cos(current_direction),
                np.sin(current_direction),
                rng.uniform(-0.3, 0.3),
            ]))
        
        index_tensor = torch.as_tensor(
            indices, dtype=torch.long, device=self.tensor_device
        )
        # self.height_values is already updated above for indices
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
        reset_states[:, 2] = torch.as_tensor(
            starts,
            dtype=torch.float32,
            device=self.tensor_device,
        )
        reset_states[:, 3] = (
            self.cruise_speed if not self.speed_control_enabled
            else self.speed_min
        )
        reset_states[:, 4] = 0.0
        reset_states[:, 5] = 0.0
        reset_states[:, 6] = 0.0
        reset_states[:, 7] = 0.0
        self.states[index_tensor] = reset_states
        self.filtered_actions[index_tensor] = 0.0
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

    @staticmethod
    def _min_pool_2d_np(values, size):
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

    @staticmethod
    def _sonar_gap_tensor(sonar):
        """Vectorised local gap descriptor (GPU tensor -> CPU numpy)."""
        front_range = sonar[:, 0]
        front_hit = sonar[:, 1]
        mid = slice(3, 9)
        distances = front_range[:, mid].min(dim=1).values
        hits = front_hit[:, mid].max(dim=1).values
        free = (distances >= 0.10) & (hits < 0.5)
        count, bins = free.shape
        device = free.device
        best_len = torch.zeros(count, dtype=torch.long, device=device)
        best_start = torch.zeros_like(best_len)
        best_end = torch.zeros_like(best_len)
        cur_len = torch.zeros_like(best_len)
        cur_start = torch.zeros_like(best_len)
        for column in range(bins):
            active = free[:, column]
            previous = cur_len
            cur_len = torch.where(
                active, cur_len + 1, torch.zeros_like(cur_len)
            )
            new_run = active & (previous == 0)
            cur_start = torch.where(
                new_run,
                torch.full_like(cur_start, column),
                cur_start,
            )
            better = active & (cur_len > best_len)
            best_len = torch.where(better, cur_len, best_len)
            best_start = torch.where(better, cur_start, best_start)
            best_end = torch.where(
                better, torch.full_like(best_end, column), best_end
            )
        has_gap = best_len > 0
        fallback = distances.argmax(dim=1)
        center = torch.where(
            has_gap,
            0.5 * (best_start + best_end).float(),
            fallback.float(),
        )
        width = torch.where(
            has_gap,
            best_len.float() / float(bins),
            torch.zeros(count, device=device),
        )
        half = max(bins / 2.0, 1.0)
        bearing = ((center - half) / half).clamp(-1.0, 1.0)
        left = distances[:, : bins // 2].max(dim=1).values.clamp(0.0, 1.0)
        right = distances[:, bins // 2:].max(dim=1).values.clamp(0.0, 1.0)
        center_index = center.round().long().clamp(0, bins - 1)
        gap_depth = distances.gather(1, center_index[:, None]).squeeze(1)
        minimum = distances.min(dim=1).values.clamp(0.0, 1.0)
        output = torch.stack((
            bearing,
            width.clamp(0.0, 1.0),
            left,
            right,
            gap_depth.clamp(0.0, 1.0),
            minimum,
        ), dim=1)
        return output.cpu().numpy()

    def _build_observation(self, sonar, indices=None):
        states = self.states if indices is None else self.states[indices]
        goals = self.goals if indices is None else self.goals[indices]
        depth_references = (
            self.depth_references if indices is None
            else self.depth_references[indices]
        )
        if self.terrain_follow_height > 0.0:
            subset_heights = (
                self.height_values if indices is None
                else self.height_values[indices]
            )
            depth_references = (
                self._terrain_height(
                    states[:, 0], states[:, 1], height_values=subset_heights
                )
                + self.terrain_follow_height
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
        if self.nav_noise_scale > 0.0:
            target = target + torch.randn(
                target.shape,
                generator=self._noise_generator,
                device=self.tensor_device,
                dtype=target.dtype,
            ) * (
                self._target_noise_scale * self.nav_noise_scale
            )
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
        if self.nav_noise_scale > 0.0:
            motion = motion + torch.randn(
                motion.shape,
                generator=self._noise_generator,
                device=self.tensor_device,
                dtype=motion.dtype,
            ) * (
                self._motion_noise_scale * self.nav_noise_scale
            )
        observation = {
            "sonar": sonar.cpu().numpy(),
            "target": target.cpu().numpy(),
            "motion": motion.cpu().numpy(),
            "sonar_gap": self._sonar_gap_tensor(sonar),
        }
        if self.sonar_pool_size > 0:
            import torch.nn.functional as F
            front = sonar[:, 0]
            pooled = -F.adaptive_max_pool2d(
                -front, (self.sonar_pool_size, self.sonar_pool_size)
            )
            observation["sonar_pooled"] = pooled.cpu().numpy()
        if self.use_privileged:
            privileged_states = self.states
            privileged_delta = self.goals - privileged_states[:, :3]
            privileged_distance = privileged_delta.norm(dim=1).clamp_min(1e-6)
            ground = self._terrain_height(
                privileged_states[:, 0], privileged_states[:, 1]
            )
            clearance = (
                privileged_states[:, 2] - ground - self.uuv_radius
            )
            if self.use_dijkstra and self.cost_fields is not None:
                cost = self._interpolate_cost(privileged_states[:, :3])
                cost = torch.where(
                    torch.isfinite(cost),
                    cost,
                    torch.full_like(cost, 5000.0),
                ).clamp(max=5000.0)
            else:
                cost = privileged_distance.clamp(max=5000.0)
            privileged = torch.stack((
                privileged_delta[:, 0] / 1000.0,
                privileged_delta[:, 1] / 1000.0,
                privileged_delta[:, 2] / 1000.0,
                clearance / 15.0,
                self.currents[:, 0],
                self.currents[:, 1],
                self.currents[:, 2],
                cost / 1000.0,
            ), dim=1)
            if indices is not None:
                privileged = privileged[indices]
            observation["privileged"] = privileged.detach().cpu().numpy()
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
        if self.actuator_tau > 0.0:
            alpha = min(1.0, self.dt / self.actuator_tau)
            self.filtered_actions += alpha * (
                actions - self.filtered_actions
            )
            actions = self.filtered_actions
        if self.actuator_noise_std > 0.0:
            actions = torch.clamp(
                actions
                + torch.randn(
                    actions.shape,
                    generator=self._noise_generator,
                    device=self.tensor_device,
                    dtype=actions.dtype,
                ) * self.actuator_noise_std,
                -1.0,
                1.0,
            )
        previous_states = self.states.clone()
        previous_position = previous_states[:, :3].clone()
        previous_yaw = previous_states[:, 5].clone()
        previous_pitch = previous_states[:, 6].clone()
        old_distance = (self.goals - previous_position).norm(dim=1)

        if self.speed_control_enabled:
            desired_speed = self.speed_min + 0.5 * (actions[:, 0] + 1.0) * (
                self.speed_max - self.speed_min
            )
            acceleration = (
                (desired_speed - self.states[:, 3]) / self.dt
            ).clamp(-self.max_decel, self.max_accel)
            self.states[:, 3] = (
                self.states[:, 3] + acceleration * self.dt
            ).clamp(self.speed_min, self.speed_max)
        else:
            self.states[:, 3] = self.cruise_speed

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
        target_pitch_rate = (
            actions[:, 2] * self.max_pitch_rate
            if self.pitch_control_enabled
            else torch.zeros_like(actions[:, 2])
        )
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
        if self.current_speed_max > 0.0:
            alpha = min(1.0, self.dt / self.current_tau)
            self.currents += -alpha * self.currents
            self.currents += torch.randn(
                self.currents.shape,
                generator=self._noise_generator,
                device=self.tensor_device,
                dtype=self.currents.dtype,
            ) * (self.current_noise_std * math.sqrt(self.dt))
            current_norm = self.currents.norm(dim=1, keepdim=True)
            self.currents *= torch.clamp(
                self.current_speed_max / current_norm.clamp_min(1e-9),
                max=1.0,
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

        if self.reward_mode == "progress":
            # One step straight toward the goal is +1, independent of
            # episode distance and cruise speed.
            navigation_shaping = (
                old_distance - distance
            ) / max(self.cruise_speed * self.dt, 1e-6)
            potential_current = -distance / self.distance_potential_scale
        elif self.reward_mode == "dijkstra":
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
        braking = distance < (
            self.cruise_speed * self.cruise_speed
            / (2.0 * self.max_decel) + self.goal_radius
        )
        if self.speed_control_enabled:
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
            terminal_overspeed = (speed - terminal_speed).clamp_min(0.0)
            speed_penalty = torch.where(
                braking,
                self.terminal_brake_weight * terminal_overspeed
                / max(self.cruise_speed, 1.0),
                self.terminal_speed_weight * cruise_error,
            ).clamp_max(0.02)
            slow_reward = torch.where(
                braking,
                self.terminal_slow_weight * (
                    (terminal_speed - speed)
                    / max(self.cruise_speed, 1.0)
                ).clamp(0.0, 1.0),
                torch.zeros_like(speed),
            )
        else:
            # Fixed-speed stages have no speed/braking authority.
            speed_penalty = torch.zeros_like(speed)
            slow_reward = torch.zeros_like(speed)
        target_heading = torch.atan2(
            self.goals[:, 1] - self.states[:, 1],
            self.goals[:, 0] - self.states[:, 0],
        )
        heading_error = self._wrap_angle(
            target_heading - self.states[:, 5]
        ).abs()
        previous_target_heading = torch.atan2(
            self.goals[:, 1] - previous_position[:, 1],
            self.goals[:, 0] - previous_position[:, 0],
        )
        previous_heading_error = self._wrap_angle(
            previous_target_heading - previous_yaw
        ).abs()
        yaw_alignment_shaping = self.yaw_alignment_weight * (
            self.reward_gamma * torch.cos(heading_error)
            - torch.cos(previous_heading_error)
        )
        horizontal = torch.hypot(
            self.goals[:, 0] - self.states[:, 0],
            self.goals[:, 1] - self.states[:, 1],
        ).clamp_min(1e-6)
        pitch_error = (
            torch.atan2(
                -(self.goals[:, 2] - self.states[:, 2]), horizontal
            ) - self.states[:, 6]
        ).abs()
        alignment_distance = torch.maximum(
            torch.full_like(distance, 100.0), 4.0 * speed
        )
        alignment_penalty = torch.where(
            distance < alignment_distance,
            self.terminal_alignment_weight * heading_error / math.pi
            + self.terminal_pitch_alignment_weight * pitch_error / math.pi,
            torch.zeros_like(heading_error),
        )
        near_goal_shaping = self.reward_gamma * (
            -torch.clamp(distance, max=50.0)
            / self.terminal_potential_scale
        ) - (
            -torch.clamp(old_distance, max=50.0)
            / self.terminal_potential_scale
        )
        safety_penalty = (
            (15.0 - clearance).clamp_min(0.0) / 15.0
        ).clamp_max(0.02)
        depth_reference = self.depth_references
        if self.terrain_follow_height > 0.0:
            depth_reference = (
                self._terrain_height(self.states[:, 0], self.states[:, 1])
                + self.terrain_follow_height
            )
        depth_error = (
            self.states[:, 2] - depth_reference
        ).abs()
        depth_penalty = (
            self.depth_hold_weight * torch.clamp(
                (depth_error / self.depth_hold_scale).square(),
                0.0,
                1.0,
            )
        ).clamp_max(0.02)
        if self.reward_mode == "progress":
            # Keep early warning (soft_distance) and a hard safety floor
            # (hard_distance) as one continuous, bounded penalty.
            soft_distance = self.progress_safety_distance
            hard_distance = self.progress_safety_hard_distance
            soft_span = max(soft_distance - hard_distance, 1e-6)
            soft_fraction = (
                (soft_distance - clearance) / soft_span
            ).clamp(0.0, 1.0)
            hard_fraction = (
                (hard_distance - clearance) / max(hard_distance, 1e-6)
            ).clamp(0.0, 1.0)
            progress_safety_soft = (
                self.progress_safety_weight * soft_fraction.pow(3)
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
            progress_safety_penalty = torch.zeros_like(clearance)
            progress_safety_soft = torch.zeros_like(clearance)
            progress_safety_hard = torch.zeros_like(clearance)
            reward = (
                navigation_shaping
                + yaw_alignment_shaping
                + near_goal_shaping
                - speed_penalty
                - alignment_penalty
                - 0.2 * safety_penalty
                - depth_penalty
                - 0.02
                + slow_reward
            )
        reward = reward + reached.float() * self.reached_bonus
        reward = reward - collided.float() * self.collision_penalty
        reward = reward - out_of_bounds.float() * 200.0
        at_limit = torch.as_tensor(
            self.episode_lengths + 1 >= self.max_steps,
            dtype=torch.bool,
            device=self.tensor_device,
        )
        terminated = collided | reached | out_of_bounds
        timeout = at_limit & ~terminated
        done = terminated | at_limit
        reward = torch.where(
            timeout, reward - self.timeout_penalty, reward
        )
        sonar = self._sonar()
        if self.sonar_dropout > 0.0:
            drop = torch.rand(
                self.num_envs,
                generator=self._noise_generator,
                device=self.tensor_device,
            ) < self.sonar_dropout
            if drop.any():
                previous = self.sonar_history[:, -1]
                sonar = torch.where(
                    drop[:, None, None, None], previous, sonar
                )
        if self.sonar_history_length > 0:
            self.sonar_history[:, :-1] = self.sonar_history[:, 1:].clone()
        # Always retain the last effective observation for sonar dropout,
        # even when the policy does not consume a temporal sonar history.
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
            self.states[:, 0],
            self.states[:, 1],
            self.states[:, 2],
            self.goals[:, 0],
            self.goals[:, 1],
            self.goals[:, 2],
            yaw_alignment_shaping,
            progress_safety_penalty,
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
                "progress_safety_penalty": float(values[index, 15]),
                "depth_hold_error_m": float(values[index, 5]),
                "depth_hold_penalty": float(values[index, 6]),
                "dijkstra_potential": float(values[index, 7]),
                # Terminal state is captured before auto-reset; evaluation
                # uses this to distinguish horizontal from depth-bound exits.
                "position_x_m": float(values[index, 8]),
                "position_y_m": float(values[index, 9]),
                "position_z_m": float(values[index, 10]),
                "goal_x_m": float(values[index, 11]),
                "goal_y_m": float(values[index, 12]),
                "goal_z_m": float(values[index, 13]),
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
            self.sonar_history[reset_indices] = (
                reset_sonar[reset_indices][:, None]
            )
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
        self._noise_generator.manual_seed(self.base_seed + 7_000_000)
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
