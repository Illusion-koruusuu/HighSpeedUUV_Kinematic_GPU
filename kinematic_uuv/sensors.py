"""Geometric three-view sonar for the static seabed terrain."""
import numpy as np
import torch

from .terrain import SeabedTerrain


class SonarArray:
    """CPU terrain sonar and motion-segment collision checks."""

    def __init__(self, elevation_bins=12, azimuth_bins=48,
                 range_min=1.0, range_max=150.0):
        self.elevation_bins = int(elevation_bins)
        self.azimuth_bins = int(azimuth_bins)
        self.range_min = float(range_min)
        self.range_max = float(range_max)
        self._views = {
            "front": (0.0, 120.0, 30.0),
            "left": (-90.0, 120.0, 8.0),
            "right": (90.0, 120.0, 8.0),
        }
        self._angles = {
            name: (
                np.deg2rad(np.linspace(
                    -elevation / 2.0,
                    elevation / 2.0,
                    self.elevation_bins,
                )),
                np.deg2rad(np.linspace(
                    yaw - azimuth / 2.0,
                    yaw + azimuth / 2.0,
                    self.azimuth_bins,
                )),
            )
            for name, (yaw, azimuth, elevation) in self._views.items()
        }
        self._terrain = None

    @property
    def observation_shape(self):
        return (6, self.elevation_bins, self.azimuth_bins)

    def set_scene(self, terrain):
        if not isinstance(terrain, SeabedTerrain):
            raise TypeError("sonar scene must be a SeabedTerrain")
        self._terrain = terrain

    @staticmethod
    def _rotation_matrix(yaw, pitch, roll=0.0):
        sr, cr = np.sin(roll), np.cos(roll)
        sp, cp = np.sin(pitch), np.cos(pitch)
        sy, cy = np.sin(yaw), np.cos(yaw)
        return np.array([
            [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
            [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
            [-sp, sr * cp, cr * cp],
        ])

    def _view(self, eta, terrain, view_name):
        elevation, azimuth = self._angles[view_name]
        elevation_grid, azimuth_grid = np.meshgrid(
            elevation, azimuth, indexing="ij"
        )
        cos_elevation = np.cos(elevation_grid)
        local_directions = np.stack((
            cos_elevation * np.cos(azimuth_grid),
            cos_elevation * np.sin(azimuth_grid),
            np.sin(elevation_grid),
        ), axis=-1)
        rotation = self._rotation_matrix(eta[5], eta[4])
        directions = (local_directions @ rotation.T).reshape(-1, 3)
        nearest = terrain.raycast(
            np.asarray(eta[:3], dtype=float),
            directions,
            self.range_min,
            self.range_max,
        )
        distances = nearest.reshape(
            self.elevation_bins, self.azimuth_bins
        )
        hit = (distances < self.range_max).astype(np.float32)
        normalized = np.clip(
            (distances - self.range_min)
            / (self.range_max - self.range_min),
            0.0,
            1.0,
        )
        return normalized, hit

    def observe(self, eta, terrain):
        self.set_scene(terrain)
        channels = []
        for name in ("front", "left", "right"):
            distance, hit = self._view(eta, terrain, name)
            channels.extend((distance, hit))
        return np.asarray(channels, dtype=np.float32)

    def segment_hits_and_clearance(self, segment_start, segment_end,
                                   clearance_position=None):
        if self._terrain is None:
            raise RuntimeError("sonar scene has not been initialised")
        hit, clearance = self._terrain.segment_clearance(
            segment_start, segment_end
        )
        return bool(hit), float(clearance)


class TorchSonarArray(SonarArray):
    """GPU terrain raycasting with CPU-equivalent collision checks."""

    def __init__(self, elevation_bins=12, azimuth_bins=48,
                 range_min=1.0, range_max=150.0, device="cuda"):
        super().__init__(
            elevation_bins, azimuth_bins, range_min, range_max
        )
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"GPU sensor requested on {device}, but CUDA is unavailable"
            )
        self._local_directions = {}
        for name, (elevation, azimuth) in self._angles.items():
            elevation_grid, azimuth_grid = np.meshgrid(
                elevation, azimuth, indexing="ij"
            )
            cos_elevation = np.cos(elevation_grid)
            directions = np.stack((
                cos_elevation * np.cos(azimuth_grid),
                cos_elevation * np.sin(azimuth_grid),
                np.sin(elevation_grid),
            ), axis=-1).reshape(-1, 3)
            self._local_directions[name] = torch.as_tensor(
                directions, dtype=torch.float32, device=self.device
            )
        self._terrain_source = None
        self._terrain_grid = None
        self._terrain_x0 = 0.0
        self._terrain_y0 = 0.0
        self._terrain_dx = 1.0
        self._terrain_dy = 1.0
        self._terrain_x1 = 0.0
        self._terrain_y1 = 0.0

    def set_scene(self, terrain):
        super().set_scene(terrain)
        if terrain is self._terrain_source:
            return
        self._terrain_source = terrain
        self._terrain_grid = torch.as_tensor(
            terrain.height_grid,
            dtype=torch.float32,
            device=self.device,
        )
        self._terrain_x0 = float(terrain.x_axis[0])
        self._terrain_y0 = float(terrain.y_axis[0])
        self._terrain_dx = float(terrain.x_axis[1] - terrain.x_axis[0])
        self._terrain_dy = float(terrain.y_axis[1] - terrain.y_axis[0])
        self._terrain_x1 = float(terrain.x_axis[-1])
        self._terrain_y1 = float(terrain.y_axis[-1])

    def _terrain_height_torch(self, x, y):
        height, width = self._terrain_grid.shape
        x_fraction = torch.clamp(
            (x - self._terrain_x0) / self._terrain_dx,
            0.0,
            width - 1.0,
        )
        y_fraction = torch.clamp(
            (y - self._terrain_y0) / self._terrain_dy,
            0.0,
            height - 1.0,
        )
        x0 = torch.floor(x_fraction).long()
        y0 = torch.floor(y_fraction).long()
        x1 = torch.clamp(x0 + 1, max=width - 1)
        y1 = torch.clamp(y0 + 1, max=height - 1)
        fx = x_fraction - x0
        fy = y_fraction - y0
        return (
            self._terrain_grid[y0, x0] * (1.0 - fx) * (1.0 - fy)
            + self._terrain_grid[y0, x1] * fx * (1.0 - fy)
            + self._terrain_grid[y1, x0] * (1.0 - fx) * fy
            + self._terrain_grid[y1, x1] * fx * fy
        )

    def _observe_terrain(self, origin, rotation):
        channels = []
        sample_distance = torch.linspace(
            self.range_min,
            self.range_max,
            64,
            device=self.device,
        )
        for name in ("front", "left", "right"):
            directions = self._local_directions[name] @ rotation.T
            points = (
                origin[None, None, :]
                + sample_distance[None, :, None]
                * directions[:, None, :]
            )
            heights = self._terrain_height_torch(
                points[..., 0].reshape(-1),
                points[..., 1].reshape(-1),
            ).reshape(points.shape[:2])
            below = (
                (points[..., 0] >= self._terrain_x0)
                & (points[..., 0] <= self._terrain_x1)
                & (points[..., 1] >= self._terrain_y0)
                & (points[..., 1] <= self._terrain_y1)
                & (points[..., 2] <= heights)
            )
            has_hit = below.any(dim=1)
            first = torch.argmax(below.to(torch.int8), dim=1)
            nearest = torch.where(
                has_hit,
                sample_distance[first],
                torch.full_like(sample_distance[first], self.range_max),
            )
            hit = has_hit.to(torch.float32)
            normalized = torch.clamp(
                (nearest - self.range_min)
                / (self.range_max - self.range_min),
                0.0,
                1.0,
            )
            channels.extend((
                normalized.reshape(
                    self.elevation_bins, self.azimuth_bins
                ),
                hit.reshape(self.elevation_bins, self.azimuth_bins),
            ))
        return torch.stack(channels).cpu().numpy()

    @torch.inference_mode()
    def observe(self, eta, terrain):
        self.set_scene(terrain)
        roll, pitch, yaw = float(eta[3]), float(eta[4]), float(eta[5])
        sr, cr = np.sin(roll), np.cos(roll)
        sp, cp = np.sin(pitch), np.cos(pitch)
        sy, cy = np.sin(yaw), np.cos(yaw)
        rotation = torch.as_tensor([
            [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
            [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
            [-sp, sr * cp, cr * cp],
        ], dtype=torch.float32, device=self.device)
        origin = torch.as_tensor(
            eta[:3], dtype=torch.float32, device=self.device
        )
        return self._observe_terrain(origin, rotation)
