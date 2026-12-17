"""Local-observation NMPC teacher (no global path / no global map).

The teacher uses the same local fields as the student: sonar, target, motion
and sonar_gap.  Sonar hits are converted to a local 3D point set and queried
with a KD-tree inside a short-horizon NMPC.  No Dijkstra path or terrain grid
is passed to the teacher.
"""
import math
import numpy as np
from collections import deque
from scipy.optimize import minimize
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import RegularGridInterpolator

from .hybrid_planner import UUVBody


class LocalSonarESDF:
    """Sliding-window local ESDF built only from current/history sonar hits."""

    def __init__(self, resolution=10.0, half_size=200.0, z_half=90.0,
                 history_steps=20, fill_distance=120.0):
        self.resolution = float(resolution)
        self.half_size = float(half_size)
        self.z_half = float(z_half)
        self.history = deque(maxlen=int(history_steps))
        self.fill_distance = float(fill_distance)
        self.interp = None
        self.origin = None
        self.axes = None

    @staticmethod
    def _sonar_points(env, observation):
        return LocalNMPCTeacher._sonar_points(env, observation)

    def update(self, env, observation):
        points = self._sonar_points(env, observation)
        self.history.append(points)
        pos = env.state["position"]
        half = self.half_size
        res = self.resolution
        x_axis = np.arange(pos[0] - half, pos[0] + half + 0.5 * res, res)
        y_axis = np.arange(pos[1] - half, pos[1] + half + 0.5 * res, res)
        z0 = max(0.0, float(pos[2]) - self.z_half)
        z1 = min(500.0, float(pos[2]) + self.z_half)
        z_axis = np.arange(z0, z1 + 0.5 * res, res)
        free = np.ones((len(y_axis), len(x_axis), len(z_axis)), dtype=bool)
        for pts in self.history:
            if len(pts) == 0:
                continue
            ix = np.rint((pts[:, 0] - x_axis[0]) / res).astype(int)
            iy = np.rint((pts[:, 1] - y_axis[0]) / res).astype(int)
            iz = np.rint((pts[:, 2] - z_axis[0]) / res).astype(int)
            valid = (
                (ix >= 0) & (ix < len(x_axis))
                & (iy >= 0) & (iy < len(y_axis))
                & (iz >= 0) & (iz < len(z_axis))
            )
            free[iy[valid], ix[valid], iz[valid]] = False
        distance = distance_transform_edt(free, sampling=res)
        self.axes = (y_axis, x_axis, z_axis)
        self.origin = np.array([x_axis[0], y_axis[0], z_axis[0]])
        self.interp = RegularGridInterpolator(
            (y_axis, x_axis, z_axis), distance,
            bounds_error=False, fill_value=self.fill_distance,
        )
        self.distance = distance

    def sample(self, points):
        if self.interp is None:
            return np.full(len(points), self.fill_distance)
        points = np.asarray(points, dtype=float)
        yxz = np.stack((points[..., 1], points[..., 0], points[..., 2]), axis=-1)
        return self.interp(yxz)


class LocalNMPCTeacher:
    def __init__(self, horizon=12, safe_margin=30.0,
                 goal_weight=1.0, obstacle_weight=10.0,
                 control_weight=0.05, yaw_rate_weight=0.05,
                 speed_weight=0.2, gap_weight=0.6):
        self.horizon = int(horizon)
        self.safe_margin = float(safe_margin)
        self.w_goal = float(goal_weight)
        self.w_obs = float(obstacle_weight)
        self.w_u = float(control_weight)
        self.w_yaw_rate = float(yaw_rate_weight)
        self.w_speed = float(speed_weight)
        self.w_gap = float(gap_weight)
        self.body = UUVBody(34.69, 1.49, spheres=7)
        self.esdf = LocalSonarESDF()

    @staticmethod
    def _sonar_points(env, observation):
        sonar = np.asarray(observation["sonar"], dtype=float)
        origin = env._sensor_origin()
        rotation = env.sonar._rotation_matrix(
            float(env.state["yaw"]), float(env.state["pitch"])
        )
        views = env.sonar._angles
        points = []
        for name, (rch, hch) in zip(
            ("front", "left", "right"), ((0, 1), (2, 3), (4, 5))
        ):
            elevation, azimuth = views[name]
            E, A = np.meshgrid(elevation, azimuth, indexing="ij")
            local = np.stack((
                np.cos(E) * np.cos(A),
                np.cos(E) * np.sin(A),
                np.sin(E),
            ), axis=-1)
            distance = env.sonar.range_min + sonar[rch] * (
                env.sonar.range_max - env.sonar.range_min
            )
            hit = sonar[hch] > 0.5
            if np.any(hit):
                directions = local[hit] @ rotation.T
                points.append(
                    origin[None, :] + directions * distance[hit, None]
                )
        if not points:
            return np.empty((0, 3), dtype=float)
        return np.concatenate(points, axis=0)

    def action(self, env):
        observation = env.teacher_observation()
        target = observation["target"]
        target_yaw = float(target[1])
        distance = float(target[3]) * 1000.0
        pos = env.state["position"]
        yaw0 = float(env.state["yaw"])
        goal_xy = pos[:2] + distance * np.array([
            math.cos(yaw0 + target_yaw), math.sin(yaw0 + target_yaw)
        ])
        self.esdf.update(env, observation)
        gap = np.asarray(observation.get("sonar_gap", np.zeros(6)))
        gap_bearing = float(gap[0]) if gap.size >= 6 else 0.0
        gap_width = float(gap[1]) if gap.size >= 6 else 0.0
        gap_min_clear = float(gap[5]) if gap.size >= 6 else 1.0
        gap_yaw = gap_bearing * math.radians(60.0)
        gap_xy = pos[:2] + 120.0 * np.array([
            math.cos(yaw0 + gap_yaw), math.sin(yaw0 + gap_yaw)
        ]) if gap_width > 0.05 else None
        # Behaviour constraint: slow down and steer toward the local gap
        # when the forward path is obstructed.
        front_clearance = gap_min_clear * float(env.sonar_range_max)
        speed_limit = float(env.speed_max)
        if front_clearance < 120.0:
            speed_limit = min(
                speed_limit, max(8.0, front_clearance / 2.0)
            )
        if front_clearance < 100.0 and gap_xy is not None:
            local_goal = gap_xy
        else:
            local_goal = goal_xy

        dt = float(env.dt)
        speed0 = float(env.state["speed"])
        yaw_rate0 = float(env.state["yaw_rate"])
        speed_min, speed_max = float(env.speed_min), float(env.speed_max)
        max_accel, max_decel = float(env.max_accel), float(env.max_decel)
        max_yaw_rate = float(env.max_yaw_rate)
        max_yaw_accel = float(env.max_yaw_accel)
        max_lat_accel = float(env.max_lat_accel)
        min_turn_radius = float(env.min_turn_radius)
        min_yaw_rate = float(env.min_yaw_rate)
        cur = env.current
        self.body = UUVBody(env.uuv_length, env.uuv_radius, spheres=7)

        def rollout(u):
            x, y = float(pos[0]), float(pos[1])
            yaw, speed, yaw_rate = yaw0, speed0, yaw_rate0
            total = 0.0
            for k in range(self.horizon):
                a_speed = float(np.clip(u[2 * k], -1.0, 1.0))
                a_yaw = float(np.clip(u[2 * k + 1], -1.0, 1.0))
                desired = min(
                    speed_limit,
                    speed_min + 0.5 * (a_speed + 1.0) * (speed_max - speed_min),
                )
                accel = float(np.clip(
                    (desired - speed) / dt, -max_decel, max_accel
                ))
                speed_new = float(np.clip(
                    speed + accel * dt, speed_min, speed_max
                ))
                yaw_limit = min(
                    max_yaw_rate,
                    max_lat_accel / max(speed_new, 1.0),
                    max(min_yaw_rate, speed_new / max(min_turn_radius, 1e-6)),
                )
                target_rate = a_yaw * yaw_limit
                yaw_rate_new = float(np.clip(
                    target_rate, yaw_rate - max_yaw_accel * dt,
                    yaw_rate + max_yaw_accel * dt
                ))
                yaw_new = yaw + yaw_rate_new * dt
                x_new = x + (speed_new * math.cos(yaw_new) + cur[0]) * dt
                y_new = y + (speed_new * math.sin(yaw_new) + cur[1]) * dt
                # goal progress toward the local gap when obstructed
                dg = math.hypot(x_new - local_goal[0], y_new - local_goal[1])
                total += self.w_goal * dg
                if gap_xy is not None:
                    total += self.w_gap * math.hypot(
                        x_new - gap_xy[0], y_new - gap_xy[1]
                    )
                # local obstacle clearance from current sonar hits
                z = float(pos[2])
                centers = self.body.centers(
                    np.array([x_new, y_new, z]), yaw_new
                )
                dist = self.esdf.sample(centers)
                clearance = float(np.min(dist) - env.uuv_radius)
                if clearance < self.safe_margin:
                    total += self.w_obs * (
                        self.safe_margin - clearance
                    ) ** 2
                total += (
                    self.w_u * (a_speed * a_speed + a_yaw * a_yaw)
                    + self.w_yaw_rate * yaw_rate_new * yaw_rate_new
                    + self.w_speed * (speed_new / max(speed_max, 1.0)) ** 2
                )
                if gap_min_clear < 0.15:
                    total += 0.8 * (speed_new / max(speed_max, 1.0)) ** 2
                x, y, yaw, speed, yaw_rate = (
                    x_new, y_new, yaw_new, speed_new, yaw_rate_new
                )
            return total

        u0 = np.zeros(2 * self.horizon)
        result = minimize(
            rollout, u0, method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * (2 * self.horizon),
            options={"maxiter": 18, "ftol": 1e-4},
        )
        u = result.x
        return np.array([
            float(np.clip(u[0], -1.0, 1.0)),
            float(np.clip(u[1], -1.0, 1.0)),
            float(env.state["pitch"]),
        ], dtype=np.float32)


def local_nmpc_action(env):
    controller = getattr(env, "_local_nmpc_teacher", None)
    if controller is None:
        controller = LocalNMPCTeacher()
        env._local_nmpc_teacher = controller
    return controller.action(env)
