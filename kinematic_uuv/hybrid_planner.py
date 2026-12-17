"""Body-aware 2.5D Hybrid A* planner with 3D ESDF and UUV capsule check.

The vehicle keeps a fixed height above the terrain (z = terrain + AGL).
Planning is performed in (x, y, heading); the full 34.69 m body is checked
against a 3D Euclidean Signed Distance Field via a multi-sphere envelope.
"""
import heapq
import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator, splprep, splev
from scipy.special import logsumexp
from scipy.ndimage import distance_transform_edt


class ESDF:
    def __init__(self, distance, x_axis, y_axis, z_axis):
        self.distance = np.asarray(distance, dtype=np.float32)
        self.x_axis = np.asarray(x_axis, dtype=float)
        self.y_axis = np.asarray(y_axis, dtype=float)
        self.z_axis = np.asarray(z_axis, dtype=float)
        self._interp = RegularGridInterpolator(
            (self.y_axis, self.x_axis, self.z_axis), self.distance,
            bounds_error=False, fill_value=0.0,
        )

    def sample(self, points):
        points = np.asarray(points, dtype=float)
        yxz = np.stack((points[..., 1], points[..., 0], points[..., 2]), axis=-1)
        return self._interp(yxz)


def build_esdf(terrain, resolution=10.0, z_max=500.0):
    x_axis = terrain.x_axis
    y_axis = terrain.y_axis
    z_axis = np.arange(0.0, z_max + 0.5 * resolution, resolution)
    surface = terrain.height_grid[:, :, None]
    free = z_axis[None, None, :] > surface
    distance = distance_transform_edt(
        free, sampling=(resolution, resolution, resolution)
    )
    return ESDF(distance, x_axis, y_axis, z_axis)


class UUVBody:
    def __init__(self, length=34.69, radius=1.49, spheres=7):
        self.length = float(length)
        self.radius = float(radius)
        self.offsets = np.linspace(
            -0.5 * self.length + self.radius,
            0.5 * self.length - self.radius,
            int(spheres),
        )

    def centers(self, position, yaw, pitch=0.0):
        forward = np.array([
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            -math.sin(pitch),
        ])
        return np.asarray(position, dtype=float)[None, :] + (
            self.offsets[:, None] * forward[None, :]
        )

    def clearance(self, esdf, position, yaw, pitch=0.0):
        values = esdf.sample(self.centers(position, yaw, pitch)) - self.radius
        return float(np.min(values))


@dataclass
class PlanResult:
    path: np.ndarray
    yaw: np.ndarray
    clearance: np.ndarray
    success: bool
    expanded: int


class HybridAStar:
    def __init__(self, terrain, esdf, body, follow_height=90.0,
                 resolution=20.0, heading_bins=36, step=40.0,
                 turn_radius=30.0, goal_tolerance=30.0,
                 clearance_margin=5.0, max_expansions=40000,
                 fixed_altitude=None):
        self.terrain = terrain
        self.esdf = esdf
        self.body = body
        self.follow_height = float(follow_height)
        self.resolution = float(resolution)
        self.heading_bins = int(heading_bins)
        self.step = float(step)
        self.turn_radius = float(turn_radius)
        self.goal_tolerance = float(goal_tolerance)
        self.clearance_margin = float(clearance_margin)
        self.max_expansions = int(max_expansions)
        self.fixed_altitude = (
            None if fixed_altitude is None else float(fixed_altitude)
        )
        self.x_min = float(terrain.x_axis[0])
        self.x_max = float(terrain.x_axis[-1])
        self.y_min = float(terrain.y_axis[0])
        self.y_max = float(terrain.y_axis[-1])

    def _z(self, x, y):
        if self.fixed_altitude is not None:
            return self.fixed_altitude
        return float(self.terrain.height(x, y)) + self.follow_height

    def _pose_clearance(self, x, y, yaw):
        return self.body.clearance(
            self.esdf, np.array([x, y, self._z(x, y)]), yaw
        )

    def _valid(self, x, y, yaw):
        if not (self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max):
            return False, -1e9
        clearance = self._pose_clearance(x, y, yaw)
        return clearance >= self.clearance_margin, clearance

    def _cell(self, x, y, yaw):
        ix = int(round((x - self.x_min) / self.resolution))
        iy = int(round((y - self.y_min) / self.resolution))
        ih = int(round((yaw % (2.0 * math.pi)) / (2.0 * math.pi)
                       * self.heading_bins)) % self.heading_bins
        return ix, iy, ih

    def _motion(self, x, y, yaw, delta_yaw):
        if abs(delta_yaw) < 1e-9:
            nx = x + self.step * math.cos(yaw)
            ny = y + self.step * math.sin(yaw)
            samples = [(x + s * self.step * math.cos(yaw),
                        y + s * self.step * math.sin(yaw), yaw)
                       for s in np.linspace(0.0, 1.0, 5)]
            return nx, ny, yaw, samples
        sign = 1.0 if delta_yaw > 0 else -1.0
        radius = self.turn_radius
        dtheta = sign * self.step / radius
        theta2 = yaw + dtheta
        dx = radius * (math.sin(theta2) - math.sin(yaw))
        dy = radius * (-math.cos(theta2) + math.cos(yaw))
        nx, ny = x + dx, y + dy
        samples = []
        for s in np.linspace(0.0, 1.0, 5):
            th = yaw + s * dtheta
            samples.append((
                x + radius * (math.sin(th) - math.sin(yaw)),
                y + radius * (-math.cos(th) + math.cos(yaw)),
                th,
            ))
        return nx, ny, theta2, samples

    def plan(self, start_xy, goal_xy):
        start_xy = np.asarray(start_xy, dtype=float)
        goal_xy = np.asarray(goal_xy, dtype=float)
        start_yaw = math.atan2(
            goal_xy[1] - start_xy[1], goal_xy[0] - start_xy[0]
        )
        start = (float(start_xy[0]), float(start_xy[1]), start_yaw)
        # Simple straight heading goal; acceptance is position tolerance.
        start_key = self._cell(*start)
        start_clear = self._pose_clearance(*start)
        if start_clear < 0.0:
            return PlanResult(np.empty((0, 3)), np.empty(0), np.empty(0),
                              False, 0)
        frontier = []
        counter = 0
        heapq.heappush(frontier, (0.0, counter, 0.0, start, None, start_clear))
        best_cost = {start_key: 0.0}
        parent = {}
        parent[start_key] = None
        # store full state by key to handle rounding collisions
        states = {start_key: start}
        clearances = {start_key: start_clear}
        expanded = 0
        goal_key = None
        while frontier and expanded < self.max_expansions:
            _, _, cost, state, parent_state, clear = heapq.heappop(frontier)
            key = self._cell(*state)
            if cost > best_cost.get(key, float("inf")) + 1e-6:
                continue
            expanded += 1
            x, y, yaw = state
            if math.hypot(x - goal_xy[0], y - goal_xy[1]) <= self.goal_tolerance:
                goal_key = key
                break
            for delta in (0.0, self.step / self.turn_radius,
                          -self.step / self.turn_radius):
                nx, ny, nyaw, samples = self._motion(x, y, yaw, delta)
                ok = True
                sample_clear = float("inf")
                for sx, sy, syaw in samples:
                    valid, c = self._valid(sx, sy, syaw)
                    if not valid:
                        ok = False
                        break
                    sample_clear = min(sample_clear, c)
                if not ok:
                    continue
                nkey = self._cell(nx, ny, nyaw)
                step_cost = self.step * (1.0 + 0.15 * abs(delta) * self.turn_radius / self.step)
                # clearance penalty: encourage keeping away from terrain
                if sample_clear < 20.0:
                    step_cost += 0.5 * (20.0 - sample_clear)
                new_cost = cost + step_cost
                if new_cost >= best_cost.get(nkey, float("inf")):
                    continue
                best_cost[nkey] = new_cost
                parent[nkey] = key
                states[nkey] = (nx, ny, nyaw)
                clearances[nkey] = sample_clear
                heuristic = math.hypot(nx - goal_xy[0], ny - goal_xy[1])
                counter += 1
                heapq.heappush(frontier, (
                    new_cost + heuristic, counter, new_cost,
                    (nx, ny, nyaw), key, sample_clear,
                ))
        if goal_key is None:
            return PlanResult(np.empty((0, 3)), np.empty(0), np.empty(0),
                              False, expanded)
        keys = []
        current = goal_key
        while current is not None:
            keys.append(current)
            current = parent[current]
        keys.reverse()
        path = []
        yaws = []
        cl = []
        for key in keys:
            x, y, yaw = states[key]
            path.append([x, y, self._z(x, y)])
            yaws.append(yaw)
            cl.append(clearances[key])
        # append the exact goal point
        path.append([goal_xy[0], goal_xy[1], self._z(goal_xy[0], goal_xy[1])])
        yaws.append(yaws[-1])
        cl.append(self._pose_clearance(goal_xy[0], goal_xy[1], yaws[-1]))
        return PlanResult(np.asarray(path), np.asarray(yaws),
                          np.asarray(cl), True, expanded)


def _slope_limited_height_profile(required_height, distance, max_slope,
                                  softmax_temperature=12.0):
    """Construct a rounded, upward-only grade envelope.

    Each required terrain-following height contributes a cone with the
    maximum allowed grade. The upper envelope is Lipschitz-continuous and
    spreads climbs/descents before reaching terrain peaks. A log-sum-exp
    soft maximum rounds the cone intersections, limiting pitch-rate changes
    instead of leaving the sharp grade switches produced by a hard envelope.
    """
    required = np.asarray(required_height, dtype=float)
    distance = np.asarray(distance, dtype=float)
    if required.ndim != 1 or distance.shape != required.shape or len(required) < 2:
        raise ValueError("height and distance must be matching 1-D arrays")
    if max_slope <= 0.0 or softmax_temperature <= 0.0:
        raise ValueError("slope and softmax temperature must be positive")

    separation = np.abs(distance[:, None] - distance[None, :])
    cone_heights = required[None, :] - max_slope * separation
    # Stable soft maximum. It is always above every cone, hence the profile
    # cannot dip below the terrain-following clearance requirement. Since
    # every cone has grade in [-max_slope, max_slope], their soft maximum does
    # too, while intersections are rounded over a distance ~temperature/slope.
    profile = softmax_temperature * logsumexp(
        cone_heights / softmax_temperature, axis=1
    )
    return profile


def _failed_plan(result):
    """Return an explicit failure; never silently expose an unsafe raw path."""
    return PlanResult(
        np.empty((0, 3), dtype=float), np.empty(0, dtype=float),
        np.empty(0, dtype=float), False, result.expanded,
    )


def _validate_xy_candidate(xs, ys, terrain, esdf, body, follow_height,
                           max_path_pitch, max_pitch_rate, validation_speed,
                           clearance_margin, fixed_altitude=None):
    horizontal_distance = np.r_[
        0.0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))
    ]
    if fixed_altitude is not None:
        zs = np.full(len(xs), float(fixed_altitude), dtype=float)
        path = np.stack((xs, ys, zs), axis=1)
        dx = np.gradient(path[:, 0]); dy = np.gradient(path[:, 1])
        yaws = np.arctan2(dy, dx)
        pitches = np.zeros(len(path), dtype=float)
        cl = np.asarray([
            body.clearance(esdf, point, float(yaw), 0.0)
            for point, yaw in zip(path, yaws)
        ], dtype=float)
        if (not np.all(np.isfinite(cl))
                or float(cl.min()) < clearance_margin):
            return None
        return PlanResult(path, yaws, cl, True, 0)

    baseline = np.asarray(terrain.height(xs, ys), dtype=float) + follow_height
    max_slope = math.tan(float(max_path_pitch))
    try:
        zs = _slope_limited_height_profile(
            baseline, horizontal_distance, max_slope
        )
    except (ValueError, FloatingPointError):
        return None
    path = np.stack((xs, ys, zs), axis=1)
    dx = np.gradient(path[:, 0]); dy = np.gradient(path[:, 1])
    yaws = np.arctan2(dy, dx)
    dz_ds = np.gradient(zs, horizontal_distance, edge_order=1)
    pitches = np.arctan(-dz_ds)
    if np.any(np.abs(pitches) > max_path_pitch + 1e-6):
        return None
    pitch_rate = np.gradient(
        pitches, horizontal_distance, edge_order=1
    ) * float(validation_speed)
    if (not np.all(np.isfinite(pitch_rate))
            or np.max(np.abs(pitch_rate)) > max_pitch_rate + 1e-6):
        return None
    cl = np.empty(len(path), dtype=float)
    for _lift in range(4):
        for i in range(len(path)):
            cl[i] = body.clearance(
                esdf, path[i], float(yaws[i]), float(pitches[i])
            )
        if np.all(np.isfinite(cl)) and float(cl.min()) >= clearance_margin:
            return PlanResult(path, yaws, cl, True, 0)
        if not np.all(np.isfinite(cl)):
            return None
        # Lift the whole smoothed profile until the oriented hull clears
        # terrain; the pitch profile is unchanged by a constant lift.
        delta = (clearance_margin - float(cl.min())) + 2.0
        zs = zs + delta
        path[:, 2] = zs
    return None


def smooth_and_validate(result, terrain, esdf, body, follow_height=90.0,
                        clearance_margin=3.0, samples=300,
                        max_path_pitch=0.18, max_pitch_rate=0.20,
                        validation_speed=20.6, fixed_altitude=None):
    """Smooth XY/vertical profile with a cone envelope; keep a safe fallback.

    First try an XY B-spline plus the rounded cone envelope.  If the planar
    spline cuts a terrain corner, fall back to the raw Hybrid A* xy polyline
    with the same rounded cone vertical profile; never return an unsafe path.
    """
    if not result.success or len(result.path) < 4:
        return _failed_plan(result)
    xy = result.path[:, :2]
    candidates = []
    try:
        tck, _ = splprep([xy[:, 0], xy[:, 1]], s=0.0,
                         k=min(3, len(xy) - 1))
        raw_length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        sample_count = max(int(samples), int(math.ceil(raw_length / 5.0)) + 1)
        u = np.linspace(0.0, 1.0, sample_count)
        xs, ys = splev(u, tck)
        candidates.append((xs, ys))
    except Exception:
        pass
    candidates.append((result.path[:, 0], result.path[:, 1]))
    for xs, ys in candidates:
        out = _validate_xy_candidate(
            xs, ys, terrain, esdf, body, follow_height,
            max_path_pitch, max_pitch_rate, validation_speed,
            clearance_margin, fixed_altitude=fixed_altitude,
        )
        if out is not None:
            out.expanded = result.expanded
            return out
    return _failed_plan(result)
