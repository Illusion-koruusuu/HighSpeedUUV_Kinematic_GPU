"""Random multi-feature seabed generator for PPO curriculum stages.

Stage 1: open floor, no obstacles.
Stage 2: a few seamounts placed across the start-goal line.
Stage 3: realistic random terrain: fBm floor, seamounts, ridges, trenches,
         basins and abyssal hills.  No artificial straight corridor.
Stage 4 uses the same terrain as stage 3; the trainer adds ocean current.
"""
import numpy as np
import torch

from .terrain import SeabedTerrain


def _grid(planning_bounds, resolution, device=None):
    lower = np.asarray(planning_bounds[0], dtype=float)
    upper = np.asarray(planning_bounds[1], dtype=float)
    x_axis = np.arange(lower[0], upper[0] + 0.5 * resolution, resolution)
    y_axis = np.arange(lower[1], upper[1] + 0.5 * resolution, resolution)
    
    # Use torch for grid generation to keep it on device if possible
    x_t = torch.from_numpy(x_axis).to(device=device, dtype=torch.float32)
    y_t = torch.from_numpy(y_axis).to(device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(y_t, x_t, indexing="ij")
    return x_axis, y_axis, grid_x, grid_y


def _segment_distance(grid_x, grid_y, points):
    """Distance to a polyline (used for ridges and trenches)."""
    device = grid_x.device
    points = torch.as_tensor(points, dtype=torch.float32, device=device)
    
    starts = points[:-1]
    ends = points[1:]
    
    # Vectorize over segments: (S, 1, 1)
    sx = starts[:, 0].view(-1, 1, 1)
    sy = starts[:, 1].view(-1, 1, 1)
    ex = ends[:, 0].view(-1, 1, 1)
    ey = ends[:, 1].view(-1, 1, 1)
    
    vx = ex - sx
    vy = ey - sy
    length2 = torch.clamp(vx * vx + vy * vy, min=1e-9)
    
    # t: (S, H, W)
    dx = grid_x.unsqueeze(0) - sx
    dy = grid_y.unsqueeze(0) - sy
    t = torch.clamp((dx * vx + dy * vy) / length2, 0.0, 1.0)
    
    px = sx + t * vx
    py = sy + t * vy
    
    # dists: (S, H, W)
    dists = torch.hypot(grid_x.unsqueeze(0) - px, grid_y.unsqueeze(0) - py)
    return torch.min(dists, dim=0).values


def _random_polyline(rng, lower, upper, length_range=(300.0, 1000.0),
                     points_range=(2, 4)):
    points = [np.array([rng.uniform(0.0, upper[0] * 0.9),
                        rng.uniform(lower[1] * 0.8, upper[1] * 0.8)])]
    heading = rng.uniform(0.0, 2.0 * np.pi)
    for _ in range(int(rng.integers(*points_range)) - 1):
        length = rng.uniform(*length_range)
        heading += rng.uniform(-0.9, 0.9)
        nxt = points[-1] + length * np.array(
            [np.cos(heading), np.sin(heading)]
        )
        nxt[0] = np.clip(nxt[0], lower[0] + 50.0, upper[0] - 50.0)
        nxt[1] = np.clip(nxt[1], lower[1] + 50.0, upper[1] - 50.0)
        points.append(nxt)
    return np.asarray(points)


def _add_ellipses_batched(height, grid_x, grid_y, centers, sigma_majors,
                          sigma_minors, angles, amplitudes):
    """Add ellipses in batches to limit peak GPU temporary memory."""
    if not amplitudes:
        return
    
    device = grid_x.device
    centers = torch.as_tensor(
        np.asarray(centers, dtype=np.float32),
        device=device,
    )
    sigma_majors = torch.as_tensor(sigma_majors, dtype=torch.float32, device=device)
    sigma_minors = torch.as_tensor(sigma_minors, dtype=torch.float32, device=device)
    angles = torch.as_tensor(angles, dtype=torch.float32, device=device)
    amplitudes = torch.as_tensor(amplitudes, dtype=torch.float32, device=device)

    # Stage 3 can contain 80 ellipses over a 501x451 grid. Materializing all
    # intermediate (N, H, W) tensors at once creates several hundred MiB of
    # transient allocations. Chunk CUDA work to reduce memory pressure while
    # retaining one large batch on CPU, where extra chunk loops are costly.
    chunk_size = 16 if grid_x.is_cuda else len(amplitudes)
    for start in range(0, len(amplitudes), chunk_size):
        stop = start + chunk_size
        centers_chunk = centers[start:stop]
        sigma_major_chunk = sigma_majors[start:stop, None, None]
        sigma_minor_chunk = sigma_minors[start:stop, None, None]
        cos_a = torch.cos(angles[start:stop]).view(-1, 1, 1)
        sin_a = torch.sin(angles[start:stop]).view(-1, 1, 1)
        amplitude_chunk = amplitudes[start:stop, None, None]

        dx = grid_x.unsqueeze(0) - centers_chunk[:, 0, None, None]
        dy = grid_y.unsqueeze(0) - centers_chunk[:, 1, None, None]
        along = dx * cos_a + dy * sin_a
        across = -dx * sin_a + dy * cos_a
        contributions = amplitude_chunk * torch.exp(
            -0.5 * (
                (along / sigma_major_chunk).square()
                + (across / sigma_minor_chunk).square()
            )
        )
        height += contributions.sum(dim=0)


def _add_ellipse(height, grid_x, grid_y, center, sigma_major,
                 sigma_minor, angle, amplitude):
    dx = grid_x - center[0]
    dy = grid_y - center[1]
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    along = dx * cos_a + dy * sin_a
    across = -dx * sin_a + dy * cos_a
    height += amplitude * torch.exp(
        -0.5 * ((along / sigma_major) ** 2
                + (across / sigma_minor) ** 2)
    )


def sample_curriculum_terrain(
    rng, stage, planning_bounds, resolution, max_height,
    start_xy=(0.0, 0.0), goal_xy=None,
    peak_sigma_range=(30.0, 120.0),
    peak_amplitude_range=(0.45, 1.0),
    device=None,
    grid_x=None, grid_y=None,
):
    lower = np.asarray(planning_bounds[0], dtype=float)
    upper = np.asarray(planning_bounds[1], dtype=float)
    if grid_x is None or grid_y is None:
        x_axis, y_axis, grid_x, grid_y = _grid(planning_bounds, resolution, device=device)
    else:
        x_axis = np.arange(lower[0], upper[0] + 0.5 * resolution, resolution)
        y_axis = np.arange(lower[1], upper[1] + 0.5 * resolution, resolution)
        device = grid_x.device
    stage = int(stage)

    # Rolling abyssal floor.
    height = (
        3.0
        + 2.0 * torch.sin(grid_x / 420.0 + rng.uniform(0.0, 6.28))
        + 1.5 * torch.cos(grid_y / 350.0 + rng.uniform(0.0, 6.28))
    )

    if goal_xy is None:
        goal_xy = np.array([
            rng.uniform(0.45, 0.85) * upper[0],
            rng.uniform(lower[1] * 0.5, upper[1] * 0.5),
        ])
    goal_xy = np.asarray(goal_xy, dtype=float)

    if stage >= 3:
        # fBm-like broad floor undulation.
        wavelengths = torch.tensor([1200.0, 760.0, 470.0, 280.0, 170.0, 95.0], device=device)
        angles = torch.tensor([rng.uniform(0.0, np.pi) for _ in wavelengths], device=device)
        kx = torch.cos(angles) * 2.0 * np.pi / wavelengths
        ky = torch.sin(angles) * 2.0 * np.pi / wavelengths
        amplitudes = torch.tensor([rng.uniform(2.0, 12.0) for _ in wavelengths], device=device)
        phases = torch.tensor([rng.uniform(0.0, 2.0 * np.pi) for _ in wavelengths], device=device)
        
        # Vectorized fBm: (N, H, W)
        components = amplitudes.view(-1, 1, 1) * torch.sin(
            kx.view(-1, 1, 1) * grid_x + ky.view(-1, 1, 1) * grid_y
            + phases.view(-1, 1, 1)
        )
        height += components.sum(dim=0)

    if stage >= 2:
        direct = goal_xy - np.asarray(start_xy, dtype=float)
        direct_length = max(float(np.linalg.norm(direct)), 1.0)
        direction = direct / direct_length
        normal = np.array([-direction[1], direction[0]])
        count = int(rng.integers(5, 9)) if stage == 2 else int(
            rng.integers(55, 80)
        )
        
        centers, sigma_majors, sigma_minors, ellipse_angles, ellipse_amplitudes = [], [], [], [], []
        for index in range(count):
            if stage == 2:
                fraction = (index + 1.0) / (count + 1.0)
                offset = rng.uniform(-90.0, 90.0)
                center = (
                    np.asarray(start_xy, dtype=float)
                    + fraction * direct + offset * normal
                )
                sigma = rng.uniform(80.0, 160.0)
                amplitude = rng.uniform(120.0, 220.0)
            else:
                center = np.array([
                    rng.uniform(lower[0] + 80.0, upper[0] - 80.0),
                    rng.uniform(lower[1] + 80.0, upper[1] - 80.0),
                ])
                sigma = rng.uniform(*peak_sigma_range)
                amplitude = rng.uniform(
                    peak_amplitude_range[0] * max_height,
                    peak_amplitude_range[1] * max_height,
                )
            centers.append(center)
            sigma_majors.append(sigma)
            sigma_minors.append(sigma * rng.uniform(0.35, 0.9))
            ellipse_angles.append(rng.uniform(0.0, np.pi))
            ellipse_amplitudes.append(amplitude)
            
        _add_ellipses_batched(
            height, grid_x, grid_y, centers, sigma_majors,
            sigma_minors, ellipse_angles, ellipse_amplitudes,
        )

    if stage >= 3:
        # Ridges.
        for _ in range(int(rng.integers(8, 13))):
            points = _random_polyline(rng, lower, upper)
            distance = _segment_distance(grid_x, grid_y, points)
            height += rng.uniform(50.0, 160.0) * torch.exp(
                -0.5 * (distance / rng.uniform(40.0, 120.0)) ** 2
            )
        # Trenches (negative features).
        for _ in range(int(rng.integers(3, 6))):
            points = _random_polyline(rng, lower, upper)
            distance = _segment_distance(grid_x, grid_y, points)
            height -= rng.uniform(40.0, 120.0) * torch.exp(
                -0.5 * (distance / rng.uniform(80.0, 200.0)) ** 2
            )
        # Basins.
        centers, sigma_majors, sigma_minors, ellipse_angles, ellipse_amplitudes = [], [], [], [], []
        for _ in range(int(rng.integers(3, 6))):
            center = np.array([
                rng.uniform(lower[0] + 100.0, upper[0] - 100.0),
                rng.uniform(lower[1] + 100.0, upper[1] - 100.0),
            ])
            centers.append(center)
            sigma_majors.append(rng.uniform(300.0, 800.0))
            sigma_minors.append(rng.uniform(250.0, 600.0))
            ellipse_angles.append(rng.uniform(0.0, np.pi))
            ellipse_amplitudes.append(-rng.uniform(20.0, 80.0))
            
        _add_ellipses_batched(
            height, grid_x, grid_y, centers, sigma_majors,
            sigma_minors, ellipse_angles, ellipse_amplitudes,
        )
        # Abyssal hills / roughness.
        height += rng.uniform(2.0, 8.0) * (
            torch.sin(grid_x / 31.0 + grid_y / 47.0)
            + 0.7 * torch.cos(grid_x / 23.0 - grid_y / 39.0)
        )

    # Keep only a small launch pad open; no global start cap.
    start_distance = torch.hypot(
        grid_x - float(start_xy[0]), grid_y - float(start_xy[1])
    )
    start_cap = 2.5 + 0.02 * torch.clamp(start_distance - 25.0, min=0.0)
    height = torch.where(
        start_distance <= 60.0,
        torch.minimum(height, start_cap),
        height,
    )
    height = torch.clamp(height, 0.4, float(max_height))
    return SeabedTerrain(height.cpu().numpy(), x_axis, y_axis, height_tensor=height)
