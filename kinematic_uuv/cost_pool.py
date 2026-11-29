"""Worker helpers that build Dijkstra cost fields outside the training process."""
import numpy as np

from .dijkstra import build_cost_field
from .terrain import SeabedTerrain


def build_cost_field_task(goal, height_grid, x_axis, y_axis, resolution,
                          terrain_margin, planning_bounds,
                          vertical_cost_scale):
    """Build one seabed cost field from picklable terrain inputs."""
    terrain = SeabedTerrain(height_grid, x_axis, y_axis)
    cost, _, _, _ = build_cost_field(
        np.asarray(goal, dtype=np.float64),
        terrain.height,
        resolution=float(resolution),
        terrain_margin=float(terrain_margin),
        planning_bounds=planning_bounds,
        vertical_cost_scale=float(vertical_cost_scale),
    )
    return cost
