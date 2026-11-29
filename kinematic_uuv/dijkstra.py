"""Three-dimensional Dijkstra cost field for seabed teacher paths."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def build_cost_field(
    goal,
    terrain_height,
    resolution=8.0,
    terrain_margin=8.0,
    planning_bounds=((-100.0, -750.0, 0.0), (1100.0, 750.0, 100.0)),
    vertical_cost_scale=2.0,
):
    """Build reverse distances to the grid cell containing the goal.

    ``terrain_height`` is a callable accepting x/y arrays and returning the
    seabed elevation. Cells inside the user-specified terrain margin are
    occupied and cannot be used by the teacher planner.
    """
    if resolution <= 0.0:
        raise ValueError("resolution must be positive")
    if terrain_margin < 0.0:
        raise ValueError("terrain_margin must be nonnegative")
    lower = np.asarray(planning_bounds[0], dtype=float)
    upper = np.asarray(planning_bounds[1], dtype=float)
    if np.any(upper <= lower):
        raise ValueError("invalid planning bounds")
    lower = np.floor(lower / resolution) * resolution
    upper = np.ceil(upper / resolution) * resolution
    shape = tuple(np.floor((upper - lower) / resolution).astype(int) + 1)
    axes = [lower[i] + np.arange(shape[i]) * resolution for i in range(3)]
    grid_x, grid_y, grid_z = np.meshgrid(*axes, indexing="ij")

    surface = np.asarray(
        terrain_height(grid_x[:, :, 0], grid_y[:, :, 0]),
        dtype=np.float32,
    )
    occupancy = grid_z <= (surface[:, :, None] + terrain_margin)

    goal_index = tuple(np.clip(
        np.rint((np.asarray(goal, dtype=float) - lower) / resolution)
        .astype(int),
        0,
        np.asarray(shape) - 1,
    ))
    # The goal itself is validated by the environment to have a larger
    # clearance than the planner margin. The nearest grid cell may still be
    # inflated by discretisation, so mark that single cell as free.
    occupancy[goal_index] = False

    free_mask = ~occupancy
    free_indices = np.flatnonzero(free_mask)
    node_map = np.full(occupancy.size, -1, dtype=np.int32)
    node_map[free_indices] = np.arange(free_indices.size, dtype=np.int32)
    node_map = node_map.reshape(shape)

    # Build the 26-neighbour grid graph from shifted slices. This visits each
    # edge once instead of materialising neighbour coordinate arrays, which
    # dominated the reset cost before.
    edge_sources = []
    edge_targets = []
    edge_weights = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                source_slice = (
                    slice(max(0, -dx), shape[0] - max(0, dx)),
                    slice(max(0, -dy), shape[1] - max(0, dy)),
                    slice(max(0, -dz), shape[2] - max(0, dz)),
                )
                target_slice = (
                    slice(max(0, dx), shape[0] - max(0, -dx)),
                    slice(max(0, dy), shape[1] - max(0, -dy)),
                    slice(max(0, dz), shape[2] - max(0, -dz)),
                )
                sources = node_map[source_slice]
                targets = node_map[target_slice]
                connected = (sources >= 0) & (targets >= 0)
                if not connected.any():
                    continue
                edge_sources.append(sources[connected])
                edge_targets.append(targets[connected])
                length = np.linalg.norm(
                    (dx, dy, vertical_cost_scale * dz)
                )
                edge_weights.append(np.full(
                    int(connected.sum()),
                    resolution * float(length),
                    dtype=np.float32,
                ))

    graph = csr_matrix(
        (
            np.concatenate(edge_weights),
            (np.concatenate(edge_sources), np.concatenate(edge_targets)),
        ),
        shape=(free_indices.size, free_indices.size),
    )
    goal_node = int(node_map[goal_index])
    costs = np.full(shape, np.inf, dtype=np.float32)
    distances = dijkstra(graph, directed=False, indices=goal_node)
    costs.ravel()[free_indices] = distances.astype(np.float32)
    return costs, lower, float(resolution), occupancy


def interpolate_cost(costs, origin, resolution, position):
    coordinate = (np.asarray(position, dtype=float) - origin) / resolution
    if np.any(coordinate < 0.0) or np.any(coordinate > np.asarray(costs.shape) - 1):
        return float("inf")
    base = np.floor(coordinate).astype(int)
    fraction = coordinate - base
    value = 0.0
    weight_sum = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                index = base + np.array([dx, dy, dz])
                if np.any(index >= np.asarray(costs.shape)):
                    continue
                weight = float(np.prod(np.where(
                    np.array([dx, dy, dz], dtype=bool),
                    fraction,
                    1.0 - fraction,
                )))
                cost = float(costs[tuple(index)])
                if np.isfinite(cost):
                    value += weight * cost
                    weight_sum += weight
    return value / weight_sum if weight_sum > 0.0 else float("inf")
