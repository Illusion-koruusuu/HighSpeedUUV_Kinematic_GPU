import unittest

import numpy as np

from kinematic_uuv.dijkstra import build_cost_field, interpolate_cost
from kinematic_uuv.terrain import SeabedTerrain


class DijkstraTests(unittest.TestCase):
    def test_goal_cell_has_zero_terrain_cost(self):
        x_axis = np.arange(-50.0, 210.0, 10.0)
        y_axis = np.arange(-50.0, 60.0, 10.0)
        terrain = SeabedTerrain(
            np.zeros((len(y_axis), len(x_axis))),
            x_axis,
            y_axis,
        )
        goal = np.array([100.0, 0.0, 20.0])
        costs, origin, resolution, occupancy = build_cost_field(
            goal,
            terrain.height,
            resolution=10.0,
            terrain_margin=8.0,
            planning_bounds=(
                (-50.0, -50.0, 0.0),
                (200.0, 50.0, 50.0),
            ),
        )
        self.assertTrue(np.isfinite(costs).any())
        self.assertLessEqual(
            interpolate_cost(costs, origin, resolution, goal),
            1e-5,
        )
        self.assertTrue(occupancy.any())
        goal_index = tuple(np.rint(
            (goal - origin) / resolution
        ).astype(int))
        self.assertFalse(occupancy[goal_index])

    def test_planner_occupies_terrain_safety_margin(self):
        x_axis = np.linspace(-50.0, 200.0, 26)
        y_axis = np.linspace(-50.0, 50.0, 11)
        grid_x, _ = np.meshgrid(x_axis, y_axis)
        ridge = 25.0 * np.exp(-0.5 * ((grid_x - 75.0) / 12.0) ** 2)
        terrain = SeabedTerrain(ridge, x_axis, y_axis)
        goal = np.array([150.0, 0.0, 40.0])
        costs, origin, resolution, occupancy = build_cost_field(
            goal,
            terrain.height,
            resolution=10.0,
            terrain_margin=8.0,
            planning_bounds=(
                (-50.0, -50.0, 0.0),
                (200.0, 50.0, 60.0),
            ),
        )
        self.assertTrue(occupancy.any())
        self.assertTrue(np.isfinite(costs).any())
        start = np.array([0.0, 0.0, 40.0])
        self.assertTrue(np.isfinite(
            interpolate_cost(costs, origin, resolution, start)
        ))


if __name__ == "__main__":
    unittest.main()
