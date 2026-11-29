import unittest
from unittest.mock import Mock, patch

import numpy as np

from training.teacher_data import collect_teacher_episode
from training.dagger import _merge_dagger_results


class TeacherDataTests(unittest.TestCase):
    def test_transient_scene_generation_failure_is_skipped(self):
        env = Mock()
        env.reset.side_effect = RuntimeError("failed to generate a valid seabed scene")
        with patch("training.teacher_data.KinematicUUVEnv", return_value=env):
            episode = collect_teacher_episode((40.0, 5, 800, {}))
        self.assertIsNone(episode)
        env.close.assert_called_once()

    def test_successful_teacher_episode_is_exported(self):
        episode = collect_teacher_episode((
            40.0,
            5,
            800,
            {
                "use_dijkstra": True,
                "sonar_history_length": 8,
                "sonar_history_stride": 4,
                "terrain_peak_count_range": (12, 18),
            },
        ))
        self.assertIsNotNone(episode)
        self.assertGreater(len(episode["actions"]), 0)
        self.assertEqual(episode["actions"].shape[1], 3)
        self.assertEqual(
            episode["observations"]["sonar_history"].shape[2:],
            (6, 12, 48),
        )
        self.assertNotIn("sonar", episode["observations"])
        self.assertNotIn("path", episode["observations"])
        self.assertEqual(
            episode["observations"]["sonar_history"].dtype, np.float16
        )

    def test_batched_dagger_records_keep_transition_axis(self):
        results = [
            {
                "observations": {
                    "target": np.zeros((1, 4), dtype=np.float32),
                    "sonar_history": np.zeros(
                        (1, 8, 6, 12, 48), dtype=np.float16
                    ),
                },
                "actions": np.zeros((1, 3), dtype=np.float32),
            },
            {
                "observations": {
                    "target": np.ones((1, 4), dtype=np.float32),
                    "sonar_history": np.ones(
                        (1, 8, 6, 12, 48), dtype=np.float16
                    ),
                },
                "actions": np.ones((1, 3), dtype=np.float32),
            },
        ]
        dataset = _merge_dagger_results(
            results,
            collected=2,
            attempts=1,
            outcomes={"success": 0, "collision": 0,
                      "out_of_bounds": 0, "timeout": 0},
        )
        self.assertEqual(dataset["observations"]["target"].shape, (2, 4))
        self.assertEqual(
            dataset["observations"]["sonar_history"].shape,
            (2, 8, 6, 12, 48),
        )
        self.assertEqual(dataset["actions"].shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
