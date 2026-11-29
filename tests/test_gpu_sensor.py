import unittest

import numpy as np
import torch

from kinematic_uuv.env import KinematicUUVEnv


class GpuSensorTests(unittest.TestCase):
    def _compare_terrain(self, sensor_device):
        common = dict(max_steps=5)
        cpu_env = KinematicUUVEnv(sensor_backend="cpu", **common)
        gpu_env = KinematicUUVEnv(
            sensor_backend="gpu",
            sensor_device=sensor_device,
            **common,
        )
        try:
            cpu_observation, _ = cpu_env.reset(seed=321)
            gpu_observation, _ = gpu_env.reset(seed=321)
            np.testing.assert_allclose(
                cpu_observation["sonar"][0::2],
                gpu_observation["sonar"][0::2],
                rtol=1e-3,
                atol=0.04,
            )
            self.assertLess(
                float(np.mean(np.abs(
                    cpu_observation["sonar"][1::2]
                    - gpu_observation["sonar"][1::2]
                ))),
                0.02,
            )
            start = cpu_env.state["position"].copy()
            end = start + np.array([10.0, 2.0, -8.0])
            cpu_hit, cpu_clearance = (
                cpu_env.sonar.segment_hits_and_clearance(
                    start, end, end
                )
            )
            gpu_hit, gpu_clearance = (
                gpu_env.sonar.segment_hits_and_clearance(
                    start, end, end
                )
            )
            self.assertEqual(cpu_hit, gpu_hit)
            self.assertAlmostEqual(
                cpu_clearance, gpu_clearance, places=4
            )
        finally:
            cpu_env.close()
            gpu_env.close()

    def test_torch_sensor_matches_numpy_on_cpu(self):
        self._compare_terrain("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_sensor_matches_numpy(self):
        self._compare_terrain("cuda")


if __name__ == "__main__":
    unittest.main()
