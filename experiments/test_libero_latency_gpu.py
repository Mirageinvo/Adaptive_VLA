"""Regression tests for allowing only an explicitly monitored idle GPU context."""
import unittest
from unittest.mock import patch
from uuid import UUID

from libero_latency_gpu import check_process_list, cuda_driver_uuid, idle_samples


class IdleContextTests(unittest.TestCase):
    def test_matches_only_the_pinned_physical_device_and_pid(self):
        rows = """#Time gpu pid type sm mem enc dec command
15:06:38 0 1500854 C 80 12 - - python
15:06:38 1 1500854 C - - - - python
15:06:38 1 2222222 C 60 10 - - python
15:06:39 1 1500854 C 0 0 - - python
"""
        samples = idle_samples(rows, 1, 1500854)
        self.assertEqual(len(samples), 2)

    def test_reports_foreign_compute_or_memory_use(self):
        for activity in ("1 0", "0 1", "- 10"):
            with self.subTest(activity=activity), self.assertRaisesRegex(ValueError, "GPU activity"):
                idle_samples(f"15:06:38 1 1500854 C {activity} - - python", 1, 1500854)

    def test_exclusive_default_and_allowance_of_only_the_named_context(self):
        own = "2222222, python3"
        idle = "1500854, python"
        check_process_list([own], 1)
        check_process_list([idle], 0, 1500854)
        check_process_list([own, idle], 1, 1500854)
        with self.assertRaisesRegex(ValueError, "Unexpected GPU"):
            check_process_list([own, idle], 1)
        with self.assertRaisesRegex(ValueError, "Unexpected GPU"):
            check_process_list([own, idle, "3333333, python"], 1, 1500854)

    def test_cuda_driver_uuid_fallback_uses_the_cuda_ordinal(self):
        expected = "6325104e-9447-4ce3-1272-7b436a1b61af"

        class Driver:
            def cuInit(self, flags):
                return 0

            def cuDeviceGet(self, device, ordinal):
                device._obj.value = ordinal
                return 0

            def cuDeviceGetUuid(self, raw_uuid, device):
                if device.value != 1:
                    return 101
                raw_uuid._obj[:] = UUID(expected).bytes
                return 0

        with patch("libero_latency_gpu.ctypes.CDLL", return_value=Driver()):
            self.assertEqual(cuda_driver_uuid(1), expected)
            with self.assertRaisesRegex(RuntimeError, "cuDeviceGetUuid.*101"):
                cuda_driver_uuid(0)
