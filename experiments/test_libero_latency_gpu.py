"""Regression tests for allowing only an explicitly monitored idle GPU context."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

from libero_latency_gpu import IdleContextAudit, check_process_list, cuda_driver_uuid, idle_samples
from robomimic_policy_latency import audit_timing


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

    def test_robomimic_shared_timing_audits_the_pinned_context(self):
        context = Mock(pid=1500854)
        processes = "2222222, python3\n1500854, python\n"
        with patch("robomimic_policy_latency.subprocess.check_output", return_value=processes) as query:
            self.assertEqual(audit_timing("test-uuid", context), processes.splitlines())
            self.assertEqual(query.call_args.args[0][2], "GPU-test-uuid")
            context.check_processes.assert_called_once_with(processes.splitlines(), 1)
        with patch("robomimic_policy_latency.audit", return_value=["own"]) as exclusive:
            self.assertEqual(audit_timing("test-uuid", None), ["own"])
            exclusive.assert_called_once_with("test-uuid")

    def test_robomimic_shared_gpu_records_multiple_neighbors(self):
        processes = "2222222, python3, 5240\n1500854, python, 17368\n3333333, python, 432\n"
        with patch("robomimic_policy_latency.subprocess.check_output", side_effect=[processes, "71, 23040\n"]) as query:
            result = audit_timing("test-uuid", None, shared_gpu=True)
        self.assertEqual(result["processes"], processes.splitlines())
        self.assertEqual(result["gpu_utilization_pct"], "71")
        self.assertEqual(result["gpu_memory_used_mib"], "23040")
        self.assertEqual([call.args[0][2] for call in query.call_args_list], ["GPU-test-uuid"] * 2)

    def test_dispatcher_passes_shared_timing_mode_only_for_measurement(self):
        from tree_ablation import timing_commands

        args = SimpleNamespace(label="lift", stage="measure", out=None, device="cuda:1", suite="square")
        series = dict(reference="reference.json", out="timing.json", arms=[("bar", "weights", "rollout.json")],
                      shared_gpu=True)
        config = dict(square_python="python", timing_series={"lift": series})
        self.assertIn("--shared-gpu", timing_commands(args, config)[0])
        args.stage = "export"
        self.assertNotIn("--shared-gpu", timing_commands(args, config)[0])
        args.stage = "measure"
        series["allow_idle_pid"] = 5
        with self.assertRaisesRegex(ValueError, "separate modes"):
            timing_commands(args, config)

    def test_profiler_rejects_transient_third_pid_between_process_checks(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "pmon.log"
            log.write_text("15:06:37 1 1111111 C 95 5 - - old_timing\n")
            with log.open("rb") as monitor, log.open("a", buffering=1) as writer:
                context = IdleContextAudit(monitor, 1, 1500854)
                writer.write("15:06:38 1 1500854 C - - - - python\n15:06:38 1 2222222 C 90 5 - - timing\n")
                active = ["2222222, python", "1500854, python"]
                context.check_processes(active, 1)
                writer.write("15:06:39 1 3333333 C 95 31 - - third\n15:06:40 1 1500854 C 0 0 - - python\n")
                with self.assertRaisesRegex(ValueError, "Unexpected GPU PID 3333333"):
                    context.check_processes(active, 1)

    def test_fresh_file_with_only_timing_rows_cannot_refresh_the_resident_pid(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "pmon.log"
            log.touch()
            with log.open("rb") as monitor, log.open("a", buffering=1) as writer:
                context = IdleContextAudit(monitor, 1, 1500854)
                writer.write("23:59:58 1 1500854 C - - - - python\n00:00:00 1 2222222 C 80 3 - - timing\n")
                context.check_processes(["2222222, python", "1500854, python"], 1)
                writer.write("00:00:03 1 2222222 C 80 3 - - timing\n")
                with self.assertRaisesRegex(RuntimeError, "No fresh host GPU sample for CUDA PID 1500854"):
                    context.check()

    def test_resident_sample_gap_is_rejected_even_after_reporting_resumes(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "pmon.log"
            log.touch()
            with log.open("rb") as monitor, log.open("a", buffering=1) as writer:
                context = IdleContextAudit(monitor, 1, 1500854)
                active = ["2222222, python", "1500854, python"]
                writer.write("23:59:57 1 1500854 C - - - - python\n")
                writer.write("00:00:01 1 1500854 C - - - - python\n")
                context.check_processes(active, 1)
                writer.write("00:00:04 1 2222222 C 80 3 - - timing\n")
                writer.write("00:00:08 1 1500854 C - - - - python\n")
                writer.write("00:00:09 1 1500854 C - - - - python\n")
                with self.assertRaisesRegex(RuntimeError, "Gap in profiler coverage for CUDA PID 1500854"):
                    context.check_processes(active, 1)

    def test_final_sample_must_come_from_the_resident_pid(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "pmon.log"
            log.touch()
            with log.open("rb") as monitor, log.open("a", buffering=1) as writer:
                context = IdleContextAudit(monitor, 1, 1500854)
                writer.write("15:06:38 1 1500854 C - - - - python\n")
                context.check_processes(["2222222, python", "1500854, python"], 1)

                now = [context.resident_seen_at]

                def append_only_timing(_):
                    now[0] += 2.
                    writer.write("15:06:39 1 2222222 C 80 3 - - timing\n")

                with (patch("libero_latency_gpu.time.monotonic", side_effect=lambda: now[0]),
                      patch("libero_latency_gpu.time.sleep", side_effect=append_only_timing)):
                    with self.assertRaisesRegex(RuntimeError, "no final sample for CUDA PID 1500854"):
                        context.report()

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
