import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voltamax import telemetry


_UUID = "GPU-18e1243d-24d5-e8b0-59ab-06f3ba2f00ef"


def _xml(records):
    listing = "".join(
        f"<process_info><pid>{pid}</pid><type>{kind}</type></process_info>" for pid, kind in records
    )
    return (
        '<nvidia_smi_log><gpu id="00000000:01:00.0"><product_name>Tesla V100S-PCIE-32GB</product_name>'
        f'<uuid>{_UUID}</uuid><gpu_virtualization_mode><virtualization_mode>None</virtualization_mode>'
        f'</gpu_virtualization_mode><processes>{listing}</processes></gpu>'
        '<gpu id="00000000:02:00.0"><product_name>GeForce RTX 4090</product_name>'
        '<processes><process_info><pid>999</pid><type>C</type></process_info></processes></gpu></nvidia_smi_log>'
    )


class ExclusivityTest(unittest.TestCase):
    def test_uses_target_uuid_and_expected_compute_pid(self):
        with patch.object(telemetry, "_smi", side_effect=[_xml([(42, "C+G")]), f"{_UUID}, 42\n"]) as smi:
            self.assertEqual(telemetry._check_gpu(42).uuid, _UUID)
            self.assertEqual(smi.call_args.args[:2], ("-i", _UUID))

    def test_rejects_extra_contexts_and_disagreement(self):
        for records, compute in (
            ([(42, "C"), (43, "G")], f"{_UUID}, 42"),
            ([(42, "C"), (43, "C")], f"{_UUID}, 42\n{_UUID}, 43"),
            ([(42, "C"), (43, "M")], f"{_UUID}, 42"),
            ([(42, "C")], ""),
            ([(42, "C")], f"{_UUID}, [N/A]"),
        ):
            with self.subTest(records=records, compute=compute):
                with patch.object(telemetry, "_smi", side_effect=[_xml(records), compute]):
                    with self.assertRaisesRegex(RuntimeError, "Unknown|not exclusive"):
                        telemetry._check_gpu(42)

    def test_does_not_treat_unavailable_graphics_listing_as_idle(self):
        unavailable = _xml([]).replace("<processes></processes>", "<processes>N/A</processes>", 1)
        with patch.object(telemetry, "_smi", return_value=unavailable):
            with self.assertRaisesRegex(RuntimeError, "Unknown NVIDIA compute/graphics"):
                telemetry.assert_gpu_idle()


class DiskTest(unittest.TestCase):
    def test_resolves_backing_namespace_and_uses_512_byte_sectors(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary:
            root = Path(temporary)
            disk = root / "nvme4n2"
            partition = disk / "nvme4n2p3"
            partition.mkdir(parents=True)
            (partition / "partition").write_text("3\n")
            (partition / "stat").write_text("2 0 2 0 3 0 3 0 0 0 0\n")
            (disk / "stat").write_text("10 0 9 0 11 0 13 0 0 0 0\n")
            st_dev = root.stat().st_dev
            (root / f"{os.major(st_dev)}:{os.minor(st_dev)}").symlink_to(partition)
            found = telemetry._nvme_path(root, root)
            self.assertEqual(found, disk)
            self.assertEqual(telemetry._disk_counters(found), {
                "read_bytes": 9 * 512, "write_bytes": 13 * 512, "read_ios": 10, "write_ios": 11,
            })


class NvmlTest(unittest.TestCase):
    def test_nvml_rx_and_tx_use_distinct_counters_and_byte_units(self):
        nvml = object.__new__(telemetry._NVML)
        nvml.issue = None
        nvml.handle = None

        def record(name, handle, *args):
            if name == "nvmlDeviceGetPcieThroughput":
                counter, out = args
                out._obj.value = {0: 16, 1: 41}[counter]

        with patch.object(nvml, "call", side_effect=record):
            readings = nvml.sample()
        self.assertEqual(readings["pcie_rx"], 41 * 1024)
        self.assertEqual(readings["pcie_tx"], 16 * 1024)

    def test_samples_reject_foreign_graphics_and_missing_compute_owner(self):
        nvml = object.__new__(telemetry._NVML)
        nvml.issue = None
        nvml.handle = None
        nvml._processes = (telemetry._ProcessInfo * 8)()

        def record(name, handle, count, processes):
            pids = ownership[name]
            count._obj.value = len(pids)
            for index, pid in enumerate(pids):
                processes[index].pid = pid

        compute, graphics = telemetry._PROCESS_QUERIES
        ownership = {compute: [42], graphics: []}
        with patch.object(nvml, "call", side_effect=record):
            nvml.assert_owner(42)
            ownership[graphics] = [43]
            with self.assertRaisesRegex(RuntimeError, r"GraphicsRunningProcesses.*43"):
                nvml.assert_owner(42)
            ownership[compute] = []
            with self.assertRaisesRegex(RuntimeError, r"ComputeRunningProcesses.*expected \[42\]"):
                nvml.assert_owner(42)


class ReportTest(unittest.TestCase):
    @staticmethod
    def boundary(at, disk):
        return telemetry._Boundary(at, disk, dict.fromkeys(telemetry._PROCESS_IO_FIELDS, 0))

    @staticmethod
    def disk(read_bytes, read_ios):
        return {"read_bytes": read_bytes, "write_bytes": 0, "read_ios": read_ios, "write_ios": 0}

    def test_decode_summary_excludes_gaps_and_marks_unsupported_direction(self):
        span = telemetry._Span(Path("/sys/block/nvme4n2"), Path("/proc/42/io"))
        unsupported = telemetry._Issue("unsupported", "NVML: Not Supported")
        span.enter(self.boundary(0, self.disk(10_240, 10)))
        span.add(1, {"pcie_rx": 1024, "pcie_tx": unsupported})
        span.add(2, {"pcie_rx": 3072, "pcie_tx": unsupported})
        span.leave(self.boundary(3, self.disk(11_264, 11)), 2)
        span.enter(self.boundary(6, self.disk(20_480, 17)))
        span.add(7, {"pcie_rx": 2048, "pcie_tx": unsupported})
        span.leave(self.boundary(8, self.disk(20_992, 18)), 1)
        report = span.report(None)
        self.assertEqual(report["duration_s"], 5)
        self.assertEqual(report["nvme"]["read_bytes_per_generated_token"], 512)
        self.assertAlmostEqual(report["nvme"]["read_ios_per_generated_token"], 2 / 3)
        rx, tx = report["gpu"]["pcie_rx"], report["gpu"]["pcie_tx"]
        self.assertEqual((rx["direction"], rx["covered_s"], rx["estimated_bytes_observed_intervals"]),
                         ("host-to-GPU", 1, 2048))
        self.assertEqual((tx["direction"], tx["status"], tx["estimated_bytes_observed_intervals"]),
                         ("GPU-to-host", "unsupported", None))
        self.assertIn("Not Supported", tx["reason"])

    def test_disk_counter_reset_is_not_reported_as_zero(self):
        span = telemetry._Span(Path("/sys/block/nvme4n2"), Path("/proc/42/io"))
        span.enter(self.boundary(0, self.disk(4096, 8)))
        span.leave(self.boundary(1, self.disk(1024, 9)), 1)
        disk = span.report(None)["nvme"]
        self.assertEqual(disk["status"], "partial")
        self.assertIsNone(disk["read_bytes"])
        self.assertIsNone(disk["read_bytes_per_generated_token"])
        self.assertIn("read_bytes decreased", disk["reason"])
        self.assertEqual(disk["read_ios"], 1)

    def test_lifecycle_uses_decode_marker_as_baseline_and_unknown_tokens_stay_null(self):
        times = [self.boundary(at, self.disk(at * 1024, at)) for at in (0, 1, 3, 5, 6, 8, 9)]
        gpu = telemetry._GPU("V100S", _UUID, "00000000:01:00.0")
        collector = telemetry.Telemetry(os.getpid())
        with (
            patch.object(telemetry, "_check_gpu", return_value=gpu),
            patch.object(telemetry, "_nvme_path", return_value=Path("/sys/block/nvme4n2")),
            patch.object(telemetry, "_NVML") as nvml,
            patch.object(collector, "_boundary", side_effect=times),
            patch.object(collector, "_sample"),
        ):
            nvml.return_value.close.return_value = None
            collector.start()
            collector.begin_request()
            collector.mark_decode()
            collector.mark_decode()
            marked = collector.end_request(2)
            collector.begin_request()
            unmarked = collector.end_request(None)
            run = collector.finish()
        self.assertEqual(marked["nvme"]["read_bytes"], 4096)
        self.assertEqual(marked["decode"]["nvme"]["read_bytes_per_generated_token"], 1024)
        self.assertIsNone(unmarked["nvme"]["read_bytes_per_generated_token"])
        self.assertIsNone(unmarked["decode"]["duration_s"])
        self.assertIsNone(run["generated_tokens"])
        self.assertEqual(run["decode"]["requests_without_decode_marker"], 1)
        self.assertEqual(run["decode"]["generated_tokens"], 2)
