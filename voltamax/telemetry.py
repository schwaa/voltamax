import csv
import ctypes
import math
import os
import re
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from ._runtime import ROOT


@dataclass(frozen=True, slots=True)
class _Issue:
    status: str
    reason: str


@dataclass(frozen=True, slots=True)
class _GPU:
    name: str
    uuid: str
    pci_bus_id: str


def _smi(*args: str) -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", *args], capture_output=True, text=True, timeout=10,
            env={**os.environ, "LC_ALL": "C", "NVML_MPS_DEVICE_ENUMERATION": "0"},
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
        raise RuntimeError(f"Cannot verify V100 exclusivity with nvidia-smi: {exc}") from exc
    if result.returncode or result.stderr.strip():
        raise RuntimeError(
            f"Cannot verify V100 exclusivity with nvidia-smi ({result.returncode}): "
            f"{(result.stderr or result.stdout).strip()}"
        )
    return result.stdout


def _check_gpu(expected_pid: int | None) -> _GPU:
    try:
        root = ET.fromstring(_smi("-q", "-x"))
    except ET.ParseError as exc:
        raise RuntimeError(f"Invalid nvidia-smi GPU/process XML: {exc}") from exc
    if root.tag != "nvidia_smi_log":
        raise RuntimeError(f"Unknown nvidia-smi GPU/process XML root: {root.tag}")
    devices = [
        g for g in root.findall("gpu")
        if re.search(r"\bV100S?\b", g.findtext("product_name", ""))
    ]
    if len(devices) != 1:
        raise RuntimeError(f"Expected exactly one V100 target, found {len(devices)}")
    node, = devices
    gpu = _GPU(node.findtext("product_name"), node.findtext("uuid", ""), node.get("id", ""))
    if not re.fullmatch(r"GPU-[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}", gpu.uuid, re.I):
        raise RuntimeError(f"Unknown V100 UUID: {gpu.uuid!r}")
    if not re.fullmatch(r"[\da-f]{4,8}:[\da-f]{2}:[\da-f]{2}\.[0-7]", gpu.pci_bus_id, re.I):
        raise RuntimeError(f"Unknown V100 PCI address: {gpu.pci_bus_id!r}")
    if node.findtext("gpu_virtualization_mode/virtualization_mode") != "None":
        raise RuntimeError(f"Cannot verify physical V100 process ownership on {gpu.uuid}: virtualization mode")
    listings = node.findall("processes")
    if len(listings) != 1 or (listings[0].text or "").strip():
        raise RuntimeError(f"Unknown NVIDIA compute/graphics process list for {gpu.uuid}")
    processes = set()
    compute = set()
    for record in listings[0]:
        kind = record.findtext("type")
        pid = record.findtext("pid", "")
        if (
            record.tag != "process_info" or kind not in {"C", "G", "C+G"}
            or not re.fullmatch(r"[1-9][0-9]*", pid) or (record.tail or "").strip()
        ):
            raise RuntimeError(f"Unknown V100 context on {gpu.uuid}: PID {pid!r}, type {kind!r}")
        processes.add(int(pid))
        if kind in {"C", "C+G"}:
            compute.add(int(pid))
    queried = set()
    for row in csv.reader(_smi(
        "-i", gpu.uuid, "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits",
    ).splitlines()):
        if not row:
            continue
        if len(row) != 2 or row[0].strip() != gpu.uuid or not re.fullmatch(r"[1-9][0-9]*", row[1].strip()):
            raise RuntimeError(f"Unknown V100 compute process on {gpu.uuid}: {row!r}")
        queried.add(int(row[1].strip()))
    expected = set() if expected_pid is None else {expected_pid}
    if processes != expected or compute != expected or queried != expected:
        raise RuntimeError(
            f"V100 {gpu.uuid} is not exclusive to {sorted(expected)}: all GPU PIDs {sorted(processes)}, "
            f"compute PIDs {sorted(compute)} (XML), {sorted(queried)} (query-compute-apps)"
        )
    return gpu


def assert_gpu_idle() -> None:
    _check_gpu(None)


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


class _ProcessInfo(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("used_memory", ctypes.c_ulonglong),
                ("gpu_instance", ctypes.c_uint), ("compute_instance", ctypes.c_uint)]


_PROCESS_QUERIES = ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetGraphicsRunningProcesses_v3")

_PCIE = {"pcie_rx": "host-to-GPU", "pcie_tx": "GPU-to-host"}
_GPU_FIELDS = ("utilization_pct", "memory_utilization_pct", "power_w", "vram_used_bytes", *_PCIE)
_PROCESS_MEMORY = {
    "VmRSS": "process_rss_bytes", "VmSize": "process_virtual_bytes",
    "VmHWM": "process_lifetime_peak_rss_bytes", "VmPeak": "process_lifetime_peak_virtual_bytes",
}
_MEMORY_FIELDS = ("host_used_bytes", *_PROCESS_MEMORY.values())
_DISK_FIELDS = ("read_bytes", "write_bytes", "read_ios", "write_ios")
_PROCESS_IO_FIELDS = (
    "rchar", "wchar", "syscr", "syscw", "read_bytes", "write_bytes", "cancelled_write_bytes",
)


class _NVML:
    def __init__(self, uuid: str):
        self.lib = None
        self.initialized = False
        self.issue = None
        try:
            self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError as exc:
            self.issue = _Issue("unsupported", f"Cannot load NVML: {exc}")
            return
        self.bind("nvmlErrorString", [ctypes.c_int], ctypes.c_char_p)
        self.bind("nvmlInit_v2", [])
        self.bind("nvmlShutdown", [])
        self.bind("nvmlDeviceGetHandleByUUID", [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)])
        self.bind("nvmlDeviceGetUtilizationRates", [ctypes.c_void_p, ctypes.POINTER(_Utilization)])
        self.bind("nvmlDeviceGetMemoryInfo", [ctypes.c_void_p, ctypes.POINTER(_Memory)])
        self.bind("nvmlDeviceGetPowerUsage", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)])
        self.bind("nvmlDeviceGetPcieThroughput", [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)])
        for name in _PROCESS_QUERIES:
            self.bind(name, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(_ProcessInfo)])
        self._processes = (_ProcessInfo * 8)()
        self.issue = self.call("nvmlInit_v2")
        if self.issue is None:
            self.initialized = True
            self.handle = ctypes.c_void_p()
            self.issue = self.call("nvmlDeviceGetHandleByUUID", uuid.encode(), ctypes.byref(self.handle))

    def bind(self, name, args, result=ctypes.c_int):
        function = getattr(self.lib, name, None)
        if function is not None:
            function.argtypes = args
            function.restype = result

    def call(self, name, *args):
        function = getattr(self.lib, name, None)
        if function is None:
            return _Issue("unsupported", f"NVML has no {name}")
        code = function(*args)
        if code == 0:
            return None
        describe = getattr(self.lib, "nvmlErrorString", None)
        description = describe(code).decode(errors="replace") if describe else str(code)
        return _Issue("unsupported" if code == 3 else "error", f"{name}: {description}")

    def assert_owner(self, pid):
        if self.issue is not None:
            raise RuntimeError(self.issue.reason)
        expected = {pid} if pid is not None else set()
        for query in _PROCESS_QUERIES:
            count = ctypes.c_uint(len(self._processes))
            error = self.call(query, self.handle, ctypes.byref(count), self._processes)
            if error is not None:
                raise RuntimeError(f"Cannot verify V100 ownership: {error.reason}")
            found = {self._processes[i].pid for i in range(count.value)}
            if not found.issubset(expected) or (query == _PROCESS_QUERIES[0] and found != expected):
                raise RuntimeError(f"V100 ownership changed: {query} returned PIDs {sorted(found)}, expected {sorted(expected)}")

    def sample(self):
        if self.issue is not None:
            return dict.fromkeys(_GPU_FIELDS, self.issue)
        util = _Utilization()
        mem = _Memory()
        value = ctypes.c_uint()
        error = self.call("nvmlDeviceGetUtilizationRates", self.handle, ctypes.byref(util))
        utilization = {"utilization_pct": util.gpu, "memory_utilization_pct": util.memory}
        if error is not None:
            utilization = dict.fromkeys(utilization, error)
        error = self.call("nvmlDeviceGetMemoryInfo", self.handle, ctypes.byref(mem))
        utilization["vram_used_bytes"] = error if error is not None else mem.used
        error = self.call("nvmlDeviceGetPowerUsage", self.handle, ctypes.byref(value))
        utilization["power_w"] = error if error is not None else value.value / 1000
        for direction, counter in (("pcie_rx", 1), ("pcie_tx", 0)):
            error = self.call("nvmlDeviceGetPcieThroughput", self.handle, counter, ctypes.byref(value))
            utilization[direction] = error if error is not None else value.value * 1024
        return utilization

    def close(self):
        if self.initialized:
            self.initialized = False
            return self.call("nvmlShutdown")
        return None


def _nvme_path(mount=ROOT, sys_dev=Path("/sys/dev/block")) -> Path | _Issue:
    try:
        st_dev = mount.stat().st_dev
        device = (sys_dev / f"{os.major(st_dev)}:{os.minor(st_dev)}").resolve(strict=True)
        if (device / "partition").exists():
            device = device.parent
    except OSError as exc:
        return _Issue("error", f"Cannot resolve backing block device for {mount}: {exc}")
    if not re.fullmatch(r"nvme[0-9]+n[0-9]+", device.name):
        return _Issue("unsupported", f"{mount} has no direct NVMe backing namespace: {device.name}")
    return device


def _disk_counters(device):
    if isinstance(device, _Issue):
        return device
    try:
        fields = device.joinpath("stat").read_text().split()
        reads, read_sectors, writes, write_sectors = (int(fields[i]) for i in (0, 2, 4, 6))
        if min(reads, read_sectors, writes, write_sectors) < 0:
            raise ValueError("negative block counter")
        return dict(zip(_DISK_FIELDS, (read_sectors * 512, write_sectors * 512, reads, writes)))
    except (OSError, IndexError, ValueError) as exc:
        return _Issue("error", f"Cannot read {device}/stat: {exc}")


def _proc_values(path, keys, *, kib=False):
    try:
        values = {}
        for line in path.read_text().splitlines():
            key, _, raw = line.partition(":")
            if key in keys:
                if kib:
                    count, unit = raw.split()
                    if unit != "kB":
                        raise ValueError(f"unexpected unit for {key}: {unit}")
                    values[key] = int(count) * 1024
                else:
                    values[key] = int(raw)
        return values
    except (OSError, ValueError) as exc:
        return _Issue("error", f"Cannot read {path}: {exc}")


def _missing(path, key):
    return _Issue("unsupported", f"{path} does not expose {key}")


def _memory_samples(status_path):
    path = Path("/proc/meminfo")
    host_keys = ("MemTotal", "MemAvailable")
    host = _proc_values(path, host_keys, kib=True)
    if not isinstance(host, _Issue):
        missing = next((key for key in host_keys if key not in host), None)
        host = _missing(path, missing) if missing else host["MemTotal"] - host["MemAvailable"]
    status = _proc_values(status_path, _PROCESS_MEMORY, kib=True)
    samples = {"host_used_bytes": host}
    for source, metric in _PROCESS_MEMORY.items():
        samples[metric] = (
            status if isinstance(status, _Issue) else status[source] if source in status else _missing(status_path, source)
        )
    return samples


def _status(issues, valid, empty_reason):
    if not issues:
        return ("ok", None) if valid else ("unavailable", empty_reason)
    kinds = {issue.status for issue in issues}
    state = "partial" if valid else ("error" if "error" in kinds else "unsupported")
    return state, "; ".join(sorted({issue.reason for issue in issues}))


class _Series:
    __slots__ = ("count", "total", "peak", "issues", "failed", "previous", "covered", "integral")

    def __init__(self):
        self.count = 0
        self.total = 0
        self.peak = None
        self.issues = set()
        self.failed = 0
        self.previous = None
        self.covered = 0.0
        self.integral = 0.0

    def add(self, value, at, integrate):
        if isinstance(value, _Issue):
            self.issues.add(value)
            self.failed += 1
            self.previous = None
            return
        self.count += 1
        if not integrate:
            self.total += value
        if self.peak is None or value > self.peak:
            self.peak = value
        if integrate:
            if self.previous is not None:
                before, rate = self.previous
                elapsed = at - before
                self.covered += elapsed
                self.integral += (value + rate) * elapsed / 2
            self.previous = (at, value)

    def report(self, empty_reason, direction=None, tokens=None):
        state, reason = _status(self.issues, self.count, empty_reason)
        result = {"status": state, "reason": reason, "samples": self.count, "failed_samples": self.failed}
        if direction is None:
            return {**result, "mean": self.total / self.count if self.count else None, "peak": self.peak}
        return {
            **result,
            "direction": direction,
            "mean_bytes_per_second": self.integral / self.covered if self.covered else None,
            "peak_bytes_per_second": self.peak,
            "estimated_bytes_observed_intervals": self.integral if self.covered else None,
            "estimated_bytes_per_generated_token_observed_intervals": (
                self.integral / tokens if self.covered and tokens else None
            ),
            "covered_s": self.covered if self.covered else None,
            "integral_unavailable_reason": (
                None if self.covered else reason or "Need two consecutive valid in-window PCIe samples"
            ),
        }


class _Deltas:
    def __init__(self, fields, source):
        self.sums = dict.fromkeys(fields, 0)
        self.issues = {key: set() for key in fields}
        self.source = source
        self.spans = 0

    def add(self, start, end):
        self.spans += 1
        for key, issues in self.issues.items():
            left = start if isinstance(start, _Issue) else start.get(key)
            right = end if isinstance(end, _Issue) else end.get(key)
            if isinstance(left, _Issue) or isinstance(right, _Issue):
                issues.update(value for value in (left, right) if isinstance(value, _Issue))
            elif left is None or right is None:
                issues.add(_missing(self.source, key))
            elif right < left:
                issues.add(_Issue("error", f"{self.source} counter {key} decreased"))
            else:
                self.sums[key] += right - left

    def report(self, tokens, empty_reason):
        values = {key: value if self.spans and not self.issues[key] else None for key, value in self.sums.items()}
        issues = set().union(*self.issues.values())
        state, reason = _status(issues, any(value is not None for value in values.values()), empty_reason)
        return {
            "status": state,
            "reason": reason,
            **values,
            **{f"{key}_per_generated_token": value / tokens if value is not None and tokens else None
               for key, value in values.items()},
        }


@dataclass(frozen=True, slots=True)
class _Boundary:
    at: float
    disk: dict[str, int] | _Issue
    process_io: dict[str, int] | _Issue


class _Span:
    def __init__(self, device, io_path):
        self.device = device
        self.disk = _Deltas(_DISK_FIELDS, device / "stat" if isinstance(device, Path) else ROOT)
        self.process_io = _Deltas(_PROCESS_IO_FIELDS, io_path)
        self.series = {name: _Series() for name in (*_GPU_FIELDS, *_MEMORY_FIELDS)}
        self.start = None
        self.duration = 0.0
        self.tokens = 0

    def enter(self, boundary):
        self.start = boundary

    def add(self, at, values):
        if self.start is None or at < self.start.at:
            return
        for name, value in values.items():
            self.series[name].add(value, at, name in _PCIE)

    def leave(self, end, tokens):
        self.duration += end.at - self.start.at
        self.tokens = self.tokens + tokens if self.tokens is not None and tokens is not None else None
        self.disk.add(self.start.disk, end.disk)
        self.process_io.add(self.start.process_io, end.process_io)
        self.start = None
        for name in _PCIE:
            self.series[name].previous = None

    def report(self, absent_reason):
        exists = self.disk.spans > 0
        empty = "No samples in the measurement window" if exists else absent_reason
        tokens = self.tokens if exists else None
        return {
            "duration_s": self.duration if exists else None,
            "spans": self.disk.spans,
            "generated_tokens": tokens,
            "per_generated_token_unavailable_reason": (
                None if tokens else absent_reason if not exists else
                "Generated token count unavailable" if tokens is None else "No generated tokens"
            ),
            "gpu": {name: self.series[name].report(empty, _PCIE.get(name), tokens) for name in _GPU_FIELDS},
            "memory": {name: self.series[name].report(empty) for name in _MEMORY_FIELDS},
            "nvme": {
                "device": f"/dev/{self.device.name}" if isinstance(self.device, Path) else None,
                **self.disk.report(tokens, empty),
            },
            "process_io": self.process_io.report(tokens, empty),
        }


class Telemetry:
    def __init__(self, pid: int, *, interval_s: float = 0.1):
        if pid <= 0 or not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("Expected a positive PID and positive finite sample interval")
        self.pid = pid
        self.interval_s = interval_s
        proc = Path(f"/proc/{pid}")
        self._io_path = proc / "io"
        self._status_path = proc / "status"
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._sample_error = None
        self._request = None
        self._decode = None
        self._tokens = 0
        self._unmarked_requests = 0

    def _boundary(self):
        return _Boundary(
            time.perf_counter(), _disk_counters(self._device), _proc_values(self._io_path, _PROCESS_IO_FIELDS),
        )

    def _span(self):
        return _Span(self._device, self._io_path)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Telemetry can only be started once")
        self._gpu = _check_gpu(self.pid)
        self._device = _nvme_path()
        self._nvml = _NVML(self._gpu.uuid)
        self._run = self._span()
        self._run_decode = self._span()
        self._run.enter(self._boundary())
        self._thread = threading.Thread(target=self._sample, name="voltamax-telemetry", daemon=True)
        self._thread.start()

    def _sample(self):
        try:
            while not self._stop.is_set():
                at = time.perf_counter()
                self._nvml.assert_owner(self.pid)
                values = self._nvml.sample()
                values.update(_memory_samples(self._status_path))
                with self._lock:
                    if self._stop.is_set():
                        break
                    self._run.add(at, values)
                    if self._request is not None:
                        self._request.add(at, values)
                    if self._decode is not None:
                        self._decode.add(at, values)
                        self._run_decode.add(at, values)
                self._stop.wait(max(0.0, self.interval_s - (time.perf_counter() - at)))
        except Exception as exc:
            self._sample_error = exc

    def _active(self):
        if self._thread is None or self._stop.is_set():
            raise RuntimeError("Telemetry is not running")

    def begin_request(self) -> None:
        self._active()
        if self._sample_error is not None:
            raise RuntimeError(f"Telemetry sampling failed: {self._sample_error}") from self._sample_error
        with self._lock:
            if self._request is not None:
                raise RuntimeError("A telemetry request is already open")
            self._request = self._span()
            self._request.enter(self._boundary())

    def mark_decode(self) -> None:
        with self._lock:
            if self._request is None:
                raise RuntimeError("No telemetry request is open")
            if self._decode is None:
                boundary = self._boundary()
                self._decode = self._span()
                self._decode.enter(boundary)
                self._run_decode.enter(boundary)

    def end_request(self, generated_tokens: int | None) -> dict:
        if generated_tokens is not None and (type(generated_tokens) is not int or generated_tokens < 0):
            raise ValueError("Generated token count must be a nonnegative integer or None")
        with self._lock:
            if self._request is None:
                raise RuntimeError("No telemetry request is open")
            boundary = self._boundary()
            request, decode = self._request, self._decode
            request.leave(boundary, generated_tokens)
            self._request = self._decode = None
            if decode is None:
                self._unmarked_requests += 1
                decode = self._span()
            else:
                decode.leave(boundary, generated_tokens)
                self._run_decode.leave(boundary, generated_tokens)
            self._tokens = (
                self._tokens + generated_tokens if self._tokens is not None and generated_tokens is not None else None
            )
        if self._sample_error is not None:
            raise RuntimeError(f"Telemetry sampling failed: {self._sample_error}") from self._sample_error
        return {**request.report(None), "decode": decode.report("Decode was not marked")}

    def finish(self) -> dict:
        self._active()
        with self._lock:
            if self._request is not None:
                raise RuntimeError("Close the active telemetry request before finishing")
            boundary = self._boundary()
            self._run.add(boundary.at, _memory_samples(self._status_path))
            self._run.leave(boundary, self._tokens)
            self._stop.set()
        self._thread.join()
        try:
            if self._sample_error is not None:
                raise RuntimeError(f"Telemetry sampling failed: {self._sample_error}") from self._sample_error
            if _check_gpu(self.pid) != self._gpu:
                raise RuntimeError("V100 target changed while collecting telemetry")
        finally:
            shutdown_issue = self._nvml.close()
        return {
            **self._run.report(None),
            "decode": {
                **self._run_decode.report("Decode was not marked in any request"),
                "requests_without_decode_marker": self._unmarked_requests,
            },
            "pid": self.pid,
            "gpu_device": {"name": self._gpu.name, "uuid": self._gpu.uuid, "pci_bus_id": self._gpu.pci_bus_id},
            "sample_interval_target_s": self.interval_s,
            "nvml_shutdown_error": shutdown_issue.reason if shutdown_issue else None,
            "methods": {
                "exclusivity": "nvidia-smi process checks at both boundaries; NVML process checks at every sample. Not a system-wide lock.",
                "pcie": (
                    "Device-wide NVML 20 ms rolling throughput samples (KB/s converted with 1024 bytes/KB). "
                    "Trapezoid estimates cover only adjacent valid in-window samples; unsampled bursts, gaps "
                    "and window edges are not reconstructed. Per-token estimates use the entire window token count."
                ),
                "gpu": "Device-wide NVML samples; means and peaks are over sampled values, not exact time totals.",
                "memory": (
                    "Host used is MemTotal minus MemAvailable; process RSS/virtual size peaks are sampled. "
                    "VmHWM/VmPeak values are process-lifetime high-water marks, not window-specific peaks."
                ),
                "nvme": "Whole checkout NVMe namespace block-stat deltas (512 B sectors); includes other device activity.",
                "process_io": (
                    "Linux /proc/PID/io deltas: rchar/wchar are logical bytes, syscr/syscw are calls, "
                    "read_bytes/write_bytes/cancelled_write_bytes are kernel accounting, not direct device totals "
                    "or complete attribution of mmap faults, readahead, and writeback."
                ),
                "decode": (
                    "From the caller's first streamed generation marker to request end. Run decode sums only "
                    "marked windows; their token counts include the first token; inter-request gaps are excluded."
                ),
            },
        }
