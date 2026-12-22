"""Audit an explicitly allowed resident CUDA context during timing."""
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import time
from uuid import UUID


def cuda_driver_uuid(index):
    """Read the UUID by CUDA ordinal on PyTorch builds without device UUIDs."""
    driver = ctypes.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(driver, name)(*args)
        if status:
            raise RuntimeError(f"{name} failed with CUDA driver status {status}")

    call("cuInit", 0)
    device = ctypes.c_int()
    call("cuDeviceGet", ctypes.byref(device), index)
    raw_uuid = (ctypes.c_ubyte * 16)()
    call("cuDeviceGetUuid", ctypes.byref(raw_uuid), device)
    return str(UUID(bytes=bytes(raw_uuid)))


def idle_samples(output, index, pid):
    samples = []
    for line in output.splitlines():
        fields = line.split()
        if len(fields) < 6 or fields[1:3] != [str(index), str(pid)]:
            continue
        sm, memory = fields[4:6]
        for activity in (sm, memory):
            if activity not in ("-", "0"):
                raise ValueError(f"Foreign CUDA PID {pid} reported GPU activity: {line.strip()}")
        samples.append(line.strip())
    return samples


def pmon_frames(output):
    for line in output.splitlines():
        fields = line.split()
        if len(fields) < 6 or not fields[1].isdigit():
            continue
        try:
            stamp = time.strptime(fields[0], "%H:%M:%S")
        except ValueError:
            continue
        yield stamp.tm_hour * 3600 + stamp.tm_min * 60 + stamp.tm_sec, fields, line


class IdleContextAudit:
    def __init__(self, output, index, pid):
        self.output = output
        self.index, self.pid = index, pid
        # A queue may share one profiler across consecutive series. Audit only this series.
        self.offset = os.fstat(output.fileno()).st_size
        self.timing_pid = None
        self.resident_stamp = None
        self.resident_seen_at = None

    def check_processes(self, rows, expected):
        check_process_list(rows, expected, self.pid)
        if expected == 1:
            timing_pid = next(int(row.split(",", 1)[0]) for row in rows if int(row.split(",", 1)[0]) != self.pid)
            if self.timing_pid is not None and timing_pid != self.timing_pid:
                raise ValueError(f"The timing PID changed from {self.timing_pid} to {timing_pid}")
            self.timing_pid = timing_pid
        self.check()

    def check(self, *, awaiting_samples=False):
        fd = self.output.fileno()
        stats = os.fstat(fd)
        if stats.st_size < self.offset:
            raise RuntimeError(f"The host GPU profiler log was truncated: {self.output.name}")
        output = os.pread(fd, stats.st_size - self.offset, self.offset).rpartition(b"\n")[0].decode(errors="replace")
        resident_stamp = latest_stamp = None
        allowed = (self.pid, self.timing_pid)
        for stamp, fields, line in pmon_frames(output):
            latest_stamp = stamp
            if int(fields[1]) != self.index or not fields[2].isdigit():
                continue
            pid = int(fields[2])
            if pid not in allowed:
                raise ValueError(f"Unexpected GPU PID {pid} in host profiler: {line}")
            if pid == self.pid:
                if resident_stamp is not None and (stamp - resident_stamp) % 86400 > 4:
                    raise RuntimeError(f"Gap in profiler coverage for CUDA PID {self.pid}: {line}")
                resident_stamp = stamp
        if resident_stamp is None and awaiting_samples:
            return []
        now = time.monotonic()
        if resident_stamp != self.resident_stamp:
            self.resident_stamp = resident_stamp
            self.resident_seen_at = now
        if (resident_stamp is None or
                now - self.resident_seen_at > 4 or
                max(0., time.time() - stats.st_mtime) + (latest_stamp - resident_stamp) % 86400 > 4):
            raise RuntimeError(f"No fresh host GPU sample for CUDA PID {self.pid}: {self.output.name}")
        return idle_samples(output, self.index, self.pid)

    def report(self):
        # Wait for a sample of the resident PID after the last measured invocation.
        last_stamp = self.check()[-1].split()[0]
        deadline = time.monotonic() + 4
        while True:
            samples = self.check()
            if samples[-1].split()[0] != last_stamp:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"The host GPU profiler produced no final sample for CUDA PID {self.pid}")
            time.sleep(.2)
        metrics = [line.split()[4:6] for line in samples]
        utilization = {name: dict(explicit_zero=sum(row[i] == "0" for row in metrics),
                                  unreported=sum(row[i] == "-" for row in metrics))
                       for i, name in enumerate(("sm", "memory_controller"))}
        return dict(pid=self.pid, timing_pid=self.timing_pid, gpu_index=self.index, profiler="nvidia-smi pmon -s u, 1s",
                    condition="one timing process with no positive utilization reported for the resident context",
                    host_log=str(Path(self.output.name).resolve()), samples=samples, utilization=utilization)


@contextmanager
def monitor_idle_context(index, pid, profiler_log):
    if pid is None:
        yield None
        return
    with profiler_log.open("rb") as output:
        audit = IdleContextAudit(output, index, pid)
        deadline = time.monotonic() + 10
        while len({row.split()[0] for row in audit.check(awaiting_samples=True)}) < 3:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"CUDA PID {pid} was not seen in three profiler samples")
            time.sleep(.25)
        yield audit


def check_process_list(active, expected, idle_pid=None):
    other = [row for row in active if row.split(",", 1)[0].strip() != str(idle_pid)]
    if len(other) != expected:
        raise ValueError(f"Unexpected GPU compute contexts: {active}")
