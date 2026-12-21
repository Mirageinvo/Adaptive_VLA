"""Audit an explicitly allowed idle CUDA context during LIBERO timing."""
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


class IdleContextAudit:
    def __init__(self, output, index, pid):
        self.output = output
        self.index, self.pid = index, pid

    def check(self):
        fd = self.output.fileno()
        stats = os.fstat(fd)
        output = os.pread(fd, stats.st_size, 0).decode(errors="replace")
        if time.time() - stats.st_mtime > 4:
            raise RuntimeError(f"The host GPU profiler stopped reporting: {self.output.name}")
        return idle_samples(output, self.index, self.pid)

    def report(self):
        # Include a profiler interval after the last measured invocation.
        fd = self.output.fileno()
        last_size = os.fstat(fd).st_size
        deadline = time.monotonic() + 4
        while os.fstat(fd).st_size <= last_size:
            if time.monotonic() >= deadline:
                raise RuntimeError("The host GPU profiler produced no final sample")
            time.sleep(.2)
        samples = self.check()
        metrics = [line.split()[4:6] for line in samples]
        utilization = {name: dict(explicit_zero=sum(row[i] == "0" for row in metrics),
                                  unreported=sum(row[i] == "-" for row in metrics))
                       for i, name in enumerate(("sm", "memory_controller"))}
        return dict(pid=self.pid, gpu_index=self.index, profiler="nvidia-smi pmon -s u, 1s",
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
        while len(audit.check()) < 3:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"CUDA PID {pid} was not seen in three profiler samples")
            time.sleep(.25)
        yield audit


def check_process_list(active, expected, idle_pid=None):
    other = [row for row in active if row.split(",", 1)[0].strip() != str(idle_pid)]
    if len(other) != expected:
        raise ValueError(f"Unexpected GPU compute contexts: {active}")
