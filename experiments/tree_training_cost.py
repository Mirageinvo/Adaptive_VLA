"""Measure update cost separately from validation and checkpoint writes."""
from datetime import datetime, timezone
from time import perf_counter

import torch

from smolvla_prepare import read, write


class TrainingCost:
    def __init__(self, output, device, precision):
        self.path = output / "train_cost.json"
        self.device = torch.device(device)
        self.prefix = read(self.path)["sessions"] if self.path.is_file() else []
        self.session = dict(start=datetime.now(timezone.utc).isoformat(), precision=str(precision),
                            gpu=torch.cuda.get_device_name(self.device),
                            gpu_uuid=str(torch.cuda.get_device_properties(self.device).uuid), phases={})
        self.phase = None

    def begin(self, phase, step):
        if phase != self.phase:
            self.phase = phase
            self.row = self.session["phases"].setdefault(phase, dict(first_step=step, updates=0, wall_seconds=0., samples=[]))
            torch.cuda.reset_peak_memory_stats(self.device)
        self.started = perf_counter()
        self.event = None
        if 20 <= self.row["updates"] < 52:
            self.event = torch.cuda.Event(enable_timing=True)
            self.event.record()

    def finish(self, step):
        if self.event is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            end.synchronize()
            self.row["samples"].append(dict(step=step, device_seconds=self.event.elapsed_time(end) / 1000.))
        self.row["updates"] += 1
        self.row["last_step"] = step
        self.row["wall_seconds"] += perf_counter() - self.started
        self.row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
        self.row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)

    def save(self):
        self.session["updated"] = datetime.now(timezone.utc).isoformat()
        for row in self.session["phases"].values():
            row["updates_per_wall_second"] = row["updates"] / row["wall_seconds"]
        write(self.path, dict(sessions=[*self.prefix, self.session]))
