import contextlib
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from model import Attention, FeedForward, RMSNorm


class Timer:
    def __init__(self, device):
        self.cuda = device.type == "cuda"
        self.tracing = False
        self.intervals = defaultdict(list)

    def stamp(self):
        if not self.cuda:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def sync(self):
        start = time.perf_counter()
        if self.cuda:
            torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1000

    @contextlib.contextmanager
    def scope(self, name):
        context = torch.profiler.record_function("prox." + name) if self.tracing else contextlib.nullcontext()
        with context:
            start = self.stamp()
            yield
            self.intervals[name].append((start, self.stamp()))

    def timings(self):
        return {
            name: [a.elapsed_time(b) if self.cuda else (b - a) * 1000 for a, b in pairs]
            for name, pairs in self.intervals.items()
        }


def profile_step(path, device, model, step, validate, save):
    """Separate diagnostic run. CPU scopes measure dispatch and waiting, events measure device time."""
    path = Path(path)
    timer = Timer(device)
    timer.tracing = True
    activities = [torch.profiler.ProfilerActivity.CPU]
    if timer.cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    hooks, active = [], {}

    def begin(module, inputs):
        name = "projection" if module is model.lm_head else type(module).__name__
        active[module] = timer.scope(name)
        active[module].__enter__()

    def end(module, inputs, outputs):
        active.pop(module).__exit__(None, None, None)

    for module in model.modules():
        if isinstance(module, (Attention, FeedForward, RMSNorm)) or module is model.lm_head:
            hooks.append(module.register_forward_pre_hook(begin))
            hooks.append(module.register_forward_hook(end))
    try:
        model.profile_timer = timer
        with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
            with timer.scope("step"):
                step(timer)
            with torch.profiler.record_function("prox.sync"):
                sync_ms = timer.sync()
    finally:
        model.profile_timer = None
        for hook in hooks:
            hook.remove()
    prof.export_chrome_trace(str(path.with_suffix(".trace.json")))
    rows = [
        {"name": e.key, "calls": e.count, "cpu_ms": e.cpu_time_total / 1000,
         "self_cpu_ms": e.self_cpu_time_total / 1000, "device_ms": e.device_time_total / 1000,
         "self_device_ms": e.self_device_time_total / 1000}
        for e in prof.key_averages()
    ]
    timings = timer.timings()
    result = {
        "operators": rows, "sync_wait_ms": sync_ms,
        "scopes_ms": {name: sum(values) for name, values in timings.items()},
        "memory": dict(torch.cuda.memory_stats(device)) if timer.cuda else {},
    }
    for name, action in (("validation", validate), ("checkpoint", save)):
        start = time.perf_counter()
        action()
        timer.sync()
        result[name + "_wall_ms"] = (time.perf_counter() - start) * 1000
    path.write_text(json.dumps(result, indent=2))
    return result
