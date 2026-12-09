"""Periodic per-process MPS memory samples, in bytes."""
from contextlib import contextmanager
import json
from threading import Event, Thread

import torch


@contextmanager
def sample_mps_memory(path, interval=0.01):
    stop = Event()
    stats = {"sample_interval_s": interval, "samples": 0, "max_tensor_bytes": 0, "max_driver_bytes": 0}

    def sample():
        stats["samples"] += 1
        stats["max_tensor_bytes"] = max(stats["max_tensor_bytes"], torch.mps.current_allocated_memory())
        stats["max_driver_bytes"] = max(stats["max_driver_bytes"], torch.mps.driver_allocated_memory())

    def poll():
        while not stop.wait(interval):
            sample()

    sample()
    worker = Thread(target=poll, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
        sample()
        with open(path, "w") as stream:
            json.dump(stats, stream, indent=2)
