"""Verify and benchmark NVLink IPC vs host-SHM collectives in TPBackendNative on 2x H200."""

import os
import time
import uuid
import multiprocessing as mp
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.model.model_tp_backend import TPBackendNative


def _worker(rank: int, ipc_flag: str, uid: str, ready_q: mp.Queue, done_q: mp.Queue):
    os.environ["EXL3_TP_NVLINK_IPC"] = ipc_flag
    torch.cuda.set_device(rank)
    backend = TPBackendNative(
        device = rank,
        active_devices = [1, 0],
        output_device = 0,
        init_method = "native",
        master = False,
        uuid = uid,
    )
    ready_q.put(rank)
    try:
        x = torch.full((1, 4096), float(rank + 1), dtype = torch.half, device = f"cuda:{rank}")
        # Warmup + parity check
        for _ in range(10):
            y = x.clone()
            backend.all_reduce(y)
            b = torch.empty((1, 16), dtype = torch.long, device = f"cuda:{rank}")
            backend.broadcast(b, 0)
        torch.cuda.synchronize(rank)
        y = x.clone()
        backend.all_reduce(y)
        b = torch.empty((1, 16), dtype = torch.long, device = f"cuda:{rank}")
        backend.broadcast(b, 0)
        torch.cuda.synchronize(rank)
        assert torch.all(y == 3.0).item(), f"Worker {rank} all_reduce mismatch: {y[0, 0].item()}"
        assert torch.all(b == 42).item(), f"Worker {rank} broadcast mismatch: {b[0, 0].item()}"

        # Timed loop (1000 iterations)
        for _ in range(1000):
            y = x.clone()
            backend.all_reduce(y)
            backend.broadcast(b, 0)
        torch.cuda.synchronize(rank)
        done_q.put(("ok", rank))
    finally:
        backend.close()


def run_mode(ipc_flag: str) -> float:
    os.environ["EXL3_TP_NVLINK_IPC"] = ipc_flag
    ctx = mp.get_context("spawn")
    uid = f"ipc_bench_{uuid.uuid4().hex[:12]}"
    ready_q = ctx.Queue()
    done_q = ctx.Queue()

    torch.cuda.set_device(0)
    backend = TPBackendNative(
        device = 0,
        active_devices = [1, 0],
        output_device = 0,
        init_method = "native",
        master = True,
        uuid = uid,
    )
    p = ctx.Process(target = _worker, args = (1, ipc_flag, uid, ready_q, done_q))
    p.start()
    try:
        assert ready_q.get(timeout = 30) == 1
        x = torch.full((1, 4096), 1.0, dtype = torch.half, device = "cuda:0")
        b = torch.full((1, 16), 42, dtype = torch.long, device = "cuda:0")
        for _ in range(10):
            y = x.clone()
            backend.all_reduce(y)
            backend.broadcast(b, 0)
        torch.cuda.synchronize(0)

        y = x.clone()
        backend.all_reduce(y)
        backend.broadcast(b, 0)
        torch.cuda.synchronize(0)
        assert torch.all(y == 3.0).item(), f"Master all_reduce mismatch: {y[0, 0].item()}"

        t0 = time.perf_counter()
        for _ in range(1000):
            y = x.clone()
            backend.all_reduce(y)
            backend.broadcast(b, 0)
        torch.cuda.synchronize(0)
        dt = time.perf_counter() - t0
        status, r = done_q.get(timeout = 60)
        assert status == "ok" and r == 1
        p.join(timeout = 10)
        return dt
    finally:
        if p.is_alive():
            p.kill()
        backend.close()


if __name__ == "__main__":
    assert torch.cuda.device_count() >= 2
    assert hasattr(ext, "cuda_ipc_get_handle")
    t_shm = run_mode("0")
    t_ipc = run_mode("1")
    print(f"Host SHM (1000x AR+Bcast_LL): {t_shm * 1000:.2f} ms ({t_shm * 1000:.3f} us/pair)")
    print(f"NVLink IPC (1000x AR+Bcast_LL): {t_ipc * 1000:.2f} ms ({t_ipc * 1000:.3f} us/pair)")
    print(f"Speedup: {t_shm / t_ipc:.2f}x")
