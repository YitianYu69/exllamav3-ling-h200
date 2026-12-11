import multiprocessing as mp
import os
import threading
import time
import uuid
import torch

from exllamav3.model.model_tp_backend import TPBackendNative


def worker(rank, ipc_flag, uid, ready_q, done_q):
    os.environ["EXL3_TP_NVLINK_IPC"] = ipc_flag
    torch.cuda.set_device(rank)
    b = TPBackendNative(
        device=rank,
        active_devices=[1, 0],
        output_device=0,
        init_method="native",
        master=False,
        uuid=uid,
    )
    ready_q.put(rank)
    try:
        x = torch.full((2048, 4096), float(rank + 1), dtype=torch.half, device=f"cuda:{rank}")
        b.all_reduce(x, True)
        torch.cuda.synchronize(rank)
        assert torch.all(x == 3.0).item(), f"all_reduce mismatch {x[0,0].item()}"
        if ipc_flag == "1":
            assert b.direct_max_wire == 32 * 1024 * 1024, f"got {b.direct_max_wire}"
            res = torch.ones((2048, 4096), dtype=torch.half, device=f"cuda:{rank}")
            class N:
                rms_norm_eps = 1e-6
                constant_bias = 0.0
                constant_scale = 1.0
                weight = torch.ones(4096, dtype=torch.half, device=f"cuda:{rank}")
            yn = b.all_reduce_resid_rmsnorm(x, res, N(), True, torch.half)
            torch.cuda.synchronize(rank)
            assert torch.all(res == 7.0).item(), f"worker res min={res.min().item()} max={res.max().item()}"
            assert torch.allclose(yn, torch.ones_like(yn), atol=1e-2), f"yn mismatch {yn[0,0].item()}"
        for _ in range(50):
            y = torch.full((2048, 4096), 1.0, dtype=torch.half, device=f"cuda:{rank}")
            b.all_reduce(y, True)
        torch.cuda.synchronize(rank)
        done_q.put(("ok", rank))
    finally:
        b.close()


def run_mode(ipc_flag):
    os.environ["EXL3_TP_NVLINK_IPC"] = ipc_flag
    ctx = mp.get_context("spawn")
    uid = f"ar_mb_{uuid.uuid4().hex[:12]}"
    ready_q, done_q = ctx.Queue(), ctx.Queue()
    torch.cuda.set_device(0)
    b = TPBackendNative(
        device=0,
        active_devices=[1, 0],
        output_device=0,
        init_method="native",
        master=True,
        uuid=uid,
    )
    p = ctx.Process(target=worker, args=(1, ipc_flag, uid, ready_q, done_q))
    p.start()
    try:
        assert ready_q.get(timeout=30) == 1
        print("worker ready, running parity...", flush=True)
        x = torch.full((2048, 4096), 1.0, dtype=torch.half, device="cuda:0")
        b.all_reduce(x, True)
        torch.cuda.synchronize(0)
        assert torch.all(x == 3.0).item(), f"master all_reduce mismatch {x[0,0].item()}"
        if ipc_flag == "1":
            res = torch.ones((2048, 4096), dtype=torch.half, device="cuda:0")
            class N:
                rms_norm_eps = 1e-6
                constant_bias = 0.0
                constant_scale = 1.0
                weight = torch.ones(4096, dtype=torch.half, device="cuda:0")
            yn = b.all_reduce_resid_rmsnorm(x, res, N(), True, torch.half)
            torch.cuda.synchronize(0)
            assert torch.all(res == 7.0).item(), f"master res min={res.min().item()} max={res.max().item()}"
            assert torch.allclose(yn, torch.ones_like(yn), atol=1e-2)
        print("parity ok, benchmarking 50x (2048,4096)...", flush=True)
        t0 = time.perf_counter()
        for _ in range(50):
            y = torch.full((2048, 4096), 1.0, dtype=torch.half, device="cuda:0")
            b.all_reduce(y, True)
        torch.cuda.synchronize(0)
        dt = (time.perf_counter() - t0) * 1000.0
        st, _ = done_q.get(timeout=30)
        assert st == "ok"
        p.join(timeout=10)
        assert p.exitcode == 0
        return dt
    finally:
        b.close()


if __name__ == "__main__":
    t_nv = run_mode("1")
    print(f"50x (2048,4096) fp16 NVLink_IPC_MB all_reduce: {t_nv:.2f} ms ({t_nv/50:.3f} ms/call)")
