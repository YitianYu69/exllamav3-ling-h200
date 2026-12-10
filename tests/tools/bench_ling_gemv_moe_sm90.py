#!/usr/bin/env python3
"""
Microbenchmark for ExLlamaV3 SM90 (H200) GEMV and MoE cooperative kernels
on Ling 3.2 Flash EXL3 TP2 shapes.

Runs each env-var configuration in an isolated subprocess so static C++
env-var caches never leak across configurations.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from exllamav3.ext import exllamav3_ext as ext


H200_BW_GBS = 4800.0  # H200 HBM3e peak bandwidth (4.8 TB/s)


def _time_fn(fn, warmup=40, iters=200, rounds=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) * 1000.0 / iters)  # us
    samples.sort()
    return samples[len(samples) // 2]


def _make_exl3_weights(k: int, n: int, K: int, device: torch.device):
    tr = torch.randint(-32768, 32768, (k // 16, n // 16, 16 * K), dtype=torch.int16, device=device)
    suh = torch.ones((k,), dtype=torch.half, device=device)
    svh = torch.ones((n,), dtype=torch.half, device=device)
    return tr, suh, svh


def _ptr_table(tensors, device):
    return torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64, device=device)


def run_gemv_worker(args):
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    shapes = [
        (4096, 4096),
        (4096, 2048),
        (2048, 4096),
        (4096, 12288),
        (12288, 4096),
    ]
    Ks = [3, 4, 5, 6]
    Ms = [1, 2]

    results = []
    for (k, n) in shapes:
        for K in Ks:
            tr, suh, svh = _make_exl3_weights(k, n, K, device)
            weight_bytes = (k * n * K) / 8.0 + 2.0 * (k + n)
            for m in Ms:
                A = torch.randn((m, k), dtype=torch.half, device=device) * 0.1
                A_had = torch.empty_like(A)
                C = torch.empty((m, n), dtype=torch.half, device=device)

                def fn():
                    ext.exl3_gemm(A, tr, C, suh, A_had, svh, 0, False, True, 0)

                us = _time_fn(fn, warmup=30, iters=150, rounds=3)
                bw_gbs = (weight_bytes / (us * 1e-6)) / 1e9
                results.append({
                    "k": k, "n": n, "K": K, "m": m,
                    "us": round(us, 3),
                    "bw_gbs": round(bw_gbs, 1),
                    "bw_pct": round(100.0 * bw_gbs / H200_BW_GBS, 2),
                })
    print("JSON_RESULT:" + json.dumps(results))


def run_moe_worker(args):
    device = torch.device("cuda:0")
    torch.manual_seed(0)

    # Routed MoE TP2: E=512 (256 local if expert-parallel, or 512 with I=768 TP2), topk=16, H=4096, I=768
    # Shared expert TP2: E=1, topk=1, H=4096, I=6144 (12288 / 2)
    configs = [
        {"name": "routed_K3", "E": 512, "topk": 16, "H": 4096, "I": 768, "Kg": 3, "Ku": 3, "Kd": 3},
        {"name": "routed_K4", "E": 512, "topk": 16, "H": 4096, "I": 768, "Kg": 4, "Ku": 4, "Kd": 4},
        {"name": "shared_K4", "E": 1, "topk": 1, "H": 4096, "I": 6144, "Kg": 4, "Ku": 4, "Kd": 4},
        {"name": "shared_K6", "E": 1, "topk": 1, "H": 4096, "I": 6144, "Kg": 6, "Ku": 6, "Kd": 6},
    ]

    results = []
    for cfg in configs:
        E, topk, H, I = cfg["E"], cfg["topk"], cfg["H"], cfg["I"]
        Kg, Ku, Kd = cfg["Kg"], cfg["Ku"], cfg["Kd"]

        # Allocate unique experts; for E=512, allocating 512 * 3 * (4096*768*K/8) ~ 2.4 GB, fits easily in 140 GB H200
        g_tr, g_suh, g_svh = [], [], []
        u_tr, u_suh, u_svh = [], [], []
        d_tr, d_suh, d_svh = [], [], []
        for _ in range(E):
            t, s1, s2 = _make_exl3_weights(H, I, Kg, device)
            g_tr.append(t); g_suh.append(s1); g_svh.append(s2)
            t, s1, s2 = _make_exl3_weights(H, I, Ku, device)
            u_tr.append(t); u_suh.append(s1); u_svh.append(s2)
            t, s1, s2 = _make_exl3_weights(I, H, Kd, device)
            d_tr.append(t); d_suh.append(s1); d_svh.append(s2)

        gtabs = (_ptr_table(g_tr, device), _ptr_table(g_suh, device), _ptr_table(g_svh, device))
        utabs = (_ptr_table(u_tr, device), _ptr_table(u_suh, device), _ptr_table(u_svh, device))
        dtabs = (_ptr_table(d_tr, device), _ptr_table(d_suh, device), _ptr_table(d_svh, device))

        for bsz in (1, 2):
            x = torch.randn((bsz, H), dtype=torch.half, device=device) * 0.05
            sel = torch.stack([torch.randperm(E)[:topk] for _ in range(bsz)]).to(device)
            rw = torch.full((bsz, topk), 1.0 / topk, dtype=torch.half, device=device)

            slots = bsz * topk
            smax = min(4 * slots, 256)
            gu_g = torch.empty((smax, 1, I), dtype=torch.half, device=device)
            gu_u = torch.empty((smax, 1, I), dtype=torch.half, device=device)
            act_out = torch.empty((smax, 1, I), dtype=torch.half, device=device)
            d_out = torch.empty((smax, 1, H), dtype=torch.float, device=device)
            out = torch.empty((max(8, bsz), H), dtype=torch.float, device=device)
            ctr = torch.zeros((smax * (I // 128) + max(8, bsz) * (H // 128) + 2 * smax + 3,), dtype=torch.int, device=device)
            had_g = torch.empty((slots, H), dtype=torch.half, device=device)
            had_u = torch.empty_like(had_g)

            def fn():
                ext.exl3_moe_coop(
                    x, sel, rw, -1, -1, H,
                    *gtabs, *utabs, *dtabs,
                    None, None, None,
                    Kg, Ku, Kd, False, True,
                    0, 0.0, 0.0, True,
                    had_g, had_u, gu_g, gu_u, act_out, d_out, ctr, out[:bsz],
                    None, None,
                )

            us = _time_fn(fn, warmup=30, iters=150, rounds=3)
            # Active weight bytes touched (approximate, assuming distinct experts per token)
            active_experts = min(E, slots)
            weight_bytes = active_experts * (H * I * (Kg + Ku) / 8.0 + I * H * Kd / 8.0)
            bw_gbs = (weight_bytes / (us * 1e-6)) / 1e9
            results.append({
                "name": cfg["name"], "bsz": bsz, "E": E, "topk": topk, "H": H, "I": I,
                "K": Kg, "us": round(us, 3),
                "bw_gbs": round(bw_gbs, 1),
                "bw_pct": round(100.0 * bw_gbs / H200_BW_GBS, 2),
            })

        # Free large expert tensors before next config
        del g_tr, g_suh, g_svh, u_tr, u_suh, u_svh, d_tr, d_suh, d_svh
        torch.cuda.empty_cache()

    print("JSON_RESULT:" + json.dumps(results))


def _spawn(mode: str, extra_env: dict):
    env = os.environ.copy()
    env.update(extra_env)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", mode]
    out = subprocess.check_output(cmd, env=env, text=True)
    for line in out.splitlines():
        if line.startswith("JSON_RESULT:"):
            return json.loads(line[len("JSON_RESULT:"):])
    raise RuntimeError(f"Missing JSON_RESULT in output:\n{out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["gemv", "moe"], default=None)
    parser.add_argument("--suite", choices=["all", "gemv", "moe"], default="all")
    args = parser.parse_args()

    if args.worker == "gemv":
        run_gemv_worker(args)
        return
    if args.worker == "moe":
        run_moe_worker(args)
        return

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, SMs: {props.multi_processor_count}, VRAM: {props.total_memory / 2**30:.1f} GiB")

    if args.suite in ("all", "gemv"):
        print("\n=== GEMV Sweep (EXL3_INT8_GEMV) ===")
        gemv_envs = [
            ("int8=0 (fp16)", {"EXL3_INT8_GEMV": "0"}),
            ("int8=1 (resid)", {"EXL3_INT8_GEMV": "1"}),
            ("int8=2 (plain)", {"EXL3_INT8_GEMV": "2"}),
            ("int8=2 maxK=8", {"EXL3_INT8_GEMV": "2", "EXL3_INT8_GEMV_MAX_K": "8"}),
        ]
        all_gemv = {}
        for label, env in gemv_envs:
            all_gemv[label] = _spawn("gemv", env)

        # Print comparison table for M=1 and M=2
        ref = all_gemv["int8=2 (plain)"]
        for idx, row in enumerate(ref):
            k, n, K, m = row["k"], row["n"], row["K"], row["m"]
            parts = []
            for label, _ in gemv_envs:
                r = all_gemv[label][idx]
                parts.append(f"{label}: {r['us']:6.2f}us ({r['bw_gbs']:6.1f} GB/s)")
            print(f"({k:5d}x{n:5d}) K={K} M={m} | " + " | ".join(parts))

    if args.suite in ("all", "moe"):
        print("\n=== MoE Coop Sweep (EXL3_MOE_COOP_WIDE / KSPLIT) ===")
        moe_envs = [
            ("default", {}),
            ("wide=0", {"EXL3_MOE_COOP_WIDE": "0"}),
            ("wide=1", {"EXL3_MOE_COOP_WIDE": "1"}),
            ("ksplit=1", {"EXL3_MOE_COOP_KSPLIT": "1"}),
            ("ksplit=2", {"EXL3_MOE_COOP_KSPLIT": "2"}),
            ("ksplit=4", {"EXL3_MOE_COOP_KSPLIT": "4"}),
            ("ksplit=8", {"EXL3_MOE_COOP_KSPLIT": "8"}),
            ("wide=1 ks=4", {"EXL3_MOE_COOP_WIDE": "1", "EXL3_MOE_COOP_KSPLIT": "4"}),
        ]
        all_moe = {}
        for label, env in moe_envs:
            all_moe[label] = _spawn("moe", env)

        ref = all_moe["default"]
        for idx, row in enumerate(ref):
            print(f"\n[{row['name']} bsz={row['bsz']} E={row['E']} topk={row['topk']} H={row['H']} I={row['I']} K={row['K']}]")
            for label, _ in moe_envs:
                r = all_moe[label][idx]
                print(f"  {label:12s}: {r['us']:7.2f} us  ({r['bw_gbs']:6.1f} GB/s, {r['bw_pct']:5.2f}% H200)")


if __name__ == "__main__":
    main()
