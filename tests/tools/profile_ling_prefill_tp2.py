#!/usr/bin/env python3
import argparse
import time
import torch
from torch.profiler import profile, ProfilerActivity
from exllamav3 import Config, Model, Cache, Generator, Tokenizer, Job, ArgmaxSampler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--seqlen", type=int, default=4096)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--no-prof", action="store_true")
    args = ap.parse_args()

    cfg = Config.from_directory(args.model_dir)
    model = Model.from_config(cfg)
    tokenizer = Tokenizer.from_config(cfg)
    cache = Cache(model, max_num_tokens=131072, max_batch_size=1)
    t0 = time.perf_counter()
    model.load(tensor_p=True, tp_backend="native", progressbar=False, max_batch_size=1, max_chunk_size=args.chunk_size)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s (chunk_size={args.chunk_size})", flush=True)

    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, max_batch_size=1, max_chunk_size=args.chunk_size)

    # Warmup 512 tokens
    ids_w = torch.randint(100, 10000, (1, 512), dtype=torch.long)
    gen.enqueue(Job(input_ids=ids_w, max_new_tokens=1, sampler=ArgmaxSampler(), stop_conditions=[], cache_salt="w"))
    while gen.num_remaining_jobs() > 0:
        gen.iterate()

    if args.no_prof:
        for sl in (4096, 16384):
            ids = torch.randint(100, 10000, (1, sl), dtype=torch.long)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen.enqueue(Job(input_ids=ids, max_new_tokens=1, sampler=ArgmaxSampler(), stop_conditions=[], cache_salt=f"m{sl}"))
            while gen.num_remaining_jobs() > 0:
                gen.iterate()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            print(f"=== Wall Prefill seqlen={sl}: {dt:.3f}s ({sl / dt:.1f} tok/s) ===", flush=True)
        return

    # Measured prefill (fresh prefix)
    ids = torch.randint(100, 10000, (1, args.seqlen), dtype=torch.long)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        gen.enqueue(Job(input_ids=ids, max_new_tokens=1, sampler=ArgmaxSampler(), stop_conditions=[], cache_salt="m"))
        while gen.num_remaining_jobs() > 0:
            gen.iterate()
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"\n=== Prefill seqlen={args.seqlen}: {dt:.3f}s ({args.seqlen / dt:.1f} tok/s) ===", flush=True)
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25), flush=True)
    print("\n=== Top by CPU time ===", flush=True)
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15), flush=True)


if __name__ == "__main__":
    main()
