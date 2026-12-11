#!/usr/bin/env python3
"""
Sweep MTP draft depth, dynamic draft confidence, and sparse head size on Ling 3.2 Flash TP2
in a single model load.
"""
import argparse
import json
import statistics
import time
import torch

from exllamav3 import Config, Model, Cache, Generator, Tokenizer, Job, ArgmaxSampler


def bench_cfg(model, cache, draft, draft_cache, tokenizer, num_draft_tokens, sparse_head, dynamic_draft, draft_confidence, repeats=3):
    gen = Generator(
        model=model,
        cache=cache,
        draft_model=draft,
        draft_cache=draft_cache,
        tokenizer=tokenizer,
        max_batch_size=1,
        max_chunk_size=4096,
        num_draft_tokens=num_draft_tokens,
        sparse_draft_head=sparse_head,
        dynamic_draft=dynamic_draft,
        draft_confidence=draft_confidence,
    )
    prompt = tokenizer.encode(
        "<role>SYSTEM</role>detailed thinking off<|role_end|>"
        "<role>HUMAN</role>Write a detailed technical explanation of how tensor parallelism, "
        "CUDA graphs, and speculative decoding interact in modern LLM inference engines.<|role_end|>"
        "<role>ASSISTANT</role>\n<think></think>",
        add_bos=False,
        encode_special_tokens=True,
    )
    # Warmup graph capture for all widths up to num_draft_tokens + 1
    w_job = Job(input_ids=prompt, max_new_tokens=32, sampler=ArgmaxSampler(), stop_conditions=[], cache_salt="warm")
    gen.enqueue(w_job)
    while gen.num_remaining_jobs() > 0:
        gen.iterate()

    runs = []
    for r in range(repeats):
        job = Job(input_ids=prompt, max_new_tokens=128, sampler=ArgmaxSampler(), stop_conditions=[], cache_salt=f"r{r}")
        t0 = time.perf_counter()
        first_t = None
        toks = 0
        rounds = 0
        acc = 0
        rej = 0
        gen.enqueue(job)
        while gen.num_remaining_jobs() > 0:
            ev = gen.iterate()
            got = 0
            for e in ev:
                if e.get("stage") == "streaming" and "token_ids" in e:
                    if first_t is None:
                        first_t = time.perf_counter()
                    n = int(e["token_ids"].shape[1])
                    got += n
            if got > 0:
                toks += got
                rounds += 1
        t1 = time.perf_counter()
        dec_t = max(1e-6, t1 - (first_t or t0))
        dec_tps = max(0, toks - 1) / dec_t
        runs.append({
            "toks": toks,
            "rounds": rounds,
            "tok_per_round": round(toks / max(1, rounds), 3),
            "acc": acc,
            "rej": rej,
            "decode_tps": round(dec_tps, 2),
        })
    med_tps = statistics.median(x["decode_tps"] for x in runs)
    med_tpr = statistics.median(x["tok_per_round"] for x in runs)
    row = {
        "draft_tokens": num_draft_tokens,
        "sparse_head": sparse_head,
        "dynamic_draft": dynamic_draft,
        "draft_confidence": draft_confidence,
        "median_decode_tps": med_tps,
        "max_decode_tps": max(x["decode_tps"] for x in runs),
        "median_tok_per_round": med_tpr,
        "runs": runs,
    }
    print(f"[SWEEP d={num_draft_tokens} sp={sparse_head} dyn={dynamic_draft} conf={draft_confidence}] "
          f"med={med_tps:.2f} tok/s max={row['max_decode_tps']:.2f} tok/s tpr={med_tpr:.3f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_json")
    args = ap.parse_args()

    cfg = Config.from_directory(args.model_dir)
    model = Model.from_config(cfg)
    draft = Model.from_config(cfg, component="mtp")
    tokenizer = Tokenizer.from_config(cfg)

    cache = Cache(model, max_num_tokens=131072, max_batch_size=1, max_history=5)
    draft_cache = Cache(draft, max_num_tokens=131072, max_batch_size=1)

    t0 = time.perf_counter()
    model.load(tensor_p=True, tp_backend="native", progressbar=False, max_batch_size=1, max_chunk_size=4096)
    draft_dev = torch.device("cuda", model.tp_output_device)
    draft.load(device=draft_dev, progressbar=False, max_chunk_size=4096)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    configs = [
        (1, 16384, False, 0.4),
        (2, 16384, False, 0.4),
        (3, 16384, False, 0.4),
        (5, 16384, False, 0.4),
        (3, 16384, True, 0.4),
        (5, 16384, True, 0.4),
        (2, 32768, False, 0.4),
    ]
    results = []
    for d, sp, dyn, conf in configs:
        results.append(bench_cfg(model, cache, draft, draft_cache, tokenizer, d, sp, dyn, conf))

    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
