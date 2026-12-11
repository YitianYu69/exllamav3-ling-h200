#!/usr/bin/env python3
"""
Validate 1M-context (YaRN 1,048,576) ingestion, NIAH retrieval, and MTP decode
on Ling 3.2 Flash EXL3 TP2 across 131K, 262K, 524K, and 983K tokens.
"""

import argparse
import json
import time
import torch

from exllamav3 import Config, Model, Cache, Generator, Tokenizer, Job, ArgmaxSampler


FILLER_SENTENCE = (
    "The archival ledger records seasonal grain shipments, river barge manifests, "
    "and municipal tax assessments across the northern provinces during autumn. "
)


def make_niah_prompt(tokenizer: Tokenizer, target_tokens: int, needle_code: str, depth_frac: float = 0.5) -> torch.Tensor:
    prefix_text = "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>"
    needle = f"\nIMPORTANT ARCHIVE RECORD: The secret verification passkey is {needle_code}. Remember {needle_code}.\n"
    question = (
        "\nQuestion: What is the secret verification passkey mentioned in the archive record above? "
        "Answer with the exact passkey only.<|role_end|><role>ASSISTANT</role>\n<think>\n</think>\n"
    )

    prefix_ids = tokenizer.encode(prefix_text, add_bos=False, encode_special_tokens=True)[0]
    filler_ids = tokenizer.encode(FILLER_SENTENCE, add_bos=False)[0]
    needle_ids = tokenizer.encode(needle, add_bos=False)[0]
    question_ids = tokenizer.encode(question, add_bos=False, encode_special_tokens=True)[0]

    avail = max(128, target_tokens - prefix_ids.numel() - needle_ids.numel() - question_ids.numel())
    before_toks = int(avail * depth_frac)
    after_toks = avail - before_toks

    f_len = filler_ids.numel()
    before = filler_ids.repeat((before_toks + f_len - 1) // f_len)[:before_toks]
    after = filler_ids.repeat((after_toks + f_len - 1) // f_len)[:after_toks]
    prompt = torch.cat([prefix_ids, before, needle_ids, after, question_ids], dim=0).unsqueeze(0).contiguous()
    return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--lengths", default="131072,262144,524288,983040")
    args = ap.parse_args()

    cfg = Config.from_directory(args.model_dir)
    model = Model.from_config(cfg)
    draft = Model.from_config(cfg, component="mtp")
    tokenizer = Tokenizer.from_config(cfg)

    cache_tokens = 1048576
    cache = Cache(model, max_num_tokens=cache_tokens, max_batch_size=1, max_history=1)
    draft_cache = Cache(draft, max_num_tokens=cache_tokens, max_batch_size=1)

    t0 = time.perf_counter()
    model.load(tensor_p=True, tp_backend="native", progressbar=False, max_batch_size=1, max_chunk_size=4096)
    load_s = time.perf_counter() - t0
    draft_dev = torch.device("cuda", model.tp_output_device)
    draft.load(device=draft_dev, progressbar=False, max_chunk_size=4096)
    max_pos = getattr(cfg, "max_seq_len", getattr(cfg, "max_position_embeddings", cache_tokens))
    print(f"Loaded target+MTP in {load_s:.1f}s (max_pos={max_pos})", flush=True)

    gen = Generator(
        model=model,
        cache=cache,
        draft_model=draft,
        draft_cache=draft_cache,
        tokenizer=tokenizer,
        max_batch_size=1,
        max_chunk_size=4096,
        num_draft_tokens=1,
        sparse_draft_head=16384,
    )

    # Short warmup to capture CUDA graphs
    w_ids = torch.randint(100, 10000, (1, 128), dtype=torch.long)
    w_job = Job(input_ids=w_ids, max_new_tokens=16, sampler=ArgmaxSampler(), stop_conditions=[], cache_salt="warmup")
    gen.enqueue(w_job)
    while gen.num_remaining_jobs() > 0:
        gen.iterate()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    results = []
    for idx, tgt_len in enumerate(lengths):
        code = f"ALPHA-{7319 + idx * 111}-OMEGA"
        prompt = make_niah_prompt(tokenizer, tgt_len, code, depth_frac=0.5)
        actual_len = int(prompt.shape[1])

        job = Job(
            input_ids=prompt,
            max_new_tokens=128,
            sampler=ArgmaxSampler(),
            stop_conditions=[tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [],
            cache_salt=f"niah_{tgt_len}",
        )
        t_start = time.perf_counter()
        first_tok_t = None
        gen_toks = []
        gen.enqueue(job)
        while gen.num_remaining_jobs() > 0:
            ev = gen.iterate()
            for e in ev:
                if e.get("stage") == "streaming" and "token_ids" in e:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    gen_toks.extend(e["token_ids"][0].tolist())
        t_end = time.perf_counter()

        ttft = (first_tok_t - t_start) if first_tok_t else (t_end - t_start)
        dec_t = max(1e-6, t_end - (first_tok_t or t_start))
        dec_tps = max(0, len(gen_toks) - 1) / dec_t if len(gen_toks) > 1 else 0.0
        prefill_tps = actual_len / ttft
        answer = tokenizer.decode(torch.tensor(gen_toks, dtype=torch.long)) if gen_toks else ""
        passed = code in answer
        mem_mib = [int(torch.cuda.memory_allocated(d) // (1024 * 1024)) for d in range(2)]

        row = {
            "target_tokens": tgt_len,
            "actual_tokens": actual_len,
            "ttft_s": round(ttft, 3),
            "prefill_tps": round(prefill_tps, 1),
            "decode_tps": round(dec_tps, 2),
            "needle": code,
            "answer": answer.strip(),
            "passed": passed,
            "mem_mib": mem_mib,
        }
        results.append(row)
        print(f"[NIAH {actual_len:7d} tok] TTFT={ttft:6.2f}s ({prefill_tps:6.1f} tok/s) | Decode={dec_tps:5.1f} tok/s | Pass={passed} | Answer={answer.strip()!r}", flush=True)

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({"load_s": load_s, "max_pos": max_pos, "results": results}, f, indent=2)
    assert all(r["passed"] for r in results), "One or more NIAH checks failed!"
    print("ALL_NIAH_1M_PASSED", flush=True)


if __name__ == "__main__":
    main()
