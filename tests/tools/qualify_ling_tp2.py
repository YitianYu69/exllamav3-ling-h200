"""Compare full-model layer split and native TP2 with a bounded Ling workload."""

import argparse
import gc
import json
import time

import torch

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.generator.sampler import ArgmaxSampler
from testlib.e2e import REFERENCE_TEXT, assert_greedy_equivalent, assert_logits_agree

CACHE_TOKENS = 1_048_576
CHUNK_TOKENS = 2048
SHORT_TOKENS = 128
PREFIX_TOKENS = 2 * CHUNK_TOKENS + 128


def generate(generator, ids, count, salt, *, forced = None, return_logits = False):
    job = Job(input_ids = ids, max_new_tokens = count, sampler = ArgmaxSampler(),
              stop_conditions = [], cache_salt = salt, return_logits = return_logits)
    start = time.monotonic()
    generator.enqueue(job)
    if forced is not None:
        job.constrain_output_now(forced)

    tokens, logits, first_token, end = [], [], None, None
    while generator.num_remaining_jobs():
        for event in generator.iterate():
            if event["stage"] != "streaming":
                continue
            produced = event.get("token_ids")
            if produced is not None and produced.numel():
                if first_token is None:
                    first_token = time.monotonic()
                tokens.extend(produced.view(-1).tolist())
            if event.get("logits") is not None:
                logits.append(event["logits"].flatten(0, -2).float().cpu())
            if event["eos"]:
                end = event

    assert end is not None and len(tokens) == count
    last_token = time.monotonic()
    result = {
        "prompt_tokens": ids.shape[-1], "output_tokens": len(tokens),
        "cached_tokens": end["cached_tokens"], "ttft_s": first_token - start,
        "decode_tokens_per_s": (len(tokens) - 1) / (last_token - first_token),
    }
    return tokens, torch.cat(logits) if logits else None, result


def resident_mib():
    return [(total - free) // 2**20 for free, total in (torch.cuda.mem_get_info(i) for i in range(2))]


def evaluate(model_dir, *, tp, repeats):
    config = Config.from_directory(model_dir)
    assert config.config_dict["max_position_embeddings"] == CACHE_TOKENS
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    cache = Cache(model, max_num_tokens = CACHE_TOKENS, max_batch_size = 1)
    generator = None
    name = "tp2" if tp else "layer_split"
    print(f"{name}: loading full checkpoint with a {CACHE_TOKENS}-token FP16 cache", flush = True)
    start = time.monotonic()
    try:
        model.load(tensor_p = tp, tp_backend = "native", progressbar = False,
                   max_batch_size = 1, max_chunk_size = CHUNK_TOKENS)
        stats = {"load_s": time.monotonic() - start, "loaded_mib": resident_mib()}
        if tp:
            keys = [m.key for m in model.get_recurrent_layers() if m.kda_direct]
            assert len(keys) == 63
            for key in keys:
                a, b = [model.plan[i][key] for i in range(2)]
                assert a[2] == b[2] == "K-heads" and a[0] == 0 and 0 < a[1] == b[0] < b[1] == 64
            stats["direct_kda_layers_split"] = len(keys)
            stats["rank0_heads_min_max"] = [min(model.plan[0][k][1] for k in keys), max(model.plan[0][k][1] for k in keys)]
        print(f"{name}: loaded {json.dumps(stats)}", flush = True)

        generator = Generator(model, cache, tokenizer, max_batch_size = 1,
                              max_chunk_size = CHUNK_TOKENS, recurrent_checkpoint_interval = CHUNK_TOKENS)
        ids = tokenizer.encode((REFERENCE_TEXT + "\n") * 32, add_bos = True)
        assert ids.shape[-1] >= PREFIX_TOKENS
        short = ids[:, :SHORT_TOKENS].contiguous()
        prefix = ids[:, :PREFIX_TOKENS].contiguous()
        forced = ids[:, SHORT_TOKENS:SHORT_TOKENS + 16].contiguous()

        _, parity_logits, _ = generate(generator, short, 17, "parity", forced = forced, return_logits = True)
        assert parity_logits is not None and parity_logits.shape[0] == 17
        stats["short_runs"] = [generate(generator, short, 96, f"short-{i}")[2] for i in range(repeats)]
        assert all(run["cached_tokens"] == 0 for run in stats["short_runs"])
        cold_tokens, cold_logits, stats["prefix_cold"] = generate(generator, prefix, 16, "reuse", return_logits = True)
        warm_tokens, _, stats["prefix_warm"] = generate(generator, prefix, 16, "reuse")
        assert stats["prefix_cold"]["cached_tokens"] == 0
        assert stats["prefix_warm"]["cached_tokens"] >= 2 * CHUNK_TOKENS
        assert_greedy_equivalent(cold_tokens, cold_logits, warm_tokens, tag = f"{name} prefix restore")
        stats["post_generation_mib"] = resident_mib()
        print(f"{name}: measured {json.dumps(stats)}", flush = True)
        return stats, parity_logits[:, :tokenizer.actual_vocab_size]
    finally:
        if generator is not None:
            generator.close()
        model.unload()
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("model_dir")
    parser.add_argument("--tp-only", action = "store_true", help = "skip the layer-split reference load")
    parser.add_argument("--repeats", type = int, default = 3)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 2
    assert min(torch.cuda.mem_get_info(i)[0] / torch.cuda.mem_get_info(i)[1] for i in range(2)) >= 0.8
    start = time.monotonic()
    result = {}
    if not args.tp_only:
        result["layer_split"], reference = evaluate(args.model_dir, tp = False, repeats = args.repeats)
    result["tp2"], candidate = evaluate(args.model_dir, tp = True, repeats = args.repeats)
    if not args.tp_only:
        assert_logits_agree(reference, candidate, tag = "native TP2 versus layer split")
    result.update(result = "pass", elapsed_s = time.monotonic() - start, cache_tokens = CACHE_TOKENS)
    print(json.dumps(result, indent = 2), flush = True)


if __name__ == "__main__":
    main()
