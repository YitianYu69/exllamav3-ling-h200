"""Compare Ling native MTP on/off with one full, graph-enabled TP2 model load."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time

import torch

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE
from exllamav3.ext import exllamav3_ext
from exllamav3.generator.sampler import ArgmaxSampler
from exllamav3.modules.gated_delta_net import GatedDeltaNet
from qualify_ling_tp2 import CACHE_TOKENS, CHUNK_TOKENS, SHORT_TOKENS, resident_mib
from qualify_ling_tp2 import generate as generate_with_logits
from testlib.compare import confident_top1_agreement, kl_divergence
from testlib.e2e import REFERENCE_TEXT, assert_greedy_equivalent, assert_logits_agree


OUTPUT_TOKENS = 96
REPEATS = 3
PREFIX_TOKENS = PAGE_SIZE + 64


def captured_kda_layers(local_context, width, history):
    return sum(
        layer.bc_split and layer.bc.graph_ready(1, width, history)
        for module in local_context["modules"]
        for layer in module.all_recurrent_modules()
        if isinstance(layer, GatedDeltaNet) and layer.kda_direct
    )


def check_devices():
    assert torch.cuda.device_count() == 2, "Expected two allocated GPUs"
    for rank in range(2):
        device = torch.device("cuda", rank)
        free, total = torch.cuda.mem_get_info(device)
        assert "H200" in torch.cuda.get_device_name(device) and free >= 0.8 * total
        probe = torch.ones((64, 64), device = device)
        assert (probe @ probe)[0, 0].item() == 64
    assert torch.cuda.can_device_access_peer(0, 1) and torch.cuda.can_device_access_peer(1, 0)


def generate(generator, prompt, count, salt):
    job = Job(input_ids = prompt, max_new_tokens = count, sampler = ArgmaxSampler(),
              stop_conditions = [], cache_salt = salt)
    tokens, round_sizes = [], []
    start = time.perf_counter()
    first_round_at, last_round_at, end = None, None, None
    generator.enqueue(job)
    while generator.num_remaining_jobs():
        before = job.new_tokens
        events = generator.iterate()
        # iterate() can prefill and then do at most one target decode pass for this job.
        if job.new_tokens > before:
            last_round_at = time.perf_counter()
            round_sizes.append(job.new_tokens - before)
            if first_round_at is None:
                first_round_at = last_round_at
        for event in events:
            if event["stage"] == "error":
                raise RuntimeError(f"Generation failed: {event}")
            if event["stage"] != "streaming":
                continue
            if event.get("token_ids") is not None:
                tokens.extend(event["token_ids"].view(-1).tolist())
            if event["eos"]:
                end = event

    assert len(tokens) == sum(round_sizes) == count and end is not None
    assert len(round_sizes) >= 2
    accepted = end.get("accepted_draft_tokens", 0)
    rejected = end.get("rejected_draft_tokens", 0)
    return tokens, {
        "prompt_tokens": prompt.shape[-1],
        "output_tokens": count,
        "target_rounds": len(round_sizes),
        "tokens_per_round": count / len(round_sizes),
        "accepted_draft_tokens": accepted,
        "rejected_draft_tokens": rejected,
        "cached_tokens": end["cached_tokens"],
        "ttft_s": first_round_at - start,
        "decode_tokens_per_s": (count - round_sizes[0]) / (last_round_at - first_round_at),
        "first_round_tokens": round_sizes[0],
        "token_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
    }


def summarize(runs, captured):
    accepted = sum(run["accepted_draft_tokens"] for run in runs)
    rejected = sum(run["rejected_draft_tokens"] for run in runs)
    return {
        "runs": runs,
        "captured_kda_layers_by_rank": captured,
        "median_decode_tokens_per_s": median(run["decode_tokens_per_s"] for run in runs),
        "median_tokens_per_round": median(run["tokens_per_round"] for run in runs),
        "median_ttft_s": median(run["ttft_s"] for run in runs),
        "draft_acceptance": accepted / (accepted + rejected) if accepted + rejected else None,
    }


def check_greedy(reference, reference_logits, actual):
    if reference == actual:
        return {"status": "exact"}
    position = next(i for i, (a, b) in enumerate(zip(reference, actual)) if a != b)
    logits = reference_logits[position]
    gap = (logits[reference[position]] - logits[actual[position]]).item()
    try:
        assert_greedy_equivalent(reference, reference_logits, actual, tag = "MTP on vs off")
    except AssertionError:
        status = "different"
    else:
        status = "near_tie"
    return {"status": status, "first_difference": position, "reference_logit_gap": gap}


def check_logits(reference, actual):
    kl = kl_divergence(reference, actual)
    agreement, confident_rows = confident_top1_agreement(reference, actual)
    result = {
        "median_kl": kl.median().item(), "mean_kl": kl.mean().item(),
        "confident_top1_agreement": agreement, "confident_rows": confident_rows,
    }
    try:
        assert_logits_agree(reference, actual, tag = "MTP on vs off with the same token history")
    except AssertionError as error:
        result.update(passed = False, failure = str(error))
    else:
        result["passed"] = True
    return result


def wait_for_checkpoint(status_file):
    deadline = time.monotonic() + 430
    while not status_file.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Checkpoint transfer did not finish: {status_file}")
        time.sleep(1)
    if status_file.read_text(encoding = "utf-8").strip() != "ready":
        raise RuntimeError(f"Checkpoint transfer failed: {status_file}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("model_dir")
    parser.add_argument("result_file", type = Path)
    parser.add_argument("--draft-tokens", type = int, default = 1)
    parser.add_argument("--sparse-head", type = int, default = 0)
    parser.add_argument("--dynamic-draft", action = "store_true")
    parser.add_argument("--draft-confidence", type = float, default = 0.4)
    parser.add_argument("--warmup-tokens", type = int, default = 32)
    parser.add_argument("--profile-decode", action = "store_true")
    parser.add_argument("--checkpoint-status", type = Path)
    args = parser.parse_args()
    assert 1 <= args.draft_tokens <= 15, "The graph verifier supports up to 16 rows"
    assert os.environ["EXL3_GRAPHS"] == os.environ["EXL3_BC_GDN_DIRECT"] == "1"
    check_devices()
    print(f"PyTorch {torch.__version__}, extension {exllamav3_ext.__file__}", flush = True)
    if args.checkpoint_status:
        wait_for_checkpoint(args.checkpoint_status)

    config = Config.from_directory(args.model_dir)
    assert config.config_dict["max_position_embeddings"] == CACHE_TOKENS
    model = Model.from_config(config)
    draft = Model.from_config(config, component = "mtp")
    tokenizer = Tokenizer.from_config(config)
    cache = Cache(model, max_num_tokens = CACHE_TOKENS, max_batch_size = 1, max_history = args.draft_tokens)
    draft_cache = Cache(draft, max_num_tokens = CACHE_TOKENS, max_batch_size = 1)
    prompt = tokenizer.encode((REFERENCE_TEXT + "\n") * 4, add_bos = True)
    prefix_prompt = prompt[:, :PREFIX_TOKENS].contiguous()
    prompt = prompt[:, :SHORT_TOKENS].contiguous()
    assert prompt.shape[-1] == SHORT_TOKENS and prefix_prompt.shape[-1] == PREFIX_TOKENS

    result = {
        "cache_tokens": CACHE_TOKENS, "draft_cache_tokens": CACHE_TOKENS,
        "cuda_graphs": True, "draft_tokens": args.draft_tokens,
        "sparse_head": args.sparse_head,
        "dynamic_draft": args.dynamic_draft,
        "draft_confidence": args.draft_confidence if args.dynamic_draft else None,
        "int8_gemv": os.getenv("EXL3_INT8_GEMV", "default"),
    }
    try:
        # Keep both caches resident across the two arms so the target has one TP plan.
        print("Loading native TP2 target with the full FP16 cache", flush = True)
        start = time.perf_counter()
        model.load(tensor_p = True, tp_backend = "native", progressbar = False,
                   max_batch_size = 1, max_chunk_size = CHUNK_TOKENS)
        result["target_load_s"] = time.perf_counter() - start
        result["target_mib"] = resident_mib()
        print(f"Target loaded in {result['target_load_s']:.1f} s, GPU residency {result['target_mib']} MiB", flush = True)

        draft_device = torch.device("cuda", model.tp_output_device)
        print(f"Loading Ling MTP draft block and cache on {draft_device}", flush = True)
        draft.load(device = draft_device, progressbar = False, max_chunk_size = CHUNK_TOKENS)
        result["draft_device"] = str(draft_device)
        result["target_and_draft_mib"] = resident_mib()

        reference, reference_logits = None, None
        for enabled in (False, True):
            mode = "on" if enabled else "off"
            print(f"Running MTP {mode}", flush = True)
            generator = Generator(
                model, cache, tokenizer, max_batch_size = 1, max_chunk_size = CHUNK_TOKENS,
                recurrent_checkpoint_interval = PAGE_SIZE,
                draft_model = draft if enabled else None,
                draft_cache = draft_cache if enabled else None,
                num_draft_tokens = args.draft_tokens if enabled else None,
                sparse_draft_head = args.sparse_head if enabled else 0,
                dynamic_draft = args.dynamic_draft if enabled else False,
                draft_confidence = args.draft_confidence,
            )
            try:
                generate(generator, prompt, args.warmup_tokens, f"mtp-{mode}-warmup")
                if args.profile_decode and not enabled:
                    with torch.profiler.profile(
                        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    ) as prof:
                        generate(generator, prompt, 16, "mtp-off-prof")
                    print("=== TORCH PROFILER (MTP OFF, 16 TOKENS) ===", flush = True)
                    print(prof.key_averages().table(sort_by = "self_cuda_time_total", row_limit = 25), flush = True)
                width = args.draft_tokens + 1 if enabled else 1
                captured = model.tp_worker_dispatch_wait_multi(
                    model.active_devices, captured_kda_layers, (width, enabled),
                )
                print(f"MTP {mode}: width {width}, captures per rank {captured}", flush = True)
                if os.environ.get("EXL3_TP_FULL_GRAPH", "0") != "1":
                    assert captured == [63, 63], (mode, width, captured)
                runs = []
                outputs = []
                for run in range(REPEATS):
                    tokens, metrics = generate(generator, prompt, OUTPUT_TOKENS, f"mtp-{mode}-{run}")
                    assert metrics["cached_tokens"] == 0
                    print(f"MTP {mode} run {run + 1}: {json.dumps(metrics)}", flush = True)
                    runs.append(metrics)
                    if not enabled:
                        assert metrics["tokens_per_round"] == 1
                        if reference is None:
                            reference = tokens
                        assert tokens == reference
                    else:
                        assert metrics["accepted_draft_tokens"] > 0
                        outputs.append(tokens)
                result[mode] = summarize(runs, captured)
                if not enabled:
                    parity, reference_logits, _ = generate_with_logits(
                        generator, prompt, OUTPUT_TOKENS, "mtp-off-logits", return_logits = True,
                    )
                    assert parity == reference and reference_logits is not None
                else:
                    result["greedy_checks"] = [check_greedy(reference, reference_logits, tokens) for tokens in outputs]
                    print(f"Greedy checks: {result['greedy_checks']}", flush = True)
                    forced, logits, _ = generate_with_logits(
                        generator, prompt, OUTPUT_TOKENS, "mtp-on-logits",
                        forced = torch.tensor([reference]), return_logits = True,
                    )
                    assert forced == reference and logits.shape == reference_logits.shape
                    vocab = tokenizer.actual_vocab_size
                    result["matched_history_logits"] = check_logits(reference_logits[:, :vocab], logits[:, :vocab])
                    cold, cold_stats = generate(generator, prefix_prompt, 16, "mtp-prefix")
                    warm, stats = generate(generator, prefix_prompt, 16, "mtp-prefix")
                    result["prefix_reuse"] = {
                        "cold_cached_tokens": cold_stats["cached_tokens"],
                        "warm_cached_tokens": stats["cached_tokens"],
                        "same_tokens": cold == warm,
                    }
            finally:
                generator.close()
        print(json.dumps(result, indent = 2), flush = True)
        args.result_file.write_text(json.dumps(result, indent = 2) + "\n", encoding = "utf-8")
        assert all(check["status"] != "different" for check in result["greedy_checks"]), result["greedy_checks"]
        assert result["matched_history_logits"]["passed"], result["matched_history_logits"]
        prefix = result["prefix_reuse"]
        assert prefix["cold_cached_tokens"] == 0 and prefix["warm_cached_tokens"] >= PAGE_SIZE, prefix
        assert prefix["same_tokens"], prefix
    finally:
        draft.unload()
        model.unload()


if __name__ == "__main__":
    main()
