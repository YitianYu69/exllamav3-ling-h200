"""Compare native TP2 graph replay with eager execution on a real Ling KDA layer."""

import argparse
import json
import statistics
import time

import torch

from exllamav3 import Cache, Config, Model
from exllamav3.ext import exllamav3_ext
from exllamav3.modules.gated_delta_net import GatedDeltaNet, GDNState
from smoke_direct_kda_tp2 import append_output_gather, assert_relative_rms, forward_hidden


VERIFY_WIDTHS = (2, 3, 4, 5, 6, 8, 12, 16)


def set_graph_path(local_context, enabled):
    layer = local_context["modules"][0]
    assert layer.kda_direct and layer.bc is not None, "Enable EXL3_BC_GDN_DIRECT and load the rebuilt extension"
    layer.bc_split = enabled


def graph_status(local_context, widths):
    layer = local_context["modules"][0]
    return [layer.bc.graph_ready(1, width, history) for width, history in widths]


def exercise(model, cache, hidden, widths):
    states = [cache.get_new_state(), cache.get_new_state()]
    outputs = {}
    try:
        for i, state in enumerate(states):
            forward_hidden(model, state, hidden[:, i:i + 20])

        for width, history in widths:
            # Alternating live requests exercises changes to both state row pointers.
            # Each slot is warmed, captured, then replayed with new input and cache rows.
            for step in range(4):
                state = states[step % len(states)]
                ids = hidden[:, 20 + step:20 + step + width]
                outputs[(width, history, step)] = forward_hidden(model, state, ids, history)
                if history:
                    assert state.last_history == width - 1
                    rejected = width - 1 if step % 2 == 0 else width // 2 - 1
                    state.rewind(rejected)
                    assert state.last_history == 0
                    outputs[(width, history, step, "after_rewind")] = forward_hidden(
                        model, state, hidden[:, 40 + step:41 + step],
                    )
    finally:
        for state in states:
            state.free()
    return outputs


def measure_decode(model, cache, hidden):
    state = cache.get_new_state()
    try:
        forward_hidden(model, state, hidden[:, :20])
        for step in range(4):
            forward_hidden(model, state, hidden[:, 20 + step:21 + step])
        durations = []
        for _ in range(3):
            start = time.perf_counter()
            for step in range(32):
                forward_hidden(model, state, hidden[:, 24 + step:25 + step])
            durations.append((time.perf_counter() - start) * 1e3 / 32)
        return statistics.median(durations)
    finally:
        state.free()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("model_dir", help = "directory of the real Ling EXL3 layer fixture")
    args = parser.parse_args()
    start = time.monotonic()

    assert torch.cuda.device_count() == 2, "Run with exactly two allocated GPUs"
    for i in range(2):
        device = torch.device("cuda", i)
        free, total = torch.cuda.mem_get_info(device)
        assert free >= 0.8 * total, f"GPU {i}: only {free / 2**30:.1f} GiB free"
        probe = torch.ones((64, 64), device = device)
        assert (probe @ probe)[0, 0].item() == 64
    print(f"PyTorch {torch.__version__}, extension {exllamav3_ext.__file__}", flush = True)

    config = Config.from_directory(args.model_dir)
    layer = next(m for m in Model.from_config(config) if isinstance(m, GatedDeltaNet) and m.kda_direct)
    model = Model(config)
    model.modules = [layer]
    model.last_kv_module_idx = 0
    model.recurrent_state_cls = GDNState
    cache = Cache(model, max_num_tokens = 256, max_batch_size = 2, max_history = 15)
    second_cache = Cache(model, max_num_tokens = 256, max_batch_size = 2, max_history = 7,
                         recurrent_dtype = torch.float)
    rng = torch.Generator().manual_seed(20261210)
    hidden = torch.randn((1, 56, layer.hidden_size), generator = rng).half()
    widths = [(1, False)] + [(width, True) for width in VERIFY_WIDTHS]
    # The second cache forces history slots to be recaptured against its staging tensors.
    scenarios = [(cache, widths), (second_cache, [(8, True)]), (cache, [(8, True)])]
    outputs = {}
    timings = {}
    captures = []

    try:
        model.load(tensor_p = True, tp_backend = "native", use_per_device = [2.0, 2.0],
                   progressbar = False, max_chunk_size = 64)
        ranges = [model.plan[i][layer.key] for i in range(2)]
        assert ranges[0][0] == 0 and ranges[0][1] == ranges[1][0] and ranges[1][1] == layer.num_k_heads
        model.tp_dispatch_all(append_output_gather, (layer.hidden_size,))
        for enabled in (False, True):
            mode = "graph" if enabled else "eager"
            model.tp_dispatch_all(set_graph_path, (enabled,))
            for scenario, (test_cache, test_widths) in enumerate(scenarios):
                outputs[(mode, scenario)] = exercise(model, test_cache, hidden, test_widths)
                by_rank = model.tp_worker_dispatch_wait_multi(model.active_devices, graph_status, (test_widths,))
                assert by_rank == [[enabled] * len(test_widths)] * 2, (mode, test_widths, by_rank)
                if enabled:
                    captures.append(by_rank)
                print(f"{mode} scenario {scenario + 1}, widths {test_widths}: {by_rank}", flush = True)
            timings[mode] = measure_decode(model, cache, hidden)

        errors = {}
        for scenario, (_, test_widths) in enumerate(scenarios):
            expected = outputs[("eager", scenario)]
            actual = outputs[("graph", scenario)]
            for width, history in test_widths:
                errors[f"scenario_{scenario + 1}_width_{width}"] = max(
                    assert_relative_rms(actual[key], value, 1.5e-2, str(key))
                    for key, value in expected.items() if key[:2] == (width, history)
                )
    finally:
        model.unload()

    print(json.dumps({
        "result": "pass", "layer": layer.key, "head_ranges": ranges,
        "verify_widths": VERIFY_WIDTHS, "captured_both_ranks": captures, "relative_rms": errors,
        "one_layer_decode_ms_per_step": timings, "elapsed_s": round(time.monotonic() - start, 2),
    }, indent = 2), flush = True)


if __name__ == "__main__":
    main()
