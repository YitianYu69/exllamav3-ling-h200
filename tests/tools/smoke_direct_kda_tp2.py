"""Run one real Ling direct KDA layer through the native TP workers on two GPUs."""

import argparse
import json
import time

import torch

from exllamav3 import Cache, Config, Model
from exllamav3.cache.recurrent_util import advance_recurrent_states, prepare_for_recurrence
from exllamav3.ext import exllamav3_ext
from exllamav3.modules.gated_delta_net import GatedDeltaNet, GDNState
from exllamav3.modules.gather import OutputGather


def append_output_gather(local_context, width):
    # The one-layer model has no LM head to install the usual output gather.
    # Its reduced hidden state is already complete on the output rank.
    output_device = local_context["output_device"]
    local_context["modules"].append(OutputGather(
        None, "output_gather", local_context["device"], output_device, [output_device], [width],
    ))


def forward_hidden(model, state, hidden, history = False):
    token_shape = torch.empty(hidden.shape[:2], dtype = torch.long)
    params = {
        "batch_shape": (1, state.cache.max_num_tokens),
        "past_len": state.position,
        "recurrent_states": [state],
        "recurrent_history": history,
    }
    prepare_for_recurrence(token_shape, params, model)
    if model.loaded_tp:
        output = model.forward_tp(hidden.contiguous(), params, model.last_kv_module_idx, model.modules)
    else:
        output = model.modules[0].forward(hidden.to(model.output_device), params)
    advance_recurrent_states(token_shape, params, model)
    return output.cpu()


def relative_rms(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-8)).item()


def assert_relative_rms(actual, expected, limit, label):
    error = relative_rms(actual, expected)
    assert error <= limit, f"{label}: relative RMS error {error:.4g} > {limit}"
    return error


def exercise_layer(model, cache, hidden):
    state = cache.get_new_state()
    outputs = {
        "first_prefill": forward_hidden(model, state, hidden[:, :7]),
        "second_prefill": forward_hidden(model, state, hidden[:, 7:40]),
    }
    checkpoint = state.stash()
    outputs["decode"] = forward_hidden(model, state, hidden[:, 40:41])
    state.free()

    state = cache.new_from_stashed(checkpoint, 40)
    outputs["restored_decode"] = forward_hidden(model, state, hidden[:, 40:41])
    assert_relative_rms(outputs["restored_decode"], outputs["decode"], 1e-6, "checkpoint restore")
    forward_hidden(model, state, hidden[:, 41:45], history = True)
    assert state.last_history == 3
    state.rewind(3)
    assert state.position == 42 and state.last_history == 0
    outputs["rewound_decode"] = forward_hidden(model, state, hidden[:, 42:43])
    state.free()

    # Keep the projection shape fixed and vary only the rejected suffix. It must
    # have no effect on the probe after rewind.
    state = cache.new_from_stashed(checkpoint, 40)
    forward_hidden(model, state, hidden[:, 40:41])
    alternate = torch.cat((hidden[:, 41:42], -hidden[:, 42:45]), dim = 1)
    forward_hidden(model, state, alternate, history = True)
    state.rewind(3)
    alternate_probe = forward_hidden(model, state, hidden[:, 42:43])
    state.free()
    assert_relative_rms(outputs["rewound_decode"], alternate_probe, 1e-6, "rejected suffix independence")

    state = cache.new_from_stashed(checkpoint, 40)
    forward_hidden(model, state, hidden[:, 40:41])
    forward_hidden(model, state, hidden[:, 41:42])
    accepted_only = forward_hidden(model, state, hidden[:, 42:43])
    state.free()
    # A single-row projection can differ from the same row in a four-row EXL3
    # projection. Use the measured single-device error to bound the TP result.
    return outputs, relative_rms(outputs["rewound_decode"], accepted_only)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("model_dir", help = "directory of the pinned Ling EXL3 checkpoint")
    args = parser.parse_args()
    start = time.monotonic()

    assert torch.cuda.device_count() == 2, "Run with exactly two allocated GPUs"
    for i in range(2):
        device = torch.device("cuda", i)
        free, total = torch.cuda.mem_get_info(device)
        assert free >= 0.8 * total, f"GPU {i}: only {free / 2**30:.1f} GiB free"
        probe = torch.ones((64, 64), dtype = torch.float, device = device)
        assert (probe @ probe)[0, 0].item() == 64
    del probe
    print(f"PyTorch {torch.__version__}, extension {exllamav3_ext.__file__}", flush = True)
    print(f"Peer access: {torch.cuda.can_device_access_peer(0, 1)}, {torch.cuda.can_device_access_peer(1, 0)}", flush = True)

    config = Config.from_directory(args.model_dir)
    layer = next(m for m in Model.from_config(config) if isinstance(m, GatedDeltaNet) and m.kda_direct)
    model = Model(config)
    model.modules = [layer]
    model.last_kv_module_idx = 0
    model.recurrent_state_cls = GDNState
    cache = Cache(model, max_num_tokens = 256, max_batch_size = 1, max_history = 3,
                  recurrent_dtype = torch.float)
    rng = torch.Generator().manual_seed(20261210)
    hidden = torch.randn((1, 45, layer.hidden_size), generator = rng).half()

    try:
        model.load(device = torch.device("cuda", 0), progressbar = False, max_chunk_size = 64)
        formats = {name: getattr(layer, name).quant_type for name in ("qkv_proj", "b_proj", "f_proj", "g_proj", "o_proj")}
        print(f"Reference layer {layer.key}, {layer.num_k_heads} heads, formats {formats}", flush = True)
        assert formats["f_proj"] == formats["g_proj"] == "exl3", "Expected real EXL3 direct gates"
        reference, reference_rewind_error = exercise_layer(model, cache, hidden)
        assert reference_rewind_error <= 0.03, f"Single-device rewind error {reference_rewind_error:.4g}"
        print(f"Single-device rewind versus accepted-only RMS: {reference_rewind_error:.4g}", flush = True)
    finally:
        model.unload()

    try:
        model.load(tensor_p = True, tp_backend = "native", use_per_device = [2.0, 2.0],
                   progressbar = False, max_chunk_size = 64)
        ranges = [model.plan[i][layer.key] for i in range(2)]
        assert all(last > first and unit == "K-heads" for first, last, unit in ranges)
        assert ranges[0][0] == 0 and ranges[0][1] == ranges[1][0] and ranges[1][1] == layer.num_k_heads
        model.tp_dispatch_all(append_output_gather, (layer.hidden_size,))
        candidate, candidate_rewind_error = exercise_layer(model, cache, hidden)
        rewind_limit = max(5e-3, 2 * reference_rewind_error)
        assert candidate_rewind_error <= rewind_limit, f"TP rewind error {candidate_rewind_error:.4g} > {rewind_limit:.4g}"
        errors = {
            name: assert_relative_rms(candidate[name], expected, 1.5e-2, name)
            for name, expected in reference.items()
        }
    finally:
        model.unload()

    print(json.dumps({
        "result": "pass", "layer": layer.key, "head_ranges": ranges,
        "rewind_vs_accepted_only_rms": {"single_device": reference_rewind_error, "tp2": candidate_rewind_error},
        "relative_rms": errors, "elapsed_s": round(time.monotonic() - start, 2),
    }, indent = 2), flush = True)


if __name__ == "__main__":
    main()
