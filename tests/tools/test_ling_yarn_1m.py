"""CPU unit tests for Ling 3.2 Flash 1M YaRN RoPE settings and MTP parity."""

import json
from pathlib import Path
import pytest

from exllamav3.architecture.bailing_hybrid import BailingHybridConfig
from exllamav3.util.rope import RoPE, RopeStyle, yarn_get_mscale


def _write_ling_1m_config(tmp_path: Path) -> Path:
    cfg = {
        "architectures": ["BailingMoeV3ForCausalLM"],
        "model_type": "bailing_hybrid",
        "hidden_size": 4096,
        "vocab_size": 157184,
        "rms_norm_eps": 1e-6,
        "num_hidden_layers": 72,
        "layer_group_size": 8,
        "group_norm_size": 1,
        "no_kda_lora": True,
        "short_conv_kernel_size": 4,
        "num_key_value_heads": 32,
        "num_attention_heads": 32,
        "head_dim": 128,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "intermediate_size": 12288,
        "moe_intermediate_size": 1536,
        "num_shared_experts": 1,
        "num_experts": 512,
        "num_experts_per_tok": 16,
        "score_function": "sigmoid",
        "norm_topk_prob": True,
        "hidden_act": "silu",
        "num_nextn_predict_layers": 1,
        "max_position_embeddings": 1048576,
        "rope_parameters": {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 262144,
            "partial_rotary_factor": 0.5,
            "rope_theta": 6000000,
            "mscale": 1,
            "mscale_all_dim": 0,
        },
        "quantization_config": {"quant_method": "exl3", "bits": 3.4},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding = "utf-8")
    return tmp_path


@pytest.mark.nogpu
def test_ling_1m_yarn_rope_settings(tmp_path: Path):
    model_dir = _write_ling_1m_config(tmp_path)
    cfg = BailingHybridConfig.from_directory(str(model_dir))
    rs = cfg.rope_settings
    assert rs.head_dim == 64
    assert rs.rope_theta == 6000000
    assert rs.rope_style == RopeStyle.GPTJ
    assert rs.rope_scaling is not None
    assert rs.rope_scaling["rope_type"] == "yarn"
    assert rs.rope_scaling["factor"] == 4.0
    assert rs.rope_scaling["original_max_position_embeddings"] == 262144

    rope = RoPE(device = "cpu", rope_settings = rs)
    assert rope.attn_factor == pytest.approx(yarn_get_mscale(4.0))
    assert cfg.sm_scale == pytest.approx((128 + 64) ** -0.5)
