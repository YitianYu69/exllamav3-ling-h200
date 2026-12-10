import pytest
import torch

from exllamav3.modules.gated_delta_net import GatedDeltaNet, GDNLayerState
from testlib.tp import DEVICE, FakeChild, FakeConsumer, FakeProducer, ctx, stub_loading

pytestmark = pytest.mark.nogpu

HEADS = 6
HEAD_DIM = 128
CONV_WIDTH = 4
CACHE_ID = 9


class Projection(FakeChild):

    def __init__(self, key, size):
        super().__init__(key)
        self.size = size

    def storage_size(self):
        return self.size

    def recons_size(self):
        return self.size * 2

    def tp_export(self, plan, producer):
        return {"cls": Projection, "key": self.key, "size": self.size}

    @staticmethod
    def tp_import_split(local_context, exported, plan, split):
        projection = Projection(exported["key"], exported["size"])
        projection.split = split
        return projection

    @staticmethod
    def tp_import_split_3(local_context, exported, plan, *splits):
        return Projection.tp_import_split(local_context, exported, plan, splits)


class SlicingConsumer(FakeConsumer):

    def recv(self, e, cuda = False, slice_dim = None, first = None, last = None):
        tensor = super().recv(e, cuda)
        if tensor is not None and slice_dim is not None:
            tensor = tensor.narrow(slice_dim, first, last - first)
        return tensor


@pytest.fixture
def layer():
    channels = HEADS * HEAD_DIM
    conv_channels = 3 * channels
    m = GatedDeltaNet(
        config = None, key = "model.layers.0.attention", layer_idx = 0, hidden_size = 256,
        k_head_dim = HEAD_DIM, v_head_dim = HEAD_DIM, num_k_heads = HEADS, num_v_heads = HEADS,
        rms_norm_eps = 1e-6, conv_kernel_size = CONV_WIDTH, gate_lower_bound = -5.0,
        key_f = "f_proj", key_g = "g_proj", qkv_proj = Projection("qkv", 20),
        b_proj = Projection("beta", 12), o_proj = Projection("out", 16), norm = FakeChild("norm"),
        f_proj = Projection("forget", 48), g_proj = Projection("gate", 64),
        a_log = torch.arange(HEADS, dtype = torch.float),
        dt_bias = torch.arange(channels, dtype = torch.float),
        conv1d_weight = torch.arange(conv_channels * CONV_WIDTH, dtype = torch.float).view(conv_channels, 1, CONV_WIDTH),
        conv1d_bias = torch.arange(conv_channels, dtype = torch.float),
    )
    m.device = DEVICE
    m.recurrent_layers.append(GDNLayerState(m, max_batch_size = 1, max_history = 3, cache_id = CACHE_ID))
    return m


def test_direct_kda_allocation_counts_both_gate_projections(layer):
    allocation, = layer.make_tp_allocation({})
    state_bytes = layer.recurrent_layers[0].storage_size()
    assert allocation.storage_to_split == state_bytes + 20 + 12 + 16 + 48 + 64
    assert allocation.storage_per_device == 0
    assert allocation.recons_temp == 128
    assert allocation.channels_to_split == HEADS
    assert allocation.channel_width == 1


@pytest.mark.parametrize("first,last", [(0, 3), (3, 6), (0, 2), (2, 6)])
def test_direct_kda_gate_and_state_shards_follow_qkv_heads(layer, first, last):
    exported = layer.tp_export(plan = {}, producer = FakeProducer())
    worker_context = ctx(consumer = SlicingConsumer())
    with stub_loading(GatedDeltaNet):
        rank = GatedDeltaNet.tp_import(worker_context, exported, {layer.key: (first, last, "K-heads")})

    assert rank.kda and rank.kda_direct and rank.gate_lower_bound == -5.0
    assert rank.num_k_heads == rank.num_v_heads == last - first
    begin, end = first * HEAD_DIM, last * HEAD_DIM
    assert rank.f_proj.split == rank.g_proj.split == (True, begin, end)
    assert rank.b_proj.split == (True, first, last)
    assert rank.o_proj.split == (False, begin, end)
    channels = HEADS * HEAD_DIM
    qkv = tuple(slice(i * channels + begin, i * channels + end) for i in range(3))
    assert rank.qkv_proj.split == tuple((True, s.start, s.stop) for s in qkv)
    torch.testing.assert_close(rank.a_log.cpu(), layer.a_log[first:last])
    torch.testing.assert_close(rank.dt_bias.cpu(), layer.dt_bias[begin:end])
    torch.testing.assert_close(rank.conv1d_weight.cpu(), torch.cat([layer.conv1d_weight[s] for s in qkv]))
    torch.testing.assert_close(rank.conv1d_bias.cpu(), torch.cat([layer.conv1d_bias[s] for s in qkv]))

    local_state = rank.tp_recurrent_lookup[CACHE_ID]
    assert local_state.recurrent_state.shape[2] == last - first
    assert local_state.conv_state.shape[1] == 3 * (end - begin)
    assert rank.has_split_cache
    assert local_state.tp_stash_pieces()[0] == {
        "dim": 2, "total": HEADS, "pieces": [(0, last - first, first)],
    }


def test_direct_kda_empty_rank_keeps_mode_with_no_gate_weights(layer):
    exported = layer.tp_export(plan = {}, producer = FakeProducer())
    with stub_loading(GatedDeltaNet):
        rank = GatedDeltaNet.tp_import(ctx(consumer = SlicingConsumer()), exported,
                                       {layer.key: (HEADS, HEADS, "K-heads")})
    assert rank.kda_direct
    assert rank.num_k_heads == 0
    assert rank.modules == []
    assert rank.tp_reduce
