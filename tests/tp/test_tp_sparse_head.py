"""CPU unit tests for TP2 SparseHead routing in Model.lm_head_argmax and column slicing."""

from types import SimpleNamespace
import pytest
import torch

from exllamav3.model.model import Model
from exllamav3.model.model_tp_fn import mp_model_reconstruct_lm_head_columns


class _FakeInner:
    def __init__(self, full_w: torch.Tensor, offset: int):
        self.full_w = full_w
        self.offset = offset

    def reconstruct_columns(self, col_t: torch.Tensor, out: torch.Tensor):
        out.copy_(self.full_w[:, self.offset + col_t])


class _FakeSparseHead:
    def __init__(self, vocab_size: int, device: torch.device, ready: bool = True):
        self.device = device
        self.ready = ready
        self.probed = []

    def argmax(self, x: torch.Tensor, embedding: bool = False):
        ids = torch.tensor([[7]], dtype = torch.long, device = x.device)
        conf = torch.tensor([[3.5]], dtype = torch.float32, device = x.device)
        emb = torch.ones((1, 1, x.shape[-1]), dtype = torch.half, device = x.device)
        return (ids, conf, emb) if embedding else (ids, conf)

    def record_probe(self, full_ids: torch.Tensor, sparse_ids: torch.Tensor):
        self.probed.append((full_ids.clone(), sparse_ids.clone()))


class _DummyTPModel:
    lm_head_argmax = Model.lm_head_argmax

    def __init__(self, sh):
        self.loaded_tp = True
        self.logit_layer_idx = 0
        self.modules = [SimpleNamespace(sparse_head = sh)]
        self.tp_calls = 0

    def tp_dispatch_lm_head_argmax(self, state: torch.Tensor, return_max: bool = False):
        self.tp_calls += 1
        ids = torch.tensor([[11]], dtype = torch.long, device = state.device)
        conf = torch.tensor([[4.25]], dtype = torch.float32, device = state.device)
        return (ids, conf) if return_max else ids


@pytest.mark.nogpu
def test_tp_reconstruct_lm_head_columns_slices():
    torch.manual_seed(0)
    full_w = torch.randn((8, 12), dtype = torch.half)
    rank0_ctx = {
        "device": torch.device("cpu"),
        "logits_module": SimpleNamespace(in_features = 8, inner = _FakeInner(full_w, 0)),
    }
    rank1_ctx = {
        "device": torch.device("cpu"),
        "logits_module": SimpleNamespace(in_features = 8, inner = _FakeInner(full_w, 6)),
    }

    cols = [10, 2, 7, 0, 11]
    out = torch.empty((8, len(cols)), dtype = torch.half)
    for ctx, a, b in ((rank0_ctx, 0, 6), (rank1_ctx, 6, 12)):
        res = mp_model_reconstruct_lm_head_columns(ctx, cols, a, b)
        assert res is not None
        pos, w_cpu = res
        out[:, torch.tensor(pos, dtype = torch.long)] = w_cpu

    expected = full_w[:, torch.tensor(cols, dtype = torch.long)]
    torch.testing.assert_close(out, expected, rtol = 0, atol = 0)


@pytest.mark.nogpu
def test_tp_lm_head_argmax_sparse_and_probe():
    sh = _FakeSparseHead(vocab_size = 32, device = torch.device("cpu"), ready = True)
    m = _DummyTPModel(sh)
    state = torch.zeros((1, 1, 8), dtype = torch.half)

    # Sparse active: zero TP dispatch, exports draft_conf and draft_embedding
    p_sparse = {"sparse_head": True, "export_draft_conf": True}
    ids = m.lm_head_argmax(state, p_sparse)
    assert ids.item() == 7
    assert m.tp_calls == 0
    assert p_sparse["draft_conf"].item() == pytest.approx(3.5)
    assert p_sparse["draft_embedding"].shape == (1, 1, 8)

    # Probe round: runs full TP head and records probe against sparse pick
    p_probe = {"sparse_head": "probe", "export_draft_conf": True}
    ids_probe = m.lm_head_argmax(state, p_probe)
    assert ids_probe.item() == 11
    assert m.tp_calls == 1
    assert p_probe["draft_conf"].item() == pytest.approx(4.25)
    assert len(sh.probed) == 1
    assert sh.probed[0][0].item() == 11 and sh.probed[0][1].item() == 7

    # Verification / sparse off: full TP head, no probe
    p_full = {"sparse_head": False}
    ids_full = m.lm_head_argmax(state, p_full)
    assert ids_full.item() == 11
    assert m.tp_calls == 2
    assert len(sh.probed) == 1
