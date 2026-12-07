# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.layers.bi_kronlstm import BiKronLSTM, reverse_cu_seqlens
from fla.models.utils import Cache
from fla.utils import IS_NVIDIA, assert_close, device

pytestmark = pytest.mark.skipif(not IS_NVIDIA, reason='the KronLSTM kernels are validated on NVIDIA GPUs only')

LAYER_SMALL = dict(hidden_size=256, num_k_heads=4, num_v_heads=4, k_head_dim=32, v_head_dim=32)


@pytest.fixture(scope='module', autouse=True)
def ieee_fp32_dots():
    # fp32 `tl.dot` defaults to tf32; the comparisons between packed and separate runs need ieee
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('TRITON_F32_DEFAULT', 'ieee')
        yield


def each_sequence_alone(layer: BiKronLSTM, x: torch.Tensor) -> torch.Tensor:
    backward_layer = layer.forward_layer if layer.backward_layer is None else layer.backward_layer
    return layer.forward_layer(x)[0] + backward_layer(x.flip(1))[0].flip(1)


@pytest.mark.parametrize('tie_directions', [False, True], ids=['two_layers', 'tied'])
def test_bi_kronlstm_cu_seqlens_runs_each_sequence_on_its_own(tie_directions):
    """A packed row of three sequences against each sequence run alone, forwards and reversed; the block trains."""
    torch.manual_seed(42)
    layer = BiKronLSTM(tie_directions=tie_directions, **LAYER_SMALL, layer_idx=0).to(device)
    assert sum(p.numel() for p in layer.parameters()) == (
        (1 if tie_directions else 2) * sum(p.numel() for p in layer.forward_layer.parameters())
    )
    cu_seqlens = torch.tensor([0, 37, 100, 163], device=device)
    x = torch.randn(1, 163, 256, device=device, requires_grad=True)
    o = layer(x, cu_seqlens=cu_seqlens)[0]
    ref = torch.cat([each_sequence_alone(layer, x[:, s:e]) for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:])], 1)
    assert_close('o', ref, o, 1e-4)
    o.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
    assert torch.isfinite(x.grad).all()


def test_bi_kronlstm_padding_mask_runs_each_sequence_on_its_own():
    """A padded batch against its rows run alone at their own lengths."""
    torch.manual_seed(42)
    layer = BiKronLSTM(**LAYER_SMALL, layer_idx=0).to(device).eval()
    x = torch.randn(2, 90, 256, device=device)
    attention_mask = torch.ones(2, 90, dtype=torch.long, device=device)
    attention_mask[1, 61:] = 0
    with torch.no_grad():
        o = layer(x, attention_mask=attention_mask)[0]
        assert_close('full row', each_sequence_alone(layer, x[:1]), o[:1], 1e-4)
        assert_close('padded row', each_sequence_alone(layer, x[1:, :61]), o[1:, :61], 1e-4)


def test_bi_kronlstm_rejects_a_cache():
    layer = BiKronLSTM(tie_directions=True, **LAYER_SMALL, layer_idx=0).to(device)
    x = torch.randn(1, 16, 256, device=device)
    with pytest.raises(ValueError, match='cache'):
        layer(x, past_key_values=Cache(), use_cache=True)


def test_reverse_cu_seqlens():
    cu_seqlens = torch.tensor([0, 37, 100, 163])
    assert reverse_cu_seqlens(cu_seqlens).tolist() == [0, 63, 126, 163]
    assert reverse_cu_seqlens(reverse_cu_seqlens(cu_seqlens)).equal(cu_seqlens)
