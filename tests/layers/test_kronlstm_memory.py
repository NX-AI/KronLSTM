# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math

import pytest
import torch
import torch.nn.functional as F

from fla.layers.kronlstm import KronLSTM
from fla.layers.kronlstm_memory import freeze_memory_half_life, set_memory_half_life, set_memory_tiers
from fla.utils import IS_NVIDIA, device

LAYER_SMALL = dict(hidden_size=256, num_k_heads=4, num_v_heads=4, k_head_dim=32, v_head_dim=32)
DECAY_PARAMETERS = ('A_log', 'dt_bias', 'f_proj.1.weight')


def decay_half_life(layer: KronLSTM, x: torch.Tensor) -> torch.Tensor:
    """The half-life in steps of every decay channel at inputs `x`, `[..., H, D]`, from the layer's own formula."""
    g = F.softplus(layer.f_proj(x).float() + layer.dt_bias).unflatten(-1, (layer.num_heads, -1))
    return math.log(2) / (layer.A_log.float().exp().unsqueeze(-1) * g)


def decay_rows(layer: KronLSTM, heads: list[int]) -> dict[str, torch.Tensor]:
    """The decay parameters of `heads`, one row per head."""
    params = dict(layer.named_parameters())
    return {name: params[name].detach().unflatten(0, (layer.num_heads, -1))[heads].clone() for name in DECAY_PARAMETERS}


@pytest.mark.parametrize(
    ('decay_gate', 'pick', 'spread', 'ranges'),
    [
        pytest.param('vector', 'longest', 'channels', [(50, 5000), (50, 5000)], id='vector-longest-channels'),
        pytest.param('vector', 'shortest', 'heads', [(50, 500), (500, 5000)], id='vector-shortest-heads'),
        pytest.param('scalar', 'longest', 'heads', [(50, 50), (500, 500)], id='scalar-longest-heads'),
    ],
)
def test_set_memory_half_life(decay_gate, pick, spread, ranges):
    """The heads taken decay at the stated half-lives for every input; the other heads keep their parameters."""
    torch.manual_seed(42)
    layer = KronLSTM(**LAYER_SMALL, decay_gate=decay_gate)
    x = torch.randn(3, 7, 256)
    before = decay_half_life(layer, torch.zeros(256)).median(-1).values
    others = decay_rows(layer, list(range(4)))

    taken = set_memory_half_life(layer, 2, 50, 5000, pick=pick, spread=spread)

    order = torch.argsort(before, descending=pick == 'longest').tolist()
    assert sorted(taken) == sorted(order[:2])
    half_life = decay_half_life(layer, x)
    # shortest memory first: with `spread='heads'` that head has the shorter band
    for head, (lo, hi) in zip(sorted(taken, key=lambda head: before[head].item()), ranges):
        channels = half_life[..., head, :]
        assert torch.allclose(channels, channels[0, 0].expand_as(channels))
        assert torch.allclose(channels[0, 0, 0], torch.tensor(float(lo)), rtol=1e-3)
        assert torch.allclose(channels[0, 0, -1], torch.tensor(float(hi)), rtol=1e-3) or decay_gate == 'scalar'
        assert (channels[0, 0].diff() >= 0).all()
    kept = [head for head in range(4) if head not in taken]
    for name, rows in decay_rows(layer, kept).items():
        assert torch.equal(rows, others[name][kept]), name


def test_set_memory_tiers_takes_separate_heads():
    torch.manual_seed(42)
    layer = KronLSTM(**LAYER_SMALL)
    before = decay_half_life(layer, torch.zeros(256)).median(-1).values

    slow, medium = set_memory_tiers(layer, [(1, 500, 5000), (2, 50, 500)])

    order = torch.argsort(before, descending=True).tolist()
    assert slow == order[:1] and sorted(medium) == sorted(order[1:3])
    after = decay_half_life(layer, torch.zeros(256))
    assert after[slow[0]].min() >= 499 and after[slow[0]].max() <= 5001
    assert all(after[head].min() >= 49.9 and after[head].max() <= 501 for head in medium)
    assert torch.equal(after[order[3]].median(), before[order[3]])


@pytest.mark.skipif(not IS_NVIDIA, reason='the KronLSTM kernels are validated on NVIDIA GPUs only')
def test_freeze_memory_half_life_holds_through_training():
    """Optimizer steps with weight decay move every decay parameter except those of the frozen heads."""
    torch.manual_seed(42)
    layer = KronLSTM(**LAYER_SMALL, layer_idx=0).to(device)
    taken = set_memory_half_life(layer, 2, 50, 5000)
    freeze_memory_half_life(layer, taken[:1])
    freeze_memory_half_life(layer, taken[1:])
    kept = [head for head in range(4) if head not in taken]
    frozen, free = decay_rows(layer, taken), decay_rows(layer, kept)
    # as the layer marks them: weight decay would move a parameter whose gradient is zero
    no_decay = [p for p in layer.parameters() if getattr(p, '_no_weight_decay', False)]
    decay = [p for p in layer.parameters() if not getattr(p, '_no_weight_decay', False)]
    optimizer = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': 0.1}, {'params': no_decay, 'weight_decay': 0.0}], lr=1e-2,
    )
    x = torch.randn(2, 100, 256, device=device)
    for _ in range(3):
        optimizer.zero_grad()
        layer(x)[0].square().mean().backward()
        optimizer.step()
    for name, rows in decay_rows(layer, taken).items():
        assert torch.equal(rows, frozen[name]), name
    for name, rows in decay_rows(layer, kept).items():
        assert not torch.equal(rows, free[name]), name


def test_rejects_unsupported_inputs():
    layer = KronLSTM(**LAYER_SMALL)
    with pytest.raises(ValueError, match='min_half_life'):
        set_memory_half_life(layer, 1, 1, 100)
    with pytest.raises(ValueError, match='Cannot take'):
        set_memory_half_life(layer, 3, 10, 100, skip=[0, 1])
    with pytest.raises(ValueError, match='pick'):
        set_memory_half_life(layer, 1, 10, 100, pick='random')
    with pytest.raises(ValueError, match='spread'):
        set_memory_half_life(layer, 1, 10, 100, spread='tiers')
