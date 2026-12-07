# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Memory lengths of chosen KronLSTM heads at initialisation.

The layer draws its decays so that a typical channel keeps a signal for about ten steps. The functions here
start chosen heads at stated half-lives instead, in steps, and can keep them there during training.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from fla.layers.kronlstm import KronLSTM

PICKS = ('longest', 'shortest')
SPREADS = ('channels', 'heads')


@torch.no_grad()
def set_memory_half_life(
    layer: KronLSTM,
    num_heads: int,
    min_half_life: float,
    max_half_life: float,
    pick: str = 'longest',
    spread: str = 'channels',
    skip: Sequence[int] = (),
) -> list[int]:
    """Give `num_heads` heads of a layer decays with half-lives from `min_half_life` to `max_half_life` steps.

    For each head taken, the rate `A_log` becomes 0, `dt_bias` becomes the inverse softplus of
    `ln 2 / half_life`, and the head's rows of the last `f_proj` map become 0. The decay of a channel is then
    `2 ** (-1 / half_life)` per step for every input. All of it stays trainable; see `freeze_memory_half_life`.

    Args:
        layer (KronLSTM):
            The layer to change in place.
        num_heads (int):
            The number of heads to take.
        min_half_life (float):
            The shortest half-life, in steps, above 1.
        max_half_life (float):
            The longest half-life, in steps.
        pick (str, Optional):
            Which heads to take, by the median half-life of their channels at zero input as the layer stands:
            `longest` or `shortest`. Default: `longest`.
        spread (str, Optional):
            `channels` spreads the channels of every head log-uniformly over the whole range.
            `heads` cuts the range into `num_heads` bands of equal log width, one per head,
            the head with the shortest memory taking the shortest band. Default: `channels`.
        skip (Sequence[int], Optional):
            Heads that are never taken. Default: `()`.

    Returns:
        The indices of the heads taken.
    """
    if pick not in PICKS:
        raise ValueError(f"pick=`{pick}` is not one of {PICKS}.")
    if spread not in SPREADS:
        raise ValueError(f"spread=`{spread}` is not one of {SPREADS}.")
    if not 1 < min_half_life <= max_half_life:
        raise ValueError(
            f"Expected 1 < min_half_life <= max_half_life, got {min_half_life} and {max_half_life}.",
        )
    skip = {int(head) for head in skip}
    if not 0 < num_heads <= layer.num_heads - len(skip):
        raise ValueError(
            f"Cannot take {num_heads} heads of a layer with {layer.num_heads} heads, {len(skip)} of them skipped.",
        )

    D = layer.gate_dim // layer.num_heads
    half_life = math.log(2) / (layer.A_log.double().exp()[:, None] * F.softplus(layer.dt_bias.double().view(-1, D)))
    median = half_life.median(1).values
    order = torch.argsort(median, descending=pick == 'longest', stable=True).tolist()
    taken = [head for head in order if head not in skip][:num_heads]
    band = {head: i for i, head in enumerate(sorted(taken, key=lambda head: (median[head].item(), head)))}
    num_bands = num_heads if spread == 'heads' else 1
    edges = torch.linspace(math.log10(min_half_life), math.log10(max_half_life), num_bands + 1, dtype=torch.float64)
    for head in taken:
        i = band[head] if spread == 'heads' else 0
        target = torch.logspace(edges[i].item(), edges[i + 1].item(), D, dtype=torch.float64)
        layer.A_log[head] = 0.0
        layer.dt_bias[head * D:(head + 1) * D] = torch.log(torch.expm1(math.log(2) / target)).float()
        layer.f_proj[-1].weight[head * D:(head + 1) * D] = 0.0
    return taken


def set_memory_tiers(
    layer: KronLSTM,
    tiers: Sequence[tuple[int, float, float]],
    pick: str = 'longest',
    spread: str = 'channels',
) -> list[list[int]]:
    """Apply `set_memory_half_life` once per tier, each tier on heads that no earlier tier took.

    Args:
        layer (KronLSTM):
            The layer to change in place.
        tiers (Sequence[tuple[int, float, float]]):
            `(num_heads, min_half_life, max_half_life)` per tier, in the order they take their heads.
        pick (str, Optional):
            As in `set_memory_half_life`. Default: `longest`.
        spread (str, Optional):
            As in `set_memory_half_life`. Default: `channels`.

    Returns:
        The indices of the heads of each tier. Heads in no tier keep the layer's own initialisation.
    """
    taken, tier_heads = [], []
    for num_heads, min_half_life, max_half_life in tiers:
        tier_heads.append(set_memory_half_life(layer, num_heads, min_half_life, max_half_life, pick, spread, taken))
        taken += tier_heads[-1]
    return tier_heads


def freeze_memory_half_life(layer: KronLSTM, heads: Sequence[int]) -> None:
    """Zero the gradients of the decay parameters of `heads`: `A_log`, `dt_bias` and their `f_proj` rows.

    Only the gradient is masked: the optimizer must leave `A_log` and `dt_bias` out of weight decay, as the
    layer marks them with `_no_weight_decay`. The `f_proj` rows that `set_memory_half_life` zeroed stay zero
    under weight decay. A later call adds its heads to those already frozen.
    """
    frozen = sorted(set(getattr(layer, '_frozen_decay_heads', ())) | {int(head) for head in heads})
    for hook in getattr(layer, '_frozen_decay_hooks', ()):
        hook.remove()
    layer._frozen_decay_heads = frozen
    keep_head = torch.ones(layer.num_heads)
    keep_head[frozen] = 0.0
    keep_channel = keep_head.repeat_interleave(layer.gate_dim // layer.num_heads)

    def masked(keep: torch.Tensor):
        def hook(grad: torch.Tensor) -> torch.Tensor:
            return grad * keep.to(grad).view(-1, *([1] * (grad.dim() - 1)))
        return hook

    layer._frozen_decay_hooks = [
        layer.A_log.register_hook(masked(keep_head)),
        layer.dt_bias.register_hook(masked(keep_channel)),
        layer.f_proj[-1].weight.register_hook(masked(keep_channel)),
    ]
