# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from fla.layers.kronlstm import KronLSTM

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.utils import Cache


def reverse_cu_seqlens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    """Return the boundaries of a packed batch after it is flipped along the token axis.

    Flipping reverses the order of the sequences and each sequence in place,
    so the boundaries become `total - cu_seqlens` in reverse order.
    """
    return (cu_seqlens[-1] - cu_seqlens.flip(0)).to(cu_seqlens.dtype)


class BiKronLSTM(nn.Module):
    """Two KronLSTM scans, one over the sequence and one over its reverse, with their outputs summed.

    The erase term makes the memory depend on the order of the writes, so the backward direction needs a scan
    of its own over the flipped input. Padded and packed inputs are flipped per sequence: no sequence reads
    its neighbour in either direction.

    Args:
        tie_directions (bool, Optional):
            Whether both scans share one layer's weights. Default: `False`.
        **kwargs:
            The arguments of `KronLSTM`, used for both directions.
    """

    def __init__(self, tie_directions: bool = False, **kwargs) -> None:
        super().__init__()
        self.tie_directions = tie_directions
        self.forward_layer = KronLSTM(**kwargs)
        self.backward_layer = None if tie_directions else KronLSTM(**kwargs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, None, None]:
        """Args:
            hidden_states (torch.Tensor):
                Inputs of shape `[B, T, hidden_size]`, or `[1, total_tokens, hidden_size]` with `cu_seqlens`.
            attention_mask (torch.Tensor, Optional):
                A `[B, T]` 0/1 padding mask. Default: `None`.
            past_key_values (Cache, Optional):
                Unsupported: a backward scan cannot be continued from a cache. Default: `None`.
            use_cache (bool, Optional):
                Unsupported, as `past_key_values`. Default: `False`.
            output_attentions (bool, Optional):
                Unused: no attention weights are returned. Default: `False`.
            cu_seqlens (torch.LongTensor, Optional):
                Cumulative sequence lengths of shape `[N + 1]` for variable-length inputs packed along `T`;
                the batch size must then be 1. Passed through `kwargs`. Default: `None`.
        """
        if past_key_values is not None or use_cache:
            raise ValueError("BiKronLSTM reads whole sequences and does not support a cache.")
        cu_seqlens = kwargs.get('cu_seqlens')
        backward_layer = self.forward_layer if self.backward_layer is None else self.backward_layer
        o_fwd = self.forward_layer(hidden_states, attention_mask=attention_mask, cu_seqlens=cu_seqlens)[0]
        o_bwd = backward_layer(
            hidden_states.flip(1),
            attention_mask=None if attention_mask is None else attention_mask.flip(1),
            cu_seqlens=None if cu_seqlens is None else reverse_cu_seqlens(cu_seqlens),
        )[0]
        return o_fwd + o_bwd.flip(1), None, None
