# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""The KronLSTM layer in plain PyTorch, for running a trained layer on a CPU and for ONNX export.

`KronLSTM` runs Triton kernels, which neither run on a CPU nor export to ONNX. The modules here hold a trained
layer and compute the same forward from its weights with ordinary tensor operations: the short convolution,
the recurrence of `naive_recurrent_kronlstm`, and the gated output norm. The memory and the convolution cache
are passed in and returned as tensors. They are for inference and tests; training stays with the kernels.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class PlainKronLSTM(nn.Module):
    """A `KronLSTM` layer's forward, token by token, in plain PyTorch.

    The module holds the layer itself, so the weights are the trained ones and nothing is copied.

    Args:
        layer (KronLSTM):
            The layer to read. It must use the short convolution.

    `forward(x, valid, recurrent, conv)` takes the inputs `[B, T, hidden_size]`, an optional boolean `[B, T]`
    mask, the memory `[B, H, K, V]` and the convolution cache `[B, 2 * key_dim + value_dim, conv_size]`, both
    zero at the start of a sequence, and returns the outputs with the two updated states. A step whose `valid`
    is false leaves both states as they were, as the layer's padding mask does by packing; its output is not
    meaningful.
    """

    def __init__(self, layer: nn.Module) -> None:
        super().__init__()
        if not layer.use_short_conv:
            raise ValueError("PlainKronLSTM reads layers with `use_short_conv=True` only.")
        self.layer = layer

    def project(self, x: torch.Tensor, valid: torch.Tensor | None, conv: torch.Tensor):
        """The layer's inputs to the recurrence: `q, k, v, beta, g, target_gate` and the new convolution cache."""
        layer = self.layer
        batch, steps, _ = x.shape
        heads, kd, vd = layer.num_heads, layer.k_head_dim, layer.v_head_dim
        qkv = layer.qkv_proj(x)
        weight = layer.qkv_conv1d.weight[:, 0, :]  # (D, W)
        bias = layer.qkv_conv1d.bias
        if valid is None:
            # Every step is read: one causal depthwise convolution over the cached inputs and the chunk.
            width = weight.size(-1)
            seq = torch.cat([conv[:, :, 1:], qkv.transpose(1, 2)], dim=2)
            mixed = F.conv1d(seq, weight.unsqueeze(1), bias, groups=weight.size(0))
            conv = seq[:, :, -width:]
            qkv = F.silu(mixed).transpose(1, 2)
        else:
            outs = []
            for t in range(steps):
                shifted = torch.cat([conv[:, :, 1:], qkv[:, t].unsqueeze(-1)], dim=2)
                y = (shifted * weight).sum(-1)
                if bias is not None:
                    y = y + bias
                outs.append(F.silu(y))
                conv = torch.where(valid[:, t].view(-1, 1, 1), shifted, conv)
            qkv = torch.stack(outs, dim=1)
        q, k, v = qkv.split((layer.key_dim, layer.key_dim, layer.value_dim), dim=-1)
        q = F.normalize(q.reshape(batch, steps, heads, kd), dim=-1)
        k = F.normalize(k.reshape(batch, steps, heads, kd), dim=-1)
        v = v.reshape(batch, steps, heads, vd)
        if layer.normalize_v:
            v = F.normalize(v, dim=-1)
        beta = layer.b_proj(x).sigmoid() if layer.use_beta else x.new_ones(batch, steps, heads)
        g = F.softplus(layer.f_proj(x).float() + layer.dt_bias)
        if layer.decay_gate == "vector":
            # reshape with sizes, not unsqueeze(-1): the TorchScript exporter can give that unsqueeze the wrong axis
            a_log = layer.A_log.float()
            g = -a_log.exp().reshape(*(int(s) for s in a_log.shape), 1) * g.reshape(batch, steps, heads, kd)
        else:
            g = (-layer.A_log.float().exp() * g).unsqueeze(3)                  # [B, T, H, 1]
        target_gate = layer.c_proj(x).float().sigmoid() if layer.use_target_gate else None
        if layer.decouple_erase and target_gate is None:
            raise ValueError("decouple_erase needs the target gate")
        return q, k, v, beta, g, target_gate, conv

    def output(self, o: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """The gated RMSNorm and the output projection over the recurrence's `[B, T, H, V]` reading."""
        layer = self.layer
        batch, steps, heads, vd = o.shape
        norm = layer.o_norm
        o = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + norm.eps)
        if norm.weight is not None:
            o = o * norm.weight
        if layer.use_output_gate:
            o = o * torch.sigmoid(layer.g_proj(x).reshape(batch, steps, heads, vd))
        return layer.o_proj(o.reshape(batch, steps, heads * vd))

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None, recurrent: torch.Tensor, conv: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.layer
        steps = x.size(1)
        kd = layer.k_head_dim
        q, k, v, beta, g, target_gate, conv = self.project(x, valid, conv)

        # naive_recurrent_kronlstm, step for step
        beta_max_scaler = 2.0 if layer.allow_neg_eigval else 1.0
        scale = kd ** -0.5
        v_norm = (v * v).sum(-1)
        beta_max = beta_max_scaler / v_norm.clamp_min(1e-18)
        beta_star = beta_max * beta
        state = recurrent
        outs = []
        for t in range(steps):
            b_q, b_k, b_v = q[:, t], k[:, t], v[:, t]
            decayed = state * g[:, t].exp().unsqueeze(-1)
            b_y = ((b_k.unsqueeze(-1) * decayed).sum(-2) * b_v).sum(-1)
            if layer.decouple_erase:
                b_u = beta_max[:, t] * (v_norm[:, t] * target_gate[:, t]) - beta_star[:, t] * b_y
            elif target_gate is not None:
                b_u = beta_star[:, t] * (v_norm[:, t] * target_gate[:, t] - b_y)
            else:
                b_u = beta_star[:, t] * (v_norm[:, t] - b_y)
            updated = decayed + b_u[..., None, None] * b_k.unsqueeze(-1) * b_v.unsqueeze(-2)
            outs.append(((b_q * scale).unsqueeze(-1) * updated).sum(-2))
            state = updated if valid is None else torch.where(valid[:, t].view(-1, 1, 1, 1), updated, state)
        return self.output(torch.stack(outs, dim=1), x), state, conv


def write_coefficients(layer: nn.Module, v: torch.Tensor, beta: torch.Tensor, target_gate: torch.Tensor | None
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """`(a, b)` with the recurrence's write `u_t = a_t - b_t y_t`, per step and head."""
    beta_max = (2.0 if layer.allow_neg_eigval else 1.0) / (v * v).sum(-1).clamp_min(1e-18)
    v_norm = (v * v).sum(-1)
    beta_star = beta_max * beta
    if layer.decouple_erase:
        return beta_max * v_norm * target_gate, beta_star
    if target_gate is not None:
        return beta_star * v_norm * target_gate, beta_star
    return beta_star * v_norm, beta_star


class ChunkedKronLSTM(PlainKronLSTM):
    """The same forward over a whole sequence, `chunk` steps at a time with matrix products.

    `PlainKronLSTM` loops over steps, and an exported graph unrolls that loop, so it grows with the sequence.
    Every write of the recurrence is rank one along `k_t v_t^T` with a scalar strength, `S_t = D_t S_{t-1} +
    u_t k_t v_t^T` with `u_t = a_t - b_t y_t` and `y_t = k_t^T D_t S_{t-1} v_t`, so within a chunk the
    strengths solve one unit lower-triangular system,

        (I + diag(b) M) u = a - b * y0,   M_ts = (k_t^T Gamma_{s->t} k_s) (v_t . v_s) for s < t,

    where `Gamma_{s->t}` is the decay from step `s` to `t` and `y0` is what the chunk's starting memory
    contributes. Forward substitution across all chunks avoids the large cancelling powers
    of the strictly lower triangle in a repeated-squaring inverse.

    Args:
        layer (KronLSTM):
            The layer to read. It must use the short convolution.
        chunk (int, Optional):
            The number of steps solved together, a power of two. Default: 16.

    `forward(x, recurrent, conv, valid=None)` reads every step by default. For external
    padding, pass a boolean `[B, T]` mask. A false step leaves the memory and convolution
    cache unchanged. Only outputs at valid steps are meaningful. For streaming ONNX,
    export with the mask as a fourth input and use it for the final partial block.
    """

    def __init__(self, layer: nn.Module, chunk: int = 16) -> None:
        super().__init__(layer)
        if chunk < 2 or chunk & (chunk - 1):
            raise ValueError(f"chunk must be a power of two, got {chunk}")
        self.chunk = chunk

    def forward(self, x: torch.Tensor, recurrent: torch.Tensor, conv: torch.Tensor,  # type: ignore[override]
                valid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.layer
        # the length as a Python int: an exported graph then reads a fixed length with constant chunk shapes
        steps = int(x.shape[1])
        if valid is not None:
            x = x.masked_fill(~valid.unsqueeze(2), 0.0)
        q, k, v, beta, g, target_gate, conv = self.project(x, valid, conv)
        a, b = write_coefficients(layer, v, beta, target_gate)
        if valid is not None:
            # Padded tokens neither decay the incoming memory nor write into it.
            skip = ~valid.unsqueeze(2)
            g = g.masked_fill(skip.unsqueeze(3), 0.0)
            a, b = a.masked_fill(skip, 0.0), b.masked_fill(skip, 0.0)
        q = q * layer.k_head_dim ** -0.5
        c = self.chunk
        n = -(-steps // c)
        pad = n * c - steps

        # no squeeze or unsqueeze: the TorchScript exporter turns a squeeze of an unknown dim into an If node
        def chunks(t: torch.Tensor) -> torch.Tensor:  # [B, T, H, ...] -> [B, H, N, C, ...]
            t = t.float()
            if pad:
                t = F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad))
            t = t.reshape(-1, n, c, *(int(s) for s in t.shape[2:]))
            return t.movedim(3, 1)

        q, k, v, g = chunks(q), chunks(k), chunks(v), chunks(g)
        a, b = chunks(a), chunks(b)                                          # [B, H, N, C]
        G = g.cumsum(3)                                                     # [B, H, N, C, Kg]
        upper = torch.ones(c, c, dtype=torch.bool, device=x.device).triu(1)
        # positive dims throughout: the TorchScript exporter can resolve a negative dim against a stale rank
        diff = (G.unsqueeze(4) - G.unsqueeze(3)).masked_fill(upper.unsqueeze(2), float("-inf"))
        decay = diff.exp()                                                  # Gamma_{s->t}, zero for s > t
        if decay.size(-1) == 1:
            kk = (k @ k.transpose(3, 4)) * decay.select(5, 0)
            qk = (q @ k.transpose(3, 4)) * decay.select(5, 0)
        else:
            kk = torch.einsum("bhntd,bhnsd,bhntsd->bhnts", k, k, decay)
            qk = torch.einsum("bhntd,bhnsd,bhntsd->bhnts", q, k, decay)
        strict = upper.transpose(0, 1)                                      # s < t
        m = kk * (v @ v.transpose(3, 4)) * strict
        nil = -b.unsqueeze(4) * m                                          # strictly lower, nilpotent
        eye = torch.eye(c, dtype=nil.dtype, device=x.device)
        # Solve (I - nil) R = I one row at a time. Each product spans all heads and chunks.
        inverse = eye[:1] + nil[:, :, :, :1, :]
        for j in range(1, c):
            row = eye[j:j + 1] + nil[:, :, :, j:j + 1, :j] @ inverse
            inverse = torch.cat((inverse, row), dim=3)
        state = recurrent.float()
        outs = []
        for i in range(n):
            gi, ki, vi = G[:, :, i], k[:, :, i], v[:, :, i]
            y0 = torch.einsum("bhck,bhkv,bhcv->bhc", ki * gi.exp(), state, vi)
            u = (inverse[:, :, i] @ (a[:, :, i] - b[:, :, i] * y0).unsqueeze(3)).squeeze(3)
            o = (q[:, :, i] * gi.exp()) @ state + (qk[:, :, i] * u.unsqueeze(2)) @ vi
            last = gi[:, :, c - 1:c]                                        # [B, H, 1, Kg]
            written = ki * (last - gi).exp() * u.unsqueeze(3)              # [B, H, C, K]
            state = last.transpose(2, 3).exp() * state + written.transpose(2, 3) @ vi
            outs.append(o)
        o = torch.stack(outs, dim=2).reshape(-1, layer.num_heads, n * c, layer.v_head_dim)[:, :, :steps]
        return self.output(o.transpose(1, 2).to(x.dtype), x), state, conv


