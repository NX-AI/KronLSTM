# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""TileLang backend for the KronLSTM scans (`scan.py`): `chunk_kronlstm_fwd_h` and `chunk_kronlstm_bwd_dhu`, split
over V into clusters where few (sequence, head) pairs leave SMs idle (`pick_nv`)."""

from __future__ import annotations

import os

import torch

from fla.backends import TileLangBackend, register
from fla.utils import get_device_smem_optin

# one program per (sequence, head) and V tile: 8 warps (TileLang adds its TMA producer warpgroup), two pipeline stages
THREADS = 256
NUM_STAGES = 2

# Thread-block clusters of 2 / 4 programs that are co-resident at one program per SM (cudaOccupancyMaxActiveClusters),
# by the SM count of a compute capability 9.0 device. A split whose clusters do not all fit runs them in waves, so it
# is only taken where they do; other devices keep the unsplit scans.
_MAX_CLUSTERS = {132: {2: 66, 4: 30}}


def pick_nv(n_progs: int, V: int, device) -> int:
    """V tiles per (sequence, head) for `n_progs` (sequence, head) pairs: the largest NV in (4, 2) whose clusters are
    all co-resident, else 1. `FLA_KRONLSTM_VSPLIT=0` (or `1`) keeps the unsplit scans; `2` / `4` force that split."""
    env = os.environ.get('FLA_KRONLSTM_VSPLIT', 'auto')

    def fits(nv: int) -> bool:
        return V % nv == 0 and V // nv in (32, 64, 128)

    if env in ('0', '1'):
        return 1
    if env in ('2', '4'):
        return int(env) if fits(int(env)) else 1
    props = torch.cuda.get_device_properties(device)
    table = _MAX_CLUSTERS.get(props.multi_processor_count) if (props.major, props.minor) == (9, 0) else None
    if table is None:
        return 1
    for nv in (4, 2):
        if fits(nv) and n_progs <= table[nv]:
            return nv
    return 1


def scan_smem_bytes(K: int, V: int, BT: int) -> int:
    """Dynamic shared memory of the larger scan (the backward) with bf16 inputs, plus TileLang's barriers:
    two stages of its five per-chunk tiles and vectors, the state gradient's operand copy, the write operand,
    the row sums' exchange buffers."""
    staged = 3 * BT * K * 2 + 2 * BT * V * 2 + K * 4 + BT * 4
    return NUM_STAGES * staged + K * V * 2 + BT * V * 2 + 4 * BT * 4 + 4 * BT * 4 + 2 * BT * 4 + 2048


def _scan_verifier(k_up: torch.Tensor, v: torch.Tensor, chunk_size: int) -> tuple[bool, str | None]:
    """What both scans share: bf16 inputs with K = V = 128 and 64-token chunks, the shape whose arithmetic order is
    Triton's, and a device whose shared memory holds the tiles."""
    if k_up.dtype != torch.bfloat16:
        return False, 'TileLang scans take bf16 inputs; other dtypes stay on Triton'
    K, V = k_up.shape[-1], v.shape[-1]
    if K != 128 or V != 128:
        return False, f'TileLang scans take K = V = 128, got K={K}, V={V}'
    if chunk_size != 64:
        return False, f'TileLang scans take chunk_size 64, got {chunk_size}'
    if not k_up.is_cuda:
        return False, 'TileLang scans need a CUDA device'
    need = scan_smem_bytes(K, V, chunk_size)
    have = get_device_smem_optin(k_up.device.index or 0)
    if need > have:
        return False, f'TileLang scans need {need // 1024} KB of shared memory per block, the device allows {have // 1024} KB'
    return True, None


@register('kronlstm')
class KronLSTMTileLangBackend(TileLangBackend):

    def chunk_kronlstm_fwd_h_verifier(self, k_up, k_tail, v, gc, Tinv, bs, pay, initial_state, output_final_state,
                                      chunk_size, cu_seqlens=None, chunk_indices=None, chunk_offsets=None):
        return _scan_verifier(k_up, v, chunk_size)

    def chunk_kronlstm_fwd_h(self, k_up, k_tail, v, gc, Tinv, bs, pay, initial_state, output_final_state, chunk_size,
                             cu_seqlens=None, chunk_indices=None, chunk_offsets=None):
        from fla.ops.kronlstm.backends.tilelang.scan import chunk_kronlstm_fwd_h_tilelang
        return chunk_kronlstm_fwd_h_tilelang(k_up, k_tail, v, gc, Tinv, bs, pay, initial_state, output_final_state,
                                             chunk_size, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
                                             chunk_offsets=chunk_offsets)

    def chunk_kronlstm_bwd_dhu_verifier(self, q_up, k_up, k_tail, v, gc, Tinv, bs, do, dv_intra, dht, has_h0, scale,
                                        chunk_size, cu_seqlens=None, chunk_indices=None, chunk_offsets=None):
        return _scan_verifier(k_up, v, chunk_size)

    def chunk_kronlstm_bwd_dhu(self, q_up, k_up, k_tail, v, gc, Tinv, bs, do, dv_intra, dht, has_h0, scale, chunk_size,
                               cu_seqlens=None, chunk_indices=None, chunk_offsets=None):
        from fla.ops.kronlstm.backends.tilelang.scan import chunk_kronlstm_bwd_dhu_tilelang
        return chunk_kronlstm_bwd_dhu_tilelang(q_up, k_up, k_tail, v, gc, Tinv, bs, do, dv_intra, dht, has_h0, scale,
                                               chunk_size, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
                                               chunk_offsets=chunk_offsets)


__all__ = ['NUM_STAGES', 'THREADS', 'KronLSTMTileLangBackend', 'pick_nv', 'scan_smem_bytes']
