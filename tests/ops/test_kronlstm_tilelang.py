# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""The TileLang scans behind `chunk_kronlstm` (`fla/ops/kronlstm/backends/tilelang`): the verifier's decisions, the
unsplit routed op against the Triton path (bitwise, with the Triton scans on a pipelined config) and the float64
reference, and the V split (`pick_nv`): deterministic, with the unsplit scans' error against float64, dense and packed,
with the states' gradients."""

import os
from contextlib import contextmanager
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.runtime.autotuner import Autotuner

from fla.ops.kronlstm import chunk_kronlstm, naive_chunk_kronlstm
from fla.ops.kronlstm.backends.tilelang import KronLSTMTileLangBackend, pick_nv
from fla.utils import IS_NVIDIA, device

_ROUTED = KronLSTMTileLangBackend.is_available() and os.environ.get('FLA_DISABLE_BACKEND_DISPATCH') != '1' \
    and os.environ.get('FLA_TILELANG', '1') != '0'
requires_route = pytest.mark.skipif(not _ROUTED, reason='TileLang backend not available or dispatch disabled')
pytestmark = pytest.mark.skipif(not IS_NVIDIA, reason='the KronLSTM kernels are validated on NVIDIA GPUs only')


def rel(x, y):
    x, y = x.double(), y.double()
    return ((x - y).norm() / y.norm().clamp_min(1e-300)).item()


def bits(x):
    return x.view(torch.int16) if x.element_size() == 2 else x.view(torch.int32)


def test_verifier():
    b = KronLSTMTileLangBackend()
    k = torch.empty(2, 128, 4, 128, dtype=torch.bfloat16, device=device)
    v = torch.empty(2, 128, 4, 128, dtype=torch.bfloat16, device=device)
    ok, _ = b.chunk_kronlstm_fwd_h_verifier(k, k, v, None, None, None, None, None, False, 64)
    assert ok == (torch.cuda.get_device_properties(0).shared_memory_per_block_optin >= 220 * 1024)
    assert not b.chunk_kronlstm_fwd_h_verifier(k.float(), k, v.float(), None, None, None, None, None, False, 64)[0]
    assert not b.chunk_kronlstm_fwd_h_verifier(k.half(), k, v.half(), None, None, None, None, None, False, 64)[0]
    assert not b.chunk_kronlstm_fwd_h_verifier(k, k, v, None, None, None, None, None, False, 32)[0]
    k64, v64 = k[..., :64].contiguous(), v[..., :64].contiguous()
    assert not b.chunk_kronlstm_fwd_h_verifier(k64, k64, v, None, None, None, None, None, False, 64)[0]
    assert not b.chunk_kronlstm_bwd_dhu_verifier(k, k, k, v64, None, None, None, v64, v64, None, False, 1.0, 64)[0]


def inputs(B, T, H, seed, N=None):
    torch.manual_seed(seed)
    d = dict(device=device, dtype=torch.float64)
    return dict(q=F.normalize(torch.randn(B, T, H, 128, **d), dim=-1), k=F.normalize(torch.randn(B, T, H, 128, **d), dim=-1),
                v=F.normalize(torch.randn(B, T, H, 128, **d), dim=-1), beta=torch.rand(B, T, H, **d) * 0.9 + 0.05,
                g=-(torch.rand(B, T, H, 128, **d) * 0.9 + 0.1) * 0.3, ct=torch.sigmoid(torch.randn(B, T, H, **d) * 5),
                S0=torch.randn(N or B, H, 128, 128, **d) * 0.1, do=torch.randn(B, T, H, 128, **d),
                dS=torch.randn(N or B, H, 128, 128, **d) * 0.1)


def run(x, dtype, cu=None):
    """The chunk op in `dtype` (fp64 leaves rounded to it), output + final state + every input gradient."""
    names = ['q', 'k', 'v', 'beta', 'g', 'ct', 'S0']
    L = {n: x[n].to(torch.float32 if n in ('ct', 'S0') else dtype).detach().clone().requires_grad_(True) for n in names}
    o, S = chunk_kronlstm(L['q'], L['k'], L['v'], L['g'], L['beta'], target_gate=L['ct'], decouple_erase=True,
                          allow_neg_eigval=True, initial_state=L['S0'], output_final_state=True, cu_seqlens=cu)
    loss = (o.double() * x['do']).sum() + (S.double() * x['dS']).sum()
    return [o.detach(), S.detach()] + [g.detach() for g in torch.autograd.grad(loss, list(L.values()))]


def gold(x, dtype, cu=None):
    names = ['q', 'k', 'v', 'beta', 'g', 'ct', 'S0']
    L = {n: x[n].to(torch.float32 if n in ('ct', 'S0') else dtype).double().detach().requires_grad_(True) for n in names}
    segs = [(0, x['q'].shape[1])] if cu is None else [(int(cu[i]), int(cu[i + 1])) for i in range(len(cu) - 1)]
    os_, Ss = [], []
    for i, (s, e) in enumerate(segs):
        S0 = L['S0'] if cu is None else L['S0'][i:i + 1]
        o, S = naive_chunk_kronlstm(L['q'][:, s:e], L['k'][:, s:e], L['v'][:, s:e], L['g'][:, s:e], L['beta'][:, s:e],
                                    target_gate=L['ct'][:, s:e], decouple_erase=True, allow_neg_eigval=True,
                                    initial_state=S0, output_final_state=True, chunk_size=64)
        os_.append(o)
        Ss.append(S)
    o, S = torch.cat(os_, 1), torch.cat(Ss, 0)
    loss = (o * x['do']).sum() + (S * x['dS']).sum()
    return [o.detach(), S.detach()] + [g.detach() for g in torch.autograd.grad(loss, list(L.values()))]


@contextmanager
def triton_scans_pipelined():
    """The Triton scans on one pipelined config (num_stages >= 2, the autotuner's pick on an H100): their arithmetic
    order is the TileLang scans', while num_stages = 1 sums the row reductions in another order."""
    from fla.ops.kronlstm import chunk_bwd, chunk_fwd
    tuners = []
    for kernel in (chunk_fwd.chunk_kronlstm_fwd_kernel_h, chunk_bwd.chunk_kronlstm_bwd_kernel_dhu):
        while not isinstance(kernel, Autotuner):
            kernel = kernel.fn
        tuners.append((kernel, kernel.configs))
        kernel.configs = [triton.Config({}, num_warps=8, num_stages=2)]
    try:
        yield
    finally:
        for kernel, configs in tuners:
            kernel.configs = configs


NAMES = ['o', 'S', 'dq', 'dk', 'dv', 'dbeta', 'dg', 'dct', 'dS0']


@requires_route
@pytest.mark.parametrize('packing', ['dense', 'dense-padded', 'varlen'])
def test_routed_op_matches_triton_bitwise(packing):
    """Dispatch on and off: the unsplit TileLang scans run, and the op's output, final state and gradients are bitwise
    the Triton path's; both sit where the float64 chunk reference puts them."""
    if packing == 'varlen':
        cu = torch.tensor([0, 100, 740, 804, 805, 1536], dtype=torch.int32, device=device)
        x = inputs(1, 1536, 3, seed=1, N=5)
    else:
        cu, x = None, inputs(2, 1024 if packing == 'dense' else 1000, 3, seed=2)
    from fla.ops.kronlstm.backends.tilelang import scan as tl_scan
    fwd_tl, bwd_tl = tl_scan.chunk_kronlstm_fwd_h_tilelang, tl_scan.chunk_kronlstm_bwd_dhu_tilelang
    with triton_scans_pipelined():
        with mock.patch.object(tl_scan, 'chunk_kronlstm_fwd_h_tilelang', wraps=fwd_tl) as fwd, \
                mock.patch.object(tl_scan, 'chunk_kronlstm_bwd_dhu_tilelang', wraps=bwd_tl) as bwd, \
                mock.patch.dict(os.environ, {'FLA_KRONLSTM_VSPLIT': '0'}):
            routed = run(x, torch.bfloat16, cu)
            calls = [fwd.call_count, bwd.call_count]
        with mock.patch.dict(os.environ, {'FLA_TILELANG': '0'}):
            triton_path = run(x, torch.bfloat16, cu)
    assert calls == [1, 1], f'TileLang scans ran {calls} times'
    ref = gold(x, torch.bfloat16, cu)
    for n, a, b, g in zip(NAMES, routed, triton_path, ref):
        assert torch.equal(bits(a), bits(b)), f'{n}: tilelang vs triton {rel(a, b):.2e}, {int((a != b).sum())} elements differ'
        assert rel(a, g) < 2e-2, f'{n}: {rel(a, g):.2e} against float64'


@requires_route
def test_other_inputs_stay_on_triton():
    """fp32 inputs (Triton's `TRITON_F32_DEFAULT` policy) and K = V = 64 keep the Triton scans."""
    from fla.ops.kronlstm.backends.tilelang import scan as tl_scan
    x = inputs(1, 256, 2, seed=3)
    with mock.patch.object(tl_scan, 'chunk_kronlstm_fwd_h_tilelang', wraps=tl_scan.chunk_kronlstm_fwd_h_tilelang) as fwd:
        run(x, torch.float32)
        q, k, v = (F.normalize(x[n][..., :64], dim=-1).bfloat16() for n in ('q', 'k', 'v'))
        chunk_kronlstm(q, k, v, x['g'][..., :64].float(), x['beta'].bfloat16(), target_gate=x['ct'].float(),
                       decouple_erase=True)
    assert fwd.call_count == 0


def test_pick_nv():
    """`FLA_KRONLSTM_VSPLIT` 0 / 1 keeps the unsplit scans and 2 / 4 force a split (if the tiles are 32, 64 or 128
    wide); unset, an H100 SXM splits as far as all clusters are co-resident (4 up to 30 pairs, 2 up to 66)."""
    with mock.patch.dict(os.environ, {'FLA_KRONLSTM_VSPLIT': '0'}):
        assert pick_nv(1, 128, device) == 1
    with mock.patch.dict(os.environ, {'FLA_KRONLSTM_VSPLIT': '4'}):
        assert pick_nv(1000, 128, device) == 4
        assert pick_nv(1, 64, device) == 1
    with mock.patch.dict(os.environ, {'FLA_KRONLSTM_VSPLIT': '2'}):
        assert pick_nv(1000, 64, device) == 2
    env = {k: v for k, v in os.environ.items() if k != 'FLA_KRONLSTM_VSPLIT'}
    with mock.patch.dict(os.environ, env, clear=True):
        props = torch.cuda.get_device_properties(0)
        if (props.major, props.minor, props.multi_processor_count) == (9, 0, 132):
            assert [pick_nv(n, 128, device) for n in (16, 30, 31, 66, 67)] == [4, 4, 2, 2, 1]
        else:
            assert pick_nv(1, 128, device) == 1


@requires_route
@pytest.mark.parametrize('nv', ['2', '4'])
@pytest.mark.parametrize('packing', ['dense', 'dense-padded', 'varlen'])
def test_split_op_matches_float64(nv, packing):
    """The V-split scans (forced NV): two runs bitwise equal, rounding-level away from the unsplit scans, and every
    output and gradient as close to the float64 chunk reference as the unsplit scans' (within 2%)."""
    if packing == 'varlen':
        cu = torch.tensor([0, 100, 740, 804, 805, 1536], dtype=torch.int32, device=device)
        x = inputs(1, 1536, 3, seed=1, N=5)
    else:
        cu, x = None, inputs(2, 1024 if packing == 'dense' else 1000, 3, seed=2)
    from fla.ops.kronlstm.backends.tilelang import scan as tl_scan
    with mock.patch.object(tl_scan, 'chunk_kronlstm_fwd_h_tilelang', wraps=tl_scan.chunk_kronlstm_fwd_h_tilelang) as fwd, \
            mock.patch.dict(os.environ, {'FLA_KRONLSTM_VSPLIT': nv}):
        split = run(x, torch.bfloat16, cu)
        again = run(x, torch.bfloat16, cu)
    assert fwd.call_count == 2
    with mock.patch.dict(os.environ, {'FLA_KRONLSTM_VSPLIT': '0'}):
        unsplit = run(x, torch.bfloat16, cu)
    ref = gold(x, torch.bfloat16, cu)
    for n, a, b, c, g in zip(NAMES, split, again, unsplit, ref):
        assert torch.equal(bits(a), bits(b)), f'{n}: two split runs differ in {int((a != b).sum())} elements'
        assert rel(a, c) < 1e-3, f'{n}: split vs unsplit {rel(a, c):.2e}'
        assert rel(a, g) <= 1.02 * rel(c, g) + 1e-7, f'{n}: {rel(a, g):.3e} against float64, unsplit {rel(c, g):.3e}'
