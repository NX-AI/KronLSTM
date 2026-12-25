# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.layers.kronlstm import KronLSTM
from fla.layers.kronlstm_plain import ChunkedKronLSTM, PlainKronLSTM
from fla.models.utils import Cache
from fla.utils import IS_NVIDIA, assert_close, device

LAYER_SMALL = dict(hidden_size=256, num_k_heads=4, num_v_heads=4, k_head_dim=32, v_head_dim=32)
# the layer's switches that change the recurrence or the projections the plain modules rebuild
LAYER_CASES = [
    pytest.param(dict(), id='default'),
    pytest.param(dict(decay_gate='scalar'), id='scalar_gate'),
    pytest.param(dict(use_target_gate=False, decouple_erase=False), id='fixed_target'),
    pytest.param(dict(decouple_erase=False, allow_neg_eigval=True, normalize_v=False, conv_bias=True),
                 id='coupled-neg_eigval-raw_v-conv_bias'),
    pytest.param(dict(use_beta=False, use_output_gate=False), id='no_beta-no_output_gate'),
]


def make_layer(seed: int = 3, **kw) -> KronLSTM:
    torch.manual_seed(seed)
    layer = KronLSTM(**LAYER_SMALL, mode='chunk', layer_idx=0, **kw).eval()
    with torch.no_grad():
        # away from the initial gates, so that every projection matters
        for name in ('b_proj', 'c_proj', 'g_proj'):
            if hasattr(layer, name):
                getattr(layer, name).weight.normal_(std=0.1)
    return layer


def zero_states(layer: KronLSTM, B: int, **kw) -> tuple[torch.Tensor, torch.Tensor]:
    recurrent = torch.zeros(B, layer.num_heads, layer.k_head_dim, layer.v_head_dim, **kw)
    conv = torch.zeros(B, 2 * layer.key_dim + layer.value_dim, layer.conv_size, **kw)
    return recurrent, conv


@pytest.fixture(scope='module', autouse=True)
def ieee_fp32_dots():
    # fp32 `tl.dot` defaults to tf32; the fp32 comparisons against the plain recurrence need ieee
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('TRITON_F32_DEFAULT', 'ieee')
        yield


@pytest.mark.skipif(not IS_NVIDIA, reason='the KronLSTM kernels are validated on NVIDIA GPUs only')
@pytest.mark.parametrize('layer_kw', LAYER_CASES)
def test_plain_matches_the_kernels(layer_kw):
    """Outputs and both final states of the Triton layer, over a prompt and then a continuation from the cache."""
    layer = make_layer(**layer_kw).to(device)
    plain = PlainKronLSTM(layer)
    x = torch.randn(2, 163, 256, device=device)
    recurrent, conv = zero_states(layer, 2, device=device)
    cache = Cache()
    with torch.no_grad():
        for part in (x[:, :100], x[:, 100:]):
            tri = layer(part, past_key_values=cache, use_cache=True)[0]
            ref, recurrent, conv = plain(part, None, recurrent, conv)
            assert_close('o', ref, tri, 2e-3)
            assert_close('recurrent_state', recurrent, cache[0]['recurrent_state'], 2e-3)
            assert_close('conv_state', conv, cache[0]['conv_state'], 1e-5)


@pytest.mark.skipif(not IS_NVIDIA, reason='the KronLSTM kernels are validated on NVIDIA GPUs only')
def test_plain_valid_is_the_padding_mask():
    """Steps masked out, at the end of one row and inside another, against the layer run with the same mask."""
    layer = make_layer().to(device)
    x = torch.randn(3, 90, 256, device=device)
    valid = torch.ones(3, 90, dtype=torch.bool, device=device)
    valid[1, 61:] = False
    valid[2, :17] = False
    with torch.no_grad():
        tri = layer(x, attention_mask=valid.long())[0]
        ref = PlainKronLSTM(layer)(x, valid, *zero_states(layer, 3, device=device))[0]
    assert_close('o', ref[valid], tri[valid], 2e-3)


@pytest.mark.parametrize('layer_kw', LAYER_CASES)
def test_chunked_matches_plain(layer_kw):
    """The closed form over chunks against the token-by-token loop, on a CPU, with a length no chunk divides."""
    layer = make_layer(**layer_kw).double()
    x = torch.randn(2, 77, 256, dtype=torch.float64)
    with torch.no_grad():
        ref, ref_recurrent, ref_conv = PlainKronLSTM(layer)(x[:, :40], None, *zero_states(layer, 2, dtype=x.dtype))
        ref2, _, _ = PlainKronLSTM(layer)(x[:, 40:], None, ref_recurrent, ref_conv)
        out, recurrent, conv = ChunkedKronLSTM(layer, chunk=16)(x[:, :40], *zero_states(layer, 2, dtype=x.dtype))
        out2, _, _ = ChunkedKronLSTM(layer, chunk=8)(x[:, 40:], recurrent, conv)
    assert_close('o', ref, out.double(), 1e-4)
    assert_close('recurrent_state', ref_recurrent, recurrent.double(), 1e-4)
    assert_close('conv_state', ref_conv, conv, 1e-9)
    assert_close('o after resume', ref2, out2.double(), 1e-4)


def test_chunked_exports_to_onnx(tmp_path):
    """The exported graph, run by ONNX Runtime on a CPU, against the module it was exported from."""
    pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    layer = make_layer()
    module = ChunkedKronLSTM(layer, chunk=16)
    x = torch.randn(1, 64, 256)
    recurrent, conv = zero_states(layer, 1)
    recurrent, conv = recurrent + 0.01, conv + 0.01
    path = str(tmp_path / 'kronlstm.onnx')
    torch.onnx.export(module, (x, recurrent, conv), path, input_names=['x', 'recurrent', 'conv'],
                      output_names=['o', 'recurrent_out', 'conv_out'], dynamo=False)
    session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    got = session.run(None, {'x': x.numpy(), 'recurrent': recurrent.numpy(), 'conv': conv.numpy()})
    with torch.no_grad():
        want = module(x, recurrent, conv)
    for name, ref, out in zip(('o', 'recurrent_state', 'conv_state'), want, got):
        assert_close(name, ref, torch.from_numpy(out), 1e-4)


def test_rejects_unsupported_inputs():
    with pytest.warns(UserWarning, match='Short convolution'):
        layer = KronLSTM(**LAYER_SMALL, use_short_conv=False)
    with pytest.raises(ValueError, match='use_short_conv'):
        PlainKronLSTM(layer)
    with pytest.raises(ValueError, match='power of two'):
        ChunkedKronLSTM(make_layer(), chunk=12)


def layer_and_inputs():
    torch.manual_seed(13)
    layer = KronLSTM(hidden_size=32, k_head_dim=16, v_head_dim=16,
                     num_k_heads=2, num_v_heads=2, layer_idx=0).eval()
    x = torch.randn(1, 1, 32).expand(1, 128, 32).contiguous()
    state = torch.zeros(1, 2, 16, 16)
    conv = torch.zeros(1, 96, 4)
    return layer, x, state, conv


@pytest.mark.parametrize('chunk', [16, 32, 64])
@pytest.mark.parametrize('negative,normalize', [(False, True), (True, True), (False, False)])
@torch.no_grad()
def test_repeated_inputs_in_fp32(chunk, negative, normalize):
    layer, x, state, conv = layer_and_inputs()
    layer.allow_neg_eigval, layer.normalize_v = negative, normalize
    # Strong writes and slow decay make the old repeated-squaring inverse lose precision.
    layer.b_proj.weight.zero_()
    if layer.b_proj.bias is not None:
        layer.b_proj.bias.fill_(3.)
    layer.dt_bias.fill_(-9)
    expected = PlainKronLSTM(layer)(x, None, state, conv)
    got = ChunkedKronLSTM(layer, chunk)(x, state, conv)
    for result, reference in zip(got, expected, strict=True):
        torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_padded_stream_continues_from_last_valid_step():
    layer, _, state, conv = layer_and_inputs()
    stream = torch.randn(2, 23, 32)
    state, conv = state.expand(2, -1, -1, -1), conv.expand(2, -1, -1)
    plain = PlainKronLSTM(layer)
    mixer = ChunkedKronLSTM(layer, 16)
    valid = torch.arange(16)[None, :] < torch.tensor([[7], [15]])
    first = stream[:, :16].masked_fill(~valid.unsqueeze(2), float('nan'))
    _, memory, cache = mixer(first, state, conv, valid)
    _, kept, kept_conv = mixer(first, memory, cache, torch.zeros_like(valid))
    torch.testing.assert_close(kept, memory)
    torch.testing.assert_close(kept_conv, cache)
    actual = mixer(stream[:, 16:], kept, kept_conv)
    for i, cut in enumerate([7, 15]):
        row = slice(i, i + 1)
        seq = torch.cat((stream[row, :cut], stream[row, 16:]), dim=1)
        y, rec, hist = plain(seq, None, state[row], conv[row])
        for result, reference in zip(actual, (y[:, cut:], rec, hist), strict=True):
            torch.testing.assert_close(result[row], reference, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_exported_padding_mask_changes_with_inputs(tmp_path):
    ort = pytest.importorskip('onnxruntime')
    pytest.importorskip('onnx')
    layer, x, state, conv = layer_and_inputs()
    mixer = ChunkedKronLSTM(layer, 32).eval()
    x = x[:, :32]
    valid = torch.ones(1, 32, dtype=torch.bool)
    graph = tmp_path / 'masked.onnx'
    names = ['x', 'state', 'conv', 'valid']
    torch.onnx.export(mixer, (x, state, conv, valid), graph, input_names=names,
                      opset_version=17, dynamo=False)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(graph), opts, providers=['CPUExecutionProvider'])
    valid[:, 19:] = False
    padded = x.masked_fill(~valid.unsqueeze(2), float('nan'))
    inputs = [padded, state, conv, valid]
    got = session.run(None, {k: v.numpy() for k, v in zip(names, inputs, strict=True)})
    expected = PlainKronLSTM(layer)(x[:, :19], None, state, conv)
    got[0] = got[0][:, :19]
    for result, reference in zip(got, expected, strict=True):
        torch.testing.assert_close(torch.from_numpy(result), reference, atol=1e-5, rtol=1e-5)
