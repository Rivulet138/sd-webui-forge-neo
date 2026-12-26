"""Offline CPU execution of Reference and Sparse production definitions.

Only startup, VAE/model storage and attention/sampling boundaries are replaced.
Tensor operations, callback registration, dispatch and recovery run production code.
"""

import copy
import logging
import re
import socket
from types import SimpleNamespace

import pytest
import torch
from test_builtin_function_contracts import definitions

PREFIX = "extensions-builtin/"


@pytest.fixture(autouse=True)
def cpu_offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Reference/Sparse contracts attempted network or CUDA initialization")

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "init", forbidden)
    monkeypatch.setattr(torch.Tensor, "cuda", forbidden)


class ModelBoundary:
    """Clone option containers as the production patcher does, without a model."""

    def __init__(self):
        self.model_options = {"transformer_options": {}}
        self.model = SimpleNamespace(predictor=SimpleNamespace(percent_to_sigma=lambda p: 10 * (1 - p)))

    def clone(self):
        result = copy.copy(self)
        result.model_options = copy.deepcopy(self.model_options)
        return result

    def add_block_modifier(self, callback):
        self.block = callback

    def add_conditioning_modifier(self, callback):
        self.conditioning = callback

    def set_model_replace_all(self, callback, name):
        assert name == "attn1"
        self.attn = callback


class VAEBoundary:
    def __init__(self):
        self.inputs = []
        self.first_stage_model = SimpleNamespace(process_in=lambda x: x * 2)

    def encode(self, image):
        self.inputs.append(image.clone())
        return image.movedim(-1, 1)


def process(unet=None, sdxl=False):
    return SimpleNamespace(seeds=[41], sd_model=SimpleNamespace(
        is_sdxl=sdxl, forge_objects=SimpleNamespace(unet=unet or ModelBoundary(), vae=VAEBoundary())))


@pytest.fixture
def reference():
    calls = []

    def attention(q, k, v, heads, mask):
        assert heads == 1 and mask is None
        calls.append((q.clone(), k.clone(), v.clone()))
        return torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1) @ v

    api = definitions(PREFIX + "forge_preprocessor_reference/scripts/forge_reference.py",
                      ["sdp", "adain", "zero_cat", "PreprocessorReference"],
                      torch=torch, Preprocessor=object, PreprocessorParameter=lambda **kw: SimpleNamespace(**kw),
                      attention=SimpleNamespace(attention_function=attention), sampling_function_inner=None)
    return api, calls


def install_reference(api, *, sdxl=False, attn=True, adain=True, weight=2, fidelity=0.5):
    ref = api.PreprocessorReference("cpu", use_attn=attn, use_adain=adain)
    p = process(sdxl=sdxl)
    source = p.sd_model.forge_objects.unet
    image = torch.arange(8.).reshape(2, 1, 2, 2)
    mask = object()
    unit = SimpleNamespace(weight=weight, threshold_a=fidelity, guidance_start=0.2, guidance_end=0.8)
    result = ref.process_before_every_sampling(p, image, mask, unit=unit)
    assert result[0] is image and result[1] is mask
    assert source.model_options == {"transformer_options": {}} and not hasattr(source, "attn")
    return ref, p, p.sd_model.forge_objects.unet, image


def options(flags=(0, 1), batch=2, sigma=5.):
    cond = [i * batch + j for i, flag in enumerate(flags) if flag == 0 for j in range(batch)]
    uncond = [i * batch + j for i, flag in enumerate(flags) if flag != 0 for j in range(batch)]
    return dict(block=("input", 0), block_index=0, sigmas=torch.tensor([sigma]), n_heads=1,
                cond_indices=cond, uncond_indices=uncond, cond_or_uncond=list(flags))


@pytest.mark.parametrize("sigma,active", [(8.1, False), (8., True), (5., True), (2., True), (1.9, False)])
def test_reference_conditioning_schedule_seed_vae_and_passthrough(reference, monkeypatch, sigma, active):
    api, _ = reference
    ref, p, model, image = install_reference(api)
    torch.testing.assert_close(p.sd_model.forge_objects.vae.inputs[0], image.movedim(1, -1))
    calls = []

    def sample(*args):
        assert ref.is_recording_style
        calls.append(args)

    monkeypatch.setitem(model.conditioning.__globals__, "sampling_function_inner", sample)
    x = torch.zeros_like(image)
    args = (object(), x, torch.tensor([sigma]), object(), object(), 7., {"keep": object()}, 99)
    state = torch.random.get_rng_state().clone()
    result = model.conditioning(*args)
    assert all(a is b for a, b in zip(args, result))
    assert len(calls) == int(active) and not ref.is_recording_style
    assert torch.equal(state, torch.random.get_rng_state())
    if active:
        expected = image * 2 + torch.randn(x.shape, generator=torch.Generator().manual_seed(42)) * sigma
        torch.testing.assert_close(calls[0][1], expected)
        assert calls[0][5] == 1 and calls[0][6] is args[6] and calls[0][7] == 99


def test_reference_exception_clears_partial_recording_and_can_retry(reference, monkeypatch):
    api, _ = reference
    ref, _, model, image = install_reference(api)

    def fail(*args):
        ref.recorded_h["partial"] = torch.ones(1)
        ref.recorded_attn1["partial"] = torch.ones(1)
        raise RuntimeError("reference forward failed")

    monkeypatch.setitem(model.conditioning.__globals__, "sampling_function_inner", fail)
    args = (object(), image, torch.tensor([5.]), None, [], 7., {}, 0)
    with pytest.raises(RuntimeError, match="reference forward failed"):
        model.conditioning(*args)
    assert not ref.is_recording_style
    assert ref.recorded_h == ref.recorded_attn1 == {}
    monkeypatch.setitem(model.conditioning.__globals__, "sampling_function_inner", lambda *a: None)
    model.conditioning(*args)
    assert not ref.is_recording_style


@pytest.mark.parametrize("sdxl", [False, True])
@pytest.mark.parametrize("fidelity", [0., 0.5, 1.])
@pytest.mark.parametrize("flags", [(0, 1), (1, 0), (0,), (1,)])
def test_reference_adain_record_replay_cfg_and_sdxl(reference, sdxl, fidelity, flags):
    api, _ = reference
    ref, _, model, _ = install_reference(api, sdxl=sdxl, fidelity=fidelity)
    style = torch.arange(8.).reshape(2, 1, 2, 2) * 3 + 10
    opt = options(flags)
    ref.is_recording_style = True
    assert model.block(style, "after", opt) is style
    ref.is_recording_style = False
    x = torch.arange(len(flags) * 8.).reshape(len(flags) * 2, 1, 2, 2)
    actual = model.block(x, "after", opt)
    expected = x.clone()
    scale = fidelity ** 3 if sdxl else fidelity
    for i, flag in enumerate(flags):
        part = x[2 * i:2 * i + 2]
        std, mean = torch.std_mean(part, dim=(2, 3), keepdim=True, correction=0)
        target_std, target_mean = torch.std_mean(style, dim=(2, 3), keepdim=True, correction=0)
        adapted = (part - mean) / std * target_std + target_mean
        expected[2 * i:2 * i + 2] = adapted if flag == 0 else adapted + (part - adapted) * scale
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("flags", [(0, 1), (1, 0), (0,), (1,)])
@pytest.mark.parametrize("fidelity", [0., 0.5, 1.])
def test_reference_attention_record_replay_and_empty_cfg_side(reference, flags, fidelity):
    api, calls = reference
    ref, _, model, _ = install_reference(api, fidelity=fidelity)
    opt = options(flags)
    style = torch.arange(8.).reshape(2, 2, 2) / 10
    ref.is_recording_style = True
    model.attn(style, style + 1, style + 2, opt)
    ref.is_recording_style = False
    x = torch.arange(len(flags) * 8.).reshape(len(flags) * 2, 2, 2) / 5
    actual = model.attn(x, x + 1, x + 2, opt)
    expected = []
    for i, flag in enumerate(flags):
        q = x[i * 2:i * 2 + 2]
        k, v = q + 1, q + 2
        dense = torch.softmax(q @ k.transpose(-1, -2) / 2 ** 0.5, -1) @ v
        rk, rv = torch.cat((k, style + 1), 1), torch.cat((v, style + 2), 1)
        adapted = torch.softmax(q @ rk.transpose(-1, -2) / 2 ** 0.5, -1) @ rv
        expected.append(adapted if flag == 0 else adapted + (dense - adapted) * fidelity)
    torch.testing.assert_close(actual, torch.cat(expected))
    assert calls and actual.shape == x.shape


@pytest.mark.parametrize("gate", ["before", "sigma", "channels", "disabled"])
def test_reference_gates_leave_features_and_dense_attention(reference, gate):
    api, calls = reference
    _, _, model, _ = install_reference(api, attn=gate != "disabled", adain=gate != "disabled", weight=0 if gate == "channels" else 2)
    opt = options(sigma=9. if gate == "sigma" else 5.)
    h = torch.arange(16.).reshape(4, 1, 2, 2)
    assert model.block(h, "before" if gate == "before" else "after", opt) is h
    if gate != "before":
        q = h.flatten(2).transpose(1, 2)
        result = model.attn(q, q, q, opt)
        assert result.shape == q.shape and len(calls) == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_reference_adain_constant_features_are_finite(reference, dtype):
    api, _ = reference
    x = torch.ones(2, 3, 2, 2, dtype=dtype)
    actual = api.adain(x, torch.full((2, 3, 1, 1), 2., dtype=dtype), torch.full((2, 3, 1, 1), 7., dtype=dtype))
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, torch.full_like(x, 7))


def test_reference_empty_helpers_and_new_sampling_reset(reference):
    api, calls = reference
    empty = torch.empty(0, 2, 3)
    full = torch.ones(2, 2, 3)
    assert api.sdp(empty, full, full, {}) is empty and calls == []
    assert api.adain(empty, None, None) is empty
    assert api.zero_cat(empty, full, 1) is full
    assert api.zero_cat(full, empty, 1) is full
    torch.testing.assert_close(api.zero_cat(full, full, 1), torch.cat((full, full), 1))
    ref, p, _, image = install_reference(api)
    ref.recorded_h["old"] = 1
    ref.recorded_attn1["old"] = 1
    ref.is_recording_style = True
    unit = SimpleNamespace(weight=2, threshold_a=0.5, guidance_start=0, guidance_end=1)
    ref.process_before_every_sampling(p, image, None, unit=unit)
    assert ref.recorded_h == ref.recorded_attn1 == {}
    assert not ref.is_recording_style


@pytest.fixture
def sparse():
    class KernelBoundary:
        def __init__(self):
            self.calls = []

        def sol_attn_is_available(self, device, dim_head):
            raise AssertionError("CPU eligibility must exit before querying the GPU")

        def sol_attn(self, q, k, v, **kwargs):
            self.calls.append((q.clone(), k.clone(), v.clone(), kwargs))
            return q + k + v

    kernel = KernelBoundary()
    api = definitions(PREFIX + "sd_forge_sparse/scripts/sparse.py",
                      ["SparseAttnPatch", "make_attention_override", "SparseAttentionForForge"],
                      torch=torch, re=re, ck=kernel, logger=logging.getLogger("reference_sparse_tests"),
                      scripts=SimpleNamespace(Script=object, AlwaysVisible=object()))
    return api, kernel


def sparse_patch(api, **kwargs):
    values = dict(tau=1.25, sigma_start=8., sigma_end=2., min_tokens=2, extra_tokens=64,
                  dense_blocks={3}, verbose=False)
    return api.SparseAttnPatch(**(values | kwargs))


@pytest.mark.parametrize("sigma,tokens,block,expected", [
    (8.1, 4, 0, "sigma"), (8., 4, 0, None), (2., 4, 0, None), (1.9, 4, 0, "sigma"),
    (5., 1, 0, "tokens"), (5., 2, 0, None), (5., 4, 3, "block"), (5., 4, None, None),
])
def test_sparse_schedule_token_and_block_boundaries(sparse, sigma, tokens, block, expected):
    api, _ = sparse
    reason = sparse_patch(api).dense_reason({"sigmas": torch.tensor([sigma])}, tokens, block)
    assert reason is None if expected is None else expected in reason


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("gate", ["cpu", "mask", "schedule", "tokens", "block"])
def test_sparse_dense_dispatch_preserves_previous_hook_and_arguments(sparse, previous, gate):
    api, kernel = sparse
    patch = sparse_patch(api)
    q = torch.arange(24.).reshape(1, 4, 6)
    kwargs = dict(mask=torch.ones(4, 4) if gate == "mask" else None,
                  transformer_options={"sigmas": torch.tensor([9. if gate == "schedule" else 5.]),
                                       "block_index": 3 if gate == "block" else 0}, scale=0.25)
    if gate == "tokens":
        q = q[:, :1]
    seen = []

    def dense(*args, **kw):
        seen.append((args, kw))
        return args[0] + 1

    def prev(func, *args, **kw):
        return func(*args, **kw) + 2

    result = api.make_attention_override(patch, prev if previous else None)(dense, q, q, q, 2, **kwargs)
    torch.testing.assert_close(result, q + (3 if previous else 1))
    assert len(seen) == 1 and seen[0][0][0] is q and seen[0][1] == kwargs
    assert kernel.calls == []


@pytest.mark.parametrize("skip_reshape", [False, True])
@pytest.mark.parametrize("skip_output", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("topk", [0., 0.2])
def test_sparse_kernel_boundary_layout_dtype_and_parameters(sparse, monkeypatch, skip_reshape, skip_output, dtype, topk):
    api, kernel = sparse
    patch = sparse_patch(api, topk_ratio=topk)
    # Explicit GPU eligibility seam permits exercising the production CPU layout/dispatch code.
    monkeypatch.setattr(patch, "ineligible", lambda *args: None)
    base = torch.arange(24., dtype=dtype).reshape(1, 4, 2, 3) / 10
    q = base.transpose(1, 2) if skip_reshape else base.reshape(1, 4, 6)
    result = api.make_attention_override(patch, None)(None, q, q, q, 2, skip_reshape=skip_reshape,
                                                     skip_output_reshape=skip_output, scale=0.75)
    qs, _, _, params = kernel.calls[0]
    assert qs.shape == (1, 4, 2, 3)
    assert qs.dtype == (torch.bfloat16 if dtype == torch.float32 else dtype)
    expected = (base.to(qs.dtype) * 3).to(dtype)
    expected = expected.transpose(1, 2) if skip_output else expected.reshape(1, 4, 6)
    torch.testing.assert_close(result, expected)
    assert result.dtype == dtype
    assert params == dict(tau=1.25, scale=0.75, token_aug=0 if topk else 64,
                          topk_ratio=topk, key_order_from=0 if topk else None)


def test_sparse_kernel_failure_preserves_hook_and_retry(sparse, monkeypatch):
    api, kernel = sparse
    patch = sparse_patch(api)
    monkeypatch.setattr(patch, "ineligible", lambda *args: None)
    override = api.make_attention_override(patch, None)
    original = kernel.sol_attn

    def fail(*args, **kwargs):
        raise RuntimeError("kernel failed")

    q = torch.ones(1, 4, 6)
    monkeypatch.setattr(kernel, "sol_attn", fail)
    with pytest.raises(RuntimeError, match="kernel failed"):
        override(None, q, q, q, 2)
    monkeypatch.setattr(kernel, "sol_attn", original)
    torch.testing.assert_close(override(None, q, q, q, 2), q * 3)


@pytest.mark.parametrize("method", ["Sol-Attn", "Spark-Attn"])
def test_sparse_registration_clone_schedule_disable_and_reenable(sparse, method):
    api, _ = sparse
    source = ModelBoundary()
    prev = lambda func, *args, **kw: func(*args, **kw) + 2
    source.model_options["transformer_options"]["optimized_attention_override"] = prev
    p = process(source)
    script = api.SparseAttentionForForge()
    script.process_before_every_sampling(p, True, min_tokens=2, method=method, dense_blocks="3,5-4")
    patched = p.sd_model.forge_objects.unet
    override = patched.model_options["transformer_options"]["optimized_attention_override"]
    assert patched is not source and override is not prev
    assert source.model_options["transformer_options"]["optimized_attention_override"] is prev
    q = torch.ones(1, 4, 6)
    torch.testing.assert_close(override(lambda q, *a, **kw: q, q, q, q, 2), q + 2)
    # Production processing resets forge_objects from the post-LoRA base before each pass.
    p.sd_model.forge_objects.unet = source
    script.process_before_every_sampling(p, False)
    assert p.sd_model.forge_objects.unet is source
    assert source.model_options["transformer_options"]["optimized_attention_override"] is prev
    script.process_before_every_sampling(p, True)
    assert p.sd_model.forge_objects.unet is not source


@pytest.mark.parametrize("text,expected", [("", set()), (None, set()), ("0, 1,25-27", {0, 1, 25, 26, 27}),
                                          ("5-3 4 3", {3, 4, 5}), ("abc", set()), ("2 - 4", {2, 3, 4})])
def test_sparse_dense_block_parser_boundaries(sparse, text, expected):
    api, _ = sparse
    assert api.SparseAttentionForForge._parse_block_list(text) == expected


@pytest.mark.parametrize("keep", [0., 100., -1., 101.])
def test_sparse_invalid_spark_ratio_does_not_publish_patch(sparse, keep):
    api, _ = sparse
    p = process()
    source = p.sd_model.forge_objects.unet
    with pytest.raises(AssertionError):
        api.SparseAttentionForForge().process_before_every_sampling(p, True, method="Spark-Attn", keep_percent=keep)
    assert p.sd_model.forge_objects.unet is source


def test_sparse_log_once_and_missing_block_index(sparse, caplog):
    api, _ = sparse
    patch = sparse_patch(api, verbose=True)
    with caplog.at_level(logging.INFO, logger="reference_sparse_tests"):
        for _ in range(3):
            assert patch.dense_reason({}, 4, None) is None
    assert len(caplog.records) == 1 and "block indices" in caplog.text
    silent = sparse_patch(api)
    silent.log_once("silent", "must remain silent")
    assert len(caplog.records) == 1


def test_reference_conditioning_executes_recording_hooks_then_replays(reference, monkeypatch):
    api, _ = reference
    ref, _, model, image = install_reference(api)
    opt = options()
    h_style = image * 2
    q_style = image.flatten(2).transpose(1, 2)

    def sample(model_arg, xt, timestep, uncond, cond, scale, model_options, seed):
        assert scale == 1
        assert model.block(h_style, "after", opt) is h_style
        model.attn(q_style, q_style, q_style, opt)

    monkeypatch.setitem(model.conditioning.__globals__, "sampling_function_inner", sample)
    args = (object(), image, torch.tensor([5.]), None, [], 7., {}, 0)
    model.conditioning(*args)
    assert not ref.is_recording_style
    assert set(ref.recorded_h) == {("input", 0)}
    assert set(ref.recorded_attn1) == {("input", 0, 0)}
    h = torch.arange(16.).reshape(4, 1, 2, 2)
    q = h.flatten(2).transpose(1, 2)
    assert torch.isfinite(model.block(h, "after", opt)).all()
    assert torch.isfinite(model.attn(q, q, q, opt)).all()
    ref.recorded_h["stale"] = 1
    ref.recorded_attn1["stale"] = 1
    model.conditioning(*args)
    assert "stale" not in ref.recorded_h and "stale" not in ref.recorded_attn1


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_reference_recording_exception_propagates_and_restores_flag(reference, monkeypatch, failure):
    api, _ = reference
    ref, _, model, image = install_reference(api)

    def sample(*args):
        raise failure("cancelled")

    monkeypatch.setitem(model.conditioning.__globals__, "sampling_function_inner", sample)
    with pytest.raises(failure, match="cancelled"):
        model.conditioning(object(), image, torch.tensor([5.]), None, [], 7., {}, 0)
    assert not ref.is_recording_style
    assert ref.recorded_attn1 == ref.recorded_h == {}


@pytest.mark.parametrize("sigma,active", [(8.1, False), (8., True), (2., True), (1.9, False)])
def test_sparse_registered_schedule_dispatches_converted_sigma(sparse, monkeypatch, sigma, active):
    api, kernel = sparse
    # Replace only hardware eligibility, leaving schedule conversion and dispatch intact.
    monkeypatch.setattr(api.SparseAttnPatch, "ineligible", staticmethod(lambda *args: None))
    source = ModelBoundary()
    patched = api.SparseAttentionForForge._apply_block_sparse_attention(source, 1.25, 0.2, 0.8, 2, 64, set(), False)
    hook = patched.model_options["transformer_options"]["optimized_attention_override"]
    q = torch.ones(1, 4, 6)
    result = hook(lambda q, *a, **kw: q, q, q, q, 2, transformer_options={"sigmas": torch.tensor([sigma])})
    torch.testing.assert_close(result, q * (3 if active else 1))
    assert len(kernel.calls) == int(active)
    assert source.model_options == {"transformer_options": {}}


@pytest.mark.parametrize("reason", ["unavailable", "dtype", "cross", "mixed", "eligible"])
def test_sparse_eligibility_metadata_boundary_without_cuda(sparse, monkeypatch, reason):
    api, kernel = sparse
    available = []

    def availability(device, dim):
        available.append((device, dim))
        return reason != "unavailable"

    monkeypatch.setattr(kernel, "sol_attn_is_available", availability)
    # Metadata-only tensors exercise all remaining eligibility gates without GPU allocations.
    def metadata(shape=(1, 4, 6), dtype=torch.float16):
        return SimpleNamespace(shape=shape, dtype=dtype, device=torch.device("cuda"))

    q = metadata(dtype=torch.int32 if reason == "dtype" else torch.float16)
    k = metadata(shape=(1, 3, 6) if reason == "cross" else q.shape, dtype=torch.float32 if reason == "mixed" else q.dtype)
    result = api.SparseAttnPatch.ineligible(q, k, metadata(dtype=q.dtype), 3)
    assert available == [(q.device, 3)]
    expected = {"unavailable": "not available", "dtype": "not supported", "cross": "cross-attention", "mixed": "mixed dtypes"}
    assert result is None if reason == "eligible" else expected[reason] in result


def test_sparse_setup_exception_does_not_publish_partial_patch(sparse):
    api, _ = sparse
    source = ModelBoundary()

    def fail(percent):
        raise RuntimeError("invalid schedule")

    source.model.predictor.percent_to_sigma = fail
    p = process(source)
    with pytest.raises(RuntimeError, match="invalid schedule"):
        api.SparseAttentionForForge().process_before_every_sampling(p, True)
    assert p.sd_model.forge_objects.unet is source
    assert source.model_options == {"transformer_options": {}}


def test_sparse_dense_exception_preserves_previous_hook_and_retries(sparse):
    api, _ = sparse
    previous_calls = []

    def previous(func, *args, **kwargs):
        previous_calls.append(1)
        return func(*args, **kwargs)

    def fail(*args, **kwargs):
        raise RuntimeError("dense failed")

    override = api.make_attention_override(sparse_patch(api), previous)
    q = torch.ones(1, 4, 6)
    with pytest.raises(RuntimeError, match="dense failed"):
        override(fail, q, q, q, 2)
    assert override(lambda q, *a, **kw: q, q, q, q, 2) is q
    assert previous_calls == [1, 1]


@pytest.mark.parametrize("method,ratio,extra", [("Sol-Attn", 0., 64), ("Spark-Attn", 0.35, 0)])
def test_sparse_script_method_maps_kernel_options(sparse, monkeypatch, method, ratio, extra):
    api, kernel = sparse
    monkeypatch.setattr(api.SparseAttnPatch, "ineligible", staticmethod(lambda *args: None))
    p = process()
    api.SparseAttentionForForge().process_before_every_sampling(
        p, True, tau=2., percent=(0.2, 0.8), min_tokens=0, extra_tokens=64, method=method, keep_percent=35.)
    hook = p.sd_model.forge_objects.unet.model_options["transformer_options"]["optimized_attention_override"]
    q = torch.ones(1, 4, 6)
    torch.testing.assert_close(hook(None, q, q, q, 2, transformer_options={"sigmas": torch.tensor([5.])}), q * 3)
    assert kernel.calls[0][3] == dict(tau=2., scale=None, token_aug=extra, topk_ratio=ratio,
                                    key_order_from=0 if ratio else None)
