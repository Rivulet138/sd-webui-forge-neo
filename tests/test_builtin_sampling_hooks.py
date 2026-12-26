"""CPU-only execution of production sampling hooks with isolated startup boundaries."""

import copy
import logging
import math
import socket
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from functools import wraps
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from test_builtin_function_contracts import definitions

PREFIX = "extensions-builtin/"
SCRIPTS = SimpleNamespace(Script=object, ScriptBuiltinUI=object, AlwaysVisible=object())


@pytest.fixture(autouse=True)
def cpu_offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Sampling hook tests must not use CUDA or network")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.Tensor, "cuda", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


class Patcher:
    """Only the clone, option storage and wrapper registration boundary is replaced."""

    def __init__(self):
        self.model_options = {"transformer_options": {}}
        self.diffusion_model = type("WanModel", (), {"patch_size": (1, 2, 2)})()

    def clone(self):
        return copy.deepcopy(self)

    def get_model_object(self, name):
        assert name == "diffusion_model"
        return self.diffusion_model

    def set_model_unet_function_wrapper(self, wrapper):
        self.wrapper = wrapper


def processing(unet=None, **kwargs):
    return SimpleNamespace(
        sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=unet)),
        extra_generation_params={}, iteration=0, batch_size=1, all_prompts=["fallback"],
        all_negative_prompts=[""], all_seeds=[42], all_subseeds=[0], **kwargs,
    )


@pytest.fixture
def radial():
    original = Mock(return_value="dense")
    wan = SimpleNamespace(attention=original)
    api = definitions(
        PREFIX + "sd_forge_radial/scripts/forge_radial.py",
        ["PatchRadialAttn", "RadialAttentionForForge", "get_radial_attn_func"],
        torch=torch, F=F, wraps=wraps, wan=wan, ORIG_ATTENTION=original, scripts=SCRIPTS,
    )
    return api, wan, original


@pytest.mark.parametrize("timestep", [[8.0], [8.0, 8.0], [7.0, 7.0]])
@pytest.mark.parametrize("fails", [False, True])
def test_radial_step_selection_dispatch_and_attention_restoration(radial, monkeypatch, timestep, fails):
    api, wan, original = radial
    factory = Mock(return_value=Mock(return_value="radial"))
    monkeypatch.setitem(api.PatchRadialAttn.patch_radial_attn.__globals__, "get_radial_attn_func", factory)
    source = Patcher()
    model = api.PatchRadialAttn.patch_radial_attn(source, 1, 1, 1, 4, 0.2, True)
    assert source.model_options == {"transformer_options": {}}
    options = dict(model.model_options["transformer_options"], sampling_sigmas=torch.tensor([10., 8., 4., 0.]))
    x = torch.zeros(len(timestep), 1, 1, 4, 4)

    def forward(x, t, **c):
        assert wan.attention(transformer_options={"block_index": 0}) == "dense"
        assert wan.attention(transformer_options={"block_index": 1}) == "radial"
        if fails:
            raise RuntimeError("forward failed")
        return x + 1

    kwargs = {"input": x, "timestep": torch.tensor(timestep), "c": {"transformer_options": options}}
    if fails:
        with pytest.raises(RuntimeError, match="forward failed"):
            model.wrapper(forward, kwargs)
    else:
        torch.testing.assert_close(model.wrapper(forward, kwargs), x + 1)
    assert wan.attention is original
    factory.assert_called_once_with(4, 1, 4, 0.2, True)


@pytest.mark.parametrize("timestep", [10., 4., 0.])
def test_radial_dense_steps_do_not_build_sparse_kernel(radial, monkeypatch, timestep):
    api, wan, original = radial
    factory = Mock(side_effect=AssertionError("dense step created radial kernel"))
    monkeypatch.setitem(api.PatchRadialAttn.patch_radial_attn.__globals__, "get_radial_attn_func", factory)
    model = api.PatchRadialAttn.patch_radial_attn(Patcher(), 1, 1, 1, 4, 0.2, True)
    model.wrapper(lambda *a, **k: wan.attention(), {
        "input": torch.zeros(1, 1, 1, 4, 4), "timestep": torch.tensor([timestep]),
        "c": {"transformer_options": dict(model.model_options["transformer_options"], sampling_sigmas=torch.tensor([10., 8., 4., 0.]))},
    })
    assert wan.attention is original
    factory.assert_not_called()


@pytest.mark.parametrize("skip_reshape", [False, True])
@pytest.mark.parametrize("skip_output", [False, True])
def test_radial_tensor_padding_and_layout(radial, monkeypatch, skip_reshape, skip_output):
    api, _, _ = radial
    package = ModuleType("lib_radial")
    module = ModuleType("lib_radial.attn_mask")
    module.MaskMap = lambda tokens, frames: (tokens, frames)
    seen = []

    def kernel(q, k, v, **kwargs):
        seen.append((q.clone(), kwargs))
        return v + 2

    module.RadialAttention = kernel
    monkeypatch.setitem(sys.modules, "lib_radial", package)
    monkeypatch.setitem(sys.modules, "lib_radial.attn_mask", module)
    x = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    arg = x.reshape(1, 3, 2, 4).permute(0, 2, 1, 3) if skip_reshape else x
    fn = api.get_radial_attn_func(4, 1, 4, 0.2, True)
    result = fn(arg, arg, arg, 2, skip_reshape=skip_reshape, skip_output_reshape=skip_output)
    expected = (x + 2).reshape(1, 3, 2, 4).permute(0, 2, 1, 3) if skip_output else x + 2
    torch.testing.assert_close(result, expected)
    assert seen[0][0].shape == (4, 2, 4)
    assert not seen[0][0][-1].any()
    assert seen[0][1]["mask_map"] == (4, 1)


@pytest.fixture
def spectrum():
    forecaster = definitions(
        PREFIX + "sd_forge_spectrum/lib_spectrum/forecaster.py",
        ["_flatten", "_unflatten", "ChebyshevForecaster", "Spectrum"],
        torch=torch, nn=torch.nn, DTYPE=torch.float32,
    )
    return definitions(
        PREFIX + "sd_forge_spectrum/lib_spectrum/__init__.py", ["State", "SpectrumNode"],
        torch=torch, math=math, dataclass=dataclass,
        ChebyshevForecaster=forecaster.ChebyshevForecaster, Spectrum=forecaster.Spectrum,
        logger=logging.getLogger("sampling-test"), context=lambda _: nullcontext(),
        main_stream=None, forecast_stream=None, stream=SimpleNamespace(should_use_stream=lambda: False),
    )


def spectrum_kwargs(t, flags=(0, 1), values=(2., 9.), scalar=False):
    return {
        "input": torch.tensor(values).reshape(-1, 1, 1, 1),
        "timestep": torch.full((len(values),), float(t)),
        "c": {"transformer_options": {"cond_or_uncond": list(flags)},
              "context": torch.tensor(values).reshape(-1, 1),
              **({"strength": torch.tensor(0.5)} if scalar else {})},
    }


def test_spectrum_real_prediction_stop_and_new_pass(spectrum):
    source = Patcher()
    model = spectrum.SpectrumNode.patch(source, 6, 0.25, 1, 0.5, 2, 0, 1, 0.5)
    assert not hasattr(source, "wrapper")
    actual = Mock(side_effect=lambda x, t, **c: c["context"].reshape_as(x))
    for step, t in enumerate([6, 5, 4, 3, 2, 1]):
        result = model.wrapper(actual, spectrum_kwargs(t))
        assert result.shape == (2, 1, 1, 1)
        assert torch.isfinite(result).all()
        assert result[1].item() > result[0].item()
        if step != 1:
            torch.testing.assert_close(result.flatten(), torch.tensor([2., 9.]))
    assert actual.call_count == 5  # Only step 1 is forecast, final half runs fully.
    result = model.wrapper(actual, spectrum_kwargs(6, values=(20., 90.)))
    torch.testing.assert_close(result.flatten(), torch.tensor([20., 90.]))
    assert actual.call_count == 6


def test_spectrum_scalar_condition_is_forwarded(spectrum):
    model = spectrum.SpectrumNode.patch(Patcher(), 6, 0.25, 1, 0.5, 2, 0, 1, 1)
    actual = Mock(side_effect=lambda x, t, **c: x * c["strength"])
    result = model.wrapper(actual, spectrum_kwargs(6, scalar=True))
    torch.testing.assert_close(result.flatten(), torch.tensor([1., 4.5]))


def test_spectrum_mixed_condition_microbatch(spectrum):
    model = spectrum.SpectrumNode.patch(Patcher(), 10, 0, 1, 0.5, 2, 0, 0, 1)
    calls = []

    def actual(x, t, **c):
        calls.append((x.clone(), t.clone(), c))
        return c["context"].reshape_as(x)

    model.wrapper(actual, spectrum_kwargs(10, flags=(0,), values=(2.,)))
    result = model.wrapper(actual, spectrum_kwargs(9))
    # Conditional history is ready while unconditional history needs its first forward.
    torch.testing.assert_close(result.flatten(), torch.tensor([2., 9.]))
    assert len(calls) == 2
    assert calls[-1][0].shape[0] == calls[-1][1].shape[0] == calls[-1][2]["context"].shape[0] == 1
    assert calls[-1][2]["context"].item() == 9


@pytest.fixture
def compile_api():
    return definitions(
        PREFIX + "sd_forge_compile/scripts/compile.py",
        ["TorchCompileForForge", "skip_torch_compile_dict", "_COMPILE_CONFIG_KEY", "_COMPILE_WRAPPER_KEY", "_ORIG_APPLY_KEY"],
        torch=torch, wraps=wraps, scripts=SCRIPTS, get_attr=getattr, set_attr_raw=setattr,
        cmd_args=SimpleNamespace(cuda_malloc=False), logger=logging.getLogger("sampling-test"),
    )


@pytest.mark.parametrize("preset,dynamic", [
    ("default", False), ("guard_filter_fn", False), ("dynamic", True),
    ("max-autotune", False), ("max-autotune-no-cudagraphs", True), ("reduce-overhead", False),
])
def test_compile_lazy_cache_switch_and_disable(compile_api, monkeypatch, preset, dynamic):
    api = compile_api
    original = lambda x: x + 1
    compiled = lambda x: x + 10
    kmodel = SimpleNamespace(diffusion_model=original)
    kmodel.apply_model = lambda x: kmodel.diffusion_model(x)
    original_apply = kmodel.apply_model
    compiler = Mock(return_value=compiled)
    monkeypatch.setattr(torch, "compile", compiler)
    p = processing(SimpleNamespace(model=kmodel))
    script = object.__new__(api.TorchCompileForForge)
    script.process_batch(p, preset)
    compiler.assert_not_called()
    wrapper = kmodel.apply_model
    for _ in range(2):
        torch.testing.assert_close(kmodel.apply_model(torch.tensor(1.)), torch.tensor(11.))
        assert kmodel.diffusion_model is original
    assert compiler.call_count == 1
    assert compiler.call_args.kwargs["dynamic"] is dynamic
    script.process_batch(p, preset)
    script.process_batch(p, "Automatic")
    assert kmodel.apply_model is wrapper
    script.process_batch(p, "Disable")
    assert kmodel.apply_model is original_apply
    assert not hasattr(kmodel, "_forge_compiled_model")
    assert not hasattr(kmodel, api._COMPILE_CONFIG_KEY)
    script.process_batch(p, "dynamic")
    assert kmodel.apply_model is not wrapper
    torch.testing.assert_close(kmodel.apply_model(torch.tensor(1.)), torch.tensor(11.))
    assert compiler.call_count == 2


@pytest.mark.parametrize("phase", ["compile", "forward"])
def test_compile_restores_diffusion_model_on_failure(compile_api, monkeypatch, phase):
    original = object()
    kmodel = SimpleNamespace(diffusion_model=original)
    kmodel.apply_model = Mock(side_effect=RuntimeError("forward failed"))
    monkeypatch.setattr(torch, "compile", Mock(
        side_effect=RuntimeError("compile failed") if phase == "compile" else None,
        return_value=object(),
    ))
    compile_api.TorchCompileForForge._wrap_apply_model(kmodel, {})
    with pytest.raises(RuntimeError, match=phase + " failed"):
        kmodel.apply_model(torch.tensor(1.))
    assert kmodel.diffusion_model is original


@pytest.mark.parametrize("preset", ["max-autotune", "reduce-overhead"])
def test_compile_cuda_malloc_guard(compile_api, monkeypatch, preset):
    monkeypatch.setattr(compile_api.cmd_args, "cuda_malloc", True)
    compiler = Mock(side_effect=AssertionError("must not compile"))
    monkeypatch.setattr(torch, "compile", compiler)
    kmodel = SimpleNamespace(apply_model=Mock())
    object.__new__(compile_api.TorchCompileForForge).process_batch(processing(SimpleNamespace(model=kmodel)), preset)
    assert not hasattr(kmodel, compile_api._ORIG_APPLY_KEY)
    compiler.assert_not_called()


def test_compile_guard_filter(compile_api):
    assert compile_api.skip_torch_compile_dict([
        SimpleNamespace(name="x"), SimpleNamespace(name="c['transformer_options']"),
    ]) == [True, False]


def test_neveroom_toggle_unloads_unet_only_once_per_change():
    api = definitions(PREFIX + "sd_forge_neveroom/scripts/forge_never_oom.py", ["NeverOOMForForge"],
                      scripts=SCRIPTS, UnetPatcher=Patcher,
                      memory_management=SimpleNamespace(logger=logging.getLogger("sampling-test"), current_loaded_models=[]))
    memory = api.memory_management
    vae = SimpleNamespace(model=object(), model_unload=Mock())
    unet = SimpleNamespace(model=Patcher(), model_unload=Mock())
    memory.current_loaded_models[:] = [vae, unet]
    script = api.NeverOOMForForge()
    script.setup(None, True, True)
    assert memory.UNET_ALWAYS_OFFLOAD and memory.VAE_ALWAYS_TILED
    assert memory.current_loaded_models == [vae]
    unet.model_unload.assert_called_once_with()
    vae.model_unload.assert_not_called()
    script.setup(None, True, False)
    unet.model_unload.assert_called_once_with()
    assert not memory.VAE_ALWAYS_TILED
    memory.current_loaded_models.append(unet)
    script.setup(None, False, False)
    assert not memory.UNET_ALWAYS_OFFLOAD
    assert unet.model_unload.call_count == 2


@pytest.fixture
def pid():
    state = SimpleNamespace(job_count=0, interrupted=False, skipped=False, nextjob=Mock())
    return definitions(
        PREFIX + "sd_forge_pid/scripts/pid.py", ["PiDForForge"],
        torch=torch, np=np, cv2=cv2, Image=Image, patch=patch, scripts=SCRIPTS,
        checkpoint_tiles=lambda **k: ["base", "PiD-model"], state=state,
        opts=SimpleNamespace(data={"multiple_tqdm": True}, samples_format="png", enable_pnginfo=False),
        devices=SimpleNamespace(cpu=torch.device("cpu")),
        memory_management=SimpleNamespace(soft_empty_cache=Mock()),
        logger=logging.getLogger("sampling-test"),
        decode_latent_batch=Mock(side_effect=lambda model, x, **k: [torch.zeros(3, 2, 2) for _ in x]),
        images=SimpleNamespace(save_image=Mock()), apply_color_correction=Mock(side_effect=lambda target, image: image),
        create_infotext=lambda *args, **kwargs: "original info",
    )


@pytest.mark.parametrize("cc", [False, True])
def test_pid_post_sample_latents_color_and_option_restoration(pid, monkeypatch, cc):
    script = pid.PiDForForge()
    p = processing(override_settings={"keep": 1})
    samples = torch.arange(32.).reshape(2, 4, 2, 2)
    ps = SimpleNamespace(samples=samples.clone())
    calls = []

    def inner(p, b, latent, sigma, prompt, overrides, extra, target, save_original, original_info):
        assert pid.opts.data["multiple_tqdm"] is False
        calls.append(latent.clone())
        assert overrides == {"keep": 1, "sd_model_checkpoint": "pid", "forge_additional_modules": ["vae", "tec"]}
        assert extra["degrade_sigma"] == 0.5
        assert save_original is True and original_info is None
        if cc:
            assert target.shape == (2, 2, 3) and target.dtype == np.uint8
        else:
            assert target is None

    monkeypatch.setattr(script, "_sample_inner", inner)
    script.post_sample(p, ps, True, "", "pid", "vae", "tec", 0.5, cc, True, True)
    torch.testing.assert_close(torch.cat(calls), samples)
    assert isinstance(ps.samples, list)
    assert pid.state.job_count == 2 and pid.state.nextjob.call_count == 2
    assert pid.opts.data == {"multiple_tqdm": True}
    assert p.override_settings == {"keep": 1} and p.extra_generation_params == {}


@pytest.mark.parametrize("disabled,hires,interrupted", [(True, False, False), (False, True, False), (False, False, True)])
def test_pid_guards(pid, monkeypatch, disabled, hires, interrupted):
    script = pid.PiDForForge()
    inner = Mock()
    monkeypatch.setattr(script, "_sample_inner", inner)
    pid.state.interrupted = interrupted
    script.post_sample(processing(override_settings={}, enable_hr=hires), SimpleNamespace(samples=torch.zeros(1, 4, 2, 2)),
                       not disabled, "", "pid", "vae", "tec", 0.5, False, True, True)
    inner.assert_not_called()
    if disabled or hires:
        pid.decode_latent_batch.assert_not_called()


@pytest.mark.parametrize("failure", [False, True])
def test_pid_inner_closes_processing_and_postprocess_drains_results(pid, monkeypatch, failure):
    image = Image.new("RGB", (2, 2))
    child = SimpleNamespace(close=Mock(), outpath_samples="out", seed=42, main_prompt="fallback")
    constructor = Mock(return_value=child)
    runner = Mock(side_effect=RuntimeError("sampling failed") if failure else None,
                  return_value=SimpleNamespace(images=[image], infotexts=["pid info"]))
    globals_ = pid.PiDForForge._sample_inner.__globals__
    monkeypatch.setitem(globals_, "StableDiffusionProcessingImg2Img", constructor)
    monkeypatch.setitem(globals_, "process_images", runner)
    p = SimpleNamespace(outpath_samples="out", outpath_grids="out", all_prompts=["fallback"], all_seeds=[42],
                        all_subseeds=[0], subseed_strength=0, seed_resize_from_h=0, seed_resize_from_w=0, width=8, height=8,
                        pid_extras=[], pid_replacements={})
    pid.PiDForForge._sample_inner(p, 0, torch.zeros(1, 4, 2, 2), 0.5, "", {}, {}, None, True, None)
    child.close.assert_called_once_with()
    assert constructor.call_args.kwargs["prompt"] == "fallback"
    assert constructor.call_args.kwargs["width"] == constructor.call_args.kwargs["height"] == 32
    p.pid_extras = [] if failure else [(image, "pid info")]
    processed = SimpleNamespace(images=[], extra_images=[], infotexts=[])
    pid.PiDForForge().postprocess(p, processed)
    assert processed.extra_images == ([] if failure else [image])
    assert processed.infotexts == ([] if failure else ["pid info"])
    assert not hasattr(p, "pid_extras")
    assert pid.images.save_image.call_count == (0 if failure else 1)
