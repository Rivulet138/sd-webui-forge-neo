"""CPU contracts for production conditioning definitions with startup isolated.

Encoder/UNet boundaries record inputs or perform deterministic CPU arithmetic.
These contracts do not load model weights or establish end-to-end generation.
"""

import logging
import math
import re
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from test_builtin_function_contracts import definitions

PREFIX = "extensions-builtin/"
SCRIPTS = SimpleNamespace(Script=object, AlwaysVisible=object())


@pytest.fixture(autouse=True)
def cpu_offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Conditioning contracts must not use CUDA or network")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.Tensor, "cuda", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


@pytest.fixture
def stitch():
    flags = SimpleNamespace(wan=False, is_referencing=False, can_reference=lambda: True)
    opts = SimpleNamespace(reference_max_side=1024, klein_do_reference=True, qwen21_do_reference=True,
                           anima_do_reference=True, krea2_do_reference=True, moss_do_reference=True,
                           img2img_background_color="#ffffff")
    encoder = Mock()
    api = definitions(
        PREFIX + "sd_forge_image_stitch/scripts/image_stitch.py", ["ImageStitch"],
        scripts=SCRIPTS, dynamic_args=flags, opts=opts, np=np, torch=torch, device=torch.device("cpu"),
        sd_models=SimpleNamespace(model_data=SimpleNamespace(forge_loading_parameters={"model": "test"})),
        images=SimpleNamespace(flatten=lambda im, color: im.convert("RGB"),
                               resize_image=lambda mode, im, w, h: im.resize((w, h))),
        images_tensor_to_samples=encoder, StableDiffusionProcessingTxt2Img=type("Txt2Img", (), {}),
        logger=logging.getLogger("conditioning.stitch"),
    )
    model = SimpleNamespace(clear_references=Mock(), set_end_image=Mock())
    p = SimpleNamespace(sd_model=model, clear_prompt_cache=Mock(), width=8, height=6, batch_size=2)
    return api.ImageStitch, flags, opts, encoder, p


def test_stitch_cpu_normalization_order_cache_and_disable(stitch):
    cls, flags, opts, encoder, p = stitch
    script = cls()
    images = [Image.new("RGB", (3, 2), (255, 0, 128)), Image.new("RGB", (3, 2), (0, 255, 64))]
    gallery = [(im, None) for im in images]
    assert cls.extract_images(gallery) == images
    script.process(p, True, gallery)
    assert encoder.call_count == 2
    for call, image in zip(encoder.call_args_list, images):
        tensor, mode, model = call.args
        expected = torch.from_numpy(np.array(image, dtype=np.float32).transpose(2, 0, 1) / 255).unsqueeze(0)
        torch.testing.assert_close(tensor, expected)
        assert tensor.device.type == "cpu" and tensor.dtype == torch.float32
        assert mode == 0 and model is p.sd_model
    script.process(p, True, gallery)
    assert encoder.call_count == 2
    opts.reference_max_side = 512
    script.process(p, True, gallery)
    assert encoder.call_count == 4
    script.process(p, False, gallery)
    assert cls.cached_parameters is None
    assert p.clear_prompt_cache.call_count == p.sd_model.clear_references.call_count == 3
    assert not flags.is_referencing


@pytest.mark.parametrize("mode,first,second", [
    ("RGB", (255, 0, 0), (0, 130, 0)),
    ("RGBA", (20, 40, 60, 0), (20, 40, 60, 255)),
])
def test_stitch_color_or_alpha_change_reencodes(stitch, mode, first, second):
    cls, _, _, encoder, p = stitch
    script = cls()
    a, b = Image.new(mode, (2, 2), first), Image.new(mode, (2, 2), second)
    np.testing.assert_array_equal(np.array(a.convert("L")), np.array(b.convert("L")))
    script.process(p, True, [(a, None)])
    script.process(p, True, [(b, None)])
    assert encoder.call_count == 2


def test_stitch_encoder_failure_clears_flag_and_allows_retry(stitch):
    cls, flags, _, encoder, p = stitch
    gallery = [(Image.new("RGB", (2, 2), "red"), None)]
    encoder.side_effect = RuntimeError("encoding failed")
    with pytest.raises(RuntimeError, match="encoding failed"):
        cls().process(p, True, gallery)
    assert not flags.is_referencing
    encoder.side_effect = None
    cls().process(p, True, gallery)
    assert encoder.call_count == 2
    assert p.sd_model.clear_references.call_count == 3


def test_stitch_wan_last_frame_resize_and_first_reference_only(stitch):
    cls, flags, _, encoder, p = stitch
    flags.wan = True
    # The production isinstance branch uses the exact injected processing class.
    txt_class = cls.process.__globals__["StableDiffusionProcessingTxt2Img"]
    txt = txt_class()
    txt.__dict__.update(p.__dict__)
    cls().process(txt, True, [(Image.new("RGB", (2, 2), "white"), None)] * 2)
    tensor, frames = p.sd_model.set_end_image.call_args.args
    torch.testing.assert_close(tensor, torch.ones(1, 3, 6, 8))
    assert frames == 2 and p.sd_model.set_end_image.call_count == 1
    encoder.assert_not_called()
    assert not flags.is_referencing


@pytest.fixture
def lora():
    patches = [SimpleNamespace(name="known.safetensors", patch=[[9.0]]),
               SimpleNamespace(name="other.safetensors", patch=[[7.0]])]
    unet = SimpleNamespace(has_online_lora=lambda: True, weight_wrapper_patches={"weight": patches})
    flags = SimpleNamespace(online_lora=True)
    api = definitions(
        PREFIX + "sd_forge_lora_schedule/scripts/control.py", ["lora_ctl", "LoRAControl"],
        scripts=SCRIPTS, re=re, math=math, dynamic_args=flags, logger=logging.getLogger("conditioning.lora"),
        available_network_aliases={"known": SimpleNamespace(filename="known.safetensors")},
        shared=SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=unet))),
    )
    return api.LoRAControl, patches, flags


@pytest.mark.parametrize("step,expected", [(0, 0), (1, 0.5), (2, 1), (5, 2), (10, 2)])
def test_lora_piecewise_interpolation_and_unrelated_patch(lora, step, expected):
    cls, patches, _ = lora
    cls().before_process(SimpleNamespace(prompt="cat <lora:known:[0@0,1@0.2,2@0.5]>"))
    assert cls.mapping == {"known.safetensors": [(0, 0), (1, 0.2), (2, 0.5)]}
    cls.adjust_lora(SimpleNamespace(sampling_step=step, total_sampling_steps=10))
    assert patches[0].patch[0][0] == pytest.approx(expected)
    assert patches[1].patch[0][0] == 7


def test_lora_before_first_knot_uses_first_weight(lora):
    cls, patches, _ = lora
    cls().before_process(SimpleNamespace(prompt="<lora:known:[0.25@0.3,1@0.9]>"))
    cls.adjust_lora(SimpleNamespace(sampling_step=0, total_sampling_steps=10))
    assert patches[0].patch[0][0] == pytest.approx(0.25)


@pytest.mark.parametrize("syntax", ["1@0", "1@0,2", "1@0@2,2@1", "1@0.8,2@0.2", "nan@0,2@1", "1@0,2@inf"])
def test_lora_invalid_schedule_not_published(lora, syntax):
    cls, _, _ = lora
    cls().before_process(SimpleNamespace(prompt=f"<lora:known:[{syntax}]>"))
    assert cls.mapping == {}


def test_lora_unknown_alias_does_not_discard_valid_schedule(lora):
    cls, _, _ = lora
    cls().before_process(SimpleNamespace(prompt="<lora:missing:[0@0,1@1]> <lora:known:[0@0,1@1]>"))
    assert cls.mapping == {"known.safetensors": [(0, 0), (1, 1)]}


def test_lora_resets_mapping_and_requires_online_patching(lora):
    cls, _, flags = lora
    p = SimpleNamespace(prompt="<lora:known:[0@0,1@1]>")
    cls().before_process(p)
    assert cls.mapping
    cls().before_process(SimpleNamespace(prompt=[p.prompt]))
    assert cls.mapping == {}
    flags.online_lora = False
    cls().before_process(p)
    assert cls.mapping == {}


@pytest.fixture
def tiled():
    return definitions(
        PREFIX + "sd_forge_multidiffusion/lib_multidiffusion/tiled_diffusion.py",
        ["BBox", "ceildiv", "split_bboxes", "AbstractDiffusion", "gaussian_weights", "MultiDiffusion", "MixtureOfDiffusers"],
        torch=torch, Tensor=torch.Tensor, np=np, exp=np.exp, pi=np.pi, sqrt=np.sqrt,
        _dev=torch.device("cpu"), opt_f=8, dynamic_args=SimpleNamespace(), T2IAdapter=type("T2IAdapter", (), {}),
    )


@pytest.mark.parametrize("method", ["MultiDiffusion", "MixtureOfDiffusers"])
@pytest.mark.parametrize("video", [False, True])
def test_tiled_real_cpu_condition_crops_batch_order_and_reconstruction(tiled, method, video):
    wrapper = getattr(tiled, method)()
    wrapper.tile_width, wrapper.tile_height, wrapper.tile_overlap, wrapper.tile_batch_size = 6, 6, 2, 3
    x = torch.arange(2 * 1 * 10 * 14, dtype=torch.float32).reshape(2, 1, 10, 14) / 100
    spatial = x + 3
    context = torch.tensor([[[2.0]], [[5.0]]])
    y = torch.tensor([[7.0, 8.0], [9.0, 10.0]])
    time = torch.tensor([0.5, 0.25])
    timestep = torch.tensor([4.0, 6.0])
    calls = []

    def model(tile, ts, **conditioning):
        bboxes = wrapper.batched_bboxes[len(calls)]
        count = len(bboxes)
        expected = torch.cat([spatial[b.slicer] for b in bboxes])
        if video:
            expected = expected.unsqueeze(2)
        torch.testing.assert_close(conditioning["c_concat"], expected)
        torch.testing.assert_close(conditioning["c_crossattn"], context.repeat(count, 1, 1))
        torch.testing.assert_close(conditioning["y"], y.repeat(count, 1))
        torch.testing.assert_close(conditioning["time_context"], time.repeat(count))
        torch.testing.assert_close(ts, timestep.repeat(count))
        assert tile.device.type == "cpu"
        calls.append(tile.clone())
        return tile * 2 + conditioning["c_concat"]

    args = {"input": x.unsqueeze(2) if video else x, "timestep": timestep, "cond_or_uncond": [0, 1],
            "c": {"c_crossattn": context, "y": y, "c_concat": spatial.unsqueeze(2) if video else spatial, "time_context": time}}
    for _ in range(2):
        calls.clear()
        result = wrapper(model, args)
        expected = x * 2 + spatial
        torch.testing.assert_close(result, expected.unsqueeze(2) if video else expected)
        assert len(calls) == wrapper.num_batches == 2
        assert [call.shape[0] for call in calls] == [6, 6]
        assert torch.all(wrapper.weights > 0)
    torch.testing.assert_close(args["c"]["y"], y)
    torch.testing.assert_close(args["c"]["c_concat"], spatial.unsqueeze(2) if video else spatial)


@pytest.mark.parametrize("height,width,batch_lengths", [(8, 14, [3, 3]), (6, 22, [3, 2])])
@pytest.mark.parametrize("depth", [1, 3])
def test_tiled_controlnet_chain_cache_and_uneven_batches(tiled, height, width, batch_lengths, depth):
    wrapper = tiled.MultiDiffusion()
    wrapper.h, wrapper.w = height, width
    wrapper.init_grid_bbox(6, 6, 2, 3)
    assert [len(batch) for batch in wrapper.batched_bboxes] == batch_lengths
    original = torch.arange(height * width * 64, dtype=torch.float32).reshape(1, 1, height * 8, width * 8)
    controls = [SimpleNamespace(cond_hint_original=original + index * 10000, cond_hint=None,
                                device="cpu", previous_controlnet=None) for index in range(depth)]
    for current, previous in zip(controls, controls[1:]):
        current.previous_controlnet = previous
    saved = {}
    for phase, refresh in enumerate([True, False, True]):
        wrapper.refresh = refresh
        if phase == 2:
            for control in controls:
                control.cond_hint_original = control.cond_hint_original + 100
        for batch_id, bboxes in enumerate(wrapper.batched_bboxes):
            shape = torch.Size((2 * len(bboxes), 1, 6, 6))
            wrapper.process_controlnet(shape, torch.float32, {"control_model": controls[0]}, [0, 1], bboxes, 2, batch_id)
            for index, control in enumerate(controls):
                expected = torch.cat([control.cond_hint_original[:, :, b.y * 8:(b.y + b.h) * 8,
                                      b.x * 8:(b.x + b.w) * 8].repeat(2, 1, 1, 1) for b in bboxes])
                torch.testing.assert_close(control.cond_hint, expected)
                if phase == 0:
                    saved[index, batch_id] = control.cond_hint
                elif phase == 1:
                    assert control.cond_hint is saved[index, batch_id]
                else:
                    assert control.cond_hint is not saved[index, batch_id]
    torch.testing.assert_close(controls[0].cond_hint_original, original + 100)


def test_tiled_repeat_and_reset_preserve_configuration(tiled):
    wrapper = tiled.AbstractDiffusion()
    x = torch.tensor([[1.0], [2.0]])
    torch.testing.assert_close(wrapper.repeat_tensor(x, 3), x.repeat(3, 1))
    torch.testing.assert_close(wrapper.repeat_tensor(x[:1], 3), torch.ones(3, 1))
    torch.testing.assert_close(wrapper.repeat_tensor(x, 3, concat=True, concat_to=5), x.repeat(3, 1)[:5])
    assert wrapper.repeat_tensor(x, 1) is x
    wrapper.tile_width, wrapper.tile_height, wrapper.tile_overlap, wrapper.tile_batch_size = 6, 5, 1, 2
    wrapper.weights = torch.ones(1)
    wrapper.control_params[(0,)] = [[torch.ones(1)]]
    wrapper.reset()
    assert (wrapper.tile_width, wrapper.tile_height, wrapper.tile_overlap, wrapper.tile_batch_size) == (6, 5, 1, 2)
    assert wrapper.weights is None and wrapper.control_params == {}


@pytest.mark.parametrize("disable_with_empty_gallery", [False, True])
def test_stitch_partial_failure_cleans_model_before_disable(stitch, disable_with_empty_gallery):
    cls, flags, _, encoder, p = stitch
    references = []
    p.sd_model.clear_references.side_effect = references.clear

    def encode(tensor, mode, model):
        if references:
            raise RuntimeError("second reference failed")
        references.append(tensor)

    encoder.side_effect = encode
    gallery = [(Image.new("RGB", (2, 2), color), None) for color in ("red", "blue")]
    with pytest.raises(RuntimeError, match="second reference failed"):
        cls().process(p, True, gallery)
    assert references == []
    assert not flags.is_referencing
    cls().process(p, disable_with_empty_gallery, [] if disable_with_empty_gallery else gallery)
    assert references == []


@pytest.mark.parametrize("syntax,step,expected", [
    ("0@0,0@0.5,1@0.5,1@1", 0, 0),
    ("0@0,0@0.5,1@0.5,1@1", 4, 0),
    ("0@0,0@0.5,1@0.5,1@1", 5, 1),
    ("0@0,0@0.5,1@0.5,1@1", 9, 1),
    ("0@0,0@0.5,1@0.5,1@1", 10, 1),
    ("0@0,1@0,2@1", 0, 1),
    ("0@0.3,1@0.3,2@1", 0, 0),
    ("0@0.3,1@0.3,2@1", 3, 1),
    ("0@0,1@0", 0, 1),
])
def test_lora_repeated_knots_are_right_continuous(lora, syntax, step, expected):
    cls, patches, _ = lora
    cls().before_process(SimpleNamespace(prompt=f"<lora:known:[{syntax}]>"))
    assert cls.mapping
    cls.adjust_lora(SimpleNamespace(sampling_step=step, total_sampling_steps=10))
    assert patches[0].patch[0][0] == pytest.approx(expected)
