"""Offline CPU contracts for the built-in IP-Adapter extension.

Production definitions execute with synthetic tensors and explicit model and
host boundaries. These tests do not load weights or initialize CUDA.
"""

import copy
import math
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from test_builtin_function_contracts import definitions

IP = "extensions-builtin/sd_forge_ipadapter/"


@pytest.fixture(autouse=True)
def offline_cpu(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline contracts attempted network access or CUDA initialization")

    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.Tensor, "cuda", forbidden)
    cuda_was_initialized = torch.cuda.is_initialized()
    yield
    assert torch.cuda.is_initialized() == cuda_was_initialized


@pytest.fixture
def ip():
    def attention(q, k, v, heads):
        return F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1)

    return definitions(IP + "lib_ipadapter/IPAdapterPlus.py", ["CrossAttentionPatch", "set_model_patch_replace"],
                       torch=torch, F=F, math=math, copy=copy,
                       attention=SimpleNamespace(attention_function=attention))


def patch_args(mask=None):
    adapter = SimpleNamespace(ip_layers=SimpleNamespace(to_kvs={"1_to_k_ip": torch.nn.Identity(), "1_to_v_ip": torch.nn.Identity()}))
    return dict(weight=0.5, ipadapter=adapter, number=0, cond=torch.ones(1, 2, 4),
                uncond=torch.zeros(1, 2, 4), weight_type="original", mask=mask, sigma_start=1.0, sigma_end=0.0)


@pytest.mark.parametrize("height,width,queries", [(4, 4, 4), (1, 64, 4), (8, 12, 6)])
@pytest.mark.parametrize("mask_value", [0.0, 1.0])
def test_ip_attention_mask_cfg_and_sigma_gate(ip, height, width, queries, mask_value):
    patch = ip.CrossAttentionPatch(**patch_args(torch.full((1, height, width), mask_value)))
    q = torch.zeros(2, queries, 4)
    context = torch.zeros(2, 2, 4)
    options = dict(cond_or_uncond=[0, 1], n_heads=1, original_shape=(2, 4, height, width), sigmas=torch.tensor([0.5]))
    result = patch(q, context, context, options)
    torch.testing.assert_close(result[0], torch.full((queries, 4), 0.5 * mask_value))
    torch.testing.assert_close(result[1], torch.zeros(queries, 4))
    options["sigmas"] = torch.tensor([2.0])
    torch.testing.assert_close(patch(q, context, context, options), torch.zeros_like(q))


def test_ip_attention_clone_does_not_leak_conditions_to_parent(ip):
    deepcopy = definitions("backend/utils.py", ["deepcopy_"]).deepcopy_
    original = SimpleNamespace(model_options={"transformer_options": {}})
    key = ("input", 1)
    ip.set_model_patch_replace(original, patch_args(), key)
    parent_patch = original.model_options["transformer_options"]["patches_replace"]["attn2"][key]
    clone = SimpleNamespace(model_options=deepcopy(original.model_options))
    ip.set_model_patch_replace(clone, patch_args(), key)
    cloned_patch = clone.model_options["transformer_options"]["patches_replace"]["attn2"][key]
    assert len(parent_patch.weights) == 1
    assert len(cloned_patch.weights) == 2
    assert cloned_patch is not parent_patch
    for name in ("weights", "ipadapters", "conds", "unconds", "masks", "weight_type", "sigma_start", "sigma_end", "unfold_batch"):
        assert len(getattr(parent_patch, name)) == 1
        assert len(getattr(cloned_patch, name)) == 2
    q, context = torch.zeros(2, 4, 4), torch.zeros(2, 2, 4)
    options = dict(cond_or_uncond=[0, 1], n_heads=1, original_shape=(2, 4, 4, 4), sigmas=torch.tensor([0.5]))
    torch.testing.assert_close(parent_patch(q, context, context, options)[0], torch.full((4, 4), 0.5))
    torch.testing.assert_close(cloned_patch(q, context, context, options)[0], torch.ones(4, 4))


@pytest.fixture
def ip_script():
    numpy_to_pytorch = definitions("modules_forge/utils.py", ["numpy_to_pytorch"], np=np, torch=torch).numpy_to_pytorch

    class Base:
        def __init__(self, *args):
            self.strength, self.start_percent, self.end_percent = 0.5, 0.1, 0.9

    return definitions(IP + "scripts/forge_ipadapter.py",
                       ["IPAdapterPatcher", "PreprocessorClipVisionForIPAdapter"], Path=Path,
                       ControlModelPatcher=Base, PreprocessorClipVision=Base, numpy_to_pytorch=numpy_to_pytorch,
                       IPAdapterApply=SimpleNamespace(apply_ipadapter=Mock(return_value=object())))


def test_ip_preprocess_rgb_normalization_and_mask_forwarding(ip_script):
    prep = ip_script.PreprocessorClipVisionForIPAdapter("name", "unused", "unused")
    prep.load_clipvision = Mock(return_value=object())
    image = np.array([[[0, 128, 255], [255, 0, 64]]], dtype=np.uint8)
    cond = prep(image, 224)
    torch.testing.assert_close(cond["image"], torch.from_numpy(image.astype(np.float32) / 255).unsqueeze(0))
    assert cond["image"].is_contiguous() and cond["weight_type"] == "original"
    unet = object()
    process = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=unet)))
    mask = torch.ones(1, 1, 2, 3)
    patch = ip_script.IPAdapterPatcher({"ip_adapter": {"weight": torch.ones(1)}})
    patch.process_before_every_sampling(process, cond, mask)
    call = ip_script.IPAdapterApply.apply_ipadapter.call_args.kwargs
    torch.testing.assert_close(call["attn_mask"], mask.squeeze(1))
    assert call["model"] is unet and call["clip_vision"] is cond["clip_vision"]
    assert process.sd_model.forge_objects.unet is ip_script.IPAdapterApply.apply_ipadapter.return_value


def test_ip_model_support_and_safetensor_namespace(ip_script):
    cls = ip_script.IPAdapterPatcher
    assert cls.try_build_from_state_dict({}, "unsupported.safetensors") is None
    tensor = torch.ones(2, 2)
    model = cls.try_build_from_state_dict({"ip_adapter.1.to_k_ip.weight": tensor, "image_proj.proj.weight": tensor}, "folder/ip-adapter-v2.SAFETENSORS")
    assert model.faceid_v2 and model.weight_v2
    assert model.ip_adapter["ip_adapter"]["1.to_k_ip.weight"] is tensor
    assert model.ip_adapter["image_proj"]["proj.weight"] is tensor


def test_ip_mask_interpolation_stays_in_unit_interval(ip):
    mask = torch.tensor([[[0.0, 1.0], [0.0, 1.0]]])
    patch = ip.CrossAttentionPatch(**patch_args(mask))
    q = torch.zeros(2, 16, 4)
    context = torch.zeros(2, 2, 4)
    options = dict(cond_or_uncond=[0, 1], n_heads=1, original_shape=(2, 4, 8, 8), sigmas=torch.tensor([0.5]))
    result = patch(q, context, context, options)
    assert result.min() >= 0 and result.max() <= 0.5


@pytest.mark.parametrize("height,width,queries", [(7, 9, 15), (12, 8, 10), (64, 1, 4)])
def test_ip_mask_has_exact_attention_token_count(ip, height, width, queries):
    patch = ip.CrossAttentionPatch(**patch_args(torch.ones(1, height, width)))
    q, context = torch.zeros(2, queries, 4), torch.zeros(2, 2, 4)
    options = dict(cond_or_uncond=[1, 0], n_heads=1, original_shape=(2, 4, height, width), sigmas=torch.tensor([0.5]))
    result = patch(q, context, context, options)
    torch.testing.assert_close(result[0], torch.zeros(queries, 4))
    torch.testing.assert_close(result[1], torch.full((queries, 4), 0.5))


def test_ip_attention_multiple_conditions_execute_without_state_growth(ip):
    args = patch_args(torch.ones(1, 4, 4))
    patch = ip.CrossAttentionPatch(**args)
    patch.set_new_condition(**args)
    q, context = torch.zeros(2, 4, 4), torch.zeros(2, 2, 4)
    options = dict(cond_or_uncond=[0, 1], n_heads=1, original_shape=(2, 4, 4, 4), sigmas=torch.tensor([0.5]))
    first = patch(q, context, context, options)
    torch.testing.assert_close(first[0], torch.ones(4, 4))
    torch.testing.assert_close(patch(q, context, context, options), first)
    assert len(patch.weights) == 2


@pytest.mark.parametrize("fail", [False, True])
def test_ip_apply_failure_preserves_original_unet(ip_script, fail):
    apply = ip_script.IPAdapterApply.apply_ipadapter
    original = object()
    process = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=original)))
    patch = ip_script.IPAdapterPatcher({})
    if fail:
        apply.side_effect = RuntimeError("explicit adapter boundary failure")
        with pytest.raises(RuntimeError, match="explicit adapter boundary"):
            patch.process_before_every_sampling(process, {}, None)
        assert process.sd_model.forge_objects.unet is original
    else:
        patch.process_before_every_sampling(process, {}, None)
        assert apply.call_args.kwargs["attn_mask"] is None


@pytest.mark.parametrize("cross_dim,expected_patches", [(8, 16), (2048, 70)])
def test_ip_apply_executes_real_routing_with_explicit_projection_boundary(ip, cross_dim, expected_patches):
    class ProjectionBoundary:
        def __init__(self, state, **kwargs):
            self.kwargs = kwargs
            self.ip_layers = SimpleNamespace(to_kvs={f"{2 * index + 1}_to_{kind}_ip": torch.nn.Identity()
                                                       for index in range(expected_patches) for kind in ("k", "v")})

        def to(self, *args, **kwargs):
            return self

        def get_image_embeds(self, cond, uncond):
            return cond, uncond

    api = definitions(IP + "lib_ipadapter/IPAdapterPlus.py", ["IPAdapterApply"],
                      torch=torch, IPAdapter=ProjectionBoundary,
                      set_model_patch_replace=ip.set_model_patch_replace,
                      memory_management=SimpleNamespace(should_use_fp16=lambda: False, get_torch_device=lambda: torch.device("cpu")))
    deepcopy = definitions("backend/utils.py", ["deepcopy_"]).deepcopy_
    model = SimpleNamespace(model_options={"transformer_options": {}},
                            model=SimpleNamespace(predictor=SimpleNamespace(percent_to_sigma=lambda percent: 1.0 - percent)))
    model.clone = lambda: SimpleNamespace(model_options=deepcopy(model.model_options))
    state = {"image_proj": {}, "ip_adapter": {"1.to_k_ip.weight": torch.zeros(4, cross_dim)}}
    embeds = torch.stack((torch.ones(1, 2, 4), torch.zeros(1, 2, 4)))
    work = api.IPAdapterApply.apply_ipadapter(state, model, 0.5, embeds=embeds, attn_mask=torch.ones(1, 4, 4), start_at=0.1, end_at=0.9)
    patches = work.model_options["transformer_options"]["patches_replace"]["attn2"]
    assert len(patches) == expected_patches
    assert sorted(patch.number for patch in patches.values()) == list(range(expected_patches))
    assert model.model_options == {"transformer_options": {}}
    patch = patches[("input", 1) if cross_dim == 8 else ("input", 4, 0)]
    q, context = torch.zeros(2, 4, 4), torch.zeros(2, 2, 4)
    options = dict(cond_or_uncond=[0, 1], n_heads=1, original_shape=(2, 4, 4, 4), sigmas=torch.tensor([0.5]))
    torch.testing.assert_close(patch(q, context, context, options)[0], torch.full((4, 4), 0.5))


def test_ip_faceid_rejects_missing_insightface_before_projection():
    projection = Mock(side_effect=AssertionError("Projection must not be constructed"))
    api = definitions(IP + "lib_ipadapter/IPAdapterPlus.py", ["IPAdapterApply"], torch=torch,
                      IPAdapter=projection,
                      memory_management=SimpleNamespace(should_use_fp16=lambda: False, get_torch_device=lambda: torch.device("cpu")))
    state = {"image_proj": {}, "ip_adapter": {"0.to_q_lora.down.weight": torch.ones(1)}}
    with pytest.raises(Exception, match="InsightFace must be provided"):
        api.IPAdapterApply.apply_ipadapter(state, object(), 1.0)
    projection.assert_not_called()
