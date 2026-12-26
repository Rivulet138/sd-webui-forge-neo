"""Offline contracts for built-ins, executing production AST definitions on CPU.

Only startup imports/registration are excluded. Function and class bodies are
compiled unchanged. Dependencies supplied below stand in for generation/UI
boundaries, never for the numerical or parsing functions under test.
"""

import ast
import csv
import logging
import math
import re
import shlex
import socket
from dataclasses import dataclass
from io import StringIO
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def definitions(path, names, **dependencies):
    """Load named production definitions without running Forge startup."""
    source = ROOT / path
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    selected = []
    found = set()
    for node in tree.body:
        declared = {node.name} if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else set()
        if isinstance(node, ast.Assign):
            declared = {target.id for target in node.targets if isinstance(target, ast.Name)}
        if declared & set(names):
            selected.append(node)
            found.update(declared)
    assert set(names) <= found, f"Missing production definitions in {path}: {set(names) - found}"
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    isolated = ast.fix_missing_locations(ast.Module(body=[future, *selected], type_ignores=[]))
    namespace = {"__name__": __name__, **dependencies}
    exec(compile(isolated, str(source), "exec"), namespace)  # noqa: S102 - Execute actual isolated production definitions.
    return SimpleNamespace(**namespace)


@pytest.fixture(autouse=True)
def offline_cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline built-in contracts attempted network access or CUDA initialization")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(torch.Tensor, "cuda", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)


@pytest.fixture
def parser():
    return definitions(
        "scripts/prompts_from_file.py",
        ["process_model_tag", "process_vae_tag", "process_string_tag", "process_int_tag", "process_float_tag",
         "process_boolean_tag", "prompt_tags", "cmdargs", "load_prompt_file"],
        shlex=shlex,
        sd_models=SimpleNamespace(get_closet_checkpoint_match=lambda name: SimpleNamespace(name="canonical.safetensors") if name == "known" else None),
        sd_vae=SimpleNamespace(vae_dict={}),
        sd_samplers=SimpleNamespace(samplers_map={"euler": "Euler", "euler a": "Euler a"}),
        gr=SimpleNamespace(update=lambda **kwargs: kwargs, skip=lambda: "skip"),
    )


def test_file_prompt_quoted_and_unquoted_text_and_typed_options(parser):
    result = parser.cmdargs('--prompt "a red cat" on a mat --negative_prompt blur bad hands --seed -1 --steps 12 --cfg_scale 3.5 --sampler_name "eULer A" --restore_faces true --tiling false --sd_model known')
    assert result == {"prompt": "a red cat on a mat", "negative_prompt": "blur bad hands", "seed": -1,
                      "steps": 12, "cfg_scale": 3.5, "sampler_name": "Euler a", "restore_faces": True,
                      "tiling": False, "sd_model": "canonical.safetensors"}


def test_file_prompt_empty_duplicate_and_unicode(parser):
    assert parser.cmdargs("") == {}
    assert parser.cmdargs('--prompt "溪羽 夜景" --seed 1 --seed 9') == {"prompt": "溪羽 夜景", "seed": 9}


@pytest.mark.parametrize("line,error,message", [
    ("prompt cat", AssertionError, "must start"),
    ("--steps", AssertionError, "missing argument"),
    ("--unknown 2", AssertionError, "unknown commandline"),
    ("--steps many", ValueError, "invalid literal"),
    ('--prompt "unterminated', ValueError, "No closing quotation"),
    ("--sd_model missing", AssertionError, "Unknown checkpoint"),
])
def test_file_prompt_invalid_arguments(parser, line, error, message):
    with pytest.raises(error, match=message):
        parser.cmdargs(line)


def test_prompt_file_decodes_and_strips_lines(parser):
    assert parser.load_prompt_file(None) == (None, "skip")
    assert parser.load_prompt_file("  溪羽 \r\n cat \n".encode() + b"\xff") == (
        None, {"value": "溪羽\ncat\n", "lines": 7},
    )


@pytest.mark.parametrize("negative,at_start,delimiter,different", [
    (False, False, "comma", False), (False, True, "space", True),
    (True, False, "space", True), (True, True, "comma", False),
])
def test_prompt_matrix_combinations_and_generation_boundary(negative, at_start, delimiter, different):
    tiles = [Image.new("RGB", (8, 8), (index * 40, 0, 0)) for index in range(4)]
    processed = SimpleNamespace(images=tiles.copy(), infotexts=["info"] * 4, seed=41)
    process = Mock(return_value=processed)
    grid = Image.new("RGB", (16, 16))
    grid_inputs = []
    def make_grid(values, *args, **kwargs):
        grid_inputs.append((values.copy(), args, kwargs))
        return grid
    image_api = SimpleNamespace(image_grid=Mock(side_effect=make_grid), draw_prompt_matrix=Mock(return_value=grid), save_image=Mock())
    matrix = definitions(
        "scripts/prompt_matrix.py", ["PromptMatrix"],
        scripts=SimpleNamespace(Script=object), fix_seed=Mock(), process_images=process,
        images=image_api, math=math, logger=logging.getLogger(__name__), opts=SimpleNamespace(grid_save=False),
    )
    varying = "base| ,red, |blue"
    p = SimpleNamespace(prompt=["positive"] if negative else varying,
                        negative_prompt=[varying] if negative else "negative", seed=41, batch_size=3)
    result = matrix.PromptMatrix().run(p, at_start, different, "negative" if negative else "positive", delimiter, 6)
    joiner = ", " if delimiter == "comma" else " "
    selections = [[], ["red"], ["blue"], ["red", "blue"]]
    expected = [joiner.join(parts + ["base"] if at_start else ["base"] + parts) for parts in selections]
    assert (p.negative_prompt if negative else p.prompt) == expected
    assert (p.prompt if negative else p.negative_prompt) == (["positive"] if negative else "negative")
    assert p.prompt_for_display == ("positive" if negative else varying)
    assert p.seed == ([41, 42, 43, 44] if different else [41] * 4)
    assert p.batch_size == 1 and p.n_iter == 4 and p.do_not_save_grid
    process.assert_called_once_with(p)
    matrix.fix_seed.assert_called_once_with(p)
    assert grid_inputs == [(tiles, (1,), {"rows": 2})]
    image_api.draw_prompt_matrix.assert_called_once_with(grid, 8, 8, varying.split("|"), 6)
    image_api.save_image.assert_not_called()
    assert result.images == [grid, *tiles]
    assert result.index_of_first_image == 1 and result.infotexts == ["info"] * 5


@pytest.fixture
def xyz():
    return definitions(
        "scripts/xyz_grid.py",
        ["apply_field", "apply_prompt", "apply_order", "apply_size", "apply_override", "confirm_range",
         "confirm_samplers", "list_to_csv_string", "csv_string_to_list_strip", "format_lora_label"],
        csv=csv, StringIO=StringIO, chain=chain, re=re, logger=logging.getLogger(__name__),
        sd_samplers=SimpleNamespace(samplers_map={"euler": "Euler"}),
    )


def test_xyz_field_override_and_prompt_replacement(xyz):
    p = SimpleNamespace(prompt="cat and cat", negative_prompt="bad cat", override_settings={})
    xyz.apply_field("steps")(p, 17, [])
    xyz.apply_override("CLIP_stop_at_last_layers")(p, 2, [])
    xyz.apply_override("flag", boolean=True)(p, "TRUE", [])
    xyz.apply_prompt(p, "dog", ["cat", "dog"])
    assert (p.steps, p.prompt, p.negative_prompt) == (17, "dog and dog", "bad dog")
    assert p.override_settings == {"CLIP_stop_at_last_layers": 2, "flag": True}
    with pytest.raises(RuntimeError, match="did not find"):
        xyz.apply_prompt(p, "fox", ["missing"])
    assert p.prompt == "dog and dog"


def test_xyz_order_size_and_validation(xyz):
    p = SimpleNamespace(prompt="cat, red, blue!", width=64, height=64)
    xyz.apply_order(p, ["blue", "cat", "red"], None)
    assert p.prompt == "blue, cat, red!"
    xyz.apply_size(p, " 128 x 96 ", None)
    assert (p.width, p.height) == (128, 96)
    xyz.apply_size(p, "invalid", None)
    assert (p.width, p.height) == (128, 96)
    validate = xyz.confirm_range(0, 1, "Strength")
    validate(p, [0, 0.5, 1])
    with pytest.raises(ValueError, match="out of range"):
        validate(p, [1.01])
    xyz.confirm_samplers(p, ["EULER"])
    with pytest.raises(ValueError, match="Unknown Sampler"):
        xyz.confirm_samplers(p, ["missing"])


@pytest.mark.parametrize("values", [[], ["one"], ["red, blue", 'a "quote"', "溪羽"], ["a", "b", "c"]])
def test_xyz_csv_roundtrip(xyz, values):
    assert xyz.csv_string_to_list_strip(xyz.list_to_csv_string(values)) == values


def test_xyz_lora_label_rounding(xyz):
    assert xyz.format_lora_label(None, None, "<lora:portrait:0.12345:1.23456>, <lora:ink:1>") == "portrait:0.123:1.235, ink:1.0"
    assert xyz.format_lora_label(None, None, "plain text") == "plain text"


@pytest.fixture
def degrid():
    return definitions(
        "scripts/degrid.py",
        ["_KERNEL", "_NORM", "_PAD", "NEGLIGIBLE_AMP", "extract_grid", "lattice_amp", "_subsample", "auto_limit", "degrid", "ScriptPostprocessingDegrid"],
        torch=torch, F=F, np=np, Image=Image,
        scripts_postprocessing=SimpleNamespace(ScriptPostprocessing=object),
    )


def test_degrid_disabled_preserves_image_identity(degrid):
    image = Image.new("RGB", (16, 16), "red")
    pp = SimpleNamespace(image=image)
    degrid.ScriptPostprocessingDegrid().process(pp, degrid_enabled=False)
    assert pp.image is image


@pytest.mark.parametrize("shape", [(8, 16), (16, 8), (4, 4)])
def test_degrid_extract_small_images_returns_zero(degrid, shape):
    x = torch.ones((1, 3, *shape), device="cpu")
    assert torch.equal(degrid.extract_grid(x), torch.zeros_like(x))


@pytest.mark.parametrize("threshold", [0.0, 0.04, 0.05, 0.5, 1.0])
def test_degrid_constant_rgb_is_unchanged(degrid, threshold):
    image = torch.tensor([0.1, 0.5, 0.9], device="cpu").expand(16, 18, 3).clone()
    result = degrid.degrid(image, threshold)
    torch.testing.assert_close(result, image)
    assert result.device.type == "cpu"


@pytest.mark.parametrize("threshold", [0.0, 0.5])
def test_degrid_removes_low_amplitude_periodic_lattice(degrid, threshold):
    parity = ((torch.arange(16)[:, None] + torch.arange(18)[None, :]) % 2).float() * 2 - 1
    image = (0.5 + 0.01 * parity)[..., None].expand(-1, -1, 3).clone()
    before = image.clone()
    cleaned = degrid.degrid(image, threshold)
    assert cleaned.shape == image.shape and torch.isfinite(cleaned).all()
    assert (cleaned - 0.5).abs().max() < 1e-6
    torch.testing.assert_close(image, before)


def test_degrid_auto_limit_clamps_and_subsamples(degrid):
    corr = torch.stack([torch.zeros(3, 10, 10), torch.ones(3, 10, 10)])
    torch.testing.assert_close(degrid.auto_limit(corr), torch.tensor([0.004, 0.05]))
    flat = torch.arange(21)
    assert torch.equal(degrid._subsample(flat, max_samples=5), flat[::5])
    assert degrid._subsample(flat, max_samples=30) is flat


def test_degrid_single_pixel_is_unchanged(degrid):
    image = torch.full((1, 1, 3), 0.5)
    torch.testing.assert_close(degrid.degrid(image, 0), image)


@pytest.fixture
def soft():
    dtype = definitions("modules/torch_utils.py", ["float64"], torch=torch)
    return definitions(
        "extensions-builtin/soft-inpainting/scripts/soft_inpainting.py",
        ["SoftInpaintingSettings", "processing_uses_inpainting", "latent_blend", "get_modified_nmask", "smoothstep", "smootherstep", "get_gaussian_kernel"],
        torch=torch, np=np, math=math, dataclass=dataclass, float64=dtype.float64,
    )


@pytest.mark.parametrize("attribute", ["mask", "image_mask", "nmask"])
def test_soft_detects_present_masks_including_zero(soft, attribute):
    assert not soft.processing_uses_inpainting(SimpleNamespace())
    assert not soft.processing_uses_inpainting(SimpleNamespace(**{attribute: None}))
    assert soft.processing_uses_inpainting(SimpleNamespace(**{attribute: 0}))


def test_soft_mask_schedule_and_smooth_curves(soft):
    settings = soft.SoftInpaintingSettings(2, 0.5, 1, 0, 1, 1)
    mask = torch.tensor([0, 0.25, 0.5, 1.0])
    torch.testing.assert_close(soft.get_modified_nmask(settings, mask, 2), mask.square())
    torch.testing.assert_close(soft.get_modified_nmask(settings, mask, 0), torch.ones_like(mask))
    x = np.linspace(0, 1, 101)
    for curve in (soft.smoothstep, soft.smootherstep):
        y = curve(x)
        assert (y[0], y[-1]) == (0, 1)
        assert np.all(np.diff(y) >= 0)
        np.testing.assert_allclose(y, 1 - curve(1 - x), atol=1e-14)


@pytest.mark.parametrize("video", [False, True])
@pytest.mark.parametrize("mix", [0.0, 0.5, 1.0])
def test_soft_latent_blend_magnitude_and_no_input_mutation(soft, video, mix):
    shape = (1, 2, 2, 3, 4) if video else (1, 2, 3, 4)
    a = torch.zeros(shape)
    b = torch.zeros(shape)
    a[:, 0] = 3
    b[:, 1] = 4
    original_a, original_b = a.clone(), b.clone()
    mask = torch.full((1, 3, 4), mix)
    settings = soft.SoftInpaintingSettings(1, 1, 1, 0, 1, 1)
    result = soft.latent_blend(settings, a, b, mask)
    linear = a * (1 - mix) + b * mix
    expected = linear * ((3 * (1 - mix) + 4 * mix) / (torch.linalg.vector_norm(linear, dim=1, keepdim=True).double() + 1e-5)).float()
    torch.testing.assert_close(result, expected)
    assert result.shape == a.shape and result.dtype == a.dtype
    torch.testing.assert_close(a, original_a)
    torch.testing.assert_close(b, original_b)


def test_soft_zero_latents_are_finite_and_gaussian_is_symmetric(soft):
    settings = soft.SoftInpaintingSettings(1, 1, 4, 0, 1, 1)
    zeros = torch.zeros(1, 4, 3, 3)
    assert torch.equal(soft.latent_blend(settings, zeros, zeros, torch.full((1, 3, 3), 0.5)), zeros)
    kernel, center = soft.get_gaussian_kernel(1.0, 2)
    assert kernel.shape == (5, 5) and center == 2 and kernel[center, center] == pytest.approx(1)
    np.testing.assert_allclose(kernel, kernel[::-1, ::-1])
    assert np.all(kernel >= 0) and kernel[0, 0] < kernel[1, 1] < kernel[2, 2]


@pytest.fixture
def preprocessors():
    utils = definitions("modules_forge/utils.py", ["HWC3", "pad64", "safer_memory", "resize_image_with_pad"], np=np, cv2=cv2, math=math)
    return definitions(
        "modules_forge/supported_preprocessor.py", ["PreprocessorParameter", "Preprocessor", "PreprocessorNone", "PreprocessorCanny"],
        torch=torch, cv2=cv2, resize_image_with_pad=utils.resize_image_with_pad,
    ), utils


def test_preprocessor_none_preserves_image_identity(preprocessors):
    api, _ = preprocessors
    image = np.zeros((23, 31, 3), dtype=np.uint8)
    preprocessor = api.PreprocessorNone()
    assert preprocessor(image, resolution=64) is image
    assert preprocessor.model_patcher is None


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_preprocessor_canny_real_pixels_padding_and_channels(preprocessors, channels):
    api, _ = preprocessors
    image = np.zeros((24, 40, channels), dtype=np.uint8)
    image[6:18, 10:30, :min(channels, 3)] = 255
    if channels == 4:
        image[..., 3] = 255
    before = image.copy()
    canny = api.PreprocessorCanny()
    result = canny(image, resolution=48, slider_1=100, slider_2=200)
    assert result.shape == (48, 80, 3) and result.dtype == np.uint8
    assert result.flags.c_contiguous
    assert set(np.unique(result)) == {0, 255}
    assert 20 < np.count_nonzero(result[..., 0]) < result.shape[0] * result.shape[1] // 4
    np.testing.assert_array_equal(result[..., 0], result[..., 1])
    np.testing.assert_array_equal(result[..., 1], result[..., 2])
    np.testing.assert_array_equal(image, before)
    assert canny.model_patcher is None


def test_preprocessor_constant_has_no_edges_and_unpads(preprocessors):
    api, utils = preprocessors
    image = np.full((17, 29, 3), 127, dtype=np.uint8)
    padded, unpad = utils.resize_image_with_pad(image, 34)
    assert padded.shape == (64, 64, 3)
    restored = unpad(padded)
    assert restored.shape == (34, 58, 3)
    np.testing.assert_array_equal(restored, np.full((34, 58, 3), 127, dtype=np.uint8))
    assert not api.PreprocessorCanny()(image, 34, 100, 200).any()
