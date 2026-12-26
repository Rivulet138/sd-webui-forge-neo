"""Real TorchAO checkpoint contracts, isolated from Forge's device startup."""

import ast
import builtins
import json
from pathlib import Path

import pytest
import safetensors
import safetensors.torch
import torch

ROOT = Path(__file__).resolve().parents[1]


def production_loader(**options):
    """Execute the unchanged production function without importing GPU startup."""
    path = ROOT / "backend/utils.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "load_torch_file")
    namespace = {"torch": torch, "safetensors": safetensors, "json": json,
                 "DISABLE_MMAP": False, "MMAP_TORCH_FILES": False, **options}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102 - Execute production implementation.
    return namespace["load_torch_file"]


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    initialized_before = torch.cuda.is_initialized()
    import backend.args as backend_args
    backend_args.args.cpu = True
    backend_args.args.disable_sage = True
    backend_args.args.disable_xformers = True
    backend_args.args.disable_flash = True
    memory = __import__("sys").modules.get("backend.memory_management")
    if memory is not None:
        memory.cpu_state = memory.CPUState.CPU

    def forbidden(*args, **kwargs):
        pytest.fail("TorchAO CPU tests attempted CUDA initialization")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.Tensor, "cuda", forbidden)
    yield
    assert torch.cuda.is_initialized() == initialized_before


@pytest.fixture
def quantized():
    pytest.importorskip("torchao")
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(27)
        model = torch.nn.Sequential(torch.nn.Linear(32, 16)).eval()
    config = Int8WeightOnlyConfig(version=2, set_inductor_config=False)
    quantize_(model, config, filter_fn=lambda module, fqn: isinstance(module, torch.nn.Linear))
    assert type(model[0].weight).__name__ == "Int8Tensor"
    assert model[0].weight.qdata.dtype == torch.int8
    assert model[0].weight.device.type == "cpu"
    return model


def assert_round_trip(original, state_dict):
    assert state_dict.keys() == original.state_dict().keys()
    weight = state_dict["0.weight"]
    assert type(weight) is type(original[0].weight)
    torch.testing.assert_close(weight.qdata, original[0].weight.qdata, rtol=0, atol=0)
    torch.testing.assert_close(weight.scale, original[0].weight.scale, rtol=0, atol=0)
    # Forge uses assign=True for meta models. Exercise its actual state-dict loader.
    from backend.state_dict import load_state_dict

    with torch.device("meta"):
        restored = torch.nn.Sequential(torch.nn.Linear(32, 16)).eval()
    load_state_dict(restored, state_dict)
    assert not restored[0].weight.is_meta
    assert type(restored[0].weight) is type(original[0].weight)
    x = torch.arange(64, dtype=torch.float32).reshape(2, 32) / 64
    with torch.inference_mode():
        expected = original(x)
        actual = restored(x)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mmap", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_torchao_pt_weights_only_round_trip(tmp_path, quantized, monkeypatch, mmap, wrapped):
    path = tmp_path / "int8.pt"
    sd = quantized.state_dict()
    torch.save({"state_dict": sd} if wrapped else sd, path)
    calls = []
    original_load = torch.load

    def traced_load(*args, **kwargs):
        calls.append(kwargs.copy())
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", traced_load)
    result, metadata = production_loader(MMAP_TORCH_FILES=mmap)(str(path), return_metadata=True)
    assert metadata is None
    assert calls[0]["weights_only"] is True
    assert bool(calls[0].get("mmap")) == mmap
    assert_round_trip(quantized, result)


@pytest.mark.parametrize("suffix", [".safetensors", ".sft"])
@pytest.mark.parametrize("disable_mmap", [False, True])
@pytest.mark.parametrize("return_metadata", [False, True])
def test_torchao_safetensors_reconstructs_quantized_tensor(tmp_path, quantized, suffix, disable_mmap, return_metadata):
    from torchao.prototype.safetensors.safetensors_support import (
        flatten_tensor_state_dict,
    )

    tensors, metadata = flatten_tensor_state_dict(quantized.state_dict())
    path = tmp_path / ("int8" + suffix)
    safetensors.torch.save_file(tensors, path, metadata=metadata)
    result = production_loader(DISABLE_MMAP=disable_mmap)(str(path), return_metadata=return_metadata)
    if return_metadata:
        result, returned_metadata = result
        assert returned_metadata == metadata
    assert_round_trip(quantized, result)


def test_torchao_safetensors_missing_piece_fails_explicitly(tmp_path, quantized):
    from torchao.prototype.safetensors.safetensors_support import (
        flatten_tensor_state_dict,
    )

    tensors, metadata = flatten_tensor_state_dict(quantized.state_dict())
    tensors.pop("0._weight_scale")
    path = tmp_path / "incomplete.safetensors"
    safetensors.torch.save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match="incomplete.*TorchAO|TorchAO.*incomplete"):
        production_loader()(str(path))


@pytest.mark.parametrize("metadata", [None, {"format": "pt", "note": "ordinary"}])
def test_ordinary_safetensors_does_not_import_torchao(tmp_path, monkeypatch, metadata):
    path = tmp_path / "plain.safetensors"
    safetensors.torch.save_file({"0.weight": torch.ones(2, 3)}, path, metadata=metadata)
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        assert not name.startswith("torchao"), "Plain checkpoint imported optional TorchAO"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    result, actual_metadata = production_loader()(str(path), return_metadata=True)
    torch.testing.assert_close(result["0.weight"], torch.ones(2, 3))
    assert actual_metadata == metadata


def test_torchao_safetensors_keeps_plain_auxiliary_tensor(tmp_path, quantized):
    from torchao.prototype.safetensors.safetensors_support import (
        flatten_tensor_state_dict,
    )

    tensors, metadata = flatten_tensor_state_dict(quantized.state_dict())
    tensors["aux.value"] = torch.tensor([3.0])
    path = tmp_path / "aux.safetensors"
    safetensors.torch.save_file(tensors, path, metadata=metadata)
    result = production_loader()(str(path))
    torch.testing.assert_close(result.pop("aux.value"), torch.tensor([3.0]))
    assert_round_trip(quantized, result)


def test_pickle_checkpoint_keeps_weights_only_security(tmp_path):
    import pickle
    from collections import UserDict

    path = tmp_path / "unsupported.pt"
    torch.save(UserDict({"0.weight": torch.ones(2, 3)}), path)
    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        production_loader()(str(path))
    with pytest.raises(AssertionError):
        production_loader()(str(path), safe_load=False)
