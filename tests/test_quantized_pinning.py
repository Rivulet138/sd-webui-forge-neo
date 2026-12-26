import ast
import logging
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from comfy_kitchen.tensor.base import BaseLayoutParams, QuantizedTensor


def load_pinning_region(enabled=False):
    """Exercise production pinning without importing application startup."""
    path = Path(__file__).resolve().parents[1] / "backend/memory_management.py"
    source = path.read_text(encoding="utf-8")
    start = source.index("# region Pin")
    end = source.index("# region Conv3d", start)
    region = ast.parse(source[start:end], filename=str(path))
    namespace = {
        "torch": torch,
        "args": SimpleNamespace(pin_shared_memory=enabled),
        "WINDOWS": True,
        "is_nvidia": lambda: True,
        "is_amd": lambda: False,
        "is_device_cpu": lambda device: device.type == "cpu",
        "get_total_memory": lambda device: 1000,
        "get_torch_device": lambda: torch.device("cuda"),
        "logger": logging.getLogger(__name__),
    }
    exec(compile(region, str(path), "exec"), namespace)  # noqa: S102 - Execute the repository's isolated pinning region.
    return namespace


def quantized_parameter(qdata=None, shape=(4, 8)):
    if qdata is None:
        qdata = torch.zeros(32, dtype=torch.float8_e4m3fn)
    params = BaseLayoutParams(scale=torch.tensor(1.0), orig_dtype=torch.bfloat16, orig_shape=shape)
    return torch.nn.Parameter(QuantizedTensor(qdata, "pinning_test", params), requires_grad=False)


class QuantizedPinningTests(unittest.TestCase):
    def setUp(self):
        self.region = load_pinning_region()
        self.region["MAX_PINNED_MEMORY"] = 1024
        self.runtime = Mock()
        self.runtime.cudaHostRegister.return_value = 0
        self.runtime.cudaHostUnregister.return_value = 0
        self.clear_error = Mock()
        self.region["discard_cuda_async_error"] = self.clear_error
        cudart_patch = patch.object(torch.cuda, "cudart", return_value=self.runtime)
        cudart_patch.start()
        self.addCleanup(cudart_patch.stop)

    def pin(self, tensor):
        return self.region["pin_memory"](tensor)

    def unpin(self, tensor):
        return self.region["unpin_memory"](tensor)

    def assert_accounting(self, expected):
        self.assertEqual(self.region["PINNED_MEMORY"], expected)
        self.assertEqual(self.region["TOTAL_PINNED_MEMORY"], sum(expected.values()))

    def test_quantized_parameter_uses_fp8_backing_bytes(self):
        weight = quantized_parameter()
        self.assertEqual(type(weight).__name__, "QuantizedTensor")
        self.assertIsInstance(weight, torch.nn.Parameter)
        self.assertEqual(weight.numel() * weight.element_size(), 64)
        self.assertTrue(self.pin(weight))
        ptr = weight._qdata.untyped_storage().data_ptr()
        self.runtime.cudaHostRegister.assert_called_once_with(ptr, 32, 1)
        self.assert_accounting({ptr: 32})
        self.assertTrue(self.unpin(weight))
        self.runtime.cudaHostUnregister.assert_called_once_with(ptr)
        self.assert_accounting({})

    def test_padded_quantized_storage_uses_physical_size(self):
        weight = quantized_parameter(torch.zeros(80, dtype=torch.uint8))
        self.region["MAX_PINNED_MEMORY"] = 80
        self.assertTrue(self.pin(weight))
        self.runtime.cudaHostRegister.assert_called_once_with(weight._qdata.data_ptr(), 80, 1)
        self.assert_accounting({weight._qdata.data_ptr(): 80})

    def test_quantized_limit_accepts_exact_backing_size(self):
        self.region["MAX_PINNED_MEMORY"] = 32
        self.assertTrue(self.pin(quantized_parameter()))

    def test_quantized_limit_rejects_insufficient_capacity(self):
        self.region["MAX_PINNED_MEMORY"] = 31
        self.assertFalse(self.pin(quantized_parameter()))
        self.runtime.cudaHostRegister.assert_not_called()
        self.assert_accounting({})

    def test_limit_includes_existing_registrations(self):
        first = quantized_parameter()
        second = quantized_parameter()
        self.region["MAX_PINNED_MEMORY"] = 63
        self.assertTrue(self.pin(first))
        self.assertFalse(self.pin(second))
        self.assert_accounting({first._qdata.data_ptr(): 32})
        self.assertTrue(self.unpin(first))
        self.assertTrue(self.pin(second))

    def test_double_pin_and_unpin_do_not_duplicate_accounting(self):
        weight = quantized_parameter()
        self.assertTrue(self.pin(weight))
        self.assertFalse(self.pin(weight))
        self.runtime.cudaHostRegister.assert_called_once()
        self.assert_accounting({weight._qdata.data_ptr(): 32})
        self.assertTrue(self.unpin(weight))
        self.assertFalse(self.unpin(weight))
        self.runtime.cudaHostUnregister.assert_called_once()
        self.assert_accounting({})

    def test_shared_storage_is_registered_and_accounted_once(self):
        backing = torch.zeros(64, dtype=torch.uint8)
        first = quantized_parameter(backing[8:40])
        second = quantized_parameter(backing[24:56])
        self.assertTrue(self.pin(first))
        self.runtime.cudaHostRegister.assert_called_once_with(backing.data_ptr(), 64, 1)
        self.assertFalse(self.pin(second))
        self.assert_accounting({backing.data_ptr(): 64})
        self.assertTrue(self.unpin(second))
        self.assertFalse(self.unpin(first))
        self.runtime.cudaHostUnregister.assert_called_once_with(backing.data_ptr())
        self.assert_accounting({})

    def test_shared_storage_limit_uses_whole_allocation(self):
        weight = quantized_parameter(torch.zeros(64, dtype=torch.uint8)[8:40])
        self.region["MAX_PINNED_MEMORY"] = 32
        self.assertFalse(self.pin(weight))
        self.runtime.cudaHostRegister.assert_not_called()
        self.assert_accounting({})

    def test_failed_registration_preserves_accounting_and_can_retry(self):
        weight = quantized_parameter()
        self.runtime.cudaHostRegister.side_effect = [1, 0]
        self.assertFalse(self.pin(weight))
        self.assert_accounting({})
        self.clear_error.assert_called_once()
        self.assertTrue(self.pin(weight))
        self.assert_accounting({weight._qdata.data_ptr(): 32})

    def test_failed_unregister_preserves_accounting_and_can_retry(self):
        weight = quantized_parameter()
        self.assertTrue(self.pin(weight))
        self.runtime.cudaHostUnregister.side_effect = [1, 0]
        self.assertFalse(self.unpin(weight))
        self.assert_accounting({weight._qdata.data_ptr(): 32})
        self.clear_error.assert_called_once()
        self.assertFalse(self.pin(weight))
        self.assertTrue(self.unpin(weight))
        self.assert_accounting({})

    def test_runtime_exceptions_preserve_accounting(self):
        weight = quantized_parameter()
        self.runtime.cudaHostRegister.side_effect = RuntimeError("register failed")
        with self.assertRaisesRegex(RuntimeError, "register failed"):
            self.pin(weight)
        self.assert_accounting({})
        self.runtime.cudaHostRegister.side_effect = None
        self.assertTrue(self.pin(weight))
        self.runtime.cudaHostUnregister.side_effect = RuntimeError("unregister failed")
        with self.assertRaisesRegex(RuntimeError, "unregister failed"):
            self.unpin(weight)
        self.assert_accounting({weight._qdata.data_ptr(): 32})

    def test_ordinary_parameter_round_trip(self):
        weight = torch.nn.Parameter(torch.zeros(16, dtype=torch.float32))
        self.assertTrue(self.pin(weight))
        self.runtime.cudaHostRegister.assert_called_once_with(weight.data_ptr(), 64, 1)
        self.assert_accounting({weight.data_ptr(): 64})
        self.assertTrue(self.unpin(weight))
        self.assert_accounting({})

    def test_ordinary_tensor_is_rejected(self):
        self.assertFalse(self.pin(torch.zeros(16)))
        self.runtime.cudaHostRegister.assert_not_called()
        self.assert_accounting({})

    def test_ordinary_tensor_alias_can_unpin_parameter(self):
        weight = torch.nn.Parameter(torch.zeros(16))
        self.assertTrue(self.pin(weight))
        self.assertTrue(self.unpin(weight.detach()))
        self.assert_accounting({})

    def test_noncontiguous_backing_is_rejected(self):
        weights = [torch.nn.Parameter(torch.zeros(4, 8).t()), quantized_parameter(torch.zeros(8, 4, dtype=torch.uint8).t())]
        for weight in weights:
            with self.subTest(type=type(weight).__name__):
                self.assertFalse(self.pin(weight))
        self.runtime.cudaHostRegister.assert_not_called()
        self.assert_accounting({})

    def test_non_cpu_parameters_are_rejected(self):
        for weight in (torch.nn.Parameter(torch.empty(4, device="meta")), quantized_parameter(torch.empty(32, dtype=torch.uint8, device="meta"))):
            with self.subTest(type=type(weight).__name__):
                self.assertFalse(self.pin(weight))
                self.assertFalse(self.unpin(weight))
        self.runtime.cudaHostRegister.assert_not_called()
        self.runtime.cudaHostUnregister.assert_not_called()

    def test_empty_parameters_are_rejected(self):
        for weight in (torch.nn.Parameter(torch.empty(0)), quantized_parameter(torch.empty(0, dtype=torch.uint8), shape=(0,))):
            with self.subTest(type=type(weight).__name__):
                self.assertFalse(self.pin(weight))
        self.runtime.cudaHostRegister.assert_not_called()
        self.assert_accounting({})

    def test_externally_pinned_memory_is_rejected(self):
        with patch.object(torch.Tensor, "is_pinned", return_value=True):
            self.assertFalse(self.pin(quantized_parameter()))
            self.assertFalse(self.pin(torch.nn.Parameter(torch.zeros(4))))
        self.runtime.cudaHostRegister.assert_not_called()
        self.assert_accounting({})

    def test_disabled_pinning_is_rejected(self):
        for limit in (-1, 0):
            self.region["MAX_PINNED_MEMORY"] = limit
            self.assertFalse(self.pin(quantized_parameter()))
            self.assertFalse(self.unpin(quantized_parameter()))
        self.runtime.cudaHostRegister.assert_not_called()
        self.runtime.cudaHostUnregister.assert_not_called()

    def test_windows_limit_is_45_percent_of_ram(self):
        region = load_pinning_region(enabled=True)
        self.assertEqual(region["MAX_PINNED_MEMORY"], 450)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for real host registration")
class RealCudaQuantizedPinningTests(unittest.TestCase):
    def test_real_cuda_quantized_parameter_round_trip(self):
        region = load_pinning_region()
        region["MAX_PINNED_MEMORY"] = 1024 * 1024
        weight = quantized_parameter(torch.zeros(4096, dtype=torch.float8_e4m3fn), shape=(64, 64))
        ptr = weight._qdata.untyped_storage().data_ptr()
        try:
            self.assertTrue(region["pin_memory"](weight))
            self.assertTrue(weight._qdata.is_pinned())
            self.assertEqual(region["PINNED_MEMORY"], {ptr: 4096})
            self.assertEqual(region["TOTAL_PINNED_MEMORY"], 4096)
            self.assertFalse(region["pin_memory"](weight))
            copied = weight._qdata.to("cuda", non_blocking=True)
            torch.cuda.synchronize()
            torch.testing.assert_close(copied.cpu().float(), weight._qdata.float())
            self.assertTrue(region["unpin_memory"](weight))
            self.assertFalse(weight._qdata.is_pinned())
            self.assertFalse(region["unpin_memory"](weight))
            self.assertEqual(region["PINNED_MEMORY"], {})
            self.assertEqual(region["TOTAL_PINNED_MEMORY"], 0)
        finally:
            if ptr in region["PINNED_MEMORY"]:
                region["unpin_memory"](weight)


if __name__ == "__main__":
    unittest.main()
