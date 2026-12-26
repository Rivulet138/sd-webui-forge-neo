"""Production LLLite patch stacking and cleanup on real CPU Linear layers."""
import itertools
from typing import Optional

import pytest
import torch
from test_builtin_function_contracts import definitions


def make_stack(count):
    cls = definitions(
        "extensions-builtin/sd_forge_controlllite/lib_controllllite/lib_controllllite_anima.py",
        ["LLLiteModuleDiT"], torch=torch, nn=torch.nn, F=torch.nn.functional, Optional=Optional,
    ).LLLiteModuleDiT
    linear = torch.nn.Linear(4, 4).eval()
    patches = [cls(str(i), linear, 2, 4) for i in range(count)]
    for patch in patches:
        patch.apply_to()
    return linear, patches


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_lllite_unlinks_each_patch_in_any_order(order):
    linear, patches = make_stack(3)
    x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
    expected = torch.nn.functional.linear(x, linear.weight, linear.bias)
    for index in order:
        patches[index].restore()
        patches[index].restore()
        torch.testing.assert_close(linear(x), expected)
        assert patches[index].org_forward is None
    assert linear.forward.__self__ is linear
    for patch in patches:
        patch.apply_to()
    for patch in patches:
        patch.restore()
    torch.testing.assert_close(linear(x), expected)
    assert linear.forward.__self__ is linear


def test_lllite_preserves_unrelated_wrapper_after_cleanup():
    linear, patches = make_stack(1)
    x = torch.ones(1, 2, 4)
    previous = linear.forward
    def unrelated(value):
        return previous(value) + 1
    linear.forward = unrelated
    patches[0].restore()
    assert linear.forward is unrelated
    expected = torch.nn.functional.linear(x, linear.weight, linear.bias) + 1
    torch.testing.assert_close(linear(x), expected)


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_lllite_cleanup_keeps_remaining_active_controls(order):
    linear, patches = make_stack(3)
    x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
    active = set(range(3))
    for index, patch in enumerate(patches):
        patch.cond_emb = torch.ones(1, 2, 2)
        with torch.no_grad():
            patch.up.weight.zero_()
            patch.up.bias.fill_(index + 1)
    for index in order:
        patches[index].restore()
        active.remove(index)
        expected = torch.nn.functional.linear(x + sum(i + 1 for i in active), linear.weight, linear.bias)
        torch.testing.assert_close(linear(x), expected)
        assert patches[index].cond_emb is None
        assert all(patches[i].cond_emb is not None for i in active)
