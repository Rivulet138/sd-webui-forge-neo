"""Real CPU/joblib regressions for soft-inpainting histogram scheduling.

Only startup definitions are isolated. The numerical oracle independently
integrates sorted weight intervals, including the production zero padding.
"""

import math
import os
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from joblib import Parallel, cpu_count, delayed
from test_builtin_function_contracts import definitions

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "extensions-builtin/soft-inpainting/scripts/soft_inpainting.py"


def load_filter(parallel=Parallel, cpus=cpu_count, delay=delayed):
    return definitions(
        SOURCE, ["weighted_histogram_filter", "get_gaussian_kernel"],
        np=np, math=math, Parallel=parallel, delayed=delay, cpu_count=cpus,
    )


@pytest.fixture(autouse=True)
def cpu_offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Soft-inpainting regressions must not use CUDA or network")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.Tensor, "cuda", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def weighted_reference(image, kernel, center, low, high, min_width):
    center = np.broadcast_to(np.asarray(center), (2,))
    radius = int(max(center))
    padded = np.pad(image, radius, mode="constant")
    output = np.zeros_like(image)
    for row, col in np.ndindex(image.shape):
        start = np.array([row + radius, col + radius]) - center
        values = padded[start[0]:start[0] + kernel.shape[0], start[1]:start[1] + kernel.shape[1]]
        pairs = sorted(zip(values.flat, kernel.flat), key=lambda pair: pair[0])
        total = sum(float(weight) for _, weight in pairs)
        left, right = max(0, total * low), min(total, total * high)
        if right - left < min_width:
            midpoint = (left + right) / 2
            left, right = max(0, midpoint - min_width / 2), min(total, midpoint + min_width / 2)
        numerator = denominator = cumulative = 0.0
        for value, weight in pairs:
            overlap = max(0, min(right, cumulative + float(weight)) - max(left, cumulative))
            numerator += float(value) * overlap
            denominator += overlap
            cumulative += float(weight)
        output[row, col] = numerator / denominator if denominator > 0 else 0
    return output


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("low,high,width", [(0, 1, 1), (0.9, 1, 1), (0.25, 0.75, 1), (0.5, 0.5, 0.1), (0, 0.1, 100)])
def test_numerical_weighted_overlap_padding_and_input_preservation(dtype, low, high, width):
    # One reported CPU makes this a valid pre-fix numerical baseline as well.
    api = load_filter(cpus=lambda: 1)
    image = np.random.default_rng(417).normal(size=(7, 9)).astype(dtype)
    kernel = np.array([[0, 0.2, 0], [0.7, 1.0, 0.3], [0, 0.4, 0]], dtype=np.float64)
    before, weights_before = image.copy(), kernel.copy()
    image.setflags(write=False)
    kernel.setflags(write=False)
    result = api.weighted_histogram_filter(image, kernel, [1, 1], low, high, width, n_jobs=1)
    expected = weighted_reference(image, kernel, [1, 1], low, high, width)
    np.testing.assert_allclose(result, expected, rtol=1e-6 if dtype == np.float32 else 1e-12, atol=1e-12)
    np.testing.assert_array_equal(image, before)
    np.testing.assert_array_equal(kernel, weights_before)
    assert result.dtype == image.dtype and result.shape == image.shape
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize("jobs", [1, 8, -1])
@pytest.mark.parametrize("shape", [(1, 1), (1, 3), (2, 2), (0, 3), (3, 0), (0, 0)])
def test_tiny_and_empty_images_have_valid_chunks(shape, jobs):
    api = load_filter(cpus=lambda: 8)
    image = np.ones(shape, dtype=np.float32)
    result = api.weighted_histogram_filter(image, np.ones((3, 3)), 1, n_jobs=jobs)
    np.testing.assert_allclose(result, weighted_reference(image, np.ones((3, 3)), 1, 0, 1, 1))
    assert result.shape == shape and result.dtype == image.dtype


@pytest.mark.parametrize("center", [1, [1], np.array([1, 1])])
def test_zero_weights_produce_zero_without_nonfinite_values(center):
    api = load_filter(cpus=lambda: 1)
    with np.errstate(all="raise"):
        result = api.weighted_histogram_filter(np.ones((3, 4)), np.zeros((3, 3)), center, n_jobs=1)
    np.testing.assert_array_equal(result, np.zeros((3, 4)))


@pytest.fixture
def recorded_filter():
    calls = []

    def parallel(**kwargs):
        calls.append(kwargs.copy())
        # A scoped ASCII root permits exercising the pre-fix loky backend too.
        # The executor and its arithmetic remain real in both versions.
        return Parallel(**kwargs, temp_folder=str(ROOT))

    return SimpleNamespace(api=load_filter(parallel=parallel, cpus=lambda: 4), calls=calls)


def test_default_is_serial_after_cpu_benchmark(recorded_filter):
    api = recorded_filter.api
    image = np.arange(35, dtype=np.float64).reshape(5, 7)
    result = api.weighted_histogram_filter(image, np.ones((1, 1)), 0)
    np.testing.assert_array_equal(result, image)
    assert recorded_filter.calls == []


@pytest.mark.parametrize("jobs,workers", [(1, 1), (None, 1), (2, 2), (-1, 4), (-2, 3), (-99, 1), (99, 4)])
def test_worker_requests_and_cpu_limits(recorded_filter, jobs, workers):
    image = np.arange(35, dtype=np.float32).reshape(5, 7)
    result = recorded_filter.api.weighted_histogram_filter(image, np.ones((1, 1)), 0, n_jobs=jobs)
    np.testing.assert_array_equal(result, image)
    if workers == 1:
        assert recorded_filter.calls == []
    else:
        assert len(recorded_filter.calls) == 1
        assert recorded_filter.calls[0]["n_jobs"] == workers


def test_zero_jobs_rejected(recorded_filter):
    with pytest.raises(ValueError, match="n_jobs"):
        recorded_filter.api.weighted_histogram_filter(np.ones((4, 4)), np.ones((1, 1)), 0, n_jobs=0)


def test_real_parallel_execution_in_unicode_temp_path(tmp_path):
    unicode_temp = tmp_path / "溪羽-soft-inpainting"
    unicode_temp.mkdir()
    before_env = dict(os.environ)

    def parallel(**kwargs):
        return Parallel(**kwargs, temp_folder=str(unicode_temp))

    api = load_filter(parallel=parallel, cpus=lambda: 2)
    image = np.random.default_rng(88).random((11, 13), dtype=np.float32)
    kernel, center = api.get_gaussian_kernel(1.5, 2)
    result = api.weighted_histogram_filter(image, kernel, center, 0.9, 1, 1, n_jobs=2)
    result = api.weighted_histogram_filter(result, kernel, center, 0.25, 0.75, 1, n_jobs=2)
    expected = weighted_reference(image, kernel, center, 0.9, 1, 1)
    expected = weighted_reference(expected, kernel, center, 0.25, 0.75, 1)
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-7)
    assert dict(os.environ) == before_env
    assert list(unicode_temp.iterdir()) == []


def test_worker_cap_and_uneven_chunks():
    calls = []

    def parallel(**kwargs):
        calls.append(kwargs.copy())
        return Parallel(**kwargs, temp_folder=str(ROOT))

    api = load_filter(parallel=parallel, cpus=lambda: 64)
    image = np.arange(35, dtype=np.float64).reshape(5, 7)
    np.testing.assert_array_equal(api.weighted_histogram_filter(image, np.ones((1, 1)), 0, n_jobs=-1), image)
    assert calls[0]["n_jobs"] == 8


@pytest.mark.parametrize("jobs", [1, 2])
def test_numerical_errors_propagate(jobs):
    api = load_filter(cpus=lambda: 2)
    with pytest.raises(TypeError):
        api.weighted_histogram_filter(np.ones((3, 3)), np.ones((3, 3)), 1, percentile_min=None, n_jobs=jobs)


def test_explicit_parallel_request_runs_real_tasks_on_threads():
    seen = []
    caller = threading.get_ident()

    def record_delayed(function):
        def task(*args, **kwargs):
            seen.append((os.getpid(), threading.get_ident()))
            return function(*args, **kwargs)
        return delayed(task)

    api = load_filter(cpus=lambda: 2, delay=record_delayed)
    image = np.arange(35, dtype=np.float32).reshape(5, 7)
    result = api.weighted_histogram_filter(image, np.ones((1, 1)), 0, n_jobs=2)
    np.testing.assert_array_equal(result, image)
    assert len(seen) == 2
    assert all(pid == os.getpid() and thread != caller for pid, thread in seen)
    assert len({thread for _, thread in seen}) <= 2
