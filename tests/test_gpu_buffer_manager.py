"""Tests for persistent stereo GPU buffer ownership."""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules["torch"] = torch

from src.core.memory_manager import GPUBufferManager


def test_stereo_buffers_are_reused_for_same_resolution():
    manager = GPUBufferManager({}, array_module=np)
    left = np.zeros((8, 12), dtype=np.uint8)
    right = np.ones((8, 12), dtype=np.uint8)

    first = manager.prepare_stereo_frame(left, right, max_disparity=4)
    first_depth = first.depth
    first_cost = manager.cost_volume_buffer
    allocations = manager.allocation_count

    second = manager.prepare_stereo_frame(right, left, max_disparity=4)

    assert second is first
    assert second.depth is first_depth
    assert manager.cost_volume_buffer is first_cost
    assert manager.allocation_count == allocations
    np.testing.assert_array_equal(second.left, right)
    np.testing.assert_array_equal(second.right, left)


def test_stereo_buffers_resize_as_one_owned_set():
    manager = GPUBufferManager({}, array_module=np)
    manager.prepare_stereo_frame(
        np.zeros((4, 6), dtype=np.uint8),
        np.zeros((4, 6), dtype=np.uint8),
        max_disparity=3,
    )
    allocations = manager.allocation_count

    frame = manager.prepare_stereo_frame(
        np.zeros((5, 7), dtype=np.uint8),
        np.zeros((5, 7), dtype=np.uint8),
        max_disparity=4,
    )

    assert frame.left.shape == (5, 7)
    assert frame.depth.shape == (5, 7)
    assert manager.cost_volume_buffer.shape == (5, 7, 4)
    assert manager.path_cost_buffer.shape == (5, 7, 4)
    assert manager.allocation_count > allocations


def test_stereo_manager_rejects_non_uint8_input():
    manager = GPUBufferManager({}, array_module=np)
    invalid = np.zeros((4, 6), dtype=np.float32)

    try:
        manager.prepare_stereo_frame(invalid, invalid, max_disparity=3)
    except ValueError as error:
        assert "uint8" in str(error)
    else:
        raise AssertionError("Expected non-uint8 stereo images to be rejected")


def test_gpu_pipeline_has_no_processing_boundary_transfers_or_allocations():
    source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "stereo"
        / "stereo_pipeline_gpu.py"
    ).read_text()

    for operation in (
        "cp.asarray",
        "cp.asnumpy",
        "cp.array",
        "cp.empty",
        "cp.zeros",
    ):
        assert operation not in source
