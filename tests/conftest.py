"""Shared pytest fixtures for the Two Clocks engine tests."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.scripted_lm import canary_model as _make_canary_model
from tests.helpers.tiny_qwen import make_tiny_qwen


@pytest.fixture
def tiny_model():
    return make_tiny_qwen()


@pytest.fixture
def canary_model():
    return _make_canary_model()


def pytest_collection_modifyitems(config, items):
    if torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0):
        return
    skip = pytest.mark.skip(reason="requires a CUDA T4 device")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)
