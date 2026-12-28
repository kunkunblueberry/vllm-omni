# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""CPU tests for SparkStreamer-H3 AV chunking, RoLA dispatch, fastpath, and QAT."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.sparkstreamer_h3 import (
    cache as cache_module,
)
from vllm_omni.diffusion.models.sparkstreamer_h3 import (
    quantization as fake_quant,
)
from vllm_omni.diffusion.models.sparkstreamer_h3.quantization import QATMixedConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_audio_kv_stream_commits_with_the_video_and_keeps_five_chunks():
    cache = cache_module.SparkARServingKVCache(2)
    for chunk in range(7):
        for layer in range(2):
            cache.stage(layer, chunk, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
            cache.stage_audio(
                layer, chunk, torch.full((1, 2 + chunk, 1, 2), float(chunk)), torch.zeros(1, 2 + chunk, 1, 2)
            )
        cache.commit_chunk(chunk)
    history = cache.audio_history(0, 7)
    assert [entry[0] for entry in history] == [2, 3, 4, 5, 6]
    assert [entry[1].shape[1] for entry in history] == [4, 5, 6, 7, 8]
    cache.stage(0, 7, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
    cache.stage(1, 7, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
    cache.stage_audio(0, 7, torch.zeros(1, 2, 1, 2), torch.zeros(1, 2, 1, 2))
    with pytest.raises(RuntimeError, match="audio KV commit"):
        cache.commit_chunk(7)
    cache.abort()
    assert not cache.pending
    assert not cache.audio_pending


def test_resolve_quant_and_adaln_bf16_routing():
    trained = {"weight_format": "nvfp4", "activation_format": "nvfp4"}
    assert fake_quant.resolve_quant("auto", None) is None
    assert fake_quant.resolve_quant("auto", trained).weight_format == "nvfp4"
    assert fake_quant.resolve_quant("off", trained) is None
    assert fake_quant.resolve_quant("on", trained).weight_format == "nvfp4"
    with pytest.raises(ValueError, match="needs a QAT-trained checkpoint"):
        fake_quant.resolve_quant("on", None)

    config = QATMixedConfig()
    assert config.quantizes_prefix("transformer_blocks.0.adaln_proj") is False
    assert config.quantizes_prefix("transformer_blocks.0.attn.to_q") is True
    assert config.quantizes_prefix("transformer_blocks.0.ff.net.2") is True


def test_writer_hook_respects_writing_contextvar():
    from vllm_omni.diffusion.models.sparkstreamer_h3.checkpoint import _writer_hook, writing

    class _Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.sparkstreamer_writer = lambda x: torch.ones_like(x) * 3.0

    mod = _Dummy()
    x = torch.zeros(2, 4)
    base = torch.ones(2, 4)
    assert torch.equal(_writer_hook(mod, (x,), base), base)
    with writing(True):
        assert torch.equal(_writer_hook(mod, (x,), base), base + 3.0)
    assert torch.equal(_writer_hook(mod, (x,), base), base)
