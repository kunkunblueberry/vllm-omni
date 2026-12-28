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
