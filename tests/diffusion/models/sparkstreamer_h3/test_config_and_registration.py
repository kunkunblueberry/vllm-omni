# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""CPU contract tests for SparkStreamer-H3 configuration and built-in registration."""

from __future__ import annotations

import os

import pytest

from vllm_omni.diffusion.models.sparkstreamer_h3.config import (
    SparkStreamerConfig,
    configure_single_card,
    reject_removed_switches,
    resolve_vae_two_phase,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_model_config_defaults_and_single_card_preset_do_not_mutate_environ():
    env_before = dict(os.environ)
    default_cfg = SparkStreamerConfig.from_model_config({})
    assert default_cfg.fast is False
    assert default_cfg.rola_lowrank is True
    assert default_cfg.history_chunks == 5
    assert default_cfg.offload_blocks == 0
    assert default_cfg.kv_offload == "0"

    single_cfg = SparkStreamerConfig.from_model_config(
        {
            "sparkstreamer_single_card": True,
            "sparkstreamer_fast": True,
        }
    )
    assert single_cfg.single_card is True
    assert single_cfg.fast is False
    assert single_cfg.offload_blocks == 50
    assert single_cfg.offload_mode == "streaming"
    assert single_cfg.adaln_offload is True
    assert single_cfg.vae_layerwise is True
    assert single_cfg.encoder_layerwise is True
    assert single_cfg.kv_offload == "auto"

    plan = configure_single_card({"sparkstreamer_single_card": True, "sparkstreamer_fast": True})
    assert plan["enabled"] is True
    assert plan["fast_forced_off"] is True
    assert plan["blocks"] == 50
    assert dict(os.environ) == env_before


def test_removed_ptq_and_invalid_two_phase_combinations_fail_fast():
    reject_removed_switches({})
    reject_removed_switches({"sparkstreamer_ptq": False})
    with pytest.raises(ValueError, match="sparkstreamer_ptq"):
        reject_removed_switches({"sparkstreamer_ptq": "kernels"})

    assert resolve_vae_two_phase({}) is False
    assert resolve_vae_two_phase({"sparkstreamer_vae_two_phase": True}, step_execution=False) is True
    with pytest.raises(ValueError, match="step execution"):
        resolve_vae_two_phase({"sparkstreamer_vae_two_phase": True}, step_execution=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_vae_two_phase({"sparkstreamer_vae_two_phase": True, "sparkstreamer_vae_layerwise": True})
    single_two_phase = SparkStreamerConfig.from_model_config(
        {"sparkstreamer_single_card": True, "sparkstreamer_vae_two_phase": True}
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_vae_two_phase(
            {"sparkstreamer_vae_two_phase": True},
            vae_layerwise=single_two_phase.vae_layerwise,
        )

    false_str_cfg = SparkStreamerConfig.from_model_config({"sparkstreamer_rola_enabled": "false"})
    assert false_str_cfg.rola_enabled is False
    assert false_str_cfg.to_model_config_overrides()["sparkstreamer_rola_enabled"] is False


def test_capture_with_resident_blocks_skips_graph_when_vae_layerwise_hooks_installed():
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.sparkstreamer_h3 import vae as vae_mod

    decoder = SimpleNamespace(
        vae=SimpleNamespace(model=SimpleNamespace(decoder=SimpleNamespace(_sparkar_layerwise_hooks=[object()]))),
    )
    assert vae_mod.capture_with_resident_blocks(decoder, 48, 84) is None


def test_to_model_config_overrides_does_not_clobber_trained_rola_contract():
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.sparkstreamer_h3.checkpoint import trained_rola_model_config

    raw = {"sparkstreamer_rola_provider": "triton"}
    cfg = SparkStreamerConfig.from_model_config(raw)
    merged = {**raw, **cfg.to_model_config_overrides()}
    assert "sparkstreamer_rola_enabled" not in merged
    assert "sparkstreamer_rola_dense_chunks" not in merged

    adapter = SimpleNamespace(
        rola_contract={
            "version": "h3-rola.v2",
            "config": {"topk_ratio": 0.1, "rank": 128, "block_size": 64, "dense_chunks": 2},
        }
    )
    resolved = trained_rola_model_config(merged, adapter)
    assert resolved["sparkstreamer_rola_enabled"] is True
    assert resolved["sparkstreamer_rola_dense_chunks"] == 2
    assert resolved["sparkstreamer_rola_provider"] == "triton"
