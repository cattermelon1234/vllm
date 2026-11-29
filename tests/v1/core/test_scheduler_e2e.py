# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest

from vllm import LLM
from vllm.sampling_params import SamplingParams

MODEL = "vllm/tiny-random-LlamaForCausalLM"
PROMPT = "Hello my name is Robert and I"


@pytest.mark.parametrize(
    "tensor_parallel_size", [int(os.environ.get("VLLM_TEST_LENGTH_AWARE_TP", "1"))]
)
def test_length_aware_scheduler_generates_with_loaded_predictor(
    tmp_path, tensor_parallel_size, vllm_runner
):
    """Exercise real weights, feedback, lease replacement, and resume via LLM."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig

    from vllm.v1.worker.length_predictor import LengthPredictor

    hidden_size = AutoConfig.from_pretrained(MODEL).hidden_size
    predictor = LengthPredictor(hidden_size, 2)
    with torch.no_grad():
        for parameter in predictor.parameters():
            parameter.zero_()
        predictor.layers[2].bias.fill_(8)
    path = str(tmp_path / "length.safetensors")
    save_file(
        predictor.state_dict(),
        path,
        metadata={
            "contract_version": "1",
            "hidden_size": str(hidden_size),
            "mlp_hidden_size": "2",
        },
    )
    with vllm_runner(
        MODEL,
        enforce_eager=True,
        max_num_seqs=1,
        tensor_parallel_size=tensor_parallel_size,
        async_scheduling=False,
        scheduler_cls="vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler",
        additional_config={
            "length_aware_scheduler": {
                "lease_iterations": 2,
                "predictor_checkpoint": path,
            }
        },
    ) as engine:
        outputs = engine.llm.generate(
            [PROMPT] * 3,
            SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
        )
        assert len(outputs) == 3
        assert all(len(output.outputs[0].token_ids) == 8 for output in outputs)
        assert all(output.outputs[0].finish_reason == "length" for output in outputs)


@pytest.fixture(scope="module")
def llm() -> LLM:
    return LLM(
        MODEL,
        enforce_eager=True,
        enable_prefix_caching=True,
        long_prefill_token_threshold=2,
        max_num_batched_tokens=6,
        max_num_seqs=3,
        block_size=16,
    )


def test_concurrent_partial_prefill(llm):
    outputs = llm.generate([PROMPT] * 3)
    assert len(outputs) == 3
    for output in outputs:
        assert len(output.outputs) == 1


def test_prefix_cache_stats_is_recorded(llm):
    # 17 tokens will make sure first 16 tokens are cached in a block
    input_tokens = {"prompt_token_ids": [101] * 17}
    _ = llm.generate([input_tokens])
    outputs = llm.generate([input_tokens])
    assert outputs[0].num_cached_tokens == 16
