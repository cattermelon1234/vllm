# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest

from vllm import LLM
from vllm.sampling_params import SamplingParams

MODEL = "vllm/tiny-random-LlamaForCausalLM"
PROMPT = "Hello my name is Robert and I"


def test_oracle_scheduler_generates_without_predictor_weights(vllm_runner):
    """Synthetic ground truth drives leases without loading an MLP checkpoint."""
    with vllm_runner(
        MODEL,
        enforce_eager=True,
        async_scheduling=False,
        max_num_seqs=1,
        max_model_len=128,
        scheduler_cls="vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler",
        additional_config={
            "length_aware_scheduler": {
                "oracle_accuracy": 0.8,
                "oracle_seed": 6800,
                "lease_iterations": 2,
            }
        },
    ) as engine:
        lengths = [24, 4, 12]
        params = [
            SamplingParams(
                temperature=0,
                ignore_eos=True,
                max_tokens=length,
                extra_args={
                    "length_aware_oracle_length": length,
                    "length_aware_oracle_key": str(i),
                },
            )
            for i, length in enumerate(lengths)
        ]
        outputs = engine.llm.generate([PROMPT] * len(lengths), params, use_tqdm=False)
        assert [len(output.outputs[0].token_ids) for output in outputs] == lengths
        assert all(output.outputs[0].finish_reason == "length" for output in outputs)


def test_prompt_features_join_generation_without_custom_scheduler(
    tmp_path, vllm_runner
):
    """Collect normalized prompt states and labels through the real LLM path."""
    import json

    import torch
    from safetensors.torch import load_file

    directory = tmp_path / "features"
    with vllm_runner(
        MODEL,
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=2,
        worker_extension_cls="vllm.length_aware.collection.CollectionWorkerExtension",
        additional_config={
            "length_feature_collection": {
                "output_dir": str(directory),
                "include_all_tokens": True,
            }
        },
    ) as engine:
        params = [
            SamplingParams(
                temperature=0,
                max_tokens=4,
                ignore_eos=True,
                extra_args={"length_aware_example_id": key},
            )
            for key in ("first", "second")
        ]
        params.append(SamplingParams(temperature=0, max_tokens=4, ignore_eos=True))
        outputs = engine.llm.generate(
            [PROMPT, "A tree", "Unmarked request"], params, use_tqdm=False
        )
        assert len(outputs) == 3
        assert len(outputs[2].outputs[0].token_ids) == 4
        engine.collective_rpc("flush_length_features")
        rows = {
            row["example_id"]: row
            for row in (
                json.loads(line)
                for line in (directory / "index.jsonl").read_text().splitlines()
            )
        }
        assert set(rows) == {"first", "second"}
        for key, output in zip(("first", "second"), outputs):
            assert len(output.outputs[0].token_ids) == 4
            row = rows[key]
            assert row["prompt_token_count"] == len(output.prompt_token_ids)
            data = load_file(str(directory / row["feature_shard"]))
            index = row["feature_row"]
            start, end = data["token_offsets"][index : index + 2].tolist()
            states = data["all_tokens"][start:end]
            assert torch.equal(data["last_token"][index], states[-1])
            assert torch.equal(data["mean_pool"][index], states.float().mean(0).half())


@pytest.mark.parametrize(
    "tensor_parallel_size", [int(os.environ.get("VLLM_TEST_LENGTH_AWARE_TP", "1"))]
)
@pytest.mark.parametrize("checkpoint_output_layer", [2, 3])
def test_length_aware_scheduler_generates_with_loaded_predictor(
    tmp_path, tensor_parallel_size, checkpoint_output_layer, vllm_runner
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
        predictor.layers[-1].bias.fill_(8)
    path = str(tmp_path / "length.safetensors")
    output_layer = len(predictor.layers) - 1
    weights = {
        key.replace(
            f"layers.{output_layer}.", f"layers.{checkpoint_output_layer}."
        ): value
        for key, value in predictor.state_dict().items()
    }
    save_file(
        weights,
        path,
        metadata={
            "contract_version": "1",
            "hidden_size": str(hidden_size),
            "mlp_hidden_size": "2",
            "dropout": "0.25",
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
