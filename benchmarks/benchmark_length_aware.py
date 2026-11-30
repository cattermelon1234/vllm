# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Controlled oracle workload on a real scheduler or a real GPU engine."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from vllm.length_aware.oracle import predict_oracle_length
from vllm.sampling_params import SamplingParams


def parameters(key, length):
    return SamplingParams(
        temperature=0,
        ignore_eos=True,
        max_tokens=length,
        detokenize=False,
        extra_args={
            "length_aware_oracle_length": length,
            "length_aware_oracle_key": key,
        },
    )


def simulation_scheduler(args, extra):
    import torch

    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
    from vllm.v1.structured_output import StructuredOutputManager

    init_none_hash(sha256)
    model = ModelConfig(
        model=args.model,
        revision=args.revision,
        max_model_len=args.max_model_len,
        skip_tokenizer_init=True,
    )
    cache = CacheConfig(block_size=16, enable_prefix_caching=False)
    cache.num_gpu_blocks = args.simulation_blocks
    config = VllmConfig(
        model_config=model,
        cache_config=cache,
        scheduler_config=SchedulerConfig(
            is_encoder_decoder=model.is_encoder_decoder,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            async_scheduling=False,
            enable_chunked_prefill=True,
            watermark=0.0,
        ),
        additional_config=extra,
    )
    layer = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        )
    )
    kv = KVCacheConfig(
        num_blocks=args.simulation_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                {"layer": layer.spec},
                layer.manager_config,
                layer.spec.block_size,
                layer.spec.dcp_sharded,
            )
        ],
    )
    cls = Scheduler
    if args.scheduler == "lease":
        from vllm.v1.core.sched.length_aware_scheduler import LengthAwareScheduler

        cls = LengthAwareScheduler
    return cls(
        config, kv, StructuredOutputManager(config), block_size=16, collect_stats=True
    )


def run_simulation(args, lengths, prompts, extra):
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request

    scheduler = simulation_scheduler(args, extra)
    requests = {}
    submitted, first, completed = {}, {}, {}
    step, cursor, computed = 0, 0, 0
    while len(completed) < len(lengths):
        if step >= args.max_steps:
            raise RuntimeError(
                "Simulation exceeded max-steps; inspect starvation or KV capacity"
            )
        while cursor < len(lengths) and cursor * args.arrival_interval_steps <= step:
            key = f"request-{cursor}"
            request = Request(
                key, prompts[cursor], parameters(key, lengths[cursor]), None
            )
            requests[key] = request
            submitted[key] = step
            scheduler.add_request(request)
            cursor += 1
        output = scheduler.schedule()
        computed += output.total_num_scheduled_tokens
        req_ids = list(output.num_scheduled_tokens)
        tokens = []
        before = {key: requests[key].num_output_tokens for key in req_ids}
        for key in req_ids:
            request = requests[key]
            ready = (
                request.num_computed_tokens
                >= request.num_prompt_tokens + request.num_output_tokens
            )
            tokens.append([42] if ready else [])
        scheduler.update_from_output(
            output, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=tokens)
        )
        for key in req_ids:
            request = requests[key]
            if request.num_output_tokens > before[key]:
                first.setdefault(key, step + 1)
            if request.is_finished():
                assert request.num_output_tokens == request.max_tokens
                completed[key] = step + 1
        step += 1
    return summarize(submitted, first, completed, step, "scheduler_steps") | {
        "preemptions": sum(request.num_preemptions for request in requests.values()),
        "computed_tokens": computed,
        "recomputed_tokens": computed
        - sum(len(prompt) + length - 1 for prompt, length in zip(prompts, lengths)),
    }


def run_gpu(args, lengths, prompts, extra):
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=args.model,
            revision=args.revision,
            dtype="float16",
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            async_scheduling=False,
            enforce_eager=args.enforce_eager,
            scheduler_cls=(
                "vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler"
                if args.scheduler == "lease"
                else None
            ),
            additional_config=extra,
        )
    )
    try:
        engine.add_request(
            "warmup", {"prompt_token_ids": prompts[0]}, parameters("warmup", 8)
        )
        while engine.has_unfinished_requests():
            engine.step()
        submitted, first, completed, final = {}, {}, {}, {}
        start = time.perf_counter()
        step, cursor = 0, 0
        while len(completed) < len(lengths):
            if step >= args.max_steps:
                raise RuntimeError("Benchmark exceeded max-steps")
            while (
                cursor < len(lengths) and cursor * args.arrival_interval_steps <= step
            ):
                key = f"request-{cursor}"
                submitted[key] = time.perf_counter() - start
                engine.add_request(
                    key,
                    {"prompt_token_ids": prompts[cursor]},
                    parameters(key, lengths[cursor]),
                )
                cursor += 1
            for output in engine.step():
                key = output.request_id
                now = time.perf_counter() - start
                if output.outputs and output.outputs[0].token_ids:
                    first.setdefault(key, now)
                if output.finished:
                    expected = lengths[int(key.split("-")[-1])]
                    if len(output.outputs[0].token_ids) != expected:
                        raise RuntimeError(
                            "Actual output differs from oracle ground truth"
                        )
                    completed[key] = now
                    final[key] = output
            step += 1
        duration = time.perf_counter() - start
        metrics = [output.metrics for output in final.values()]
        return summarize(submitted, first, completed, duration, "seconds") | {
            "output_tokens_per_second": sum(lengths) / duration,
            "preemptions": sum(m.num_preemptions for m in metrics)
            if all(metrics)
            else None,
        }
    finally:
        engine.engine_core.shutdown()


def summarize(submitted, first, completed, duration, units):
    latency = [completed[key] - submitted[key] for key in completed]
    ttft = [first[key] - submitted[key] for key in completed]
    return {
        "units": units,
        "duration": duration,
        "completed": len(completed),
        "mean_completion_latency": float(np.mean(latency)),
        "p50_completion_latency": float(np.percentile(latency, 50)),
        "p95_completion_latency": float(np.percentile(latency, 95)),
        "mean_ttft": float(np.mean(ttft)),
        "completion_latency_by_request": {
            key: completed[key] - submitted[key] for key in completed
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="lmsys/vicuna-13b-v1.5")
    parser.add_argument("--revision")
    parser.add_argument("--scheduler", choices=["fcfs", "lease"], default="lease")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="No model execution; report steps, not GPU performance",
    )
    parser.add_argument("--oracle-accuracy", type=float, default=0.8)
    parser.add_argument(
        "--oracle-timing", choices=["prefill", "arrival"], default="prefill"
    )
    parser.add_argument("--seed", type=int, default=6800)
    parser.add_argument("--lease-iterations", type=int, default=8)
    parser.add_argument("--num-requests", type=int, default=64)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument(
        "--output-lens", type=int, nargs="+", default=[16, 32, 128, 256]
    )
    parser.add_argument("--arrival-interval-steps", type=int, default=1)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--simulation-blocks", type=int, default=4096)
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.num_requests < 1
        or args.prompt_len < 1
        or min(args.output_lens) < 1
        or args.arrival_interval_steps < 0
        or not 0 <= args.oracle_accuracy <= 1
    ):
        parser.error("Invalid workload sizes, arrival interval, or oracle accuracy")
    if args.prompt_len + max(args.output_lens) > args.max_model_len:
        parser.error("Prompt plus output length exceeds max-model-len")
    if args.output.exists():
        parser.error("Output already exists; use a fresh result path")
    rng = random.Random(args.seed)
    lengths = [rng.choice(args.output_lens) for _ in range(args.num_requests)]
    prompts = [
        [rng.randrange(10, 1000) for _ in range(args.prompt_len)] for _ in lengths
    ]
    estimates = [
        predict_oracle_length(length, f"request-{i}", args.oracle_accuracy, args.seed)
        for i, length in enumerate(lengths)
    ]
    extra = (
        {
            "length_aware_scheduler": {
                "lease_iterations": args.lease_iterations,
                "oracle_accuracy": args.oracle_accuracy,
                "oracle_seed": args.seed,
                "oracle_timing": args.oracle_timing,
            }
        }
        if args.scheduler == "lease"
        else {}
    )
    run = run_simulation if args.simulate else run_gpu
    result = run(args, lengths, prompts, extra)
    result.update(
        {
            "config": vars(args) | {"output": str(args.output)},
            "true_lengths": lengths,
            "oracle_predictions": estimates,
            "realized_accuracy": sum(a == b for a, b in zip(lengths, estimates))
            / len(lengths),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key
                not in (
                    "completion_latency_by_request",
                    "true_lengths",
                    "oracle_predictions",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
