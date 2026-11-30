# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collect prompt representations independently of prediction and scheduling."""

import json
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import save_file

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner


@dataclass(frozen=True)
class CollectionConfig:
    output_dir: str
    include_all_tokens: bool = False
    max_pending_batches: int = 2
    max_batch_bytes: int = 128 * 1024 * 1024

    def __post_init__(self):
        if not isinstance(self.output_dir, str) or not self.output_dir:
            raise ValueError("output_dir must be a nonempty local path")
        if type(self.include_all_tokens) is not bool:
            raise ValueError("include_all_tokens must be a boolean")
        for value in (self.max_pending_batches, self.max_batch_bytes):
            if type(value) is not int or value <= 0:
                raise ValueError("Collection buffer limits must be positive integers")


@dataclass
class _Request:
    example_id: str
    prompt_length: int
    captured: bool = False


def pool_prompt(hidden: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pool final normalized states; FP32 averages are stored as FP16."""
    if hidden.ndim != 2 or hidden.shape[0] == 0:
        raise ValueError("Expected nonempty [prompt_tokens, hidden_size] states")
    return {
        "last_token": hidden[-1].to(torch.float16),
        "mean_pool": hidden.float().mean(0).to(torch.float16),
        "last8_pool": hidden[-8:].float().mean(0).to(torch.float16),
        "last32_pool": hidden[-32:].float().mean(0).to(torch.float16),
    }


class PromptFeatureCollector:
    """Snapshot prompt features with bounded copies and background shard writes.

    Only one worker owns an output directory. Call `flush` before reading shards
    and `close` at shutdown. A new run requires a new output directory.
    """

    def __init__(self, config: CollectionConfig):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self._requests: dict[str, _Request] = {}
        self._pending: deque[Future] = deque()
        self._writer = ThreadPoolExecutor(max_workers=1)
        self._next_shard = 0
        self._closed = False
        (self.output_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema": "length-aware-prompt-features-v1",
                    "feature_convention": "final normalized states; no L2 norm",
                    "feature_dtype": "float16",
                    "include_all_tokens": config.include_all_tokens,
                    "pooling": ["last_token", "mean_pool", "last8_pool", "last32_pool"],
                },
                indent=2,
            )
            + "\n"
        )

    def begin_step(self, output: "SchedulerOutput") -> None:
        self._check_open()
        for req_id in output.finished_req_ids:
            self._requests.pop(req_id, None)
        for request in output.scheduled_new_reqs:
            if request.req_id in self._requests:
                continue
            params = request.sampling_params
            extra = params.extra_args if params is not None else None
            if not extra or "length_aware_example_id" not in extra:
                continue
            if (
                request.prompt_token_ids is None
                or request.prompt_embeds is not None
                or request.mm_features
                or request.lora_request is not None
            ):
                raise ValueError("Feature collection requires plain text token prompts")
            example_id = extra["length_aware_example_id"]
            if not isinstance(example_id, str) or not 0 < len(example_id) <= 256:
                raise ValueError(
                    "length_aware_example_id must be a string of 1..256 characters"
                )
            self._requests[request.req_id] = _Request(example_id, request.prompt_len)

    @torch.inference_mode()
    def capture(self, hidden: torch.Tensor, batch: "InputBatch") -> None:
        self._check_open()
        while self._pending and self._pending[0].done():
            self._pending.popleft().result()
        selected = []
        for i, req_id in enumerate(batch.req_ids):
            request = self._requests.get(req_id)
            if request is None or request.captured:
                continue
            if (
                batch.num_computed_tokens_np[i] != 0
                or batch.num_scheduled_tokens[i] < request.prompt_length
            ):
                raise ValueError(
                    "Feature collection requires an uncached, unchunked prompt"
                )
            start = int(batch.query_start_loc_np[i])
            selected.append((req_id, request, start))
        if not selected:
            return
        count = len(selected)
        total_tokens = sum(request.prompt_length for _, request, _ in selected)
        nbytes = count * hidden.shape[1] * 2 * 4
        if self.config.include_all_tokens:
            nbytes += total_tokens * hidden.shape[1] * 2 + (count + 1) * 8
        if nbytes > self.config.max_batch_bytes:
            raise ValueError(
                "Capture exceeds max_batch_bytes; reduce the collection batch size"
            )
        if len(self._pending) >= self.config.max_pending_batches:
            self._pending.popleft().result()
        pooled: dict[str, list[torch.Tensor]] = {}
        tokens = []
        offsets = [0]
        records = []
        for row, (req_id, request, start) in enumerate(selected):
            states = hidden[start : start + request.prompt_length]
            for name, value in pool_prompt(states).items():
                pooled.setdefault(name, []).append(value)
            if self.config.include_all_tokens:
                tokens.append(states.to(torch.float16))
                offsets.append(offsets[-1] + request.prompt_length)
            records.append(
                {
                    "example_id": request.example_id,
                    "internal_request_id": req_id,
                    "prompt_token_count": request.prompt_length,
                    "feature_row": row,
                }
            )
        snapshot = {name: torch.stack(values) for name, values in pooled.items()}
        if tokens:
            snapshot["all_tokens"] = torch.cat(tokens)
            snapshot["token_offsets"] = torch.tensor(offsets, device=hidden.device)
        # Copies are enqueued on the producer stream; snapshots own their storage.
        if hidden.is_cuda:
            cpu = {
                name: torch.empty_like(tensor, device="cpu", pin_memory=True)
                for name, tensor in snapshot.items()
            }
            for name, tensor in snapshot.items():
                cpu[name].copy_(tensor, non_blocking=True)
            event = torch.cuda.Event(blocking=True)
            event.record(torch.cuda.current_stream(hidden.device))
        else:
            cpu = {name: tensor.cpu() for name, tensor in snapshot.items()}
            event = None
        shard = self._next_shard
        self._next_shard += 1
        self._pending.append(
            self._writer.submit(
                self._write,
                shard,
                records,
                cpu,
                event,
                snapshot,
            )
        )
        for _, request, _ in selected:
            request.captured = True

    def _write(self, shard, records, tensors, event, snapshot):
        # Retain GPU snapshot references until their D2H copies have completed.
        if event is not None:
            event.synchronize()
        filename = f"features-{shard:06d}.safetensors"
        temporary = self.output_dir / (filename + ".tmp")
        save_file(tensors, str(temporary))
        temporary.replace(self.output_dir / filename)
        with (self.output_dir / "index.jsonl").open("a") as index:
            for record in records:
                index.write(json.dumps({**record, "feature_shard": filename}) + "\n")

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Feature collector is closed")

    def flush(self) -> None:
        self._check_open()
        while self._pending:
            self._pending.popleft().result()

    def close(self) -> None:
        if not self._closed:
            try:
                self.flush()
            finally:
                self._closed = True
                self._writer.shutdown(wait=True)


class CollectionWorkerExtension:
    """Expose an explicit flush RPC for offline collection scripts."""

    model_runner: "GPUModelRunner"

    def flush_length_features(self):
        collector = self.model_runner.length_feature_collector
        if collector is not None:
            collector.flush()


def create_feature_collector(config: "VllmConfig") -> PromptFeatureCollector | None:
    if not isinstance(config.additional_config, dict):
        return None
    raw = config.additional_config.get("length_feature_collection")
    if raw is None:
        return None
    options = CollectionConfig(**raw)
    parallel = config.parallel_config
    if (
        config.cache_config.enable_prefix_caching
        or config.scheduler_config.enable_chunked_prefill
        or config.scheduler_config.async_scheduling
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.data_parallel_size != 1
        or config.speculative_config is not None
        or config.kv_transfer_config is not None
        or config.lora_config is not None
        or config.model_config.runner_type != "generate"
        or config.model_config.hf_config.model_type != "llama"
    ):
        raise ValueError(
            "Collection requires synchronous Llama text generation without "
            "prefix caching, chunked prefill, PP/CP/DP, speculation, "
            "LoRA, or KV transfer"
        )
    from vllm.distributed.parallel_state import get_tp_group

    if not get_tp_group().is_first_rank:
        return None
    return PromptFeatureCollector(options)
