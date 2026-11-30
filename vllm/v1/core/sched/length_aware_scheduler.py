# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shortest predicted remaining output scheduling with decode service leases."""

import json
import math
import time

from vllm.length_aware.oracle import (
    load_oracle_lengths,
    predict_oracle_length,
    prompt_token_key,
)
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.length_predictor import LengthPredictorConfig


class LengthAwareScheduler(Scheduler):
    """Protect admitted decodes for K steps, then prefer shorter work."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = LengthPredictorConfig.from_vllm_config(self.vllm_config)
        if config is None:
            raise ValueError(
                "LengthAwareScheduler requires length_aware_scheduler config"
            )
        self.lease_iterations = config.lease_iterations
        self.length_prediction_config = config
        self.oracle_lengths = (
            load_oracle_lengths(config.oracle_length_file)
            if config.oracle_length_file is not None
            else None
        )
        self.raw_predictions: dict[str, float] = {}
        self.prediction_log = (
            open(config.prediction_log_file, "a", buffering=1)  # noqa: SIM115
            if config.prediction_log_file is not None
            else None
        )

    def _oracle_estimate(self, request: Request) -> int:
        extra = request.sampling_params.extra_args if request.sampling_params else None
        extra = extra or {}
        if self.oracle_lengths is not None:
            if request.prompt_token_ids is None:
                raise ValueError("Oracle replay requires prompt token IDs")
            key = prompt_token_key(request.prompt_token_ids)
            if key not in self.oracle_lengths:
                raise ValueError(
                    "Prompt missing from oracle lookup; check dataset and tokenizer"
                )
            length = self.oracle_lengths[key]
        else:
            length = extra.get("length_aware_oracle_length")
            key = extra.get("length_aware_oracle_key")
        if type(length) is not int or not 0 < length <= request.max_tokens:
            raise ValueError(
                "Oracle requests require length_aware_oracle_length in [1, max_tokens]"
            )
        if not isinstance(key, str):
            raise ValueError("Oracle requests require a stable length_aware_oracle_key")
        config = self.length_prediction_config
        assert config.oracle_accuracy is not None
        return predict_oracle_length(
            length, key, config.oracle_accuracy, config.oracle_seed
        )

    @staticmethod
    def _score(request: Request) -> tuple[int, float, str]:
        total = request.predicted_total_output_tokens
        remaining = max(1, (total or request.max_tokens) - request.num_output_tokens)
        return remaining, request.arrival_time, request.request_id

    def add_request(self, request: Request) -> None:
        if request.resumable or request.mm_features or request.lora_request:
            raise ValueError("Length-aware scheduling requires plain text requests")
        if self.length_prediction_config.oracle_accuracy is not None:
            estimate = self._oracle_estimate(request)
            if self.length_prediction_config.oracle_timing == "arrival":
                request.predicted_total_output_tokens = estimate
        super().add_request(request)

    def _free_request(self, request: Request, delay_free_blocks: bool = False):
        raw = self.raw_predictions.pop(request.request_id, None)
        if self.prediction_log is not None and request.prompt_token_ids is not None:
            reason = request.get_finished_reason()
            record = {
                "prompt_key": prompt_token_key(request.prompt_token_ids),
                "prompt_tokens": request.num_prompt_tokens,
                "raw_prediction": raw,
                "predicted": request.predicted_total_output_tokens,
                "output_tokens": request.num_output_tokens,
                "preemptions": request.num_preemptions,
                "finish_reason": str(reason) if reason is not None else None,
            }
            self.prediction_log.write(json.dumps(record) + "\n")
        return super()._free_request(request, delay_free_blocks)

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        request.lease_decode_steps = 0
        super()._preempt_request(request, timestamp, drop_stale_output)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self.pause_state == PauseState.UNPAUSED:
            self._reconsider_membership()
        # The base FCFS allocator evicts from the tail under memory pressure.
        self.running.sort(
            key=lambda r: (
                r.lease_decode_steps >= self.lease_iterations,
                self._score(r),
            )
        )
        decode_ids = {
            r.request_id
            for r in self.running
            if r.num_computed_tokens >= r.num_prompt_tokens and r.num_output_tokens > 0
        }
        output = super().schedule(throttle_prefills)
        self._lease_decode_ids = decode_ids.intersection(output.num_scheduled_tokens)
        return output

    def _reconsider_membership(self) -> None:
        expired = [
            r for r in self.running if r.lease_decode_steps >= self.lease_iterations
        ]
        candidates = [
            r
            for r in self.waiting
            if r.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
        ]
        unseen = [r for r in candidates if r.predicted_total_output_tokens is None]
        probe = min(unseen, key=lambda r: r.arrival_time) if unseen else None
        known = sorted(
            (r for r in candidates if r.predicted_total_output_tokens is not None),
            key=self._score,
        )
        full = len(self.running) >= min(
            self.max_num_active_reqs, self.max_num_running_reqs
        )
        selected = []
        for candidate in ([probe] if probe is not None else []) + known:
            if not full:
                break
            if not expired:
                break
            victim = max(expired, key=self._score)
            if (
                candidate is not probe
                and self._score(candidate)[0] >= self._score(victim)[0]
            ):
                continue
            self.running.remove(victim)
            expired.remove(victim)
            self._preempt_request(victim, time.monotonic())
            selected.append(candidate)
        for request in expired:
            request.lease_decode_steps = 0
        # Rebuild through the queue interface; preemption prepends victims.
        waiting = list(self.waiting)
        self.waiting.remove_requests(waiting)
        selected_ids = {r.request_id for r in selected}
        remaining = [r for r in waiting if r.request_id not in selected_ids]
        remaining.sort(
            key=lambda r: (
                r.predicted_total_output_tokens is not None,
                (0, r.arrival_time, r.request_id)
                if r.predicted_total_output_tokens is None
                else self._score(r),
            )
        )
        for request in selected + remaining:
            self.waiting.add_request(request)

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        for req_id, value in model_runner_output.predicted_total_output_tokens.items():
            request = self.requests.get(req_id)
            if request is not None and request.predicted_total_output_tokens is None:
                self.raw_predictions[req_id] = value
                request.predicted_total_output_tokens = (
                    min(request.max_tokens, max(1, math.ceil(value)))
                    if math.isfinite(value)
                    else request.max_tokens
                )
        decode_ids: set[str] = getattr(self, "_lease_decode_ids", set())
        for req_id, tokens in zip(
            model_runner_output.req_ids, model_runner_output.sampled_token_ids
        ):
            request = self.requests.get(req_id)
            if (
                request is not None
                and tokens
                and request.predicted_total_output_tokens is None
                and self.length_prediction_config.oracle_accuracy is not None
            ):
                request.predicted_total_output_tokens = self._oracle_estimate(request)
            if request is not None and req_id in decode_ids and tokens:
                request.lease_decode_steps += 1
        return super().update_from_output(scheduler_output, model_runner_output)
