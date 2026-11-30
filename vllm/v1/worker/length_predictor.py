# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in prompt-hidden-state length prediction and checkpoint loading."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass(frozen=True)
class LengthPredictorConfig:
    predictor_checkpoint: str | None = None
    lease_iterations: int = 8
    oracle_accuracy: float | None = None
    oracle_seed: int = 0
    oracle_timing: Literal["prefill", "arrival"] = "prefill"
    oracle_length_file: str | None = None
    prediction_log_file: str | None = None

    @classmethod
    def from_vllm_config(cls, config: "VllmConfig") -> "LengthPredictorConfig | None":
        if not isinstance(config.additional_config, dict):
            return None
        raw = config.additional_config.get("length_aware_scheduler")
        if raw is None:
            return None
        result = cls(**raw)
        if type(result.lease_iterations) is not int or result.lease_iterations <= 0:
            raise ValueError("lease_iterations must be a positive integer")
        if result.oracle_accuracy is None:
            if (
                not isinstance(result.predictor_checkpoint, str)
                or not result.predictor_checkpoint
            ):
                raise ValueError("Specify predictor_checkpoint or oracle_accuracy")
        else:
            if result.predictor_checkpoint is not None:
                raise ValueError(
                    "Specify only one of predictor_checkpoint and oracle_accuracy"
                )
            if (
                isinstance(result.oracle_accuracy, bool)
                or not isinstance(result.oracle_accuracy, (int, float))
                or not 0 <= result.oracle_accuracy <= 1
            ):
                raise ValueError("oracle_accuracy must be between zero and one")
            if type(result.oracle_seed) is not int:
                raise ValueError("oracle_seed must be an integer")
        if result.oracle_timing not in ("prefill", "arrival"):
            raise ValueError("oracle_timing must be prefill or arrival")
        if result.oracle_length_file is not None:
            if (
                result.oracle_accuracy is None
                or not isinstance(result.oracle_length_file, str)
                or not result.oracle_length_file
            ):
                raise ValueError(
                    "oracle_length_file requires oracle_accuracy and a local path"
                )
        if result.prediction_log_file is not None and (
            not isinstance(result.prediction_log_file, str)
            or not result.prediction_log_file
        ):
            raise ValueError("prediction_log_file must be a local path")
        parallel = config.parallel_config
        if (
            config.scheduler_config.async_scheduling
            or config.scheduler_config.policy != "fcfs"
            or config.scheduler_config.cache_aware_admission_window != 0
            or parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or config.speculative_config is not None
            or config.lora_config is not None
            or config.kv_transfer_config is not None
            or config.ec_transfer_config is not None
            or config.cache_config.kv_offloading_size is not None
            or config.model_config.hf_config.model_type != "llama"
            or config.model_config.runner_type != "generate"
        ):
            raise ValueError(
                "Length-aware scheduling requires synchronous Llama text generation, "
                "FCFS policy, and no PP/CP, speculation, LoRA, or KV transfer/offload"
            )
        return result


class LengthPredictor(nn.Module):
    """Predict total output tokens from the last normalized prompt hidden state."""

    def __init__(self, hidden_size: int, mlp_hidden_size: int, dropout: float = 0.25):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_size, 1),
        )
        self.predicted_req_ids: set[str] = set()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.layers(hidden_states.float()).squeeze(-1)

    @classmethod
    def load(
        cls, path: str, hidden_size: int, device: torch.device
    ) -> "LengthPredictor":
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            metadata = checkpoint.metadata() or {}
            if metadata.get("contract_version") != "1":
                raise ValueError("Unsupported length predictor contract_version")
            if int(metadata.get("hidden_size", "0")) != hidden_size:
                raise ValueError("Length predictor hidden_size differs from the model")
            width = int(metadata.get("mlp_hidden_size", "0"))
            if not 0 < width <= hidden_size:
                raise ValueError("mlp_hidden_size must be between 1 and hidden_size")
            dropout = float(metadata.get("dropout", "0.25"))
            if not 0 <= dropout <= 1:
                raise ValueError(
                    "Length predictor dropout must be between zero and one"
                )
            keys = set(checkpoint.keys())
            output_layer = 3 if "layers.3.weight" in keys else 2
            expected = {
                "layers.0.weight": [width, hidden_size],
                "layers.0.bias": [width],
                f"layers.{output_layer}.weight": [1, width],
                f"layers.{output_layer}.bias": [1],
            }
            if keys != set(expected):
                raise ValueError("Unexpected length predictor checkpoint keys")
            for key, shape in expected.items():
                if checkpoint.get_slice(key).get_shape() != shape:
                    raise ValueError(f"Invalid length predictor tensor shape: {key}")
        state = load_file(path)
        if output_layer == 2:
            # Earlier exports omitted the parameter-free dropout layer.
            for parameter in ("weight", "bias"):
                state[f"layers.3.{parameter}"] = state.pop(f"layers.2.{parameter}")
        predictor = cls(hidden_size, width, dropout).float()
        predictor.load_state_dict(state, strict=True)
        return predictor.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def predict_prompt_ends(
        self, hidden_states: torch.Tensor, batch: "InputBatch", prompt_lens
    ) -> tuple[list[str], torch.Tensor | None]:
        req_ids, positions = [], []
        for i, req_id in enumerate(batch.req_ids):
            if req_id in self.predicted_req_ids:
                continue
            prompt_len = int(prompt_lens[batch.idx_mapping_np[i]])
            computed = int(batch.num_computed_tokens_np[i])
            if computed < prompt_len <= computed + batch.num_scheduled_tokens[i]:
                req_ids.append(req_id)
                positions.append(
                    int(batch.query_start_loc_np[i]) + prompt_len - computed - 1
                )
        if not positions:
            return [], None
        indices = torch.tensor(positions, device=hidden_states.device)
        self.predicted_req_ids.update(req_ids)
        return req_ids, self(hidden_states[indices])


def load_length_predictor(
    config: "VllmConfig", device: torch.device
) -> LengthPredictor | None:
    predictor_config = LengthPredictorConfig.from_vllm_config(config)
    if predictor_config is None or predictor_config.oracle_accuracy is not None:
        return None
    assert predictor_config.predictor_checkpoint is not None
    return LengthPredictor.load(
        predictor_config.predictor_checkpoint,
        config.model_config.get_hidden_size(),
        device,
    )
