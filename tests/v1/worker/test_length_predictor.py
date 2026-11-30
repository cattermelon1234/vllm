# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The predictor loads data-only weights and returns output-token estimates."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm.length_aware.oracle import predict_oracle_length
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.length_predictor import LengthPredictor


@pytest.mark.parametrize("length", [1, 17, 256])
def test_oracle_accuracy_endpoints_and_reproducible_errors(length):
    """A miss remains a miss even when ground truth equals the generation cap."""
    for i in range(64):
        key = f"request-{i}"
        assert predict_oracle_length(length, key, 1.0, 6800) == length
        estimate = predict_oracle_length(length, key, 0.0, 6800)
        assert estimate != length
        assert 1 <= estimate <= 2 * length
        assert estimate == predict_oracle_length(length, key, 0.0, 6800)


def test_checkpoint_predicts_total_tokens(tmp_path):
    predictor = LengthPredictor(4, 2)
    with torch.no_grad():
        for parameter in predictor.parameters():
            parameter.zero_()
        predictor.layers[-1].bias.fill_(12)
    path = str(tmp_path / "predictor.safetensors")
    save_file(
        predictor.state_dict(),
        path,
        metadata={"contract_version": "1", "hidden_size": "4", "mlp_hidden_size": "2"},
    )
    loaded = LengthPredictor.load(path, 4, torch.device("cpu"))
    assert torch.equal(loaded(torch.ones(3, 4)), torch.full((3,), 12.0))
    assert not loaded.training
    assert all(not p.requires_grad for p in loaded.parameters())
    with pytest.raises(ValueError, match="hidden_size"):
        LengthPredictor.load(path, 8, torch.device("cpu"))


def test_checkpoint_rejects_wrong_shapes_before_loading(tmp_path):
    predictor = LengthPredictor(4, 2)
    path = str(tmp_path / "bad.safetensors")
    save_file(
        predictor.state_dict(),
        path,
        metadata={"contract_version": "1", "hidden_size": "4", "mlp_hidden_size": "3"},
    )
    with pytest.raises(ValueError, match="tensor shape"):
        LengthPredictor.load(path, 4, torch.device("cpu"))


@pytest.mark.parametrize("output_layer", [2, 3])
def test_training_mlp_checkpoint_predictions_match(tmp_path, output_layer):
    """Both checkpoint layouts preserve trained weights and disable dropout."""
    head = nn.Sequential(
        nn.Linear(4, 2), nn.ReLU(), nn.Dropout(0.25), nn.Linear(2, 1)
    ).eval()
    with torch.no_grad():
        head[0].weight.copy_(torch.tensor([[1, -2, 3, -4], [-1, 2, -3, 4]]))
        head[0].bias.copy_(torch.tensor([0.5, -0.5]))
        head[3].weight.copy_(torch.tensor([[2.0, -3.0]]))
        head[3].bias.fill_(7)
    weights = {
        f"layers.{key}".replace("layers.3.", f"layers.{output_layer}."): value
        for key, value in head.state_dict().items()
    }
    path = str(tmp_path / "trained.safetensors")
    save_file(
        weights,
        path,
        metadata={
            "contract_version": "1",
            "hidden_size": "4",
            "mlp_hidden_size": "2",
            "dropout": "0.25",
        },
    )
    loaded = LengthPredictor.load(path, 4, torch.device("cpu"))
    inputs = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1], [-1, -2, -3, -4]])
    expected = head(inputs.float()).squeeze(-1)
    assert isinstance(loaded.layers[2], nn.Dropout)
    assert loaded.layers[2].p == 0.25
    assert not loaded.layers[2].training
    for _ in range(2):
        assert torch.equal(loaded(inputs.half()), expected)


def test_prompt_end_selection_preserves_request_identity_and_skips_recomputation():
    """Only completed prompts predict, using request slots rather than batch order."""
    predictor = LengthPredictor(4, 1).eval()
    with torch.no_grad():
        for parameter in predictor.parameters():
            parameter.zero_()
        predictor.layers[0].weight[0, 0] = 1
        predictor.layers[-1].weight[0, 0] = 1
    batch = InputBatch.make_dummy(2, 4, InputBuffers(2, 4, torch.device("cpu")))
    batch = replace(
        batch,
        idx_mapping_np=np.array([1, 0]),
        num_computed_tokens_np=np.array([1, 0]),
    )
    hidden = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    prompts = np.array([4, 3])
    req_ids, values = predictor.predict_prompt_ends(hidden, batch, prompts)
    assert req_ids == [batch.req_ids[0]]
    assert values is not None
    assert torch.equal(values, torch.tensor([4.0]))
    # The same original prompt can be replayed after preemption.
    assert predictor.predict_prompt_ends(hidden, batch, prompts) == ([], None)
    next_batch = replace(batch, num_computed_tokens_np=np.array([3, 2]))
    req_ids, values = predictor.predict_prompt_ends(hidden, next_batch, prompts)
    assert req_ids == [batch.req_ids[1]]
    assert values is not None
    assert torch.equal(values, torch.tensor([12.0]))
