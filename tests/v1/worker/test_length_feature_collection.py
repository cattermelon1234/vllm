# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check feature values, request ownership, and bounded durable collection."""

import json
from dataclasses import replace

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file

from vllm.length_aware.collection import CollectionConfig, PromptFeatureCollector
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.request import Request
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers


def prefill(req_id="internal", example_id="example", *, marked=True):
    request = Request(
        req_id,
        list(range(10)),
        SamplingParams(
            max_tokens=4,
            extra_args={"length_aware_example_id": example_id} if marked else None,
        ),
        pooling_params=None,
    )
    new = NewRequestData.from_request(request, ([],), list(range(10)))
    output = replace(SchedulerOutput.make_empty(), scheduled_new_reqs=[new])
    batch = replace(
        InputBatch.make_dummy(1, 10, InputBuffers(1, 10, torch.device("cpu"))),
        req_ids=[req_id],
    )
    return output, batch


def test_collection_ignores_warmup_and_other_unmarked_requests(tmp_path):
    """Only explicitly marked dataset examples may create feature records."""
    collector = PromptFeatureCollector(CollectionConfig(str(tmp_path / "features")))
    try:
        for req_id in ("_warmup_0_", "_v2_mixed_warmup_prefill_0_", "ordinary"):
            output, batch = prefill(req_id=req_id, marked=False)
            collector.begin_step(output)
            collector.capture(torch.ones(10, 4), batch)
        collector.flush()
        assert not (collector.output_dir / "index.jsonl").exists()
        assert not list(collector.output_dir.glob("*.safetensors"))

        output, batch = prefill()
        collector.begin_step(output)
        collector.capture(torch.full((10, 4), 7.0), batch)
        collector.flush()
        rows = [
            json.loads(line)
            for line in (collector.output_dir / "index.jsonl").read_text().splitlines()
        ]
        assert [row["example_id"] for row in rows] == ["example"]
        data = load_file(str(collector.output_dir / rows[0]["feature_shard"]))
        assert torch.equal(data["last_token"], torch.full((1, 4), 7.0).half())
    finally:
        collector.close()


def test_collection_preserves_features_and_request_lifetimes(tmp_path):
    collector = PromptFeatureCollector(
        CollectionConfig(
            str(tmp_path / "features"),
            include_all_tokens=True,
            max_pending_batches=1,
        )
    )
    output, batch = prefill()
    hidden = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    try:
        collector.begin_step(output)
        collector.capture(hidden, batch)
        # Own the snapshot: later graph-buffer reuse must not change saved values.
        hidden.fill_(-100)
        collector.capture(hidden, batch)
        collector.flush()
        rows = [
            json.loads(line)
            for line in (collector.output_dir / "index.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 1
        assert rows[0]["example_id"] == "example"
        features = load_file(str(collector.output_dir / rows[0]["feature_shard"]))
        original = torch.arange(40, dtype=torch.float32).reshape(10, 4)
        assert torch.equal(features["last_token"][0], original[-1].half())
        assert torch.equal(features["mean_pool"][0], original.mean(0).half())
        assert torch.equal(features["last8_pool"][0], original[-8:].mean(0).half())
        assert torch.equal(features["last32_pool"][0], original.mean(0).half())
        assert torch.equal(features["all_tokens"], original.half())
        assert features["token_offsets"].tolist() == [0, 10]
        collector.begin_step(
            replace(SchedulerOutput.make_empty(), finished_req_ids={"internal"})
        )
        next_output, next_batch = prefill(example_id="next-lifetime")
        collector.begin_step(next_output)
        collector.capture(hidden, next_batch)
        collector.flush()
        rows = [
            json.loads(line)
            for line in (collector.output_dir / "index.jsonl").read_text().splitlines()
        ]
        assert [row["example_id"] for row in rows] == ["example", "next-lifetime"]
    finally:
        collector.close()


def test_collection_refuses_oversized_snapshot_before_writing(tmp_path):
    collector = PromptFeatureCollector(
        CollectionConfig(
            str(tmp_path / "features"),
            max_batch_bytes=1,
        )
    )
    try:
        output, batch = prefill()
        collector.begin_step(output)
        with pytest.raises(ValueError, match="max_batch_bytes"):
            collector.capture(torch.ones(10, 4), batch)
        assert not list(collector.output_dir.glob("*.safetensors"))
    finally:
        collector.close()


def test_collection_surfaces_background_writer_failure(tmp_path):
    collector = PromptFeatureCollector(CollectionConfig(str(tmp_path / "features")))
    output, batch = prefill()
    collector.begin_step(output)
    collector.output_dir.rename(tmp_path / "moved")
    collector.capture(torch.ones(10, 4), batch)
    try:
        with pytest.raises(SafetensorError, match="No such file or directory"):
            collector.flush()
    finally:
        collector.close()
