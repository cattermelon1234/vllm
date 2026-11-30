# Collecting prompt features for length prediction

Use the default vLLM scheduler to generate responses while collecting prompt
representations. Collection does not require predictor weights or
`LengthAwareScheduler`. This is an offline research tool; capture and disk I/O
add overhead, so disable it when measuring serving performance.

## Project organization

The installed `vllm/length_aware/` package contains collection and storage logic.
`gpu/model_runner.py` only creates the collector, passes request metadata and
final normalized hidden states, and closes it at shutdown.
`examples/length_aware/` contains runnable experiment scripts. Keep large datasets
and model weights outside this checkout. This layout works with one editable
vLLM fork; if the research project later becomes a separate Python package,
install it on every worker and retain the small runner integration.

## Collect a dataset

Prepare a JSONL file with one row per generation. `prompt_token_ids` must already
include the exact Vicuna chat formatting used for serving. Each `example_id`
must be unique and at most 256 characters. Example format:

```json
{"example_id":"conversation-1-turn-0","conversation_id":"conversation-1","prompt_token_ids":[1,123,456]}
```

The token IDs above illustrate the format, not a Vicuna chat template. Deduplicate
prompts and group duplicate conversations before collection. The script assigns
80/10/10 train/validation/test partitions by hashing `conversation_id`; this
keeps turns from one conversation together but does not detect near-duplicates.

Install `pyarrow` in the same environment as your editable vLLM installation:

```bash
uv pip install pyarrow
.venv/bin/python -m examples.length_aware.collect_dataset \
  --input /data/prepared-prompts.jsonl \
  --output /data/vicuna-length-run-001 \
  --revision YOUR_VICUNA_COMMIT_SHA \
  --batch-size 4 --max-tokens 1024
```

Use `--temperature` and `--top-p` to match your deployment. Sampling seeds are
derived from the base seed and example ID and recorded for each row. Append
`--include-all-tokens` to retain every prompt token's final hidden state for
learned pooling experiments. Otherwise, only four fixed-size representations are
saved: last token, whole-prompt mean, last-eight mean, and last-32 mean.

The script writes:

- `manifest.json`: model/tokenizer revision, software versions, sampling settings,
  and label/split conventions.
- `examples.parquet`: prompts, generated token IDs, actual output lengths,
  finish/stop reasons, seeds, partitions, and feature locations.
- `features/features-*.safetensors`: FP16 representations with FP32 mean reduction.
- `features/index.jsonl`: stable example IDs and tensor row locations.
- `complete.json`: written only after the run succeeds.

Output lengths count vLLM's returned generated token IDs; prompt tokens are
excluded. A `length` finish reason means generation reached its configured cap,
not that the model naturally finished. Preserve this distinction during training.
The script rejects prompts that cannot fit with the requested output budget.

Each forward batch produces a new tensor shard. Optional `all_tokens` is a
concatenated token matrix; `token_offsets[row:row+2]` selects a prompt's states.
Files and output directories are never appended across runs. Keep incomplete
runs for inspection and use a fresh output path to restart; automatic resume
and training are not implemented.

## Enable capture in another offline script

Pass `additional_config={"length_feature_collection": {"output_dir": "/data/new-features"}}`
to `LLM`. Add `include_all_tokens: true` to save token matrices. Pass
`length_aware_example_id` through `SamplingParams.extra_args` to associate features
with your own examples. Capture requires this explicit marker; unmarked requests,
including internal engine warmup requests, are ignored.

Set `worker_extension_cls="vllm.length_aware.collection.CollectionWorkerExtension"`
and call `llm.collective_rpc("flush_length_features")` after generation, before
reading the index. Writer errors propagate through capture, flush, or shutdown.

V1 supports synchronous Llama-family text generation and tensor parallelism on
one node. Disable prefix caching, chunked prefill, async scheduling, pipeline/
context/data parallelism, speculation, LoRA, and KV transfer. Only TP rank zero
writes files. Prompt features are captured once per request; preemption replay
does not duplicate them. Decode-state collection is not implemented.

Background writes are bounded by `max_pending_batches` (default two), with a
`max_batch_bytes` limit (default 128 MiB) per snapshot. Reaching the queue bound
applies backpressure. Oversized batches fail before snapshot allocation; reduce
the batch size, or explicitly raise the byte limit if memory permits. GPU copies
retain snapshot storage until a CUDA event completes. Full-prompt token matrices
can be much larger than pooled vectors.
