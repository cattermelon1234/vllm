# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate responses and join prompt features to output-length labels."""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from itertools import islice
from pathlib import Path

from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSONL: example_id, conversation_id, prompt_token_ids",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="lmsys/vicuna-13b-v1.5")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=6800)
    parser.add_argument("--include-all-tokens", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_tokens < 1:
        parser.error("batch-size and max-tokens must be positive")

    import pyarrow as pa
    import pyarrow.parquet as pq

    args.output.mkdir(parents=True, exist_ok=False)
    feature_dir = (args.output / "features").resolve()
    schema = pa.schema(
        [
            ("example_id", pa.string()),
            ("conversation_id", pa.string()),
            ("split", pa.string()),
            ("prompt_token_ids", pa.list_(pa.int32())),
            ("generated_token_ids", pa.list_(pa.int32())),
            ("output_length", pa.int32()),
            ("finish_reason", pa.string()),
            ("stop_reason", pa.string()),
            ("seed", pa.int64()),
            ("feature_shard", pa.string()),
            ("feature_row", pa.int32()),
        ]
    )
    manifest = {
        "schema": "length-aware-generation-dataset-v1",
        "model": args.model,
        "revision": args.revision,
        "tokenizer_revision": args.revision,
        "input": str(args.input.resolve()),
        "split": "sha256(conversation_id) % 100: <80 train, <90 validation, else test",
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "base_seed": args.seed,
        },
        "label": "generated token IDs length, excluding prompt, serving stop rules",
        "max_model_len": args.max_model_len,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": "float16",
        "versions": {name: version(name) for name in ("vllm", "torch", "transformers")},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    llm = LLM(
        model=args.model,
        revision=args.revision,
        tokenizer_revision=args.revision,
        dtype="float16",
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=args.max_model_len,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        async_scheduling=False,
        worker_extension_cls="vllm.length_aware.collection.CollectionWorkerExtension",
        additional_config={
            "length_feature_collection": {
                "output_dir": str(feature_dir),
                "include_all_tokens": args.include_all_tokens,
            }
        },
    )
    seen = set()
    count = 0
    try:
        with (
            args.input.open() as source,
            pq.ParquetWriter(args.output / "examples.parquet", schema) as writer,
        ):
            index = None
            try:
                while lines := list(islice(source, args.batch_size)):
                    examples = [json.loads(line) for line in lines]
                    params = []
                    for row in examples:
                        example_id = row["example_id"]
                        if (
                            not isinstance(example_id, str)
                            or not 0 < len(example_id) <= 256
                        ):
                            raise ValueError(
                                "example_id must be a string of 1..256 characters"
                            )
                        if example_id in seen:
                            raise ValueError(f"Duplicate example_id: {example_id}")
                        seen.add(example_id)
                        if not isinstance(row["conversation_id"], str):
                            raise ValueError("conversation_id must be a string")
                        ids = row["prompt_token_ids"]
                        if (
                            not isinstance(ids, list)
                            or not ids
                            or any(type(token) is not int or token < 0 for token in ids)
                        ):
                            raise ValueError(
                                "prompt_token_ids must contain nonnegative integers"
                            )
                        if len(ids) + args.max_tokens > args.max_model_len:
                            raise ValueError(
                                "Prompt plus max-tokens exceeds the context limit"
                            )
                        seed = int.from_bytes(
                            sha256(f"{args.seed}:{example_id}".encode()).digest()[:4],
                            "big",
                        )
                        params.append(
                            SamplingParams(
                                temperature=args.temperature,
                                top_p=args.top_p,
                                max_tokens=args.max_tokens,
                                seed=seed,
                                extra_args={"length_aware_example_id": example_id},
                            )
                        )
                    outputs = llm.generate(
                        [
                            {"prompt_token_ids": row["prompt_token_ids"]}
                            for row in examples
                        ],
                        params,
                        use_tqdm=False,
                    )
                    llm.collective_rpc("flush_length_features")
                    if len(outputs) != len(examples):
                        raise ValueError("Missing generation outputs")
                    if index is None:
                        index = (feature_dir / "index.jsonl").open()
                    features = {
                        row["example_id"]: row
                        for row in (json.loads(line) for line in index)
                    }
                    if set(features) != {row["example_id"] for row in examples}:
                        raise ValueError("Missing or duplicated feature ownership")
                    rows = []
                    for example, output, sampling in zip(examples, outputs, params):
                        if output.prompt_token_ids != example["prompt_token_ids"]:
                            raise ValueError("Prompt/output alignment mismatch")
                        completion = output.outputs[0]
                        feature = features[example["example_id"]]
                        partition = (
                            int(
                                sha256(example["conversation_id"].encode()).hexdigest(),
                                16,
                            )
                            % 100
                        )
                        rows.append(
                            {
                                "example_id": example["example_id"],
                                "conversation_id": example["conversation_id"],
                                "split": "train"
                                if partition < 80
                                else "validation"
                                if partition < 90
                                else "test",
                                "prompt_token_ids": output.prompt_token_ids,
                                "generated_token_ids": list(completion.token_ids),
                                "output_length": len(completion.token_ids),
                                "finish_reason": completion.finish_reason,
                                "stop_reason": str(completion.stop_reason)
                                if completion.stop_reason is not None
                                else None,
                                "seed": sampling.seed,
                                "feature_shard": "features/" + feature["feature_shard"],
                                "feature_row": feature["feature_row"],
                            }
                        )
                    writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                    count += len(rows)
                    print(f"Collected {count} examples", flush=True)
            finally:
                if index is not None:
                    index.close()
    finally:
        llm.llm_engine.engine_core.shutdown()
    (args.output / "complete.json").write_text(json.dumps({"examples": count}) + "\n")


if __name__ == "__main__":
    main()
