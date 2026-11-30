# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare and audit oracle lookups for the original custom-JSONL serving benchmark."""

import argparse
import json
import random
from hashlib import sha256
from pathlib import Path

from vllm.length_aware.oracle import load_oracle_lengths, predict_oracle_length


def prepare_replay(dataset_path: Path, baseline_path: Path, seed: int, output_cap: int):
    """Reconstruct CustomDataset's seeded order and verify saved token counts."""
    baseline = json.loads(baseline_path.read_text())
    rows = [
        json.loads(line)
        for line in dataset_path.read_text().splitlines()
        if line.strip()
    ]
    random.Random(seed).shuffle(rows)
    count = baseline["num_prompts"]
    if (
        type(count) is not int
        or count <= 0
        or count > len(rows)
        or baseline.get("completed") != count
        or baseline.get("failed") != 0
    ):
        raise ValueError("Reference must have enough prompts and no failed requests")
    selected = rows[:count]
    inputs, outputs = baseline["input_lens"], baseline["output_lens"]
    if len(inputs) != count or len(outputs) != count:
        raise ValueError("Reference needs detailed per-request input/output lengths")
    if [row["input_tokens"] for row in selected] != inputs:
        raise ValueError(
            "Selected input lengths differ; check prompt file and client seed"
        )
    recorded_cap = int(baseline.get("output_cap", output_cap))
    if recorded_cap != output_cap:
        raise ValueError("Output cap differs from reference result")
    keys = [row["prompt_token_sha256"] for row in selected]
    if len(set(keys)) != count:
        raise ValueError("Reference must use distinct prompts")
    for length in outputs:
        if type(length) is not int or not 0 < length <= output_cap:
            raise ValueError("Invalid output length or output cap")
    return {
        "schema": "length-aware-oracle-replay-v1",
        "source_dataset": str(dataset_path.resolve()),
        "dataset_sha256": sha256(dataset_path.read_bytes()).hexdigest(),
        "source_baseline": str(baseline_path.resolve()),
        "baseline_sha256": sha256(baseline_path.read_bytes()).hexdigest(),
        "model_id": baseline.get("model_id"),
        "client_seed": seed,
        "num_prompts": count,
        "output_cap": output_cap,
        "request_rate": baseline.get("request_rate"),
        "burstiness": baseline.get("burstiness"),
        "ordered_prompt_keys": keys,
        "input_lens": inputs,
        "lengths": dict(zip(keys, outputs)),
        "label": "reference-run output lengths; verify against each new run",
    }


def audit_replay(document, result, accuracy: float, seed: int):
    """Measure actual accuracy and identify generation-length drift on replay."""
    keys = document["ordered_prompt_keys"]
    reference = [document["lengths"][key] for key in keys]
    actual = result["output_lens"]
    if (
        result.get("failed") != 0
        or result.get("completed") != len(keys)
        or result["input_lens"] != document["input_lens"]
        or len(actual) != len(keys)
    ):
        raise ValueError("Replay contains failures or a different prompt selection")
    for field in ("request_rate", "burstiness"):
        if result.get(field) != document.get(field):
            raise ValueError(f"Replay differs in {field}")
    if int(result.get("output_cap", document["output_cap"])) != document["output_cap"]:
        raise ValueError("Replay differs in output cap")
    estimates = [
        predict_oracle_length(length, key, accuracy, seed)
        for key, length in zip(keys, reference)
    ]
    count = len(keys)
    return {
        "requests": count,
        "configured_accuracy": accuracy,
        "reference_exact_match": sum(a == b for a, b in zip(estimates, reference))
        / count,
        "observed_exact_match": sum(a == b for a, b in zip(estimates, actual)) / count,
        "changed_output_lengths": sum(a != b for a, b in zip(reference, actual)),
        "output_cap_hits": sum(length == document["output_cap"] for length in actual),
        "reference_output_tokens": sum(reference),
        "observed_output_tokens": sum(actual),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--dataset", type=Path, required=True)
    prepare.add_argument("--baseline", type=Path, required=True)
    prepare.add_argument("--client-seed", type=int, default=42)
    prepare.add_argument("--output-cap", type=int, default=2048)
    prepare.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("--oracle-file", type=Path, required=True)
    report.add_argument("--result", type=Path, required=True)
    report.add_argument("--oracle-accuracy", type=float, default=0.8)
    report.add_argument("--oracle-seed", type=int, default=6800)
    args = parser.parse_args()
    if args.command == "prepare":
        document = prepare_replay(
            args.dataset, args.baseline, args.client_seed, args.output_cap
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(document, stream, indent=2)
        load_oracle_lengths(str(args.output))
        print(f"Prepared {document['num_prompts']} prompt lengths in {args.output}")
    else:
        load_oracle_lengths(str(args.oracle_file))
        document = json.loads(args.oracle_file.read_text())
        result = json.loads(args.result.read_text())
        print(
            json.dumps(
                audit_replay(document, result, args.oracle_accuracy, args.oracle_seed),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
