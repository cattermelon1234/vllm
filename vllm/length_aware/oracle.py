# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic, deliberately imperfect output-length oracle for experiments."""

import json
from hashlib import sha256
from pathlib import Path


def prompt_token_key(token_ids: list[int]) -> str:
    """Match the token hashes emitted by the original LMSYS prompt exporter."""
    return sha256(json.dumps(list(token_ids)).encode()).hexdigest()


def load_oracle_lengths(path: str) -> dict[str, int]:
    """Read a bounded, operator-provided prompt-to-length lookup."""
    source = Path(path)
    if source.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Oracle lookup exceeds the 64 MiB limit")
    document = json.loads(source.read_text())
    if document.get("schema") != "length-aware-oracle-replay-v1":
        raise ValueError("Unsupported oracle replay schema")
    lengths = document.get("lengths")
    if not isinstance(lengths, dict) or not 0 < len(lengths) <= 1000000:
        raise ValueError("Oracle lookup must contain 1..1000000 prompt lengths")
    for key, length in lengths.items():
        if (
            not isinstance(key, str)
            or len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)
            or type(length) is not int
            or not 0 < length <= 2**31 - 1
        ):
            raise ValueError("Invalid prompt hash or output length in oracle lookup")
    return lengths


def predict_oracle_length(
    true_length: int, key: str, accuracy: float, seed: int
) -> int:
    """Return the true total with probability `accuracy`, else half or twice it.

    Estimates intentionally may exceed the request's output cap. Clamping them
    to a synthetic workload's true length would turn overestimates into hits.
    """
    if type(true_length) is not int or true_length < 1:
        raise ValueError("Oracle ground-truth length must be a positive integer")
    if not isinstance(key, str) or not 0 < len(key) <= 256:
        raise ValueError("Oracle key must be a string of 1..256 characters")
    if isinstance(accuracy, bool) or not 0 <= accuracy <= 1:
        raise ValueError("Oracle accuracy must be between zero and one")
    digest = sha256(f"{seed}:{key}".encode()).digest()
    if accuracy == 1 or int.from_bytes(digest[:8], "big") / 2**64 < accuracy:
        return true_length
    if digest[8] % 2 and true_length > 1:
        return (true_length + 1) // 2
    return 2 * true_length
