# Length-aware lease scheduling

The experimental `LengthAwareScheduler` prefers requests with shorter predicted
remaining output, while granting each admitted request a lease of eight completed
decode iterations by default. Enable it explicitly with a trained predictor:

```bash
vllm serve lmsys/vicuna-13b-v1.5 \
  --scheduler-cls vllm.v1.core.sched.length_aware_scheduler.LengthAwareScheduler \
  --no-async-scheduling \
  --additional-config '{"length_aware_scheduler":{"lease_iterations":8,"predictor_checkpoint":"/models/length_predictor.safetensors"}}'
```

Tensor parallelism is supported. V1 requires Llama-family text generation and
does not support pipeline/context parallelism, speculative decoding, LoRA,
multimodal or streaming-input requests, KV transfer/offload, priority scheduling,
or cache-aware admission. The standard scheduler is unchanged when this feature
is disabled.

## Leases and admission

Prefill chunks, recomputation, and the first sampled token during prefill do not
count toward the lease. At lease expiry, a request can be replaced by a waiting
request with strictly shorter predicted remaining output; otherwise its lease
renews. Memory pressure can preempt a request before its lease expires.

New requests need prefill before a prediction exists. When the batch is full,
at most one oldest unseen request per scheduling iteration can replace an expired
request to obtain prefill and an initial lease. It waits if no lease has expired.
When capacity is available, unseen requests enter in arrival order.

Preemption frees KV state and can require recomputation on resume. Predictions
persist across preemption. This policy can starve long requests under sustained
short-request traffic. Benchmark lease lengths and recomputation costs for your
workload before deploying.

## Predictor checkpoint

Supply a local safetensors file trained for the exact model and hidden-state
contract. Training and trained weights are not included. The MLP is
`Linear(hidden_size, mlp_hidden_size)`, ReLU, then `Linear(mlp_hidden_size, 1)`,
with biases and FP32 arithmetic. Width must be between 1 and `hidden_size`.

The input is the final normalized hidden state of the last original prompt token.
The target is total generated-token count, excluding the prompt. Prediction runs
once after prompt completion, including chunked-prefill and prefix-cache cases.
Remaining length is the prediction minus output tokens already generated, floored
at one. Finite predictions are rounded upward and clamped to `[1, max_tokens]`;
nonfinite predictions fall back to `max_tokens`.

The checkpoint must contain string metadata `contract_version="1"`,
`hidden_size`, and `mlp_hidden_size`, and exactly these tensors:

| Key | Shape |
| --- | --- |
| `layers.0.weight` | `(mlp_hidden_size, hidden_size)` |
| `layers.0.bias` | `(mlp_hidden_size,)` |
| `layers.2.weight` | `(1, mlp_hidden_size)` |
| `layers.2.bias` | `(1,)` |

Missing or incompatible checkpoints fail startup. Evaluate predictor error,
TTFT, completion latency, throughput, preemptions, recomputed tokens, and output
quality against the standard scheduler using identical workloads. Eight iterations
is an experimental starting point, not a measured optimum.
