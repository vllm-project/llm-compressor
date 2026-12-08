# RATIO calibration experiments

This implements a small, training-free variant of
[RATIO](https://arxiv.org/abs/2609.39801) for comparing large reasoning models.
It calibrates token-specific **additive logit penalties**, without changing model
weights. Calibration scores the full-precision and quantized checkpoints in
separate processes, so only one model needs to fit at a time. No vLLM dependency
is needed for calibration or Transformers generation.

The implementation follows TSPD equations 5–9: collect probabilities on identical
reference prefixes, compute positive log-odds differences, take their median per
token and quantizer, take the minimum across quantizers, and normalize by the
median across retained tokens. It uses the arithmetic median for even-sized sets.

This is **RATIO-lite on reviewed candidates**, rather than a full reproduction.
The paper's top-p candidate discovery, AWQ/GPTQ stability criteria, generated
trajectory analysis, and contextual validation (QRBA/RTV) are omitted. Supply a
reviewed token list, then retain candidates with a positive mean log-probability
shift and at least `--min-events` positive events in **every** quantized checkpoint.
Events are included when either model assigns at least `--min-probability` to the
candidate; this probability floor replaces the paper's top-p union filtering.
Using the existing 50-marker list provides a useful controlled experiment that
holds candidates fixed while changing the penalty. It does not test RATIO's
token-discovery advantage. One quantized checkpoint is supported as an explicit
simplification; use both AWQ and GPTQ artifacts for cross-quantizer aggregation.

## Prepare reference trajectories

Use held-out calibration questions, separate from the evaluation set. Generate
reference reasoning responses once, normally with the unquantized checkpoint,
then preserve their exact token IDs. Every scoring run must read the **same**
JSONL in the same order, with the same sampling stride and candidate list.

Each line contains a prompt followed by its fixed reference response:

```json
{"input_ids": [1, 42, 13, 57, 9, 2], "response_start": 3, "response_end": 6}
```

`response_start` is the index of the first response token; `response_end` is an
exclusive boundary and defaults to the sequence length. Set it to the end of
the reasoning portion when you want to exclude final answers. Prompt tokens and
the prediction beyond the final response token are excluded automatically.
The numeric IDs above are illustrative, not a calibration dataset.

For example, collect trajectories with a separately installed vLLM:

```python
import json

from vllm import LLM, SamplingParams

# Select tensor_parallel_size and context/output limits for your hardware.
llm = LLM(model=BASE_MODEL, tensor_parallel_size=4, max_model_len=16384)
tokenizer = llm.get_tokenizer()
prompts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    for question in calibration_questions
]
outputs = llm.generate(
    prompts, SamplingParams(temperature=0.6, seed=42, max_tokens=8192)
)
with open("reference.jsonl", "w") as file:
    for output in outputs:
        # Keep complete reference responses for calibration.
        response = output.outputs[0]
        if response.finish_reason == "length":
            continue
        prompt_ids = list(output.prompt_token_ids)
        file.write(json.dumps({
            "input_ids": prompt_ids + list(response.token_ids),
            "response_start": len(prompt_ids),
        }) + "\n")
```

Run subsequent scoring commands after this process exits. Use the same model
family and exact tokenizer vocabulary for all checkpoints. Score unmodified
checkpoints, before any Overthink or RATIO penalties have been applied.

## Collect scores one model at a time

Run from the repository root after installing this branch. These commands leave
checkpoint weights untouched. Substitute your actual 30B–100B checkpoint paths.

```bash
python examples/ratio/calibrate.py collect \
    --model /models/base --tokenizer /models/base \
    --data reference.jsonl --tokens overthink_tokens.json \
    --output runs/ratio/base.safetensors \
    --chunk-size 128 --position-stride 4 --max-samples 128

python examples/ratio/calibrate.py collect \
    --model /models/quantized --tokenizer /models/base \
    --data reference.jsonl --tokens overthink_tokens.json \
    --output runs/ratio/quantized.safetensors \
    --chunk-size 128 --position-stride 4 --max-samples 128

python examples/ratio/calibrate.py fit \
    --reference runs/ratio/base.safetensors \
    --quantized runs/ratio/quantized.safetensors \
    --output runs/ratio/penalties.json
```

For the paper's cross-quantizer aggregation, collect separate AWQ and GPTQ score
artifacts and pass both paths to `--quantized`. Other quantization formats can be
used for experiments; the aggregate is the minimum across all supplied artifacts.

`--device-map auto` allows model sharding/offloading with Accelerate. If the
embedding weights are offloaded to the meta device, pass `--input-device` with
their execution device (for example, `cuda:0`). All models
must be loadable as a Transformers causal LM with KV-cache support. Packed
checkpoint loading and memory use depend on the quantization backend; there is
no new weight decompression implementation here. The collector retains only
candidate log probabilities on CPU and bounds vocabulary-logit allocation by
`chunk_size × vocab_size`; the model weights, attention workspace, and full
trajectory KV cache still require memory. `--position-stride` reduces retained
positions, not context length or the need to run the intervening prefixes.
Choose trajectory/context limits to fit your hardware.

Scores are bound to a hash of the tokenizer vocabulary, ordered input IDs,
response boundaries, and sampled positions. Fitting rejects mismatches. The JSON
artifact records the source checkpoints, thresholds, retained and rejected token
evidence, and whether only one quantizer was used. Existing CLI outputs are never
overwritten. `fit` runs entirely on CPU and does not load model weights.

## Apply additive penalties

Use the exact tokenizer from calibration. The adapter validates its vocabulary
before returning biases. Penalties are applied at every decoding step, including
outside a reasoning block. Do not combine them with Overthink weight scaling in
the RATIO comparison arm.

```python
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from llmcompressor.entrypoints.ratio import RatioCalibration

tokenizer = AutoTokenizer.from_pretrained("/models/base")
calibration = RatioCalibration.load("runs/ratio/penalties.json")
llm = LLM(model="/models/quantized", tensor_parallel_size=4)
calibration.validate_tokenizer(llm.get_tokenizer())
params = SamplingParams(
    temperature=1.0,
    top_p=0.95,
    seed=42,
    max_tokens=8192,
    logit_bias=calibration.to_logit_bias(tokenizer, strength=1.0),
)
outputs = llm.generate(prompts, params)
```

For a vLLM OpenAI-compatible endpoint, pass the returned signed map as the
request's `logit_bias` (JSON token-ID keys are strings). Some APIs clamp bias
magnitudes; check this if your exported strengths exceed their limits.

For Transformers:

```python
from llmcompressor.entrypoints.ratio import RatioLogitsProcessor

outputs = model.generate(
    **inputs,
    max_new_tokens=8192,
    logits_processor=[RatioLogitsProcessor(calibration, tokenizer, strength=1.0)],
)
```

`strength=1` uses the calibrated penalties, whose median is 1. Sweep strengths
without rerunning collection; `strength=0` disables the correction. Keep the
model checkpoint unchanged and retain the JSON alongside experiment results.
This additive correction cannot generally be folded into a bias-free output head
by scaling its rows, so it is deliberately not a checkpoint weight modifier.

## Comparison arms

| Arm | Checkpoint | Decoding correction |
| --- | --- | --- |
| Base | Original full precision | None |
| Quantized | Ordinary quantized checkpoint | None |
| Overthink | Same quantized parent, with PR #3543 row scaling | None |
| RATIO-lite | Same ordinary quantized checkpoint | Calibrated additive biases |

For Overthink, apply `OverthinkPenalizer` to a copy of the same checkpoint, while
its output head is still unquantized. Alternatively, apply it before the same
quantization recipe and seed; verify that the resulting parents are comparable.
Optional base+Overthink and base+RATIO-lite arms can isolate effects unrelated to
quantization. Keep prompts, chat templates, sampling settings, reasoning budgets,
and evaluation seeds aligned. Report accuracy, generated tokens, truncations, and
latency/throughput separately; shorter outputs alone do not establish speedup.
