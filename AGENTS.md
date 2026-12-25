# AGENTS.md

## What is this project?

`llmcompressor` is a library for optimizing large language models for deployment with
vLLM. It provides quantization and sparsity algorithms for weights, activations, KV
caches, and attention, saves models in the [`compressed-tensors`](https://github.com/vllm-project/compressed-tensors)
format, and integrates with Hugging Face models and checkpoints.

## Documentation

- [LLM Compressor documentation](https://docs.vllm.ai/projects/llm-compressor/en/latest/) — full documentation site
- [Getting started](https://docs.vllm.ai/projects/llm-compressor/en/latest/getting-started/) — installation and first compression runs
- [User guide](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/entrypoints/) — step-by-step compression workflows (choosing an algorithm, dataset, model, and scheme)
- [Guides](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/) — deep dives on compression schemes, observers, distributed execution, and memory management
- [Developer Guides](https://docs.vllm.ai/projects/llm-compressor/en/latest/developer-tutorials/) — how to add modifiers, observers, custom models, and MoE support
- [API reference](https://docs.vllm.ai/projects/llm-compressor/en/latest/api/) — API documentation
- [Development docs](docs/DEVELOPMENT.md) — local development notes
- [Examples](examples/) — runnable compression recipes organized by workflow
- [README](README.md) — project overview, model highlights, and community links

## Repository layout

| Path | Contents |
|------|----------|
| `src/llmcompressor/` | Library source code |
| `src/llmcompressor/modifiers/` | Compression algorithms (quantization, sparsity, distillation) |
| `src/llmcompressor/entrypoints/` | `oneshot`, `train`, and `model_free_ptq` pipelines |
| `src/llmcompressor/modeling/` | Model definitions and transformers compatibility layers |
| `src/llmcompressor/observers/` | Quantization observers and calibration |
| `src/llmcompressor/recipe/` | Recipe (modifier) loading and validation |
| `tests/` | Unit, integration, and GPU test suites |
| `examples/` | Example compression scripts |
| `docs/` | Documentation sources |
| `tools/` | Developer tooling |

## Tools

- `tools/inspect_tensors.py` — print per-tensor name, shape, dtype, and share of checkpoint
  size for a local safetensors model or a Hugging Face model stub, without downloading weights.

## Contributing

LLM Compressor welcomes high-quality contributions regardless of how the code was
written. However, contributions authored in whole or in part by AI agents are subject
to the policy below. These rules exist to keep humans accountable for every change
that lands in the repository and to keep the review process meaningful.

If you want to contribute to the project, read [CONTRIBUTING.md](CONTRIBUTING.md),
which includes the project's **agentic contributions policy** along with the general
contribution guidelines (issue reporting, claiming work, RFCs, and development
setup). In particular:

- Agents must **not** claim issues or open pull requests without a human in the loop.
- Agents must open pull requests **in draft mode**; only a human may mark a pull
  request ready for review.
- Pull requests require a human attestation — the original author posting
  "I have reviewed this PR" as a comment or review — before they can be merged.
  Maintainers may force the check to pass with the `attestation-override` label,
  which agents must not add.
- Pull requests must follow the [pull request template](.github/PULL_REQUEST_TEMPLATE.md)
  (summary, changes, and testing).
