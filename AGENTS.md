# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, OpenCode, etc.) working in the
LLM Compressor repository.

## What is this project?

`llmcompressor` is a library for optimizing large language models for deployment with
vLLM. It provides quantization and sparsity algorithms for weights, activations, KV
caches, and attention, saves models in the [`compressed-tensors`](https://github.com/vllm-project/compressed-tensors)
format, and integrates with Hugging Face models and checkpoints.

## Documentation

Before making changes, consult the following resources:

- [LLM Compressor documentation](https://docs.vllm.ai/projects/llm-compressor/en/latest/) — full documentation site
- [Getting started](https://docs.vllm.ai/projects/llm-compressor/en/latest/getting-started/) — installation and first compression runs
- [User guide](https://docs.vllm.ai/projects/llm-compressor/en/latest/steps/compress.md) — step-by-step compression workflows (choosing an algorithm, dataset, model, and scheme)
- [Guides](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/) — deep dives on compression schemes, observers, distributed execution, and memory management
- [Developer tutorials](https://docs.vllm.ai/projects/llm-compressor/en/latest/developer-tutorials/) — how to add modifiers, observers, custom models, and MoE support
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

## Development setup

```bash
pip install -e .[dev]
```

> **Tip:** For development, it is also recommended to install
> [Compressed Tensors](https://github.com/vllm-project/compressed-tensors) from source.

### Formatting and linting

```bash
make style    # apply formatting fixes
make quality  # run linting and formatting checks (no fixes)
```

### Testing

```bash
make test
```

> **Warning:** The full test suite can take a long time and may require many GPUs.
> Run the subset of tests relevant to your change instead, e.g.
> `pytest tests/llmcompressor/path/to/test.py`.

## Contributing

If you want to contribute to the project, read [CONTRIBUTIONS.md](CONTRIBUTIONS.md),
which includes the project's **agentic contributions policy**. In particular:

- Agents must **not** claim issues or open pull requests without a human in the loop.
- Pull requests require a human attestation comment before they can be merged.
- Pull requests must follow the [pull request template](.github/PULL_REQUEST_TEMPLATE.md)
  (summary, purpose, changes, and testing).

For general (human) contribution guidelines — issue reporting, claiming work, RFCs,
and development setup — see [CONTRIBUTING.md](CONTRIBUTING.md).
