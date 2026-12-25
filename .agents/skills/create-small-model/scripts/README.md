# Small Model Scripts

This directory contains utility scripts for creating and working with small models.

## Available Scripts

- `save_small_model.py` - Template for saving a small version of the model
- `validate_vllm.py` - Validate that the small model loads and inferences correctly in vLLM (skipped if vLLM is not installed)

The following scripts are shared with other skills:

- `tools/inspect_tensors.py` - Inspect and analyze tensors in models
- `.agents/skills/create-tiny-model/scripts/inspect_config.py` - Inspect the config fields of a model without downloading all files
- `.agents/skills/create-tiny-model/scripts/finetune.py` - Finetune models on a toy dataset
- `.agents/skills/create-tiny-model/scripts/validate_tiny_model.py` - Validate that the model loads and inferences correctly in transformers

## Usage

Run scripts from the project root:
```bash
python .agents/skills/create-small-model/scripts/<script_name>.py
```
