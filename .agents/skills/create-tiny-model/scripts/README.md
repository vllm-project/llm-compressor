# Tiny Model Scripts

This directory contains utility scripts for creating and working with tiny models.

## Available Scripts

- `inspect_config.py` - Inspect the config fields of a model without downloading all files
- `save_tiny_model.py` - Template for saving a tiny version of the model
- `finetune.py` - Finetune tiny models on a toy dataset
- `validate_tiny_model.py` - Validate that the tiny model was created correctly

To inspect the tensors of a checkpoint, use the shared `tools/inspect_tensors.py` script.

## Usage

Run scripts from the project root:
```bash
python .agents/skills/create-tiny-model/scripts/<script_name>.py
```

Or add your own scripts here for tiny model operations.
