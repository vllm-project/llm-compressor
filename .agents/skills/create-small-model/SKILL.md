---
name: create-small-model
description: Create a small version of a known model for testing model loading in vLLM. Small models have fewer layers and fewer experts than the original, but identical hidden dimensions and the same attention/mlp layer types.
args:
  model_id:
    type: string
    description: The HuggingFace model ID to use (e.g., "Qwen/Qwen3-30B-A3B")
    required: false
---

# Create Small Model Skill

This skill creates a small version of a known model for testing model loading in vLLM.

This skill is similar to the `create-tiny-model` skill, with a few key differences:

- **Identical hidden dimensions**: Small models only reduce the number of layers and the number of experts. Hidden dimensions such as `hidden_size`, `intermediate_size`, `moe_intermediate_size`, `head_dim`, `num_attention_heads`, and `num_key_value_heads` are never changed. This ensures that the small model exercises the same kernels, tensor shapes, and tensor-parallel shardings as the original model.
- **Same layer types**: Small models are used to test loading in vLLM, so they must contain at least one of every attention type (e.g. full, sliding window, linear) and mlp type (e.g. dense, MoE, shared experts) found in the original model.
- **Loadable in vLLM**: Small models must load and inference correctly in vLLM.
- **Naming**: Small model names always end with the `-small` suffix (e.g. `Qwen3-1B-A0.4B-small`), both for the saved model directory and the HuggingFace Hub model id.

Because hidden dimensions are not reduced, small models are typically larger than tiny models (often a few billion parameters).

## Arguments

- `model_id` (optional): The HuggingFace model ID to use for creating small models. Examples: "Qwen/Qwen3-30B-A3B", "deepseek-ai/DeepSeek-V3"

## Available Scripts

Scripts are located in `.agents/skills/create-small-model/scripts/`:

- `save_small_model.py` - Template for saving a small version of the model
- `validate_vllm.py` - Validate that the small model loads and inferences correctly in vLLM. Skipped if vLLM is not installed

This skill also uses scripts shared with other skills. These should be used directly, not copied into this skill:

- `tools/inspect_tensors.py` - Inspect and analyze tensors in a checkpoint. Accepts either a local model directory or a HuggingFace model stub, and only reads the safetensors headers (weights are never downloaded)
- `.agents/skills/create-tiny-model/scripts/inspect_config.py` - Inspect the config fields of a model without downloading all files
- `.agents/skills/create-tiny-model/scripts/finetune.py` - Finetune a model on a toy dataset
- `.agents/skills/create-tiny-model/scripts/validate_tiny_model.py` - Validate that the model loads and inferences correctly in transformers

## Templates

Templates are located in `.agents/skills/create-small-model/templates/`:

- `README_TEMPLATE.md` - Template for generating model README with placeholders for model details


## Steps to creating a small model

When this skill is invoked, the following steps will be completed:

1. **Inspect config**: Use `inspect_config.py` to understand the model configuration fields. Specifically find which fields control the number of layers, the number of experts, and the layer types (e.g. `layer_types`, `mlp_only_layers`, `first_k_dense_replace`, `full_attention_interval`, `decoder_sparse_step`). Check if the model is multimodal. If the model is multimodal, remember to always load with `...ForConditionalGeneration` rather than `AutoModelForCausalLM`

2. **Inspect original checkpoint**: Use `tools/inspect_tensors.py` with the original model stub to see the tensors in the original checkpoint. Use this to confirm which attention and mlp layer types exist in the model and which layers they appear in.

3. **Create small model**: Make a copy of `save_small_model.py`. Modify the copy to create a small version of the given model which:
   - Reduces the number of layers to the minimum needed to include at least one of every attention type and mlp type in the original model. For example, if a model has 3 dense layers followed by MoE layers (`first_k_dense_replace=3`), keep at least 1 dense layer and 1 MoE layer. If a model alternates between linear and full attention layers every 4 layers, keep at least one full period of the pattern.
   - Reduces the number of experts (e.g. to 8-16). The number of experts must remain greater than or equal to `num_experts_per_tok`, and must remain divisible by any expert grouping such as `n_group`. Keep `topk_group` <= `n_group`. Keep the number of shared experts unchanged.
   - Keeps all hidden dimensions identical to the original model.
   - Updates any per-layer config fields so that they are consistent with the new number of layers.
   - For multimodal models, the vision encoder depth may be reduced in the same way, keeping the vision hidden dimensions identical. Make sure any indices into the vision encoder layers (e.g. `deepstack_visual_indexes`) remain valid.

   Do not try to match mtp layers. Make sure the save path ends with the `-small` suffix.

4. **Fine-tune**: Fine tune the model on a toy dataset using `.agents/skills/create-tiny-model/scripts/finetune.py`. A fine tuned model produces coherent outputs, which allows the vLLM validation step to detect incorrectly loaded weights. Note: vision-language models may require script modifications to load correctly. Make sure the target perplexity is ~3.0, a model with a high perplexity with respect to the toy dataset is not considered valid. Because small models are larger than tiny models, you may need to reduce the batch size or use multiple GPUs. If loading across multiple GPUs fails inside transformers' hub kernels (`kernelize`), set `USE_HUB_KERNELS=0`.

   If the model is a vision-language model, do not try to fine tune on a vision dataset, only fine tune on the provided text dataset. Continue to load with `...ForConditionalGeneration`.

5. **Validate checkpoint structure**: Make sure that the saved model checkpoint structure is analogous to the checkpoint structure of the original large model checkpoint. vLLM loads weights by name, so the tensor names, shapes (aside from the reduced number of layers and experts), and dtypes must match the original checkpoint. Note that the fine tuned checkpoint may be saved in a different dtype than the original (e.g. fp32), and that `config.json` may be saved in a different format than the original config. Compare the original repository's files (config, tokenizer files, sharding) as well. The `transformers` library can sometimes contain bugs where models are saved in invalid checkpoint structures. Use `tools/inspect_tensors.py` to inspect the checkpoint format of both the saved model and the original model. If the two structures do not match, create a converter script to convert our small saved checkpoint structure into a checkpoint structure which matches the original. Do not try to match mtp layers.

6. **Validate model**: Confirm that the model loads and inferences correctly in transformers using `.agents/skills/create-tiny-model/scripts/validate_tiny_model.py`.

7. **Validate with vLLM (optional)**: Confirm that the model loads and inferences correctly in vLLM using `validate_vllm.py`. This step is skipped if vLLM is not installed. If the model does not fit on a single GPU, pass `--tensor_parallel_size`. Because small models keep the original hidden dimensions, also validate with tensor parallelism (e.g. `--tensor_parallel_size 2`) when multiple GPUs are available. Extra vLLM engine args can be passed as JSON with `--engine_args` (e.g. `--engine_args '{"moe_backend": "triton"}'`). When using a vLLM virtual environment, put its `bin` directory on `PATH` (or activate it), since vLLM may need tools such as `ninja` to JIT compile kernels. If loading fails, check whether the failure is caused by the small model's config (e.g. an invalid number of experts or a mismatched checkpoint structure) and fix it.

8. **Generate README**: Create a comprehensive README.md for the model using the template at `templates/README_TEMPLATE.md`. Fill in all placeholders with actual values:
   - `{model_name}` - Name of the small model directory (ending in `-small`)
   - `{base_model_id}` - Original HuggingFace model ID
   - `{architecture}` - Model architecture type (from config.model_type)
   - `{total_params}` - Total parameter count in billions
   - `{activated_params}` - Activated parameter count for MoE models
   - `{config_table}` - Markdown table comparing original vs small config
   - `{checkpoint_description}` - Description of checkpoint structure (single file vs sharded)
   - `{creation_process}` - Summary of the steps taken to create the model
   - `{validation_output}` - Output from running `validate_tiny_model.py` and `validate_vllm.py` (note if vLLM validation was skipped)
   - `{additional_notes}` - Any additional notes about the model
   - `{license_metadata}` - The `license` metadata of the base model card (e.g. `license: apache-2.0`, or `license: other` with `license_name` and `license_link`)
   - `{license_section}` - A statement that the model is a derivative of the base model, distributed under the base model's license

   If the base model repository contains a license file (e.g. `LICENSE`, `LICENSE.md`), copy it into the small model directory and link to it from the README.

9. **Upload** Upload the model to HuggingFace Hub using:
   ```bash
   hf upload inference-optimization/{small-model-id} {path-to-model} --repo-type=model
   hf collections add-item inference-optimization/small-models-6ad6e678575d0b5073df7eea inference-optimization/{small-model-id} model
   ```

   If you do not have permissions within the `inference-optimization` org, skip this step. If the upload fails (e.g. due to storage limits), make sure that no empty repository is left behind.

   IMPORTANT: Make sure the small model id reflects the number of parameters in the small model, not the base model, and ends with the `-small` suffix. For example, if the base model is `Qwen/Qwen3-30B-A3B`, then the small model should be something like `Qwen3-1B-A0.4B-small`

   IMPORTANT: Make sure to upload the **fine tuned model**, not the base model.

10. **Move to working directory**: Move (do not copy) the final model directory to the project's working directory for easy access. Small models are large, so avoid leaving duplicate copies on disk.

   IMPORTANT: Make sure to move the **fine tuned model**, not the base model.

Make sure that, if you create any extra files, that they are created in a temporary directory, not in the skills folder.
