---
{license_metadata}
base_model:
- {base_model_id}
library_name: transformers
---

# {model_name}

This is a small version of [{base_model_id}](https://huggingface.co/{base_model_id}) created for testing model loading in vLLM. It has fewer layers and fewer experts than the original model, but identical hidden dimensions and the same attention and mlp layer types.

## Model Details

- **Base Model**: {base_model_id}
- **Architecture**: {architecture}
- **Total Parameters**: {total_params}B
- **Activated Parameters**: {activated_params}

## Configuration Changes

The following parameters were reduced from the original model. All hidden dimensions are unchanged.

{config_table}

## Checkpoint Structure

{checkpoint_description}

## Usage

### vLLM

```python
from vllm import LLM, SamplingParams

llm = LLM("{model_name}")
output = llm.generate(["According to all known laws"], SamplingParams(temperature=0.0, max_tokens=20))
print(output[0].outputs[0].text)
```

### Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{model_name}", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("{model_name}")

input_ids = tokenizer("According to all known laws", return_tensors="pt").input_ids.to(model.device)
output = model.generate(input_ids, max_new_tokens=20)
print(tokenizer.decode(output[0]))
```

## Creation Process

This model was created using the llm-compressor `create-small-model` skill.

{creation_process}

## Validation

{validation_output}

## License

{license_section}

## Notes

{additional_notes}
