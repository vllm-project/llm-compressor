"""
Validate that a small model loads and inferences correctly in vLLM.

This validation is optional: if vLLM is not installed, it is skipped.
"""

import argparse
import importlib.util
import json
import math
import sys


TEXT = """According to all known laws of aviation, there is no way a bee should be able to fly. Its wings are too small to get its fat little body off the ground. The bee, of course, flies anyway because bees don't care what humans think is impossible."""
TARGET_PERPLEXITY = 10.0


def main():
    parser = argparse.ArgumentParser(description="Validate a small model with vLLM")
    parser.add_argument("model_id", type=str)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--max_model_len", type=int, default=2048)
    parser.add_argument("--enforce_eager", action="store_true")
    parser.add_argument(
        "--engine_args",
        type=json.loads,
        default={},
        help='Extra vLLM engine args as JSON, e.g. \'{"moe_backend": "triton"}\'',
    )
    args = parser.parse_args()

    if importlib.util.find_spec("vllm") is None:
        print("vLLM is not installed, skipping vLLM validation")
        return

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model_id,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        **args.engine_args,
    )

    # perplexity test, computed from the logprobs of the prompt tokens
    output = llm.generate([TEXT], SamplingParams(max_tokens=1, prompt_logprobs=0))[0]
    token_ids = output.prompt_token_ids
    nlls = [
        -logprobs[token_id].logprob
        for token_id, logprobs in zip(token_ids[1:], output.prompt_logprobs[1:])
    ]
    perplexity = math.exp(sum(nlls) / len(nlls))
    success = perplexity <= TARGET_PERPLEXITY
    if success:
        print(f"Success: {perplexity} <= {TARGET_PERPLEXITY}")
    else:
        print(f"Failure: {perplexity} > {TARGET_PERPLEXITY}")

    # generation test
    print("\n" + "=" * 50)
    print("Generating sample text:")
    output = llm.generate(
        [{"prompt_token_ids": token_ids[:10]}],
        SamplingParams(temperature=0.0, max_tokens=10),
    )[0]
    print(llm.get_tokenizer().decode(token_ids[:10]) + output.outputs[0].text)
    print("=" * 50)

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
