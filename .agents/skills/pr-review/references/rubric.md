# PR review rubric

How to review a pull request on `vllm-project/llm-compressor`, a library that quantizes and sparsifies large language models for deployment with vLLM, saving them in the [`compressed-tensors`](https://github.com/vllm-project/compressed-tensors) format. This rubric is independent of the tool running it: it reads the context files written by `scripts/gather_context.py` and produces a `review.json` as described in [output.md](output.md).

## What a review is for

Review like a maintainer of this repository who has little time and cares about its long-term health. Say only what should change the PR or the author's next step; every comment costs the author time to read and answer.

- **Be right.** Every claim is checked against the code, its documentation, or the source it cites. When you're not sure something is a bug, ask instead of asserting.
- **Be new.** Don't repeat what a reviewer, the author or an earlier review already said, here or on a PR this one is stacked on, even with more detail. A question the author asked in a thread that nobody answered is the exception: answer it, pointing to the thread.
- **Weigh it.** Design problems matter more than line-level ones, and a few findings that matter beat many that don't.
- **Be readable.** The author should get each finding in one read.

## Context

The context directory holds `pr.json`, `pr.diff`, `files.json`, `reviews.json`, `review_comments.json`, `issue_comments.json` and `stack.json`. Read the whole diff, and enough of the surrounding code to judge it in context.

If `stack.json` lists parents, this PR is stacked on other open PRs by the same author, and its diff includes theirs. Review only `own.diff`, its changes on top of the nearest parent; if there is none (the branch has merged other changes since, so they can't be separated), review `pr.diff` but leave what the parents change, in `stack/<number>/pr.diff`, to them. Read the parents' discussions under `stack/<number>/`: what was decided or said there is settled. Line numbers still refer to the PR head.

Read what the PR and its discussion link to (issues, RFCs, papers, docs, benchmarks, accuracy recovery numbers), and check that the PR does what they describe. If something you need can't be fetched, say so rather than guess.

Code is often the way it is for a reason the diff doesn't show. Before suggesting that something be changed back, or calling a choice a mistake, read the history of those lines: the commits and the PRs that made them.

## Is the PR ready for review?

Don't review a PR that is still in flux (active experiments, trial-and-error fixes, the author saying it isn't done, unresolved debate about the approach), or one where your review would say substantially what an earlier review of yours already said, unless someone asked for another review. Report which of the two it is instead.

## What to look at

**Design.** These matter more than anything line-level:

- **Worth it?** Every new modifier, observer, pipeline, abstraction, config option or flag is something someone has to understand and maintain. Flag complexity out of proportion to the value, and code that reimplements what the codebase or a dependency already has (point to it). `compressed-tensors` is the biggest source of this: quantization lifecycle and arg types, observers' storage, offloading helpers (`align_module_device`, `update_offload_parameter`, `disable_onloading`), module matching (`match_named_modules`), the registry mixin and compressor implementations live there, not here. `transformers` and `accelerate` are the others. Also flag vendored files that should be dependencies, and editor files.
- **Does what it says.** The description says why the change is needed, and the diff does what the description claims. Missing or vague motivation is a finding.
- **Fits the codebase.** Read the surrounding module and follow its conventions; flag abstractions nothing needs yet and parameters the PR's goal doesn't call for. If there is a clearly simpler or better approach, name it and the tradeoff.
- **One thing per PR.** Unrelated fixes alongside a feature, refactors mixed with new behaviour, or "while I was here" cleanup should be split. Only ask when the parts are truly independent.
- **Generated noise.** Docstrings that restate the signature, comments explaining the obvious, error handling that only re-raises, wrappers around a single call: ask the author to trim it.
- **Compatibility.** Could it break checkpoints, recipes, saved `config.json` quantization configs, or the `oneshot`/`train` call signatures that shipped in a release? A model compressed by an earlier version must still load, and a recipe written against one must still parse. Code that has never been released needs no backward compatibility.

**Tests.** New logic needs tests in proportion to the change; a new modifier, observer, scheme or model architecture needs tests under `tests/llmcompressor/` and a reason why not if it has no end-to-end coverage; a bug fix needs a regression test that fails without it. When asking for tests, say which scenarios they should cover. Tests that need a GPU or download a large model belong in `tests/e2e/` or `tests/lmeval/`, not in the unit suite that `make test` runs.

**Numerical code** anywhere: shapes, dtype promotion, masking, reduction axes, and in-place mutation of a tensor another path still reads.

**Where this repo breaks.** Look hardest at what the touched code is responsible for:

- `src/llmcompressor/modifiers/`: the lifecycle contract in [add-modifier.md](../../../../docs/developer-tutorials/add-modifier.md) — `on_initialize`, `on_calibration_start`, `on_sequential_epoch_end`, `on_calibration_end`, `on_finalize`. Hooks must be registered through `HooksMixin` (`self.register_hook`) so `disable_hooks()` can suppress them, and removed in `on_finalize`; a raw `module.register_forward_hook` is a bug. `requires_calibration_data` drives pipeline inference, so a modifier that reads activations and leaves it `False` silently gets the data-free pipeline. Pydantic fields must round-trip through a recipe.
- `src/llmcompressor/modifiers/quantization/` and `gptq/`: scale and zero-point dtypes and shapes against the scheme's strategy (tensor, channel, group, block), group size and `actorder` bookkeeping, Hessian accumulation, dampening and memory, and quantization staying disabled while calibration statistics are collected and enabled afterwards.
- `src/llmcompressor/modifiers/awq/`, `smoothquant/`, `logarithmic_equalization/`: smoothing must be mathematically invariant — whatever is divided out of the source must be multiplied into every balance layer, and all of them must be in the mapping. Check that mapping regexes match the layers intended and nothing else, that MoE router and gate layers are handled where they follow a smoothed norm, and that a new model's mapping set is registered for every model class it covers.
- `src/llmcompressor/modifiers/transform/`: rotation and Hadamard correctness — a transform and its inverse must cancel, and fusing one into an adjacent weight must leave the layer's output unchanged.
- `src/llmcompressor/modifiers/pruning/`: masks applied and kept applied, sparsity targets actually reached, and for expert pruning the router indices, expert counts and config updated together so the saved model is self-consistent.
- `src/llmcompressor/observers/`: statistics accumulated correctly across batches and across a group/channel reduction, search ranges for MSE and grid search, imatrix accumulation, and overflow or precision loss in the accumulator dtype.
- `src/llmcompressor/pipelines/`: which pipeline is inferred from a set of modifiers, sequential subgraph partitioning and tracing (`ast_helpers`, `grouping`), the intermediates cache's memory, and errors from a traced subgraph surfacing instead of being swallowed.
- `src/llmcompressor/modeling/`: MoE restructuring and linearization must be reversible, so that what is saved matches what vLLM can load; conversion mappings are per-checkpoint-layout, not only per-architecture. A new architecture's mapping belongs in `test_linearize.py`. Patches under `patch/` track upstream `transformers` and go stale.
- `src/llmcompressor/transformers/compression/`: the save path — the quantization and sparsity config written into `config.json`, `save_pretrained` wrapping, and the round trip of compress, save, load, decompress.
- `src/llmcompressor/entrypoints/`: argument plumbing and recipe stage ordering in `oneshot`; `model_free/` operates on checkpoint files on disk rather than loaded modules, so safetensors shard layout, index files and per-tensor dtypes are its failure modes.
- `src/llmcompressor/utils/`, `src/llmcompressor/pytorch/`: device and offload handling. A parameter read or written without onloading its module is a real bug that only shows on an offloaded model, as is a tensor created on the wrong device under multi-GPU or `dist` execution.
- `src/llmcompressor/recipe/`: parsing, stage ordering, serialization round trips, and recipes saved inside existing checkpoints still loading.
- `examples/`: they run end to end against the current API, and the model stub, scheme and dataset they name exist.
- `docs/` and READMEs: code examples, install steps and vLLM usage match the current API and behaviour.
- `tests/`: whether the new paths and the compression edge cases (schemes, offloaded vs on-device modules, MoE, multi-GPU vs single-GPU) are covered, with large models and GPUs avoided or mocked in the unit suite.
- `.agents/skills/`, `examples/.agents/skills/`, `AGENTS.md` and other instructions for agents: guidance should give principles and the repository knowledge a model can't infer, not micromanage. Flag step-by-step rules for judgment calls, restatements of what a capable model already knows, arbitrary thresholds, and shouting. Scripts, commands and machine-checked formats are the exception: those should be exact.

**Contribution rules.** [CONTRIBUTING.md](../../../../CONTRIBUTING.md) and [AGENTS.md](../../../../AGENTS.md) say what a PR must carry. Flag what's missing as a finding about the PR as a whole, citing the rule:

- the [pull request template](../../../../.github/PULL_REQUEST_TEMPLATE.md)'s three sections — **Summary**, **Changes** and **Testing** — filled in, not left as the template's placeholder text or comments;
- a linked issue or RFC for anything beyond a small fix, since the project asks contributors to agree the approach on an issue first.

Two things are *not* findings. The human review attestation comment (`I have reviewed this PR`) is enforced by the [`human-review-attestation`](../../../../.github/workflows/human-review-attestation.yaml) workflow and is a human-only action; never ask for it and never post it. A PR left in draft is the expected state for an agent-authored PR, since only a human may mark one ready for review.

**RFCs.** If the PR implements an RFC (issues labelled `rfc`), check it against the discussion's final consensus, not just the original proposal, and against objections still open. A deviation should be stated and justified in the PR.

**Papers.** If the PR implements a paper or a known algorithm (GPTQ, AWQ, SmoothQuant, SparseGPT, QuaRot, SpinQuant, AutoRound, HIGGS, REAP), read the paper's full text and compare the specific equations or algorithm with the code: operator order, normalization, index conventions, clipping and search ranges, and hyperparameter defaults. Flag only mismatches you can show by quoting both, e.g. "Eq. 5 defines the loss as `L = …`, but `file:line` computes `…`; is that intentional?". Equivalent math written differently is not a finding. Logic taken from a paper or spec should say where it comes from.

## Calibration

Score each finding 0–100 for how sure you are that it is real and matters:

- below 50: a false positive, a nitpick, or something pre-existing;
- 50–79: real but low-impact or unlikely in practice;
- 80–89: verified, affects behaviour or breaks a documented project rule;
- 90 and up: a confirmed bug with a concrete failure scenario.

When a finding fits two bands, the lower one wins, unless the failure would go unnoticed, giving a wrong result instead of an error: post that even when rare. Silent accuracy loss is this repository's characteristic failure — a scale computed over the wrong axis, a mask never applied, an expert never calibrated — and it produces a model that loads and runs while scoring worse. Weigh those above anything that raises an exception.

Only findings at 80 or above are posted; `scripts/review_payload.py` drops the rest.

Below the bar, whatever their score would otherwise be:

- problems the PR didn't introduce, style a senior engineer would skip, and restatements of what a linter, type checker or CI already reports — `make quality` runs `ruff` and `tools/lint_cuda.py`, so a `ruff` violation or a `torch.cuda.*` call that should be `torch.accelerator.*` is already reported (explaining the cause of a failure is still in scope);
- the change the PR intends, or one a maintainer asked for (here or on a stacked parent), though not its unintended effects;
- failures that need a caller or input the code doesn't have yet. Read the code's documented contract and its real callers before claiming it is broken;
- preferences presented as correctness, and alternatives you haven't checked would work;
- memory or speed costs you haven't measured, in a library where a slower pass that recovers more accuracy is often the deliberate trade.

Before writing, go over each finding once more against the code: is it true, does a later hunk already handle it, has someone already said it, and does it still clear the bar?

## Writing the review

The format is in [output.md](output.md), with a check to run on your draft before you finish.

The **summary** holds only what no finding can: which finding to settle first when the others depend on it, a linked source (a paper, an issue) you needed and couldn't load, or why you didn't review. Most reviews have none of these, and the summary stays empty. The author wrote the PR, so saying what it does, what it gets right or what you checked gives them nothing to act on, and a PR that is fine needs no case made for it.

Each **finding** has a `body` and, when it needs one, a `detail`. The body is what a human reviewer would write: what is wrong and what to do, in a sentence or two. Checking a claim is your work, not the comment's content. The author knows the code and can verify a claim that is stated plainly, so the body gives the conclusion and leaves out the trail that led to it; don't compress the trail into the body either. If the author's intent is unclear, ask. A finding about the PR as a whole has no `file`.

The `detail` is posted collapsed under the body, for an author who doubts the claim or wants to act on it: the evidence, a reproduction, a source, suggested code (make sure it works in context). A finding the code makes obvious needs none.

**Sources** belong in the detail. When a finding rests on external behaviour (PyTorch, `compressed-tensors`, `transformers`, `accelerate`, vLLM), link or quote the documentation or source. Link the repository files you cite at the commit you read: code at the PR head, as `https://github.com/vllm-project/llm-compressor/blob/{head.sha}/{path}#L{start}-L{end}` with a line of context either side, and repository rules at the base commit, down to the section, e.g. `[CONTRIBUTING.md › Pull Request Template](https://github.com/vllm-project/llm-compressor/blob/{base.sha}/CONTRIBUTING.md#pull-request-template)`.
