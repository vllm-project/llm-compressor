# Command-Line Interface

`llm-compressor` installs a `llmcompressor` command with read-only verbs for
inspecting compressed checkpoints. They are **experimental**: the argument
names, the output format and the `--json` payload may change between releases
without a deprecation period.

```console
llmcompressor validate <checkpoint-dir> [--json] [--no-dequantize] [--max-abs X] [--max-problems N]
llmcompressor report   <checkpoint-dir> [--src <dir>] [--json]
llmcompressor schemes  [--info] [--json]
```

Nothing here performs quantization. To produce a checkpoint, use
[`oneshot`](entrypoints/oneshot.md),
[`model_free_ptq`](entrypoints/model-free-ptq.md) or
[`convert_checkpoint`](entrypoints/convert.md) from Python.

The transcripts below are real output for `Qwen/Qwen3-0.6B`, quantized with
`model_free_ptq` unless stated otherwise. Only stdout is shown; on a host
without an accelerator, `report` also logs one library WARNING to stderr.

## `validate` — acceptance-test an emitted checkpoint

Every validator the model-free path runs reads an *input*:

| existing | what it does | when |
|---|---|---|
| `model_free.validate.validate_config` | checks the `QuantizationConfig` and each scheme | before the run |
| `model_free.validate.validate_safetensors_index` | inspects the **source** index for fused groups split across shards (logs only) | before the run |
| `model_free.lifecycle.validate_weight_for_quantization` | checks one source weight's rank and divisibility | during the run |
| `convert_checkpoint` | runs `converter.validate()` per source shard | before the conversion |

`validate` reads the library's own **output** back. It reads the shard
headers, the quantization parameters and one sample module -- never the rest
of the payload -- so its cost follows the size of the scales, a few percent of
the checkpoint, rather than the size of the model.

```console
$ llmcompressor validate Qwen3-0.6B-MXFP8
Qwen3-0.6B-MXFP8  format=mxfp8-quantized
  ok    quantization_config fields have the expected types
  ok    every re: pattern in targets and ignore compiles
  ok    compressed-tensors parses this quantization_config (0.20.2a20261207)
  ok    format 'mxfp8-quantized' is a known compression format
  ok    507 tensor header(s) across 1 shard(s) are well-formed and self-consistent
  ok    196 module(s) carry a payload + weight_scale
  ok    no module carries quantized tensors without a weight_scale
  ok    every 2-D weight is quantized, ignored, or outside every target (2 ignored, 0 outside every target)
  ok    every quantized module is selected by a config group and not ignored
  ok    56 fused sibling set(s) (gate_up_proj, qkv_proj) share one quantization scheme
  ok    196 of 196 quantized module(s) carry the tensors their format requires
  ok    196 of 196 quantized module(s) store their payload in the dtype their format's compressor writes (F8_E4M3)
  ok    196 of 196 quantized module(s) match the group/32 geometry
  ok    model.safetensors.index.json maps all 507 tensor(s) to the shards that hold them
  ok    metadata.total_size equals the tensor bytes (1.00 GiB)
  ok    no non-finite encodings in 196 qparam tensor(s), 13.12 MiB scanned
  ok    decompressed model.layers.0.mlp.down_proj with its format's compressor (mxfp8-quantized): finite, peak |w| = 0.4062

shards=1  shard_source=index  tensors=507  modules=311  quantized=196  passthrough=113  ignored=2  out_of_scope=0  class_targeted_dense=0  unquantized_quantizable=0  ignore_patterns=7  bytes=1.00 GiB

PASS (17 of 17 checks)
```

### Undecidable checks are skips, never passes

A check that cannot run, or for which the checkpoint does not contain enough
information to decide, is **named, counted as skipped, and excluded from the
pass count**. It is never reported as a pass, and never turned into a refusal:
exit `3` is only for a defect in the artifact, never for a gap in what this
tool knows. The same model quantized with `oneshot`:

```console
$ llmcompressor validate Qwen3-0.6B-W4A16-oneshot
Qwen3-0.6B-W4A16-oneshot  format=pack-quantized
  ...
  skip  every 2-D weight is quantized, ignored, or outside every target
           1 2-D weight(s) left dense under class-name targets ['Linear'], e.g. ['model.embed_tokens']: a checkpoint does not record module classes, so whether these were selected cannot be decided here; embeddings and MoE routers are legitimately left dense this way
  ...
  skip  weight index agrees with the shards
           single shard and no index file, which needs none
  ...
PASS (14 of 14 checks; 2 SKIPPED, not run)
```

`oneshot` matches real `nn.Linear` modules, so with `targets: ["Linear"]` it
leaves `embed_tokens` dense without listing it in `ignore`; `model_free_ptq`
matches tensor names, so the same target selects every 2-D weight. A
checkpoint records names but not classes, so `validate` names the module and
does not refuse the artifact. A weight selected **by name** -- a `re:` target,
or one equal to the module's name -- and left dense is a definite defect, and
fails.

### What it catches

| finding | how |
|---|---|
| a `quantization_config` with mistyped fields, or a `re:` pattern that does not compile | type checks, and compiling every pattern |
| a `quantization_config` that `compressed-tensors` itself refuses | `QuantizationConfig.model_validate`, the parser transformers' loader uses |
| a declared `format` outside `CompressionFormat`, top-level or per group | the format enum, read live |
| a shard `safetensors` would refuse: a gap, an overlap, trailing bytes, a truncated data section, a header that is not strict UTF-8 JSON, an offset or dimension that is not an integer below 2^64 | the rules the `safetensors` library applies, checked against it by a differential test |
| a header that lies about a tensor's size, or a name stored in two shards | declared bytes against shape × dtype; names across shards |
| a module that kept its payload but lost its scale, or kept its scales but lost its weight | quantized-only tensors (`weight_packed`, `weight_shape`, `weight_*` qparams, a payload in an integer, byte or sub-16-bit float dtype) without `weight_scale`, and the reverse |
| a weight the config's targets select **by name**, left dense and not ignored | name matching against `targets` and `ignore`, with the precedence compressed-tensors applies when several targets match |
| a quantized module the `ignore` list covers, or that no config group selects | the same matching, in the other direction |
| `q/k/v`, `gate/up` or, where vLLM fuses them, `q_a/kv_a_with_mqa` siblings under different schemes | the sets serving engines pack into one weight; the same scheme declared by two groups is not a split |
| a module missing a tensor its format and scheme require (`weight_global_scale`, `weight_shape`, `weight_zero_point`, `input_scale`, `input_global_scale`, `output_scale`) | the compressor's own `compression_param_names` for the weight, and the activation qparams `initialize_qparams` registers for the scheme's activation args |
| a payload in a dtype its format's compressor does not write, such as a BF16 `weight` under `float-quantized` | the dtype each compressor writes |
| a static `kv_cache_scheme` whose attention modules carry no `k_scale` / `v_scale` | the attention modules compressed-tensors' kv-cache path registers them on |
| a packed width or row count that disagrees with `weight_shape`, or a scale grid, global scale or zero point of the wrong shape | the packing factor and the shapes `compressed-tensors` registers for the strategy, including stacked 3-D experts |
| a multi-shard checkpoint with no weight index | shard count against index presence |
| an index naming a file that does not exist or lies outside the checkpoint directory, naming no weight file at all, or mapping a tensor to the wrong shard | the `weight_map` against the shards |
| NaN/Inf in any scale or zero-point | a dtype-aware scan of every quantization parameter |
| a payload that decodes to NaN/Inf, to all zeros, or beyond `--max-abs` | decompressing one module with its format's own compressor |

Deliberately **not** failures: a weight no target selects (left dense on
purpose, and counted in the passing accounting check); and, as notes or skips,
a weight only a class-name target could have selected (undecidable from the
bytes), a norm weight of any rank (compressed-tensors' `match_quantizable_tensors`
skips a module whose name ends in `norm`), a single-shard checkpoint with no index, a
`metadata.total_size` that matches neither the tensor bytes nor the file sizes
(producers use both conventions, and no loader reads the field), a
`*.safetensors` file the index does not name, fields a newer
`compressed-tensors` release added, a module in a legacy layout this tool does
not read (`sparse-24-bitmask`, `marlin-24`), a checkpoint that quantizes
nothing (an expert-pruned or rotation-only model, whose format and config
schema no loader consults), and a dtype tag this version does not know but the
installed `safetensors` accepts. A tag the installed `safetensors` refuses
fails, because no loader built on it can open the shard.

### Formats

Every format in `CompressionFormat` is recognised. The numerical check
decompresses one module with the compressor of the format that governs it --
in a `mixed-precision` checkpoint, the format of that module's config group:

| format | payload | logical K from stored width |
|---|---|---|
| `float-quantized`, `int-quantized`, `naive-quantized`, `mxfp8-quantized` | `weight` | unpacked |
| `nvfp4-pack-quantized`, `mxfp4-pack-quantized` | `weight_packed` | `2 × stored` |
| `mxfp6-pack-quantized` | `weight_packed` | `stored × 4 // 3` |
| `pack-quantized` | `weight_packed` (int32) | from `weight_shape`; otherwise `stored × 32 // num_bits`, an upper bound |
| `mixed-precision` | — | per group |

`pack-quantized` packs `ceil(K × num_bits / 32)` int32 words, which is not
invertible -- that is why the compressor also writes `weight_shape`, and why
`validate` prefers that tensor and never fails on the fallback estimate.
Stacked experts, as `compressed-tensors`' `MoEExpertPacker` writes them (one
3-D tensor per projection), are compared with their leading expert dimension;
a shape the packer's layout does not decide is a skip. A module carrying the DeepSeek-style `weight_scale_inv` and no `weight_scale`
fails: no `compressed-tensors` compressor reads that spelling, so a
compressed-tensors loader would find no scale. Checkpoints that use it declare
their own `quant_method` and are outside this command's scope.

## `report` — what did that run actually do?

```console
$ llmcompressor report Qwen3-0.6B-MXFP8 --src Qwen3-0.6B
report for Qwen3-0.6B-MXFP8
  format            : mxfp8-quantized
  geometry          : group/32 weight=float8 scale=U8
  overall           : 1.40 GiB -> 1.00 GiB   (1.396x)
  quantized modules : 840.00 MiB -> 433.12 MiB   (1.939x)
  scale overhead    : 0.03125 B/elem measured vs 0.03125 implied by the declared geometry -- agrees
  index total_size  : declared 1076625408 vs measured 1076625408 tensor bytes -- agrees
  modules           : 196 quantized  113 passthrough  2 ignored
  ignore patterns   :
      re:.*mlp\.gate$              -> 0 module(s)  (in DEFAULT_IGNORE)
      re:.*block_sparse_moe\.gate$ -> 0 module(s)  (in DEFAULT_IGNORE)
      re:.*moe\.gate$              -> 0 module(s)  (in DEFAULT_IGNORE)
      re:.*mixer\.gate$            -> 0 module(s)  (in DEFAULT_IGNORE)
      re:.*router$                 -> 0 module(s)  (in DEFAULT_IGNORE)
      re:.*lm_head$                -> 1 module(s)  (in DEFAULT_IGNORE)
      re:.*embed_tokens$           -> 1 module(s)  (in DEFAULT_IGNORE)
      5 DEFAULT_IGNORE pattern(s) match nothing here, which is expected: they cover architectures this model does not have
```

Two ratios, because one is misleading. A whole-file ratio is governed by
whatever stayed dense — usually the vocabulary projections, which are large
and conventionally excluded — so two users with identical schemes see
different "compression ratios" purely because their vocab sizes differ.

The quantized-modules ratio counts **everything those modules store** on both
sides — payload, scales, zero points, `weight_shape` — because that is what
quantizing them costs, and it covers only modules present on both sides. A
payload-only ratio would be a fixed property of the dtypes (exactly 2× for
bf16 to fp8, 4× for bf16 to int4) and would say nothing about the scheme. Here
the scale overhead of 1/32 is why MXFP8 gives 1.939× rather than 2×; W4A16 at
group size 128 gives 3.879×.

Without `--src` both ratios are `null` rather than estimated. If `--src` shares
only some module names with the output -- a wrong directory, or a
differently-fused architecture -- the coverage is reported as a warning rather
than hidden behind a confident ratio.

Each ignore pattern is shown with its **membership** in the installed
library's [`DEFAULT_IGNORE`](entrypoints/model-free-ptq.md#default-ignores).
`model_free_ptq` merges those patterns into the caller's list, and the merged
list is what `quantization_config.ignore` records; which entries came from the
caller and which from the default is not recorded. Membership is therefore not
provenance: a pattern the caller listed by hand is indistinguishable from the
same pattern added by default. Most of `DEFAULT_IGNORE` covers MoE routers, so
on a dense model most of it matches nothing, which is expected. An unmatched
pattern outside it is flagged as a likely typo -- except a pattern for a
`lm_head` tied to the input embeddings, which is not stored and so cannot
match. A pattern that matched modules which were quantized anyway is shown as
`N module(s), M quantized anyway`, since that is the defect a reader most
needs to see, and is never explained away as an expected miss. When `llmcompressor` is not importable, membership is reported as
unknown (`library_default_available: false` in the JSON) rather than guessed.

`report` describes and never judges -- a checkpoint worth refusing is
`validate`'s verdict. It never exits `3`: on any compressed-tensors checkpoint
it can read, it exits `0`, whatever it finds.

## `schemes` — the preset vocabulary

```console
$ llmcompressor schemes --info
SCHEME       WEIGHT     GEOMETRY         ACTIVATIONS   W-ONLY  SCALE
FP8          fp8        tensor           fp8 static    no      -
FP8_BLOCK    fp8        block/128x128    fp8 dynamic   no      -
FP8_DYNAMIC  fp8        channel          fp8 dynamic   no      -
INT8         int8       channel          int8 dynamic  no      -
MXFP4        fp4        group/32         fp4 dynamic   no      uint8
MXFP4A16     fp4        group/32         unquantized   yes     uint8
...
NVFP4A16     fp4        tensor_group/16  unquantized   yes     float8_e4m3fn
...
W4A16        int4       group/128        unquantized   yes     -
W4A16_ASYM   int4 asym  group/128        unquantized   yes     -
...

33 preset(s) registered by the installed compressed-tensors
```

Read live, never transcribed, so it cannot drift from the installed
`compressed-tensors`. The names come out of `preset_name_to_scheme`'s own error
message and are each confirmed with `is_preset_scheme`, because the
`PRESET_SCHEMES` dict is not in that module's `__all__`.

## Exit codes

| code | meaning |
|---|---|
| `0` | ran, and the checkpoint passed (`report`, `schemes`: ran) |
| `1` | usage error, a directory that is not a compressed-tensors checkpoint, a file the invoking user cannot read, or an internal error |
| `3` | the checkpoint exists and failed validation — **do not serve it** |

Exit `1` always comes with a message on stderr, never a stack trace: one line
for a checkpoint problem, the usage line plus the error for a usage error. A
bare `llmcompressor` prints the help. A directory is not a compressed-tensors
checkpoint when it has no readable `config.json`, no `quantization_config`, a
`quant_method` other than `compressed-tensors`, or neither a weight index nor
any `*.safetensors` file; everything wrong *inside* such a checkpoint is a
validation failure, exit `3`. A shard or index the invoking user cannot read
is a problem with the environment, not with the checkpoint, so it exits `1`. `2` is never
used, including for usage errors: it is reserved for a refusal *before*
anything is written, which no read-only verb can produce.

```console
$ llmcompressor validate ./out && vllm serve ./out
```

## Machine-readable output

Every verb accepts `--json`, and every payload carries a `schema_version`:

```console
$ llmcompressor validate ./out --json | jq '.ok, .summary'
$ llmcompressor report ./out --json | jq '.ratios.quantized_modules'
$ llmcompressor schemes --json | jq -r '.schemes[] | select(.weights_only).name'
```

`summary` carries `passed`, `failed`, `skipped`, `ran` and `problems`, with
`ran == passed + failed` — skips are never counted as passes, and `ok: false`
always comes with a nonzero `failed`. The top-level `problems` list carries
every problem found; `--max-problems` limits only the human output.

JSON output is never coloured, and nothing but JSON is written to stdout. For
human output, `NO_COLOR` and `FORCE_COLOR` are honoured (`FORCE_COLOR=0`
disables, matching the `supports-color` convention), colour is off when stdout
is not a TTY, and stripping the escapes from a coloured run reproduces the
uncoloured bytes exactly.

## Where the verbs can run

The command lives in its own package, `llmcompressor_cli`, beside
`llmcompressor` rather than inside it, so starting it never executes
`llmcompressor/__init__.py` and the `datasets` import that comes with it.

`validate` and `report` need neither `llmcompressor` nor `compressed-tensors`,
and so neither `torch` nor `transformers`, which `compressed-tensors` imports.
They read shard headers and quantization parameters in pure Python, so they
run in a serving environment -- which is where a checkpoint's fitness is
usually asked about -- and on a bare interpreter alike. With `compressed-tensors`
installed and `llmcompressor` not, every `validate` check runs; only `report`'s
`DEFAULT_IGNORE` membership is unknown. Without `compressed-tensors`:

- `validate` skips the three checks that call into it -- `compressed-tensors
  parses this quantization_config`, `every quantized module carries the tensors
  its format requires` and `dequantize a sample module` -- and counts them as
  skipped, so the verdict never reads as fully checked.
- Targets and ignore patterns are matched with the CLI's own copy of
  `match_name`'s dialect: a `re:` pattern is applied with `re.match`, anchored
  at the start, and anything else must equal the module name. `validate` says
  so in a note, `report` in a warning.
- The format check compares against a built-in copy of `CompressionFormat`'s
  values and says so: `(compared against a built-in list)`.
- `report` shows every ignore pattern's origin as unknown, since
  `llmcompressor` needs `compressed-tensors` too. It imports `llmcompressor`
  only for that, and only when the checkpoint has ignore patterns.

Every other check, and every count, byte total and ratio, is computed as it is
with `compressed-tensors` installed. The NaN/Inf scan of the quantization
parameters uses `torch` where it imports and pure Python where it does not,
with the same result. The same MXFP8 checkpoint as above, on an interpreter
with none of these packages installed:

```console
$ llmcompressor validate Qwen3-0.6B-MXFP8
Qwen3-0.6B-MXFP8  format=mxfp8-quantized
  note  name matching uses this module's own regex dialect
           compressed_tensors is not importable here; the dialect mirrors match_name (re: prefix, anchored at the start)
  ...
  skip  compressed-tensors parses this quantization_config
           ModuleNotFoundError: No module named 'compressed_tensors' -- not importable here
  ok    format 'mxfp8-quantized' is a known compression format (compared against a built-in list)
  ...
  skip  every quantized module carries the tensors its format requires
           compressed_tensors is not importable here
  ...
  skip  dequantize a sample module
           compressed_tensors is not importable
  ...
PASS (14 of 14 checks; 3 SKIPPED, not run)
```

`validate` also uses `safetensors`: to decide whether a dtype tag this tool
does not know is one the installed `safetensors` can load, and to read the
sample module. Without it, both checks are skips.

`schemes` reads the preset table out of `compressed-tensors` and has no
fallback: without it, it exits `1` with `cannot read the preset table (...);
is compressed-tensors installed?`.
