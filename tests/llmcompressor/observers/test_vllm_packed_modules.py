"""
Check FUSED_MODULE_MAPPINGS against the layer groups that vLLM packs into one
weight. The groups come from vllm_packed_modules.json, which
tools/generate_vllm_packed_modules.py collects from the literal
`packed_modules_mapping` and stacked params mappings of the model files under
vllm/model_executor/models and vllm/models at one vLLM commit, with the linear
layers of each class in those files that builds a packed layer. Its module
docstring lists what it cannot see. To refresh the snapshot, run the script on
a vLLM checkout, then triage the groups and modules this test reports.

Each reason in the tables below cites the vLLM source at the snapshot's commit,
as a path under vllm/ and a line.
"""

import json
from pathlib import Path

import pytest

from llmcompressor.observers.fused_mappings import (
    FUSED_MODULE_MAPPINGS,
    resolve_fused_names,
)

SNAPSHOT = json.loads(
    (Path(__file__).parent / "vllm_packed_modules.json").read_text(encoding="utf-8")
)


def _key(packed: str, *names: str) -> tuple[str, frozenset[str]]:
    # the generator dedupes groups this way, so a name-order change keeps entries
    return packed, frozenset(names)


# vLLM groups that llm-compressor does not need to fuse, or that this test
# cannot check
OUT_OF_SCOPE = {
    _key("conv1d", "q_conv1d", "k_conv1d", "v_conv1d"): (
        "delta attention short convs: nn.Conv1d in transformers, built without "
        "a quant_config in vLLM (models/kimi_k3/nvidia/kda.py:681)"
    ),
    _key("fc13", "fc1", "fc3"): (
        "AIMv2 and dots.ocr vision encoder MLP "
        "(model_executor/models/aimv2.py:210, dots_ocr.py:593)"
    ),
    _key("gate_up_proj", "fc1", "fc3"): (
        "Voxtral audio encoder MLP (model_executor/models/voxtral.py:848)"
    ),
    _key("gate_up_proj", "gate_proj", "up_proj", "w1", "w3"): (
        "Pixtral vision encoder, HF and Mistral checkpoint names in one list "
        "(model_executor/models/pixtral.py:797)"
    ),
    _key(
        "input_mix_weight_down_block_inject",
        "input_mix_weight_down",
        "block_inject_weight",
    ): (
        "Qwen4Exp hyper-connection mixer, built with quant_config=None "
        "(models/qwen4_exp/nvidia/hyperconnection.py:109)"
    ),
    _key(
        "input_mix_weight_down_block_inject",
        "input_mix_weight_down",
        "block_inject_weight",
        "_input_mix_padding",
    ): (
        "Qwen4Exp hyper-connection mixer, built with quant_config=None "
        "(models/qwen4_exp/nvidia/hyperconnection.py:109)"
    ),
    _key("merged_kv", "k_proj", "v_proj"): (
        "Molmo2 image pooling, vision (model_executor/models/molmo2.py:750)"
    ),
    _key("merged_proj", "gate_proj", "dense_h_to_4h"): (
        "GLM-4V vision projector (model_executor/models/glm4v.py:384)"
    ),
    _key("merged_qkv", "wq", "wk", "wv"): (
        "Molmo2 vision backbone attention (model_executor/models/molmo2.py:749)"
    ),
    _key(
        "qkv",
        "attention.query",
        "attention.key",
        "attention.value",
        "q_proj",
        "k_proj",
        "v_proj",
    ): "RADIO vision encoder (model_executor/models/radio.py:626)",
    _key("qkv", "q", "k", "v"): (
        "vision tower attention of Qwen2.5-VL, Qwen3-VL, GLM-4.1V and others "
        "(model_executor/models/qwen2_5_vl.py:625)"
    ),
    _key(
        "qkv_indexer_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "sparse_indexer_q",
        "sparse_indexer_k",
        "sparse_indexer_z",
        "g_proj",
    ): (
        "Step5 DSA layers: vLLM rejects a quantized fused layer "
        "(models/step5/nvidia/model.py:507)"
    ),
    _key("qkv_proj", "indexer.index_qk_proj"): (
        "part of a group: Qwen4Exp QSA packs indexer.index_qk_proj into qkv_proj "
        "with q/k/v when they are quantized alike, but its file declares only "
        "that shard (models/qwen4_exp/nvidia/qsa.py:484), and the model file "
        "the q/k/v ones (models/qwen4_exp/nvidia/model.py:723). No mapping "
        "fuses the whole group yet"
    ),
    _key("qkv_proj", "q_proj", "k_proj", "v_proj", "gate_proj"): (
        "MuseSpark1x Omni: vLLM accepts only ModelOpt NVFP4 or Quark checkpoints "
        "(models/muse_spark/nvidia/model.py:1974, amd/model.py:1016)"
    ),
    _key("qkv_proj", "q_proj", "k_proj", "v_proj", "wq", "wk", "wv"): (
        "Pixtral vision encoder, HF and Mistral checkpoint names in one list "
        "(model_executor/models/pixtral.py:794)"
    ),
    _key("qkv_proj", "query_key_value"): (
        "Param2MoE stores q/k/v pre-fused, vLLM only renames the layer "
        "(model_executor/models/param2moe.py:447)"
    ),
    _key("qkvg_proj", "q_proj", "k_proj", "v_proj", "g_proj"): (
        "Step5 packs these only when q/k/v and g_proj are unquantized "
        "(models/step5/nvidia/model.py:980)"
    ),
    _key("wk_weights_proj", "weights_proj"): (
        "HY-V4 indexer: load_weights renames wk, covered by wk_weights_proj "
        "(models/hy_v4/nvidia/model.py:495)"
    ),
}

# Whisper and Cohere ASR decoders, also used by Canary and Nemotron Parse
CROSS_ATTENTION = (
    "cross-attention: vLLM packs k/v into kv_proj and keeps q_proj separate, "
    "but the attention mapping fuses q/k/v (model_executor/models/whisper.py:812, "
    "cohere_asr.py:2043)"
)

# vLLM groups that llm-compressor should fuse but does not yet
NOT_YET_COVERED = {
    _key("kv_proj", "k_proj", "v_proj"): CROSS_ATTENTION,
    _key("qkvb_proj", "q_proj", "k_proj", "v_proj", "b_proj"): (
        "Bailing MoE V3 delta attention q/k/v/b_proj, beside an unpacked f_proj "
        "(model_executor/models/bailing_moe_v3.py:1424, 721)"
    ),
    _key(
        "in_proj_qkvbfg_a",
        "q_proj",
        "k_proj",
        "v_proj",
        "b_proj",
        "f_a_proj",
        "g_a_proj",
    ): (
        "GLM-5-Next delta attention also packs g_a_proj, which Kimi does not "
        "(models/glm5next/common/model.py:970)"
    ),
    _key("kv_proj", "key_net", "value_net"): (
        "Cohere ASR cross-attention under NeMo checkpoint names, which only "
        "model_free_ptq sees (model_executor/models/cohere_asr.py:1819); under "
        "transformers names it is the cross-attention kv_proj above"
    ),
    _key("kv_proj", "key_proj", "value_proj"): (
        "Qwen4Exp per-layer embedding (ple) key and value projections "
        "(models/qwen4_exp/nvidia/model.py:728)"
    ),
    _key("qkg_proj", "q_proj", "k_proj", "g_proj"): (
        "Ricursive packs q/k with g_proj, and keeps v_proj separate "
        "(model_executor/models/ricursive.py:118, 125)"
    ),
    _key("qkv_gate_proj", "q_proj", "k_proj", "v_proj", "output_gate_proj"): (
        "Beam packs the attention gate (checkpoint self_attn.gate_proj) with "
        "q/k/v (models/beam/nvidia/model.py:193, 352)"
    ),
    _key("qkv_proj", "q_proj", "k_proj", "v_proj", "index_q_proj", "index_k_proj"): (
        "MiniMax-M3 sparse attention packs the indexer q/k with q/k/v "
        "(models/minimax_m3/nvidia/model.py:1703)"
    ),
    _key("qkv_proj", "q_proj", "k_proj", "v_proj", "o_gate_proj"): (
        "Muse Spark DSpark draft packs o_gate_proj with q/k/v "
        "(models/muse_spark/common/dspark.py:408)"
    ),
    _key("qkv_proj", "query", "key", "value"): (
        "BERT and RoBERTa self-attention, TeleChat2 query with fused key_value "
        "(model_executor/models/bert.py:806, telechat2.py:38)"
    ),
    _key("qkv_proj", "query_net", "key_net", "value_net"): (
        "Cohere ASR self-attention under NeMo checkpoint names, which only "
        "model_free_ptq sees (model_executor/models/cohere_asr.py:1816); its "
        "transformers names q/k/v_proj resolve"
    ),
    _key("qkvr", "wq_du", "wk_dv", "wv_dv", "wr_du"): (
        "Inkling packs q/k/v with r_proj, checkpoint wq_du/wk_dv/wv_dv/wr_du "
        "(models/inkling/nvidia/model.py:411)"
    ),
}

MODELS = "vllm/model_executor/models"

# vLLM modules (file, class) that llm-compressor does not need to fuse
MODULES_OUT_OF_SCOPE = {
    (f"{MODELS}/molmo2.py", "ImagePoolingAttention"): (
        "Molmo2 image pooling, vision (model_executor/models/molmo2.py:543)"
    ),
    (f"{MODELS}/radio.py", "RadioAttention"): (
        "RADIO vision encoder (model_executor/models/radio.py:356)"
    ),
}

# vLLM modules whose layers llm-compressor resolves to other groups than vLLM
# packs there
MODULES_NOT_YET_COVERED = {
    (f"{MODELS}/bailing_moe_v3.py", "BailingMoeV3MLAAttention"): (
        "Bailing MoE V3 MLA keeps g_proj out of fused_qkv_a_proj, but the MLA "
        "mapping fuses its optional g_proj, which Kimi K3 packs "
        "(model_executor/models/bailing_moe_v3.py:505, 561)"
    ),
    (f"{MODELS}/cohere_asr.py", "CohereASRCrossAttention"): CROSS_ATTENTION,
    (f"{MODELS}/whisper.py", "WhisperCrossAttention"): CROSS_ATTENTION,
    (f"{MODELS}/ricursive.py", "RicursiveAttention"): (
        "Ricursive packs q/k with g_proj, and keeps v_proj separate "
        "(model_executor/models/ricursive.py:118, 125)"
    ),
    (f"{MODELS}/sarvam.py", "SarvamMLAAttention"): (
        "Sarvam MLA loads q_a_proj and kv_a_proj_with_mqa as separate layers, "
        "but the MLA mapping fuses them (model_executor/models/sarvam.py:138, 167)"
    ),
}

# FUSED_MODULE_MAPPINGS groups that vLLM does not declare under the mapping's
# fused_name
NOT_IN_VLLM = {
    _key(
        "in_proj_qkvgfab",
        "q_proj",
        "k_proj",
        "v_proj",
        "b_proj",
        "forget_gate.f_a_proj",
    ): (
        "transformers names of Kimi delta attention; vLLM uses checkpoint names "
        "(models/kimi_k3/nvidia/model.py:942)"
    ),
    _key(
        "in_proj_qkvgfab",
        "q_proj",
        "k_proj",
        "v_proj",
        "b_proj",
        "forget_gate.f_a_proj",
        "g_proj",
    ): (
        "transformers names of Kimi delta attention; vLLM uses checkpoint names "
        "(models/kimi_k3/nvidia/model.py:942)"
    ),
    _key("fused_qkv_a_proj", "wq_a", "wkv_a_with_mqa"): (
        "Mistral checkpoint names, which vLLM renames before packing "
        "(model_executor/models/mistral_large_3.py:23, 32)"
    ),
    _key("fused_wqa_wkv", "q_a_proj", "kv_proj"): (
        "transformers names of DeepSeek V4 attention; vLLM uses wq_a/wkv "
        "(models/deepseek_v4/nvidia/model.py:1069)"
    ),
    _key("fused_wkv_wgate", "kv_proj", "gate_proj"): (
        "transformers names of DeepSeek V4 compressors; vLLM uses wkv/wgate "
        "(models/deepseek_v4/nvidia/model.py:1071)"
    ),
    _key("qkv_proj", "q_proj", "k_proj"): (
        "Gemma 4 attention_k_eq_v layers, whose k_proj vLLM loads into the k and "
        "v shards of qkv_proj, a mapping built from a variable "
        "(model_executor/models/gemma4.py:110). The q/k group in the snapshot "
        "is K2 Horizon's qk_proj (model_executor/models/k2_horizon.py:1484)"
    ),
}

# A group whose only layer is the packed one is stored fused in the checkpoint
# (identity packing), so there is nothing to fuse
GROUPS = [
    (group["packed"], tuple(group["names"]))
    for group in SNAPSHOT["groups"]
    if group["names"] != [group["packed"]]
]


def _param(packed: str, names: tuple[str, ...]):
    key = _key(packed, *names)
    marks = ()
    if key in OUT_OF_SCOPE:
        marks = pytest.mark.skip(reason=OUT_OF_SCOPE[key])
    elif key in NOT_YET_COVERED:
        marks = pytest.mark.xfail(reason=NOT_YET_COVERED[key], strict=True)
    return pytest.param(packed, names, marks=marks, id=f"{packed}:{'+'.join(names)}")


@pytest.mark.unit
def test_tables_match_snapshot():
    keys = [*OUT_OF_SCOPE, *NOT_YET_COVERED]
    assert len(keys) == len(set(keys))
    assert set(keys) <= {_key(packed, *names) for packed, names in GROUPS}

    modules = [*MODULES_OUT_OF_SCOPE, *MODULES_NOT_YET_COVERED]
    assert len(modules) == len(set(modules))
    assert set(modules) <= {(m["file"], m["class"]) for m in SNAPSHOT["modules"]}


def _context_names(names: tuple[str, ...]) -> list[tuple[str, ...]]:
    """
    The context_names of each mapping that fuses exactly these names, or no
    context. The snapshot does not hold the modules that need context layers
    (vLLM builds delta attention under vllm/model_executor/layers), so these
    come from the mapping, and the test does not check that vLLM keeps them
    beside the group
    """
    contexts = [
        mapping.context_names
        for mapping in FUSED_MODULE_MAPPINGS
        if mapping.context_names
        and set(mapping.names)
        <= set(names)
        <= {*mapping.names, *mapping.optional_names}
    ]
    return contexts or [()]


@pytest.mark.unit
@pytest.mark.parametrize("packed,names", [_param(*group) for group in GROUPS])
def test_vllm_packed_group_is_fused(packed, names):
    """
    The layers of a vLLM packed group, with no other layers than the context
    layers of a mapping that fuses them, resolve to exactly that group: a
    mapping's required names are all in it, its optional names may join, and
    mappings whose context layers are absent do not apply
    """
    for context in _context_names(names):
        groups = [set(group) for group in resolve_fused_names({*names, *context})]
        assert set(names) in groups, f"vLLM packs {names} into {packed}"


@pytest.mark.unit
@pytest.mark.parametrize(
    "mapping", FUSED_MODULE_MAPPINGS, ids=lambda mapping: mapping.fused_name
)
def test_mapping_is_packed_by_vllm(mapping):
    """
    Each mapping, with and without its optional names, is a group that vLLM
    packs under the mapping's fused_name, unless NOT_IN_VLLM gives a reason
    """
    vllm_keys = {_key(packed, *names) for packed, names in GROUPS}
    for names in {mapping.names, mapping.names + mapping.optional_names}:
        key = _key(mapping.fused_name, *names)
        assert key in vllm_keys or key in NOT_IN_VLLM, key


@pytest.mark.unit
def test_not_in_vllm_matches_mappings():
    keys = {
        _key(mapping.fused_name, *names)
        for mapping in FUSED_MODULE_MAPPINGS
        for names in (mapping.names, mapping.names + mapping.optional_names)
    }
    assert set(NOT_IN_VLLM) <= keys


@pytest.mark.unit
def test_not_in_vllm_is_absent_from_snapshot():
    """An entry is stale once vLLM packs its names under its fused_name, and
    the reason with it"""
    vllm_keys = {_key(packed, *names) for packed, names in GROUPS}
    assert not set(NOT_IN_VLLM) & vllm_keys


def _module_param(module: dict):
    key = module["file"], module["class"]
    marks = ()
    if key in MODULES_OUT_OF_SCOPE:
        marks = pytest.mark.skip(reason=MODULES_OUT_OF_SCOPE[key])
    elif key in MODULES_NOT_YET_COVERED:
        marks = pytest.mark.xfail(reason=MODULES_NOT_YET_COVERED[key], strict=True)
    # the path under the model directory, e.g. deepseek_v4/nvidia/model.py
    name = f"{module['file'].split('/models/', 1)[-1]}:{module['class']}"
    return pytest.param(module, marks=marks, id=name)


@pytest.mark.unit
@pytest.mark.parametrize("module", [_module_param(m) for m in SNAPSHOT["modules"]])
def test_vllm_module_is_fused_as_packed(module):
    """
    The linear layers of a vLLM module, with its packed layers split into their
    sub layers, resolve only to groups that the module packs. This catches a
    mapping that fuses more layers than vLLM packs on that module, e.g. through
    an optional name that vLLM keeps separate there. Layers that the module
    builds under mutually exclusive conditions are merged, so a branch on its
    own is not checked here, e.g. Bailing MoE V3 delta attention with b_proj
    excluded, which packs qkv_proj instead of qkvb_proj. A packed layer is
    split into the sub layers of every group its file declares under that
    packed name, so two such groups in one file are not told apart
    """
    file_groups = [
        (group["packed"], frozenset(group["names"]))
        for group in SNAPSHOT["groups"]
        if module["file"] in group["files"] and group["names"] != [group["packed"]]
    ]
    packed = {names for name, names in file_groups if name in module["layers"]}
    layers = set(module["layers"])
    for name, names in file_groups:
        if name in layers:
            layers = layers - {name} | names

    groups = {frozenset(group) for group in resolve_fused_names(layers)}
    assert groups <= packed, f"{sorted(map(sorted, groups - packed))} not in {packed}"
