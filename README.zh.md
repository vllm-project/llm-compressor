<div align="center">

<picture>
  <source
    media="(prefers-color-scheme: dark)"
    srcset="docs/assets/llmcompressor-icon-name-dark.png"
  >
  <source
    media="(prefers-color-scheme: light)"
    srcset="docs/assets/llmcompressor-icon-name-light.png"
  >
  <img
    src="docs/assets/llmcompressor-icon-name-light.png"
    alt="LLM Compressor"
    width="420"
  >
</picture>

[![docs](https://img.shields.io/badge/docs-LLM--Compressor-blue)](https://docs.vllm.ai/projects/llm-compressor/en/latest/) [![PyPI](https://img.shields.io/pypi/v/llmcompressor.svg)](https://pypi.org/project/llmcompressor/) [![slack](https://img.shields.io/badge/slack-llm--compressor-green)](https://inviter.co/vllm-slack) [![huggingface](https://img.shields.io/badge/huggingface-RedHatAI-red)](https://huggingface.co/RedHatAI)

</div>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

`llmcompressor` 是一个快速、高效且易于使用的算法库，专注于为 vLLM 推理部署进行大模型优化与压缩，具备以下核心能力：

* 完备的量化算法与变换支持，涵盖权重（Weight）、激活值（Activation）、KV Cache 以及注意力机制（Attention）量化
* 与 Hugging Face 模型及仓库无缝集成
* 模型以 `compressed-tensors` 格式保存，与 vLLM 引擎直接兼容
* 支持 DDP（分布式数据并行）与磁盘卸载（Disk Offloading），以高硬件效率压缩超大规模模型

**✨ 阅读官方发布博客 [点击此处](https://neuralmagic.com/blog/llm-compressor-is-here-faster-inference-with-vllm/)！✨**

<p align="center">
   <img alt="LLM Compressor Flow" src="https://github.com/user-attachments/assets/adf07594-6487-48ae-af62-d9555046d51b" width="80%" />
</p>

---

💬 欢迎加入 [vLLM 官方社区 Slack](https://inviter.co/vllm-slack)，在以下频道分享您的问题、想法与建议：

- `#sig-quantization`
- `#llm-compressor`

---
## 🚀 最新动态 (What's New!)

LLM Compressor 迎来了多项重磅更新！如需更深入了解，请参阅 [LLM Compressor 概览演示文档](https://docs.google.com/presentation/d/1WNkYBKv_CsrYs69lb7bJKjh2dWt8U1HXUw7Gr4Wn3gE/edit?usp=sharing)。

自 v0.15.0 版本发布以来，我们合入了多项重要改进：

* **三种全新专家剪枝算法（HOPE / AIMER / RAZOR）**：HOPE 是一种二阶剪枝器，相比一阶显著性（first-order saliency），它致力于最小化专家间的成对交互质量（pairwise expert-interaction mass），在 40%–50% 稀疏度下效果尤为突出。AIMER 是一种无需校准数据的剪枝器，仅基于专家权重即可排序，并可直接作用于 safetensors 检查点。RAZOR 通过衡量删除某专家对路由混合输出的损害来评估专家重要性，同时考虑了其他专家及路由权重提升后的补偿替代效应。这三种算法与 REAP、MoNe 一同构建于全新的 `ExpertPruningModifierBase` 框架之上。
* **基于 Token 掩码的校准（Token-masked calibration）**：GPTQ 的 Hessian 矩阵计算、REAP 的显著性统计以及 MoNe 的融合统计现均已支持 `use_loss_mask=True`，可将校准范围精准限定在助手回复等指定 Token 上，而非整条序列。共享辅助模块保证了各算法在掩码行为上的一致性。
* **将 iMatrix 作为默认权重量化观察器（Observer）**：当存在校准数据集时，系统现默认选用 iMatrix 观察器，并采用经过消融实验调优的集中默认值（范数 2.8、幅度归一化、200 点网格以及 `maxshrink=0.95`）。分块 QAD 因需要重新观察而继续保留 RTN 观察器；此外，观察器的 Triton 核函数现已支持在 Intel XPU 上运行，并在 SM80 架构上支持 FP8 网格搜索。
* **MTP（多词元预测）量化支持**：Multi-token prediction 层现已支持在更多模型架构上进行量化与导出，包括 Qwen3.5/Qwen3.8、Qwen4 MoE 及 GLM-MoE-DSA，并配套提供了相应的 MTP 权重重映射与示例。
* **自动顺序分区（Automatic sequential partitioning）**：设置 `sequential_targets_per_subgraph="auto"` 时，系统会依据每个修改器（Modifier）对 Hessian 矩阵、量化暂存空间及缓存激活值的显存估算，将连续的顺序目标自动分组为可装入 GPU 显存的子图。该机制会综合考虑 `gpu_memory_utilization`、卸载的校准缓存、DDP 与逐层压缩；当无法估算显存时将自动回退为每个子图一个目标。
* **实验性 LUT-B 查找表量化**：基于查找表（码本，codebook）的量化功能现已在 `llmcompressor.modifiers.experimental.lutb` 下开放。码本观察器针对单尺度缩放采用动态规划（Dynamic Programming）、针对 block32 尺度缩放采用坐标下降（Coordinate Descent）来拟合查找表，并同时支持 GPTQ 与延迟 GPTQ（Delayed GPTQ）变体。延迟 GPTQ 会推迟到 GPTQ 完成权重调整后再拟合码本，从而进一步提升精度。

### 精选模型 (Model Highlights)

Red Hat AI 团队持续使用 LLM Compressor 构建了一批生产就绪的量化检查点：

* **Ergo NVFP4**：为 [Ergo](https://huggingface.co/Amazon-FMR/Ergo-bf16) 构建的 NVFP4/FP8 混合量化检查点。路由专家（routed experts）通过 GPTQ 量化至 NVFP4，注意力层与共享专家则量化至 FP8，将模型体积从 ~2.22 TB 缩减至 ~598 GB（体积减小约 73%）。
  - [RedHatAI/Ergo-NVFP4](https://huggingface.co/RedHatAI/Ergo-NVFP4)
  - [Ergo NVFP4 MoE GPTQ 示例](https://github.com/vllm-project/llm-compressor/pull/3622)
* **Qwen4-35B-A3B FP4 检查点**：针对 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 分别按不同代际 GPU 优化的 FP4 量化检查点：
  - [RedHatAI/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-NVFP4)：NVFP4 格式，针对 Blackwell GPU 深度优化。
  - [RedHatAI/Qwen4-35B-A3B-MXFP4xFP8](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-MXFP4xFP8)：MXFP4xFP8 格式，针对 Hopper GPU 深度优化。
* **MXFP4xFP8 检查点**：面向 [Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)、[GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) 与 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 的混合精度量化检查点，按层分别指派 MXFP4 或 FP8 精度。MXFP4 层采用 MXFP4 权重搭配逐组（per-group）FP8 动态激活量化，其余量化层则采用分块（block-wise）FP8 量化，专为 Hopper GPU 优化。
  - [RedHatAI/Muse-Spark-Open-816B-A42B-MXFP4xFP8](https://huggingface.co/RedHatAI/Muse-Spark-Open-816B-A42B-MXFP4xFP8)：路由专家采用 MXFP4，注意力层与专家块周边的稠密投影保持 FP8，平均每参数约 4.2 bits，模型体积从 ~1644 GB 缩减至 ~428 GB（减小约 74%）。在合入主线前可通过 [vllm-project/vllm#64389](https://github.com/vllm-project/vllm/pull/64389) 在 vLLM 中使用。
  - [RedHatAI/GLM-5.3-MXFP4xFP8](https://huggingface.co/RedHatAI/GLM-5.3-MXFP4xFP8)：路由专家与稠密 MLP 采用 MXFP4，注意力层、共享专家与 MTP 层保持 FP8，平均每参数约 4.5 bits，模型体积从 ~1507 GB 缩减至 ~415 GB（减小约 72%），已在 vLLM v0.32+ 中提供原生支持。
  - [RedHatAI/Qwen3.8-27B-MXFP4xFP8](https://huggingface.co/RedHatAI/Qwen3.8-27B-MXFP4xFP8)
* **Nemotron 3.5 Super VL FP8 检查点**：针对 [Nemotron 3.5 Super VL](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) 的全量 FP8 量化检查点，权重、激活值与 MTP 层均量化至 FP8。完整智能体评测指标与性能基准请参阅模型卡片：
  - [RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8](https://huggingface.co/RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8)
* **GLM-5.3 FP4 检查点**：为 [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) 构建的 NVFP4 与 MXFP4 量化检查点。Transformer 模块内的线性算子量化为 FP4，而 MoE 路由、嵌入层、DSA 索引器与输出头保持原始精度以确保精度恢复。
  - [RedHatAI/GLM-5.3-MXFP4](https://huggingface.co/RedHatAI/GLM-5.3-MXFP4)
  - [RedHatAI/GLM-5.3-NVFP4](https://huggingface.co/RedHatAI/GLM-5.3-NVFP4)
  - [GLM-5.3 MXFP4 示例](examples/model_free_ptq/glm_5_3_mxfp4.py)
* **GLM-5.3-Flash NVFP4**：为 [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) 构建的 NVFP4 量化检查点。专家层量化至 NVFP4，MTP 层按块量化至 FP8。
  - [RedHatAI/GLM-5.3-Flash-NVFP4](https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4)
  - [GLM-5.3-Flash NVFP4 示例](examples/quantizing_moe/glm53_flash_example.py)
* **Qwen3.8-Flash-Next NVFP4**：为 [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 构建的 NVFP4 量化检查点。
  - [RedHatAI/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RedHatAI/Qwen3.8-Flash-Next-NVFP4)
* **Qwen3.8-27B INT4、NVFP4 与 MXFP4**：为 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 构建的 INT4、NVFP4 与 MXFP4 三种 4-bit 量化检查点，兼顾不同硬件平台与精度需求。
  - [RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4)
  - [RedHatAI/Qwen3.8-27B-NVFP4](https://huggingface.co/RedHatAI/Qwen3.8-27B-NVFP4)
  - [RedHatAI/Qwen3.8-27B-MXFP4](https://huggingface.co/RedHatAI/Qwen3.8-27B-MXFP4)
  - [Qwen3.8-27B INT4 示例](examples/quantization_w4a16/qwen3_8_gptq_awq_example.py)
  - [Qwen3.8-27B NVFP4 示例](examples/quantization_w4a4_fp4/qwen3_8_gptq_awq_example.py)
  - [Qwen3.8-27B MXFP4 示例](examples/quantization_w4a4_mxfp4/qwen3_8_gptq_awq_example.py)
* **Nemotron 3.5 Lightning FP8**：使用基于 GPTQ 的 FP8 量化为 [Nemotron 3.5 Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) 构建的 FP8 量化检查点。
  - [RedHatAI/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-FP8](https://huggingface.co/RedHatAI/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-FP8)
  - [Nemotron 3.5 Lightning FP8 示例](examples/quantization_w8a8_fp8/nemotron_3_5_lightning_example.py)
* **Qwen3.8-2.4T-A95B NVFP4、NVFP4+FP8 与 REAP+NVFP4**：针对 [Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) 的 NVFP4 与 NVFP4+FP8 量化检查点，以及结合 [REAP](https://arxiv.org/pdf/2510.13999) 专家剪枝（在量化前分别剪去 25% 和 50% 最不显著的专家）与 NVFP4 的 `REAP-25` 和 `REAP-50` 变体，在保持精度恢复的同时进一步大幅减少显存占用。
  - [RedHatAI/Qwen3.8-2.4T-A95B-NVFP4](https://huggingface.co/RedHatAI/Qwen3.8-2.4T-A95B-NVFP4)
  - [RedHatAI/Qwen3.8-2.4T-A95B-NVFP4-FP8](https://huggingface.co/RedHatAI/Qwen3.8-2.4T-A95B-NVFP4-FP8)
  - [RedHatAI/Qwen3.8-2.4T-A95B-NVFP4-REAP-25](https://huggingface.co/RedHatAI/Qwen3.8-2.4T-A95B-NVFP4-REAP-25)
  - [RedHatAI/Qwen3.8-2.4T-A95B-NVFP4-REAP-50](https://huggingface.co/RedHatAI/Qwen3.8-2.4T-A95B-NVFP4-REAP-50)
  - [Qwen3.8-2.4T-A95B NVFP4+FP8 示例](examples/quantizing_moe/qwen_3_8_example.py)
  - [Qwen3.8 REAP + NVFP4 示例](examples/reap_expert_pruning/qwen38_example.py)
* **Muse-Glimmer-30B FP8、NVFP4 与 INT4**：针对 [Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) 构建的 FP8、NVFP4 与 INT4 量化检查点，支持该多模态模型的单卡部署。
  - [RedHatAI/Muse-Glimmer-30B-FP8-block](https://huggingface.co/RedHatAI/Muse-Glimmer-30B-FP8-block)
  - [RedHatAI/Muse-Glimmer-30B-NVFP4](https://huggingface.co/RedHatAI/Muse-Glimmer-30B-NVFP4)
  - [RedHatAI/Muse-Glimmer-30B-INT4](https://huggingface.co/RedHatAI/Muse-Glimmer-30B-INT4)
  - [Muse-Glimmer FP8_Block 示例](examples/model_free_ptq/muse_glimmer_fp8_block.py)
* **Kimi-K3 NVFP4 与 FP8**：针对 [Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) 的 NVFP4 与逐块 FP8 量化检查点。库中现已内置原生 `KimiK3ForConditionalGeneration` 模型定义以支持该架构的量化。
  - [RedHatAI/Kimi-K3-NVFP4](https://huggingface.co/RedHatAI/Kimi-K3-NVFP4)
  - [RedHatAI/Kimi-K3-FP8-BLOCK](https://huggingface.co/RedHatAI/Kimi-K3-FP8-BLOCK)
  - [Kimi-K3 量化示例](examples/quantizing_moe/kimi_k3_example.py)


### 支持的精度与类型 (Supported Precisions and Types)
* 激活值量化：W8A8（int8 与 fp8）、W4AFP8、Microscale（NVFP4、MXFP4、MXFP6A8、MXFP8）
* 混合精度：W4A16、W8A16、MXFP8A16、MXFP6A16、MXFP4A16、NVFP4A16
* 注意力与 KV Cache 量化：FP8、NVFP4
* 低比特 / 任意比特量化：WNA4、WNA8、WNA16

### 支持的算法 (Supported Algorithms)
* 基础训练后量化 (Simple PTQ)
* GPTQ
* AWQ
* SmoothQuant
* AutoRound
* 基于旋转的算法 (Rotation-based: SpinQuant, QuIP)
* REAP 专家剪枝 (REAP expert pruning)

### 循序渐进量化模型 (Quantizing your model, step-by-step)

关于如何选择量化方案、算法及其具体应用场景的详细信息，请参阅我们的[分步模型压缩指南 (Step-by-step compression guide)](https://docs.vllm.ai/projects/llm-compressor/en/latest/steps/choosing-model/)。

有关 LLM Compressor 功能特性的更多信息，亦可查阅我们的[用户指南 (User Guides)](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/entrypoints/) 与[常见问题解答 (FAQ)](https://docs.vllm.ai/projects/llm-compressor/en/latest/faq/faq/)。


## 安装指南 (Installation)

```bash
pip install llmcompressor
```

## 快速上手 (Get Started)

### 端到端示例 (End-to-End Examples)

使用 `llmcompressor` 应用量化算法：

### 权重与激活值量化 (Weight and Activation Quantization)
* [激活值量化至 `int8`](examples/quantization_w8a8_int8/README.md)
* [激活值量化至 `fp8`](examples/quantization_w8a8_fp8/README.md)
* [激活值量化至 MXFP8](examples/quantization_w8a8_mxfp8)
* [MXFP6 权重与 MXFP8 激活值](examples/quantization_w6a8_mxfp6)
* [激活值量化至 `fp4` (NVFP4)](examples/quantization_w4a4_fp4)
* [激活值量化至 `fp4` (MXFP4)](examples/quantization_w4a4_mxfp4)
* [使用 AutoRound 进行 `fp4` 激活值量化](examples/autoround/quantization_w4a4_fp4/README.md)
* [激活值量化至 `fp8` 且权重量化至 `int4`](examples/quantization_w4a8_fp8)

### 纯权重量化 (Weight Only Quantization)
* [纯权重量化至 `fp4`（NVFP4 格式）](examples/quantization_w4a16_fp4/nvfp4)
* [纯权重量化至 `fp4`（MXFP4 格式）](examples/quantization_w4a16_fp4/mxfp4)
* [使用 GPTQ 进行 `int4` 纯权重量化](examples/quantization_w4a16/README.md)
* [使用 AWQ 进行 `int4` 纯权重量化](examples/awq/README.md)
* [使用 AutoRound 进行纯权重量化 (`wNa16`)](examples/autoround/quantization_wNa16/README.md)

### 注意力机制与 KV Cache 量化 (Attention and KV Cache Quantization)
* [KV Cache 量化至 `fp8`](examples/quantization_kv_cache/README.md)
* [基于 Per-head 的 KV Cache `fp8` 量化](examples/quantization_kv_cache/llama3_fp8_head_kv_example.py)
* [注意力机制量化至 `fp8`](examples/quantization_attention/README.md)
* [结合 SpinQuant 的注意力机制 `NVFP4` 量化（实验性功能）](experimental/attention/README.md)

### 特定架构量化 (Architecture-Specific Quantization)
* [量化 MoE 混合专家大语言模型](examples/quantizing_moe/README.md)
* [量化视觉-语言多模态大模型 (VLM)](examples/multimodal_vision/README.md)
* [量化音频-语言多模态大模型 (ALM)](examples/multimodal_audio/README.md)

### 非均匀量化 (Non-Uniform Quantization)
* [模型非均匀混合精度量化 (Quantizing Models Non-uniformly)](examples/quantization_non_uniform/README.md)

### 超大模型量化支持 (Big Model Quantization Support)
* [利用时序依次加载（Sequential Onloading）量化超大模型](examples/big_models_with_sequential_onloading/README.md)
* [利用磁盘卸载（Disk Offloading）量化超大模型](examples/disk_offloading/README.md)

### 无需 HF 模型定义的量化 (Model-Free Definition Quantization)
* [在没有 Hugging Face 模型定义的情况下直接量化模型](examples/model_free_ptq/README.md)

### DDP 分布式量化 (DDP Quantization)
* [结合 GPTQ 的分布式数据并行量化 (Distributed data parallel quantization)](examples/quantization_w4a16/llama3_ddp_example.py)


## 快速导览 (Quick Tour)
下面演示如何使用 `Round-to-Nearest` (RTN) 算法对 `Qwen3-30B-A3B` 的权重与激活值进行 FP8 量化。

请注意，示例中的模型可以替换为任意本地或远端兼容 Hugging Face 的权重，并且可以调整 `recipe` 参数以适配不同的量化算法或格式。

### 应用量化 (Apply Quantization)
通过选择量化算法并调用 `oneshot` API 来应用量化。

```python
from compressed_tensors.offload import dispatch_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

MODEL_ID = "Qwen/Qwen3-30B-A3B"

# Load model.
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Configure the quantization algorithm and scheme.
# In this case, we:
#   * quantize the weights to FP8 using RTN with block_size 128
#   * quantize the activations dynamically to FP8 during inference
recipe = QuantizationModifier(
    targets="Linear",
    scheme="FP8_BLOCK",
    ignore=["lm_head", "re:.*mlp.gate$"],
)

# Apply quantization.
oneshot(model=model, recipe=recipe)

# Confirm generations of the quantized model look sane.
print("========== SAMPLE GENERATION ==============")
dispatch_model(model)
input_ids = tokenizer("Hello my name is", return_tensors="pt").input_ids.to(
    model.device
)
output = model.generate(input_ids, max_new_tokens=20)
print(tokenizer.decode(output[0]))
print("==========================================")

# Save to disk in compressed-tensors format.
SAVE_DIR = MODEL_ID.split("/")[1] + "-FP8-BLOCK"
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
```

### 使用 vLLM 进行高性能推理 (Inference with vLLM)

由 `llmcompressor` 创建的模型权重可以直接加载并运行在 `vllm` 中：

安装：

```bash
pip install vllm
```

运行：

```python
from vllm import LLM
model = LLM("Qwen/Qwen3-30B-A3B-FP8-BLOCK")
output = model.generate("My name is")
```

## 问题反馈与参与贡献 (Questions / Contribution)

- 如有任何疑问或需求，欢迎提交 [GitHub Issue](https://github.com/vllm-project/llm-compressor/issues)，我们将持续补充相关示例或文档说明。
- 我们非常欢迎对代码、示例、生态集成和文档的贡献，以及 Bug 反馈和新特性建议！[了解如何参与贡献请查阅 CONTRIBUTING.md](CONTRIBUTING.md)。

## 引用说明 (Citation)

如果您在学术研究或工程项目中使用了 LLM Compressor，欢迎引用：

```bibtex
@software{llmcompressor2024,
    title={{LLM Compressor}},
    author={Red Hat AI and vLLM Project},
    year={2024},
    month={8},
    url={https://github.com/vllm-project/llm-compressor},
}
```

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月18日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
