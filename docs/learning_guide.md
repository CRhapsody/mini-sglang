# Mini-SGLang 深度学习文档

> 本文档是对 [Mini-SGLang](https://github.com/sgl-project/mini-sglang) 项目的全面剖析，旨在帮助读者从零理解一个高性能 LLM 推理引擎的架构设计与实现细节。

---

## 目录

1. [项目概览](#1-项目概览)
2. [软件工程设计思想](#2-软件工程设计思想)
3. [系统架构总览](#3-系统架构总览)
4. [从零设计一个 LLM 推理引擎的思路](#4-从零设计一个-llm-推理引擎的思路)
5. [逐模块代码详解](#5-逐模块代码详解)
   - 5.1 [core.py — 核心数据结构](#51-corepy--核心数据结构)
   - 5.2 [env.py — 环境变量管理](#52-envpy--环境变量管理)
   - 5.3 [distributed/ — 分布式通信](#53-distributed--分布式通信)
   - 5.4 [layers/ — 模型基础算子层](#54-layers--模型基础算子层)
   - 5.5 [models/ — 模型定义与权重加载](#55-models--模型定义与权重加载)
   - 5.6 [attention/ — 注意力后端](#56-attention--注意力后端)
   - 5.7 [kvcache/ — KV 缓存管理](#57-kvcache--kv-缓存管理)
   - 5.8 [kernel/ — 自定义 CUDA Kernel](#58-kernel--自定义-cuda-kernel)
   - 5.9 [engine/ — 推理引擎核心](#59-engine--推理引擎核心)
   - 5.10 [scheduler/ — 调度器](#510-scheduler--调度器)
   - 5.11 [message/ — 消息序列化](#511-message--消息序列化)
   - 5.12 [tokenizer/ — 分词与反分词](#512-tokenizer--分词与反分词)
   - 5.13 [server/ — API 服务器与启动器](#513-server--api-服务器与启动器)
   - 5.14 [llm/ — 离线推理接口](#514-llm--离线推理接口)
   - 5.15 [utils/ — 工具函数集](#515-utils--工具函数集)
   - 5.16 [benchmark/ — 基准测试工具](#516-benchmark--基准测试工具)
6. [LLM 推理引擎的基本运行思路](#6-llm-推理引擎的基本运行思路)
7. [深入问答（Q&A）](#7-深入问答qa)
   - 7.1 [Top-p 的实现方法，Top-p 与 Top-k 的关系](#q1-top-p-的实现方法top-p-是和-top-k-一起使用吗)
   - 7.2 [为什么单独写 distributed 模块？NCCL 详解](#q2-为什么要单独写一个-distributed-模块学习-nccl-部分)
   - 7.3 [开闭原则与注册表模式](#q3-什么是开闭原则注册表模式在做什么)
   - 7.4 [Mixin 模式详解](#q4-什么是-mixin为什么能避免类继承层次过深)
   - 7.5 [消息自动序列化/反序列化机制](#q5-消息类型如何支持自动序列化反序列化)
   - 7.6 [BaseOP vs torch.nn.Module](#q6-自定义-baseop-相比-torchnnmodule-的优势具体在哪里)
   - 7.7 [frozen dataclass + cached_property 优化](#q7-dataclassfrozentrue--cached_property-的优化在哪里)
   - 7.8 [CUDA Stream 隐藏 CPU 调度延迟](#q8-使用不同的-cuda-stream-为何能隐藏-cpu-调度延迟)
   - 7.9 [Scheduler 调度 vs Engine all-reduce 并行](#q9-scheduler-执行的是什么调度与-engine-层级的-all-reduce-并行有什么区别)

---

## 1. 项目概览

Mini-SGLang 是 [SGLang](https://github.com/sgl-project/sglang) 的精简实现版本，用约 **5000 行 Python 代码**实现了一个功能完备的 LLM 推理服务系统。它支持以下核心特性：

| 特性 | 说明 |
|------|------|
| **Radix Cache** | 基于基数树的 KV 缓存复用，共享前缀的请求可以复用已计算的 KV |
| **Chunked Prefill** | 将长 prompt 分块处理，降低峰值显存占用 |
| **Overlap Scheduling** | CPU 调度与 GPU 计算重叠执行，隐藏 CPU 调度延迟 |
| **Tensor Parallelism** | 多 GPU 张量并行推理 |
| **CUDA Graph** | 捕获并重放 CUDA 计算图，减少 GPU kernel launch 开销 |
| **FlashAttention / FlashInfer** | 集成高性能注意力 kernel |

支持的模型架构：**Llama-3** 系列、**Qwen-3** 系列。

---

## 2. 软件工程设计思想

Mini-SGLang 在工程设计上运用了多种经典的软件工程思想，值得深入学习：

### 2.1 分层架构（Layered Architecture）

系统被清晰地分为多个层次：

```
用户层 (LLM / API Server)
    ↓
调度层 (Scheduler)
    ↓
引擎层 (Engine)
    ↓
计算层 (Model + Layers + Attention + Kernel)
    ↓
存储层 (KVCache)
```

每一层只依赖下一层的接口，不关心实现细节，实现了**关注点分离（Separation of Concerns）**。

### 2.2 抽象基类与多态（Abstract Base Class + Polymorphism）

项目大量使用抽象基类定义接口：

- `BaseAttnBackend` → `FlashInferBackend` / `FlashAttentionBackend` / `HybridBackend`
- `BaseKVCache` → `MHAKVCache`
- `BaseCacheManager` → `NaiveCacheManager` / `RadixCacheManager`
- `BaseLLMModel` → `LlamaForCausalLM` / `Qwen3ForCausalLM`
- `BaseOP` → 所有层（Linear, Norm, Embedding 等）

这使得系统具有良好的**可扩展性**——添加新的 attention 后端或新的模型只需实现对应接口。

### 2.3 注册表模式（Registry Pattern）

使用 `Registry` 类实现组件的注册与发现：

```python
SUPPORTED_ATTENTION_BACKENDS = Registry[BackendCreator]("Attention Backend")

@SUPPORTED_ATTENTION_BACKENDS.register("fi")
def create_fi_backend(...):
    return FlashInferBackend(...)
```

这是一种**开闭原则（Open-Closed Principle）**的实践——对扩展开放，对修改关闭。

### 2.4 Mixin 模式

`SchedulerIOMixin` 将 I/O 通信逻辑从 `Scheduler` 主体中分离出来，通过 Mixin 的方式注入。这种设计避免了类继承层次过深的问题。

### 2.5 消息驱动架构（Message-Driven Architecture）

各进程间通过 **ZeroMQ** 消息队列通信，消息类型使用 dataclass 定义并支持自动序列化/反序列化。这是一种典型的**发布-订阅 / 推拉模式**。

### 2.6 全局上下文模式（Global Context）

使用 `Context` 类保存全局推理状态（当前 batch、attention 后端等），通过 `set_global_ctx` / `get_global_ctx` 访问。这避免了在深层函数调用中传递大量参数。

### 2.7 自定义轻量级 OP 系统

没有使用 `torch.nn.Module`，而是设计了自己的 `BaseOP` 体系，支持 `state_dict()` / `load_state_dict()` / `forward()`。这使得权重管理更加灵活，也避免了 PyTorch Module 的额外开销。

### 2.8 配置继承链

```
EngineConfig → SchedulerConfig
```

使用 `dataclass(frozen=True)` 确保配置不可变，使用 `cached_property` 延迟加载。

### 2.9 双流重叠执行（Overlap Scheduling）

使用两个 CUDA Stream：
- **scheduler stream**：处理调度元数据
- **engine stream**：执行 GPU 计算

两个 stream 并行工作，隐藏 CPU 调度延迟。

---

## 3. 系统架构总览

### 3.1 多进程架构

Mini-SGLang 是一个多进程系统：

```
┌─────────────┐     ┌──────────────┐     ┌───────────────────┐
│  API Server │────▶│  Tokenizer   │────▶│  Scheduler (Rank0)│
│  (FastAPI)  │◀────│  Worker      │◀────│  Scheduler (Rank1)│
└─────────────┘     └──────────────┘     │  ...              │
                                         └───────────────────┘
```

- **API Server**：FastAPI 实现的 HTTP 服务，提供 OpenAI 兼容 API
- **Tokenizer Worker**：负责文本 ↔ token 的转换
- **Scheduler Worker**：每个 GPU 一个，管理调度和推理计算

### 3.2 请求生命周期

1. 用户发送 HTTP 请求 → API Server
2. API Server → Tokenizer（文本转 token）
3. Tokenizer → Scheduler Rank0（token ids + 采样参数）
4. Rank0 广播给所有 Rank
5. 所有 Scheduler 执行调度 + Engine 前向计算
6. Rank0 收集输出 token → Detokenizer
7. Detokenizer 转文本 → API Server
8. API Server 流式返回给用户

### 3.3 通信方式

- **ZeroMQ (ZMQ)**：控制消息传递（请求、token、完成信号等）
- **NCCL / PyNCCL**：GPU 间张量通信（all-reduce, all-gather）
- **torch.distributed (gloo)**：CPU 端同步

---

## 4. 从零设计一个 LLM 推理引擎的思路

如果要从头设计一个类似 Mini-SGLang 的 LLM 推理引擎，建议按以下步骤：

### 第一步：理解 LLM 推理的基本流程

LLM 推理分为两个阶段：
- **Prefill（预填充）**：一次性处理整个 prompt，计算所有 token 的 KV cache
- **Decode（解码）**：逐 token 生成，每次只处理一个新 token

### 第二步：实现最小可运行版本

1. **加载模型权重**：从 HuggingFace 加载 safetensors 格式权重
2. **实现模型前向传播**：Embedding → N × (LayerNorm → Attention → LayerNorm → MLP) → LM Head
3. **实现简单的 KV Cache**：为每一层维护 key/value 缓存
4. **实现采样**：greedy / temperature / top-k / top-p
5. **实现自回归循环**：prefill → decode loop

### 第三步：引入批处理（Batching）

- **Continuous Batching**：不同请求可以在不同时刻加入/退出 batch
- 需要设计 `Req`（请求）和 `Batch`（批次）数据结构
- 需要 **Page Table** 管理不同请求的 KV cache 位置

### 第四步：优化性能

1. **PagedAttention**：使用分页管理 KV cache，避免内存碎片
2. **FlashAttention**：使用高性能 attention kernel
3. **CUDA Graph**：捕获 decode 阶段的计算图，减少 launch 开销
4. **Chunked Prefill**：分块处理长 prompt
5. **Overlap Scheduling**：CPU 调度与 GPU 计算重叠

### 第五步：引入高级缓存策略

- **Radix Cache**：基数树管理 KV cache，复用共享前缀

### 第六步：支持分布式推理

- **Tensor Parallelism**：将模型参数按 head 维度切分到多个 GPU
- 使用 NCCL 进行 all-reduce / all-gather 通信

### 第七步：构建服务化能力

- 实现 OpenAI 兼容 API
- 多进程架构：API Server + Tokenizer + Scheduler
- 流式响应（SSE）

---

## 5. 逐模块代码详解

### 5.1 core.py — 核心数据结构

`core.py` 定义了整个系统最基础的数据结构，是理解系统的起点。

#### SamplingParams — 采样参数

```python
@dataclass
class SamplingParams:
    temperature: float = 0.0      # 温度参数，0 表示贪心
    top_k: int = -1               # top-k 采样，-1 表示不限制
    top_p: float = 1.0            # top-p (nucleus) 采样
    ignore_eos: bool = False      # 是否忽略 EOS token
    max_tokens: int = 1024        # 最大生成 token 数
```

- `is_greedy` 属性：当 temperature ≤ 0 或 top_k == 1 且 top_p == 1.0 时为贪心模式

#### Req — 单个请求

```python
@dataclass(eq=False)
class Req:
    input_ids: torch.Tensor   # CPU tensor，存储所有 token ids（输入 + 已生成）
    table_idx: int             # 在 page table 中的行索引
    cached_len: int            # 已缓存到 KV cache 中的长度
    output_len: int            # 预期最大输出长度
    uid: int                   # 唯一标识
    sampling_params: SamplingParams
    cache_handle: BaseCacheHandle  # 缓存管理句柄
```

关键属性和方法：
- `device_len`：当前实际长度（输入 + 已生成），初始化时等于 `len(input_ids)`
- `max_device_len`：最大可能长度 = `device_len_初始 + output_len`
- `remain_len`：剩余可生成长度 = `max_device_len - device_len`
- `extend_len`：需要新计算的长度 = `device_len - cached_len`（prefill 时为 prompt 长度减去缓存命中部分，decode 时为 1）
- `complete_one()`：完成一步解码，`cached_len = device_len; device_len += 1`
- `append_host(next_token)`：将新生成的 token 追加到 CPU 端的 `input_ids`

#### Batch — 一批请求

```python
@dataclass
class Batch:
    reqs: List[Req]                          # 本批次的请求列表
    phase: Literal["prefill", "decode"]      # 阶段标记
    input_ids: torch.Tensor                  # GPU tensor，由 scheduler 设置
    out_loc: torch.Tensor                    # KV cache 写入位置
    padded_reqs: List[Req]                   # 可能包含 dummy req 用于 CUDA Graph 对齐
    attn_metadata: BaseAttnMetadata          # 注意力元数据，由 attention backend 设置
```

#### Context — 全局上下文

```python
@dataclass
class Context:
    page_size: int                          # 页大小（当前固定为 1）
    attn_backend: BaseAttnBackend           # 注意力后端
    _batch: Batch | None                    # 当前正在处理的 batch
```

- `forward_batch(batch)` 是一个 context manager，确保同一时刻只有一个 batch 在处理
- 通过 `set_global_ctx()` / `get_global_ctx()` 全局访问，避免在模型深层传递参数

---

### 5.2 env.py — 环境变量管理

实现了一个环境变量管理系统，使用单例模式。

```python
class EnvClassSingleton:
    SHELL_MAX_TOKENS = EnvInt(2048)
    DISABLE_OVERLAP_SCHEDULING = EnvBool(False)
    FLASHINFER_USE_TENSOR_CORES = EnvOption()
    PYNCCL_MAX_BUFFER_SIZE = EnvMem(1024**3)
    ...
```

- `EnvVar` 是一个泛型类，支持 int、float、bool、内存大小等类型
- 所有环境变量以 `MINISGL_` 为前缀
- `__init__` 中自动扫描所有类属性并从环境变量初始化
- 单例模式确保全局只有一个实例 `ENV`

---

### 5.3 distributed/ — 分布式通信

#### info.py — TP 信息

```python
@dataclass(frozen=True)
class DistributedInfo:
    rank: int   # 当前 GPU 的编号
    size: int   # 总 GPU 数
```

通过 `set_tp_info()` / `get_tp_info()` 全局管理，类似于 `Context` 的设计。

#### impl.py — 通信实现

定义了抽象接口 `DistributedImpl`，有两个实现：

1. **TorchDistributedImpl**：使用 `torch.distributed` 的 NCCL 后端
2. **PyNCCLDistributedImpl**：使用自定义的 PyNCCL 封装

`DistributedCommunicator` 使用**插件模式**——`plugins` 列表中最后一个插件是当前使用的实现。当启用 PyNCCL 时，会将其 push 到列表末尾。

PyNCCL 的优势：
- 使用预分配的通信 buffer，避免每次 all-reduce 都分配临时显存
- 更好地与 CUDA Graph 配合

---

### 5.4 layers/ — 模型基础算子层

#### base.py — 自定义 OP 系统

Mini-SGLang **没有使用 `torch.nn.Module`**，而是设计了自己的 `BaseOP` 体系：

```python
class BaseOP:
    def forward(self, *args, **kwargs) -> Any: ...
    def state_dict(self, *, prefix="", result=None) -> Dict[str, Tensor]: ...
    def load_state_dict(self, state_dict, *, prefix="", _internal=False) -> None: ...
```

- `state_dict()` 自动遍历 `__dict__`，收集所有 `torch.Tensor` 和嵌套的 `BaseOP`
- `load_state_dict()` 反向操作，从字典中恢复权重
- `StateLessOP`：无参数的算子（如 Attention、RoPE），不参与权重管理
- `OPList`：类似 `nn.ModuleList`，管理一组 OP

**设计动机**：避免 `torch.nn.Module` 的额外开销（hook、buffer 管理等），在推理场景下更轻量。

#### linear.py — 张量并行线性层

所有线性层继承自 `_LinearTPImpl`，核心是 `F.linear(x, weight, bias)`。

- **LinearColParallelMerged**：列并行，输出维度按 TP 切分。用于 gate_proj + up_proj 合并
- **LinearQKVMerged**：Q/K/V 合并的列并行线性层，按 KV head 数切分
- **LinearOProj**：行并行 + all-reduce，用于 attention 的输出投影
- **LinearRowParallel**：行并行 + all-reduce，用于 MLP 的 down_proj

**张量并行原理**：
- 列并行：每个 GPU 持有权重矩阵的一部分列，输入不切分，输出需要拼接
- 行并行：每个 GPU 持有权重矩阵的一部分行，输入需要切分，输出需要 all-reduce 求和

#### attention.py — 注意力层

```python
class AttentionLayer(StateLessOP):
    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        # 1. 分割 Q, K, V
        q, k, v = qkv.split([qo_dim, kv_dim, kv_dim], dim=-1)
        # 2. 可选的 QK Norm（Qwen3 使用）
        # 3. RoPE 位置编码
        q, k = self.rotary.forward(positions, q, k)
        # 4. 调用 attention backend
        o = ctx.attn_backend.forward(q, k, v, layer_id, batch)
        return o.view(-1, qo_attn_dim)
```

注意：`AttentionLayer` 是无状态的（`StateLessOP`），因为权重在 QKV 线性层中。

#### embedding.py — 词嵌入层

- **VocabParallelEmbedding**：词表按 TP 切分，每个 GPU 只存储一部分词嵌入
  - 使用自定义 kernel `indexing` 实现高效查表
  - TP > 1 时需要 all-reduce
- **ParallelLMHead**：语言模型头，支持 `tie_word_embeddings`（与输入嵌入共享权重）
  - Prefill 时只取最后一个 token 的 logits（通过 `get_last_indices`）
  - TP > 1 时需要 all-gather 拼接完整词表的 logits

#### norm.py — 归一化层

- **RMSNorm**：使用 FlashInfer 的 `rmsnorm` 实现
- **RMSNormFused**：融合了 residual add 的 RMSNorm，使用 `fused_add_rmsnorm`
  - 这是一个重要的优化：将 `residual = residual + x` 和 `x = rmsnorm(x)` 融合为一个 kernel

#### rotary.py — 旋转位置编码 (RoPE)

```python
class RotaryEmbedding(StateLessOP):
    def __init__(self, head_size, rotary_dim, max_position_embeddings, base, post_process=None):
        # 预计算 cos/sin 缓存
        inv_freq = 1.0 / (base ** (arange(0, rotary_dim, 2) / rotary_dim))
        freqs = einsum("i,j -> ij", t, inv_freq)
        self._cos_sin_cache = cat((freqs.cos(), freqs.sin()), dim=-1)
```

- 使用 FlashInfer 的 `apply_rope_with_cos_sin_cache_inplace` 进行高效的 inplace RoPE
- 支持 Llama3 的 rope_scaling
- 使用 `@lru_cache` 确保相同配置的 RoPE 只创建一次

#### activation.py — 激活函数

```python
def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    from flashinfer import silu_and_mul
    return silu_and_mul(x)
```

将 SiLU 激活和门控乘法融合为一个 kernel（`gate * silu(up)`）。

---

### 5.5 models/ — 模型定义与权重加载

#### config.py — 模型配置

```python
@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    num_qo_heads: int        # Query/Output head 数
    num_kv_heads: int        # KV head 数（GQA 时 < num_qo_heads）
    head_dim: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int   # MLP 中间层大小
    rms_norm_eps: float
    rotary_config: RotaryConfig
    hidden_act: str          # 激活函数类型
    tie_word_embeddings: bool
```

`from_hf()` 方法从 HuggingFace 的 config 自动转换。

#### base.py — 模型基类

```python
class BaseLLMModel(ABC, BaseOP):
    @abstractmethod
    def forward(self) -> torch.Tensor: ...
```

注意 `forward()` **没有参数**——输入通过全局 `Context` 获取。这是一个重要的设计决策，使得 CUDA Graph 捕获更简单。

#### qwen3.py / llama.py — 模型实现

以 Qwen3 为例：

```python
class Qwen3DecoderLayer(BaseOP):
    def forward(self, x, residual=None):
        x, residual = self.input_layernorm.forward(x, residual)     # Fused RMSNorm
        x = self.self_attn.forward(x)                                # QKV → Attn → O_proj
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)                                      # Gate+Up → SiLU*Mul → Down
        return x, residual

class Qwen3ForCausalLM(BaseLLMModel):
    def forward(self):
        output = self.model.forward(get_global_ctx().batch.input_ids)
        logits = self.lm_head.forward(output)
        return logits
```

Llama 和 Qwen3 的区别仅在于 Qwen3 使用了 **QK Norm**（`has_qk_norm=True`）。

#### utils.py — 共享模型组件

- **GatedMLP**：Gate-Up 合并线性层 → SiLU_and_Mul → Down 线性层
- **RopeAttn**：QKV 合并线性层 → AttentionLayer → O 线性层

#### weight.py — 权重加载

1. **加载**：从 HuggingFace 下载或本地加载 safetensors 文件
2. **分片**：`_shard_state_dict()` 按 TP 切分权重
   - Q/K/V/Gate/Up proj：按 dim=0 切分（列并行）
   - O/Down proj：按 dim=1 切分（行并行）
   - Embedding/LM Head：按词表维度切分
3. **合并**：`_merge_state_dict()` 将 Q/K/V 合并为 QKV，Gate/Up 合并为 Gate_Up

---

### 5.6 attention/ — 注意力后端

#### base.py — 注意力接口

```python
class BaseAttnBackend(ABC):
    def forward(self, q, k, v, layer_id, batch) -> Tensor: ...
    def prepare_metadata(self, batch) -> None: ...
    def init_capture_graph(self, max_seq_len, bs_list) -> None: ...
    def prepare_for_capture(self, batch) -> None: ...
    def prepare_for_replay(self, batch) -> None: ...
```

- **HybridBackend**：组合两个后端，prefill 用一个，decode 用另一个（如 Hopper 上 prefill 用 FA3，decode 用 FlashInfer）

#### fi.py — FlashInfer 后端

FlashInfer 后端的核心流程：

1. **prepare_metadata**：构建 FlashInfer 需要的元数据
   - `cu_seqlens_q/k`：累积序列长度（前缀和）
   - `indices`：page table 中的页索引
   - `positions`：位置编码所需的位置信息
2. **forward**：
   - 先 `store_kv` 将新计算的 K/V 写入缓存
   - 调用 FlashInfer 的 wrapper.run() 执行注意力计算
3. **CUDA Graph 支持**：
   - `init_capture_graph`：创建 capture 数据缓冲区
   - `prepare_for_capture`：为每个 batch size 创建 `CUDAGraphBatchDecodeWithPagedKVCacheWrapper`
   - `prepare_for_replay`：将实际数据复制到 capture 缓冲区

#### fa.py — FlashAttention 后端

类似 FlashInfer，但使用 `sgl_kernel.flash_attn.flash_attn_with_kvcache` 实现。

#### utils.py — 共享工具

- `BaseCaptureData`：CUDA Graph 捕获时使用的预分配缓冲区
- `make_positions()`：为一批请求生成位置编码的位置数组

---

### 5.7 kvcache/ — KV 缓存管理

#### base.py — 接口定义

```python
class BaseKVCache(ABC):
    def k_cache(self, index: int) -> Tensor: ...   # 获取第 index 层的 K 缓存
    def v_cache(self, index: int) -> Tensor: ...   # 获取第 index 层的 V 缓存
    def store_kv(self, k, v, out_loc, layer_id): ...  # 写入 KV

class BaseCacheManager(ABC):
    def match_prefix(self, input_ids) -> (handle, indices): ...  # 前缀匹配
    def lock_handle(self, handle, unlock=False): ...             # 锁定/解锁
    def insert_prefix(self, input_ids, indices) -> int: ...      # 插入前缀
    def evict(self, size) -> Tensor: ...                         # 驱逐
```

#### mha_pool.py — MHA KV 缓存池

```python
class MHAKVCache(BaseKVCache):
    # 内存布局: (2, num_layers, num_pages, 1, local_kv_heads, head_dim)
    # 2 = K + V
```

- 支持两种布局：`LayerFirst`（默认）和 `PageFirst`
- `store_kv` 使用自定义 CUDA kernel 实现高效写入

#### naive_manager.py — 简单缓存管理器

不做任何缓存复用，每次请求都从头计算。`match_prefix` 总是返回空匹配。

#### radix_manager.py — 基数树缓存管理器

核心数据结构是 **Radix Tree（基数树/压缩前缀树）**：

```python
class RadixTreeNode:
    children: Dict[int, RadixTreeNode]   # 子节点
    ref_count: int                        # 引用计数
    timestamp: int                        # 最后访问时间
    _key: torch.Tensor                    # token ids
    _value: torch.Tensor                  # 对应的 page indices
```

关键操作：
- **match_prefix**：沿树走，找到最长匹配前缀，返回对应的 page indices
- **insert_prefix**：请求完成后，将其 token 序列插入树中
- **evict**：使用 LRU 策略，从叶节点开始驱逐 `ref_count == 0` 的节点
- **_split_at**：当部分匹配时，分裂节点

引用计数机制：
- `lock_handle`：沿路径递增 ref_count，将节点从 evictable 移到 protected
- `unlock`：沿路径递减 ref_count，ref_count 降为 0 时变为 evictable

---

### 5.8 kernel/ — 自定义 CUDA Kernel

使用 `tvm-ffi` 实现 Python ↔ C++/CUDA 的绑定。

#### store.py — KV Cache 写入 kernel

将新计算的 K/V 写入 KV cache 的指定位置（由 `out_loc` 索引）。

#### index.py — 嵌入查表 kernel

高效的 embedding lookup，支持 vocab_range 切分（TP 场景）。

#### radix.py — 快速比较 kernel

`fast_compare_key`：比较两个 1D int tensor，返回第一个不同位置的索引。用于 Radix Tree 的前缀匹配。

#### pynccl.py — PyNCCL 通信

封装 NCCL 通信库，支持 all-reduce 和 all-gather，使用预分配 buffer。

#### utils.py — Kernel 构建工具

- `load_aot`：AOT（Ahead-of-Time）编译
- `load_jit`：JIT（Just-in-Time）编译，支持 C++ 模板参数

---

### 5.9 engine/ — 推理引擎核心

#### config.py — 引擎配置

```python
@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    tp_info: DistributedInfo
    dtype: torch.dtype
    max_running_req: int = 256
    attention_backend: str = "auto"
    cuda_graph_max_bs: int | None = None
    memory_ratio: float = 0.9      # KV cache 占用显存比例
    ...
```

#### engine.py — Engine 类

Engine 是**单 GPU 上的推理执行器**，负责：

1. **初始化**：
   - 设置 CUDA 设备和 Stream
   - 初始化分布式通信
   - 加载模型权重（先在 meta device 创建，再加载实际权重）
   - 计算可用 KV cache 页数
   - 创建 KV cache、Page Table、Attention Backend
   - 设置全局 Context
   - 捕获 CUDA Graph

2. **forward_batch**：
   ```python
   def forward_batch(self, batch, args):
       with self.ctx.forward_batch(batch):
           if self.graph_runner.can_use_cuda_graph(batch):
               logits = self.graph_runner.replay(batch)
           else:
               logits = self.model.forward()
       for req in batch.reqs:
           req.complete_one()
       next_tokens = self.sampler.sample(logits[:batch.size], args)
       # 异步复制到 CPU
       next_tokens_cpu = next_tokens.to("cpu", non_blocking=True)
       copy_done_event = torch.cuda.Event()
       copy_done_event.record()
       return ForwardOutput(next_tokens, next_tokens_cpu, copy_done_event)
   ```

#### graph.py — CUDA Graph 管理

```python
class GraphRunner:
    def _capture_graphs(self, max_seq_len, vocab_size, model):
        # 为每个 batch size 捕获一个 CUDA Graph
        for bs in sorted(bs_list, reverse=True):
            graph = torch.cuda.CUDAGraph()
            batch = Batch(reqs=[dummy_req] * bs, phase="decode")
            with torch.cuda.graph(graph):
                self.logits[:bs] = model.forward()
            graph_map[bs] = graph
```

- 只对 **decode 阶段**捕获 CUDA Graph（prefill 的 token 数不固定）
- 支持的 batch size 列表：`[1, 2, 4, 8, 16, ..., max_bs]`
- `pad_batch`：将实际 batch size 向上对齐到最近的支持大小
- `replay`：重放已捕获的 graph

#### sample.py — 采样器

```python
class Sampler:
    def prepare(self, batch) -> BatchSamplingArgs:
        # 收集所有请求的采样参数
        # 如果全部是 greedy，返回 temperatures=None
    
    def sample(self, logits, args):
        if args.temperatures is None:  # greedy
            return torch.argmax(logits, dim=-1)
        # 使用 FlashInfer 的采样实现
        probs = sampling.softmax(logits, temperatures)
        return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p)
```

---

### 5.10 scheduler/ — 调度器

调度器是系统的"大脑"，负责管理请求的生命周期。

#### config.py — 调度器配置

```python
@dataclass(frozen=True)
class SchedulerConfig(EngineConfig):
    max_extend_tokens: int = 8192   # prefill 预算
    cache_type: str = "radix"       # 缓存策略
    offline_mode: bool = False      # 离线模式
```

#### utils.py — PendingReq

```python
@dataclass
class PendingReq:
    uid: int
    input_ids: torch.Tensor
    sampling_params: SamplingParams
    chunked_req: ChunkedReq | None = None  # 如果被分块，指向当前块
```

#### table.py — TableManager

管理 Page Table 和 Token Pool 的槽位分配：

```python
class TableManager:
    def __init__(self, max_running_reqs, page_table):
        self._free_slots = list(range(max_running_reqs))
        self.page_table = page_table
        self.token_pool = torch.zeros_like(page_table, dtype=torch.int32)
```

- `token_pool`：存储每个请求的 token ids（GPU 端），形状与 page_table 相同
- `allocate()` / `free(slot)`：简单的栈式分配

#### cache.py — CacheManager

封装 `BaseCacheManager`，增加了 free_slots 管理：

```python
class CacheManager:
    def allocate(self, needed_len):
        if needed_len <= len(self._free_slots):
            # 从空闲列表分配
        else:
            # 空间不足，驱逐一些缓存
            evicted = self.manager.evict(needed_len - free_len)
            merged = cat([self._free_slots, evicted])
```

#### prefill.py — Prefill 调度

**PrefillAdder** — 负责逐个尝试添加请求到 prefill batch：

```python
class PrefillAdder:
    def try_add_one(self, pending_req):
        # 1. 检查 token 预算
        # 2. 匹配前缀缓存
        # 3. 估算所需空间（extend_len + output_len）
        # 4. 检查是否有足够的 cache 空间
        # 5. 分配 table 槽位
        # 6. 如果 prompt 太长，创建 ChunkedReq（分块处理）
```

**ChunkedReq** — 分块 prefill 的关键：
- 继承自 `Req`，但 `can_decode()` 返回 False
- 当一个 prompt 被分成多块时，前面的块是 `ChunkedReq`，只做 prefill 不做 decode
- 最后一块是普通 `Req`，可以进入 decode 阶段

**PrefillManager**：
```python
class PrefillManager:
    def schedule_next_batch(self, prefill_budget):
        adder = PrefillAdder(token_budget=prefill_budget, ...)
        for pending_req in self.pending_list:
            if req := adder.try_add_one(pending_req):
                reqs.append(req)
            else:
                break
        return Batch(reqs=reqs, phase="prefill")
```

#### decode.py — Decode 调度

```python
class DecodeManager:
    running_reqs: Set[Req]  # 正在运行的 decode 请求
    
    def schedule_next_batch(self):
        return Batch(reqs=list(self.running_reqs), phase="decode")
    
    def filter_reqs(self, reqs):
        # 更新运行集合：添加新请求，移除已完成的
        self.running_reqs = {req for req in self.running_reqs.union(reqs) if req.can_decode()}
```

#### io.py — I/O 通信

`SchedulerIOMixin` 处理所有的消息收发：

- **单 GPU 模式**：直接从 ZMQ 收发
- **多 GPU Rank0**：收消息后广播给其他 Rank
- **多 GPU Rank1+**：从 Rank0 接收广播的消息
- **离线模式**：由 `LLM` 类覆盖 `offline_receive_msg` / `offline_send_result`

#### scheduler.py — 主调度器

核心调度循环：

```python
def overlap_loop(self, last_data):
    # 1. 接收新消息（非阻塞，除非空闲）
    for msg in self.receive_msg(blocking=...):
        self._process_one_msg(msg)
    
    # 2. 调度下一个 batch
    forward_input = self._schedule_next_batch()
    
    # 3. 在 engine stream 上执行前向计算
    if forward_input:
        with engine_stream:
            ongoing_data = (forward_input, self._forward(forward_input))
    
    # 4. 在 scheduler stream 上处理上一个 batch 的结果
    self._process_last_data(last_data, ongoing_data)
    
    return ongoing_data
```

**Overlap Scheduling 的精髓**：
- 当 GPU 在执行当前 batch 的计算时（engine stream）
- CPU 在处理上一个 batch 的结果（scheduler stream）
- 两个 stream 并行工作，GPU 几乎不会等待 CPU

**_prepare_batch** 的关键步骤：
1. 分配 KV cache 空间（`cache_manager.allocate`）
2. 计算 2D 索引（将 page table 的 2D 坐标转换为 1D 索引）
3. 将 out_loc 写入 page table
4. 准备 attention 元数据
5. 准备采样参数

---

### 5.11 message/ — 消息序列化

所有进程间通信的消息类型：

**Backend 消息**（发往 Scheduler）：
- `UserMsg`：用户请求（uid, input_ids, sampling_params）
- `ExitMsg`：退出信号
- `BatchBackendMsg`：批量消息

**Tokenizer 消息**（发往 Tokenizer）：
- `DetokenizeMsg`：解码消息（uid, next_token, finished）
- `TokenizeMsg`：编码消息（uid, text, sampling_params）

**Frontend 消息**（发往 API Server）：
- `UserReply`：用户回复（uid, incremental_output, finished）

**序列化**：使用自定义的 `serialize_type` / `deserialize_type`，通过 `__type__` 字段标记类型，支持嵌套的 dataclass、tensor（转 numpy bytes）等。底层使用 msgpack。

---

### 5.12 tokenizer/ — 分词与反分词

#### tokenize.py — TokenizeManager

使用 HuggingFace tokenizer 将文本转为 token ids。支持 `apply_chat_template`。

#### detokenize.py — DetokenizeManager

增量解码，维护每个请求的 `DecodeStatus`：

```python
@dataclass
class DecodeStatus:
    decoded_ids: List[int]   # 所有已生成的 token ids
    decoded_str: str         # 已解码的完整字符串
    read_offset: int         # 已读取的 id 位置
    surr_offset: int         # surrogate 偏移
    sent_offset: int         # 已发送的字符串位置
```

核心技巧：使用 **surrogate 机制** 处理增量解码中 Unicode 字符跨 token 的问题。

#### server.py — tokenize_worker

独立进程，循环处理 tokenize 和 detokenize 消息。

---

### 5.13 server/ — API 服务器与启动器

#### args.py — 命令行参数

使用 `argparse` 定义所有命令行参数，包括模型路径、TP 数、端口、attention 后端等。

#### launch.py — 进程启动

```python
def launch_server():
    # 1. 解析命令行参数
    # 2. 启动 Scheduler 进程（每个 GPU 一个）
    # 3. 启动 Tokenizer 进程
    # 4. 启动 API Server（主进程）
    # 5. 或启动交互式 Shell
```

使用 `multiprocessing` 启动各子进程，通过 `mp.Queue` 进行启动同步。

#### api_server.py — FastAPI 服务

提供 OpenAI 兼容的 API 端点：
- `GET /v1/models`：列出模型
- `POST /v1/chat/completions`：聊天补全（支持流式）
- `POST /v1/completions`：文本补全

使用 SSE（Server-Sent Events）实现流式响应。

---

### 5.14 llm/ — 离线推理接口

`LLM` 类继承自 `Scheduler`，提供简洁的 Python API：

```python
class LLM(Scheduler):
    def generate(self, prompts, sampling_params):
        # 1. 设置 pending_requests
        # 2. 调用 self.run_forever()（继承自 Scheduler）
        # 3. 当所有请求完成时抛出 RequestAllFinished 异常退出循环
        # 4. 收集结果并返回
```

关键覆盖：
- `offline_receive_msg`：从 `pending_requests` 列表中取请求，模拟 ZMQ 接收
- `offline_send_result`：收集生成的 token，不通过 ZMQ 发送

---

### 5.15 utils/ — 工具函数集

- **logger.py**：彩色日志，支持 `info_rank0` 等只在 Rank0 打印的方法
- **mp.py**：ZMQ 队列封装（Push/Pull/Pub/Sub，同步/异步）
- **registry.py**：通用注册表
- **arch.py**：GPU 架构检测（sm90 = Hopper, sm100 = Blackwell）
- **hf.py**：HuggingFace 配置加载
- **misc.py**：数学工具（divide_even, divide_up 等）
- **torch_utils.py**：NVTX 标注、dtype 上下文管理器

---

### 5.16 benchmark/ — 基准测试工具

- **client.py**：异步基准测试客户端
  - `benchmark_one`：单个请求的基准测试
  - `benchmark_trace`：按时间戳回放请求
  - `process_benchmark_results`：计算 TTFT、TPOT、E2E 等指标
  - 支持 Qwen trace 和 Mooncake trace 格式
- **perf.py**：CUDA kernel 性能测试工具

---

## 6. LLM 推理引擎的基本运行思路

> 本节以 `benchmark/offline/bench.py` 的运行过程为脉络，深入剖析 LLM 推理引擎的基本运行思路，包括并行策略、存储优化和计算优化。

### 6.1 bench.py 的运行流程概览

```python
# benchmark/offline/bench.py
llm = LLM("/data/Qwen3-8B", max_seq_len_override=4096, max_extend_tokens=16384, cuda_graph_max_bs=32)
prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, 1024))] for _ in range(256)]
sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, 1024)) for _ in range(256)]
llm.generate(["Benchmark: "], SamplingParams(temperature=0.1))  # warm up
llm.generate(prompt_token_ids, sampling_params)
```

这段代码的执行可以分为以下几个阶段：

### 6.2 阶段一：引擎初始化

#### 6.2.1 LLM 对象创建

`LLM` 继承自 `Scheduler`，`Scheduler` 内部创建 `Engine`。初始化链路为：

```
LLM.__init__
  → SchedulerConfig(model_path, tp_info=DistributedInfo(0,1), ...)
  → Scheduler.__init__(config)
    → Engine.__init__(config)
      → 设置 CUDA 设备和 Stream
      → 初始化分布式通信（单 GPU 用 gloo）
      → 在 meta device 上创建模型骨架
      → 加载 HuggingFace 权重 → 合并 QKV/GateUp → 加载到 GPU
      → 计算可用 KV cache 页数
      → 分配 KV cache 显存
      → 创建 Page Table
      → 创建 Attention Backend（自动选择 FA + FI 混合）
      → 设置全局 Context
      → 捕获 CUDA Graph
    → 创建 TableManager, CacheManager, DecodeManager, PrefillManager
```

#### 6.2.2 显存规划

这是推理引擎的关键决策之一：

```
总显存 = 模型权重 + KV Cache + CUDA Graph + 临时缓冲区
```

Engine 的做法：
1. 记录加载模型前的空闲显存 `init_free_memory`
2. 加载模型后再次查询空闲显存，计算模型占用
3. 按 `memory_ratio`（默认 0.9）分配剩余显存给 KV cache
4. 每页 KV cache 大小 = `2 × head_dim × num_kv_heads_local × page_size × dtype_size × num_layers`

#### 6.2.3 CUDA Graph 捕获

对 decode 阶段的每个 batch size（如 1, 2, 4, 8, 16, 24, 32）：
1. 创建 dummy batch
2. 执行一次 warmup forward
3. 在 `torch.cuda.graph()` 上下文中捕获计算图
4. 共享 graph pool 以减少显存占用

### 6.3 阶段二：Prefill（预填充）

当调用 `llm.generate()` 时：

1. **请求入队**：256 个请求被放入 `pending_requests`
2. **调度循环开始**：`run_forever()` 进入主循环
3. **接收消息**：`offline_receive_msg()` 从 `pending_requests` 取出一批请求（受 `prefill_budget` 限制）
4. **Prefill 调度**：`PrefillManager.schedule_next_batch()` 尝试将请求打包成 batch

#### 6.3.1 Prefill 的核心计算

对于每个 prefill batch：

```
Input: prompt token ids (长度各异，如 [100, 523, 1024, ...])
                    ↓
Embedding Lookup (VocabParallelEmbedding)
                    ↓
For each layer (0 to num_layers-1):
    RMSNorm + Residual Add (fused)
    QKV Linear (合并的列并行)
    [QK Norm] (Qwen3)
    RoPE (旋转位置编码)
    Attention (FlashAttention3 for prefill)
      → 存储 K, V 到 KV Cache
      → 计算 attention output
    O Linear (行并行 + all-reduce)
    RMSNorm + Residual Add (fused)
    Gate+Up Linear (列并行)
    SiLU * Mul (fused activation)
    Down Linear (行并行 + all-reduce)
                    ↓
Final RMSNorm
                    ↓
LM Head → logits (只取每个序列最后一个 token)
                    ↓
Sampling → next_token
```

#### 6.3.2 Chunked Prefill

如果一个 prompt 很长（如 4096 tokens），而 `max_extend_tokens=16384`，它可能需要分多次处理：

```
Prompt (4096 tokens)
  → Chunk 1: tokens[0:8192]    → ChunkedReq (不做 decode)
  → Chunk 2: tokens[8192:4096] → Req (做 decode)
```

分块的好处：
- 避免单个请求独占 GPU，其他请求饥饿
- 降低峰值显存占用
- 允许 decode 请求与 prefill 交替执行

### 6.4 阶段三：Decode（自回归解码）

Prefill 完成后，请求进入 decode 阶段：

1. **DecodeManager** 收集所有可继续解码的请求
2. 组成 decode batch
3. 每个请求只需处理 **1 个新 token**

#### 6.4.1 Decode 的核心特点

- **计算量小**：每个请求只有 1 个 token 的计算
- **访存密集**：需要读取整个 KV cache 来计算 attention
- **batch 效率高**：多个请求可以共享同一次 kernel launch

#### 6.4.2 CUDA Graph 加速

Decode 阶段的计算图是固定的（每个请求处理 1 个 token），非常适合 CUDA Graph：

```python
if self.graph_runner.can_use_cuda_graph(batch):
    logits = self.graph_runner.replay(batch)
else:
    logits = self.model.forward()
```

CUDA Graph 的优势：
- 消除了每个 kernel 的 CPU launch 开销（通常 5-10 μs/kernel）
- 对于 decode 阶段这种 kernel 数量多但每个 kernel 计算量小的场景，效果显著
- 一个 Transformer 层可能有 10+ 个 kernel，32 层就是 300+ 个 kernel launch

### 6.5 并行策略

#### 6.5.1 Tensor Parallelism（张量并行）

Mini-SGLang 实现了经典的 Megatron-LM 风格张量并行：

```
GPU 0                          GPU 1
┌──────────────────┐          ┌──────────────────┐
│ QKV Linear (半)   │          │ QKV Linear (半)   │
│ Attention (半head)│          │ Attention (半head)│
│ O Linear (半)     │──all-reduce──│ O Linear (半)  │
│ Gate+Up (半)      │          │ Gate+Up (半)      │
│ Down (半)         │──all-reduce──│ Down (半)      │
└──────────────────┘          └──────────────────┘
```

每个 Transformer 层有 **2 次 all-reduce**：
1. Attention 的 O projection 之后
2. MLP 的 Down projection 之后

#### 6.5.2 Continuous Batching（连续批处理）

不同于传统的静态 batching，Mini-SGLang 使用 continuous batching：
- 请求可以在任意时刻加入 batch
- 完成的请求立即退出，释放资源
- 不需要等待最长的请求完成

#### 6.5.3 Overlap Scheduling（重叠调度）

这是 Mini-SGLang 的核心优化之一：

```
时间线:
Scheduler Stream: ──[调度 batch N+1]──[处理 batch N 结果]──[调度 batch N+2]──
Engine Stream:    ──────────[执行 batch N]──────────[执行 batch N+1]──────────
```

实现方式：
- 使用两个 CUDA Stream：`self.stream`（scheduler）和 `self.engine.stream`（engine）
- 当 engine stream 在执行 batch N 的 GPU 计算时
- scheduler stream 同时在处理 batch N-1 的结果（CPU 操作：检查完成、释放资源、发送回复）
- 通过 `stream.wait_stream()` 确保数据依赖正确

### 6.6 存储优化

#### 6.6.1 Paged KV Cache

借鉴操作系统的虚拟内存管理思想：

```
Page Table (每个请求一行):
请求 0: [page_3, page_7, page_12, page_1, ...]
请求 1: [page_5, page_9, page_0, ...]
请求 2: [page_8, page_2, page_11, page_6, page_4, ...]

KV Cache Pool:
[page_0][page_1][page_2][page_3]...[page_N]
```

优势：
- **消除碎片**：不需要为每个请求预分配连续的 KV cache 空间
- **灵活分配**：请求可以使用任意空闲页
- **高效驱逐**：可以按页粒度释放

#### 6.6.2 Radix Cache（基数树缓存）

当多个请求共享相同前缀时（如 system prompt），Radix Cache 可以复用已计算的 KV：

```
请求 A: "You are a helpful assistant. What is 1+1?"
请求 B: "You are a helpful assistant. What is 2+2?"
                                    ↑
                    共享前缀的 KV cache 只需计算一次
```

Radix Tree 结构：
```
Root
  └── "You are a helpful assistant. " → [page_3, page_7, page_12]
        ├── "What is 1+1?" → [page_1, page_5]
        └── "What is 2+2?" → [page_9, page_0]
```

LRU 驱逐策略：当 KV cache 空间不足时，从最久未使用的叶节点开始驱逐。

#### 6.6.3 显存高效的权重加载

```python
# 先在 meta device 创建模型骨架（不分配实际显存）
with torch.device("meta"), torch_dtype(config.dtype):
    self.model = create_model(config.model_path, config.model_config)
# 再一次性加载权重
self.model.load_state_dict(self._load_weight_state_dict(config))
```

这避免了先在 CPU 创建再复制到 GPU 的双倍显存开销。

#### 6.6.4 Pin Memory 异步传输

```python
# 在 CPU 端使用 pinned memory
indices_host = torch.empty(needed_size, dtype=torch.int32, pin_memory=True)
# 异步传输到 GPU
return indices_host.to(self.device, non_blocking=True)
```

Pinned memory 允许 GPU 通过 DMA 直接访问，避免了额外的 CPU 内存拷贝。

### 6.7 计算优化

#### 6.7.1 FlashAttention

传统 attention 的显存复杂度为 O(N²)，FlashAttention 通过分块计算将其降低到 O(N)：

```
标准 Attention:
  S = Q @ K^T        → O(N²) 显存
  P = softmax(S)     → O(N²) 显存
  O = P @ V

FlashAttention:
  分块计算，在 SRAM 中完成 softmax
  → O(N) 显存，且利用 GPU SRAM 的高带宽
```

Mini-SGLang 在 Hopper GPU 上默认使用：
- **Prefill**：FlashAttention3（利用 Hopper 的 TMA 和 warp specialization）
- **Decode**：FlashInfer（针对 decode 的 paged attention 优化）

#### 6.7.2 Fused Kernels

多个操作融合为一个 kernel，减少显存读写：

1. **Fused RMSNorm + Residual Add**：
   ```
   原始: residual = residual + x; x = rmsnorm(x)  → 2 次读写
   融合: fused_add_rmsnorm(x, residual)            → 1 次读写
   ```

2. **SiLU and Mul**：
   ```
   原始: gate = silu(gate); x = gate * up  → 2 次读写
   融合: silu_and_mul(gate_up)              → 1 次读写
   ```

3. **RoPE Inplace**：
   ```
   apply_rope_with_cos_sin_cache_inplace  → 原地修改，无额外分配
   ```

#### 6.7.3 QKV 合并与 Gate-Up 合并

```python
# 原始：3 次矩阵乘法
q = x @ W_q
k = x @ W_k
v = x @ W_v

# 合并：1 次矩阵乘法
qkv = x @ W_qkv  # W_qkv = cat([W_q, W_k, W_v])
q, k, v = qkv.split(...)
```

同理，Gate 和 Up projection 也合并为一次矩阵乘法。这减少了 kernel launch 次数，也提高了 GPU 利用率。

#### 6.7.4 自定义 CUDA Kernel

- **store_cache**：高效的 scatter 写入，将新计算的 KV 写入 cache 的指定位置
- **indexing**：高效的 gather 读取，支持分片词表的 embedding lookup
- **fast_compare_key**：快速比较两个 tensor，用于 Radix Tree 的前缀匹配

#### 6.7.5 CUDA Graph

Decode 阶段的完整前向传播被捕获为 CUDA Graph：

```
无 CUDA Graph:
  CPU: [launch kernel 1] [launch kernel 2] ... [launch kernel 300]
  GPU:      [kernel 1]        [kernel 2]    ...      [kernel 300]
  每个 launch 有 ~5-10μs 的 CPU 开销

有 CUDA Graph:
  CPU: [replay graph]
  GPU: [kernel 1][kernel 2]...[kernel 300]  (连续执行，无间隙)
```

#### 6.7.6 异步 GPU→CPU 复制

```python
next_tokens_gpu = self.sampler.sample(logits, args)
next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)  # 异步复制
copy_done_event = torch.cuda.Event()
copy_done_event.record()
# ... 后续通过 copy_done_event.synchronize() 等待完成
```

这允许 GPU 在复制结果的同时继续执行下一个 batch 的计算。

### 6.8 完整的一轮调度流程

以 overlap scheduling 模式为例，一轮完整的调度：

```
1. receive_msg()
   → offline_receive_msg() 取出一批 pending requests
   → _process_one_msg() 将 UserMsg 加入 PrefillManager

2. _schedule_next_batch()
   → PrefillManager.schedule_next_batch() 或 DecodeManager.schedule_next_batch()
   → 返回 Batch

3. _prepare_batch(batch)
   → cache_manager.allocate() 分配 KV cache 页
   → graph_runner.pad_batch() 对齐 batch size
   → _make_2d_indices() 计算 token 加载/写入索引
   → page_table 更新
   → attn_backend.prepare_metadata() 准备注意力元数据
   → sampler.prepare() 准备采样参数

4. _forward(forward_input)
   → _load_token_ids() 从 token_pool 加载 input_ids
   → engine.forward_batch()
     → model.forward() 或 graph_runner.replay()
     → sampler.sample()
     → 异步复制结果到 CPU
   → _write_token_ids() 将新 token 写入 token_pool
   → decode_manager.filter_reqs() 更新 decode 集合

5. _process_last_data(last_data, ongoing_data)
   → copy_done_event.synchronize() 等待上一轮的 CPU 复制完成
   → 检查每个请求是否完成
   → 释放已完成请求的资源
   → send_result() 发送结果
```

### 6.9 性能关键路径总结

```
┌─────────────────────────────────────────────────────────────┐
│                    LLM 推理引擎性能优化全景                      │
├─────────────┬───────────────────────────────────────────────┤
│  并行策略    │ Tensor Parallelism (多 GPU)                    │
│             │ Continuous Batching (动态批处理)                 │
│             │ Overlap Scheduling (CPU/GPU 重叠)               │
│             │ Chunked Prefill (长 prompt 分块)                │
├─────────────┼───────────────────────────────────────────────┤
│  存储优化    │ Paged KV Cache (分页管理)                       │
│             │ Radix Cache (前缀复用)                          │
│             │ Meta Device 权重加载                             │
│             │ Pin Memory 异步传输                              │
│             │ 显存自动规划                                     │
├─────────────┼───────────────────────────────────────────────┤
│  计算优化    │ FlashAttention / FlashInfer                    │
│             │ CUDA Graph (减少 launch 开销)                   │
│             │ Fused Kernels (RMSNorm+Residual, SiLU*Mul)    │
│             │ QKV/GateUp 合并 (减少矩阵乘法次数)               │
│             │ 自定义 CUDA Kernel (store, index, compare)      │
│             │ 异步 GPU→CPU 复制                               │
└─────────────┴───────────────────────────────────────────────┘
```

这些优化共同作用，使得 Mini-SGLang 在仅 5000 行代码的情况下，达到了接近 SGLang 主线版本的推理性能。

---

## 7. 深入问答（Q&A）

### Q1: Top-p 的实现方法，Top-p 是和 Top-k 一起使用吗？

#### 7.1.1 Top-p (Nucleus Sampling) 的原理

Top-p 采样也叫**核采样（Nucleus Sampling）**，其核心思想是：

1. 将所有 token 按概率从高到低排序
2. 从最高概率开始，累加概率直到累积概率达到阈值 `p`
3. 只在这些被选中的 token 中进行随机采样

例如，假设 `top_p = 0.9`，词表中有 5 个 token 的概率分别为：

```
token A: 0.40
token B: 0.30
token C: 0.15
token D: 0.10
token E: 0.05
```

累积概率依次为：0.40 → 0.70 → 0.85 → 0.95 > 0.9，所以选中 {A, B, C, D}，排除 E。然后在 {A, B, C, D} 中按归一化后的概率采样。

Top-p 的优势：**自适应候选集大小**。当模型非常确定时（某个 token 概率很高），候选集很小；当模型不确定时，候选集自动变大。

#### 7.1.2 Top-k 的原理

Top-k 采样更简单：直接取概率最高的 k 个 token，在其中采样。

#### 7.1.3 Top-p 和 Top-k 可以一起使用

**是的，Top-p 和 Top-k 可以同时使用，且这是推荐的做法。** 在 Mini-SGLang 中，两者的组合逻辑在 `engine/sample.py` 中实现：

```python
# engine/sample.py 中的 sample_impl 函数
def sample_impl(logits, temperatures, top_k, top_p):
    probs = sampling.softmax(logits, temperatures)
    
    if top_k is None and top_p is None:
        return sampling.sampling_from_probs(probs)           # 纯温度采样
    if top_p is None:
        return sampling.top_k_sampling_from_probs(probs, top_k)  # 仅 top-k
    if top_k is None:
        return sampling.top_p_sampling_from_probs(probs, top_p)  # 仅 top-p
    # 同时使用 top-k 和 top-p
    return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p)
```

当 top-k 和 top-p 同时使用时，效果是**取交集**：
1. 先用 top-k 筛选出概率最高的 k 个 token
2. 再在这 k 个 token 中用 top-p 进一步筛选
3. 最终在筛选后的候选集中采样

这种组合的好处是：top-k 提供了一个**硬上限**（最多 k 个候选），top-p 提供了一个**软下限**（至少覆盖 p 的概率质量）。

#### 7.1.4 Sampler 的 prepare 阶段优化

在 `Sampler.prepare()` 中，有几个重要的优化：

```python
def prepare(self, batch):
    # 优化 1: 如果所有请求都是 greedy，直接返回 None，后续用 argmax
    if all(p.is_greedy for p in params):
        return BatchSamplingArgs(temperatures=None)
    
    # 优化 2: 只有当确实有请求使用 top-k 时才创建 top-k tensor
    if any(k != self.vocab_size for k in top_ks):
        top_k = make_device_tensor(top_ks, torch.int32, self.device)
    
    # 优化 3: 只有当确实有请求使用 top-p 时才创建 top-p tensor
    if any(p < 1.0 for p in top_ps):
        top_p = make_device_tensor(top_ps, torch.float32, self.device)
```

这意味着：
- 如果所有请求都不使用 top-k（top_k=-1），则 `top_k=None`，跳过 top-k 计算
- 如果所有请求都不使用 top-p（top_p=1.0），则 `top_p=None`，跳过 top-p 计算
- 采样参数使用 **pin_memory + non_blocking** 异步传输到 GPU

---

### Q2: 为什么要单独写一个 distributed/ 模块？学习 NCCL 部分

#### 7.2.1 为什么需要自定义 distributed 模块

PyTorch 自带 `torch.distributed` 已经提供了 NCCL 后端的 all-reduce/all-gather，为什么 Mini-SGLang 还要自己封装一套？原因有三：

**原因一：CUDA Graph 兼容性**

`torch.distributed` 的 NCCL 后端在 CUDA Graph 捕获时存在问题。CUDA Graph 要求在捕获期间所有 GPU 操作都是确定性的，而 `torch.distributed` 内部可能有额外的同步和内存分配操作，这些与 CUDA Graph 不兼容。

Mini-SGLang 的 PyNCCL 封装使用**预分配的通信 buffer**：

```python
# kernel/pynccl.py
def init_pynccl(*, tp_rank, tp_size, tp_cpu_group, max_size_bytes):
    # max_size_bytes 预分配一块固定大小的通信缓冲区
    return cls(tp_rank, tp_size, max_size_bytes, nccl_id)
```

预分配 buffer 意味着通信操作不会在运行时分配新的显存，完全兼容 CUDA Graph。

**原因二：更精细的 Stream 控制**

`torch.distributed` 使用自己内部的 CUDA stream 来执行通信操作，这可能与 Mini-SGLang 的双 stream（scheduler stream + engine stream）设计冲突。自定义 PyNCCL 可以精确控制通信操作在哪个 stream 上执行。

**原因三：插件化设计，灵活切换**

`DistributedCommunicator` 使用插件模式：

```python
class DistributedCommunicator:
    plugins: List[DistributedImpl] = [TorchDistributedImpl()]  # 默认用 torch

    def all_reduce(self, x):
        return self.plugins[-1].all_reduce(x)  # 总是用最后一个插件
```

启用 PyNCCL 时，只需 push 一个新插件：

```python
def enable_pynccl_distributed(tp_info, tp_cpu_group, max_bytes):
    comm = init_pynccl(...)
    DistributedCommunicator.plugins.append(PyNCCLDistributedImpl(comm))
```

这样可以在不修改任何调用方代码的情况下切换通信后端。如果 PyNCCL 初始化失败，系统自动回退到 `torch.distributed`。

#### 7.2.2 NCCL 基础知识

**NCCL（NVIDIA Collective Communications Library）** 是 NVIDIA 提供的 GPU 间通信库，专为多 GPU 和多节点场景优化。

核心通信原语：

| 操作 | 说明 | 在 Mini-SGLang 中的用途 |
|------|------|------------------------|
| **all-reduce** | 所有 GPU 的张量求和，结果广播给所有 GPU | 行并行线性层（O_proj, Down_proj）后聚合梯度 |
| **all-gather** | 收集所有 GPU 的张量，拼接后广播 | LM Head 拼接完整词表的 logits |

NCCL 的通信流程：
```
GPU 0: tensor_0  ──┐
GPU 1: tensor_1  ──┤── all-reduce(SUM) ──→ 所有 GPU 得到 tensor_0 + tensor_1
```

#### 7.2.3 distributed 模块的三层架构

```
┌─────────────────────────────────────────────┐
│  info.py — TP 信息管理                        │
│  DistributedInfo(rank, size)                 │
│  全局单例: set_tp_info() / get_tp_info()      │
├─────────────────────────────────────────────┤
│  impl.py — 通信实现（策略模式）                  │
│  DistributedImpl (抽象基类)                    │
│    ├── TorchDistributedImpl (torch.distributed) │
│    └── PyNCCLDistributedImpl (自定义 NCCL)      │
│  DistributedCommunicator (插件管理器)            │
├─────────────────────────────────────────────┤
│  kernel/pynccl.py — PyNCCL 底层封装            │
│  通过 tvm-ffi 调用 C++/CUDA 的 NCCL 接口       │
│  使用预分配 buffer，兼容 CUDA Graph             │
└─────────────────────────────────────────────┘
```

#### 7.2.4 NCCL 初始化流程

```python
def init_pynccl(*, tp_rank, tp_size, tp_cpu_group, max_size_bytes):
    # 1. Rank 0 创建 NCCL unique ID
    if tp_rank == 0:
        id_list = [module.create_nccl_uid()]
    else:
        id_list = [None]
    
    # 2. 通过 CPU 端的 gloo 后端广播 NCCL ID 给所有 rank
    torch.distributed.broadcast_object_list(id_list, src=0, group=tp_cpu_group)
    
    # 3. 每个 rank 用相同的 NCCL ID 创建通信器
    return cls(tp_rank, tp_size, max_size_bytes, nccl_id)
```

注意：NCCL 初始化需要所有 rank 共享一个 unique ID。这个 ID 通过 CPU 端的 gloo 后端广播（因为此时 NCCL 还没初始化）。这就是为什么即使使用 PyNCCL，也需要先初始化 gloo 后端。

#### 7.2.5 Engine 中的通信初始化

```python
def _init_communication(self, config):
    if config.tp_info.size == 1 or config.use_pynccl:
        # 情况 1: 单 GPU 或使用 PyNCCL
        # 只初始化 gloo（用于 CPU 端同步和 NCCL ID 广播）
        torch.distributed.init_process_group(backend="gloo", ...)
        enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)
    else:
        # 情况 2: 使用 torch.distributed 的 NCCL
        torch.distributed.init_process_group(backend="nccl", ...)
        tp_cpu_group = torch.distributed.new_group(backend="gloo")
```

---

### Q3: 什么是开闭原则？注册表模式在做什么？

#### 7.3.1 开闭原则（Open-Closed Principle, OCP）

开闭原则是 SOLID 面向对象设计原则之一，由 Bertrand Meyer 在 1988 年提出：

> **软件实体（类、模块、函数等）应该对扩展开放（Open for extension），对修改关闭（Closed for modification）。**

通俗理解：
- **对扩展开放**：当需要添加新功能时，可以通过添加新代码来实现
- **对修改关闭**：添加新功能时，不需要修改已有的代码

**反面例子**（违反开闭原则）：

```python
# 每次添加新的 attention 后端，都要修改这个函数
def create_attention_backend(name, config, kvcache, page_table):
    if name == "fi":
        return FlashInferBackend(config, kvcache, page_table)
    elif name == "fa":
        return FlashAttentionBackend(config, kvcache, page_table)
    elif name == "new_backend":  # 每次都要改这里！
        return NewBackend(config, kvcache, page_table)
    else:
        raise ValueError(f"Unknown backend: {name}")
```

#### 7.3.2 注册表模式如何实现开闭原则

Mini-SGLang 使用 `Registry` 类来实现开闭原则：

```python
# 第一步：创建注册表（一次性，不再修改）
SUPPORTED_ATTENTION_BACKENDS = Registry[BackendCreator]("Attention Backend")

# 第二步：通过装饰器注册新后端（扩展，不修改已有代码）
@SUPPORTED_ATTENTION_BACKENDS.register("fi")
def create_fi_backend(config, kvcache, page_table):
    from .fi import FlashInferBackend
    return FlashInferBackend(config, kvcache, page_table)

@SUPPORTED_ATTENTION_BACKENDS.register("fa")
def create_fa_backend(config, kvcache, page_table):
    from .fa import FlashAttentionBackend
    return FlashAttentionBackend(config, kvcache, page_table)

# 第三步：使用注册表查找并创建后端（不需要 if-else）
backend = SUPPORTED_ATTENTION_BACKENDS[backend_name](config, kvcache, page_table)
```

**核心机制**：
- `Registry` 内部维护一个 `dict`，键是名字（如 `"fi"`），值是工厂函数
- `@register("name")` 装饰器将函数注册到字典中
- `registry["name"]` 查找并返回对应的工厂函数

**好处**：
1. 添加新后端只需写一个新文件 + 一个 `@register` 装饰器，**不需要修改任何已有代码**
2. 注册表自动管理所有已注册的后端，可以方便地列出、查找
3. 延迟导入（`from .fi import FlashInferBackend` 在函数内部），只有真正使用时才加载

---

### Q4: 什么是 Mixin？为什么能避免类继承层次过深？

#### 7.4.1 Mixin 模式详解

**Mixin** 是一种通过多重继承来复用代码的设计模式。Mixin 类**不独立使用**，而是作为"混入"的功能模块，注入到其他类中。

Mixin 的特点：
- **不能独立实例化**（通常没有 `__init__` 或只接受部分参数）
- **提供一组相关的方法**
- **通过多重继承混入到目标类**

#### 7.4.2 Mini-SGLang 中的 Mixin 实践

```python
# io.py — Mixin 类，只负责 I/O 通信
class SchedulerIOMixin:
    def __init__(self, config, tp_cpu_group):
        # 初始化 ZMQ 队列
        self.receive_msg = ...
        self.send_result = ...
    
    def _recv_msg_single_rank(self, blocking): ...
    def _recv_msg_multi_rank0(self, blocking): ...
    def _recv_msg_multi_rank1(self, blocking): ...
    def _reply_tokenizer_rank0(self, reply): ...
    def sync_all_ranks(self): ...

# scheduler.py — 主类，混入 I/O 功能
class Scheduler(SchedulerIOMixin):
    def __init__(self, config):
        self.engine = Engine(config)
        super().__init__(config, self.engine.tp_cpu_group)  # 调用 Mixin 的 __init__
        # ... 调度相关的初始化
```

#### 7.4.3 为什么避免了类继承层次过深

**如果不用 Mixin，用传统继承**：

```python
# 方案 A: 深层继承（不好）
class BaseScheduler:
    # 基础调度逻辑
    pass

class SchedulerWithIO(BaseScheduler):
    # 添加 I/O 功能
    pass

class SchedulerWithCache(SchedulerWithIO):
    # 添加缓存功能
    pass

class SchedulerWithDecode(SchedulerWithCache):
    # 添加 decode 功能
    pass

class Scheduler(SchedulerWithDecode):
    # 最终的调度器
    pass
```

这种层层继承的问题：
1. **脆弱基类问题**：修改中间某层会影响所有下层
2. **不灵活**：如果想要一个没有缓存但有 I/O 的调度器，无法做到
3. **理解困难**：需要沿着继承链追溯多层才能理解完整行为

**使用 Mixin 的方案**：

```python
# 方案 B: Mixin（好）
class SchedulerIOMixin:     # I/O 功能模块
    pass

class Scheduler(SchedulerIOMixin):  # 平坦的继承，只有一层
    # 调度逻辑、缓存、decode 都作为组合（has-a）而非继承（is-a）
    self.cache_manager = CacheManager(...)
    self.decode_manager = DecodeManager(...)
    self.prefill_manager = PrefillManager(...)
```

Mixin 的好处：
1. **继承层次扁平**：`Scheduler` 只继承一个 Mixin，其他功能通过组合实现
2. **职责清晰**：I/O 逻辑完全封装在 `SchedulerIOMixin` 中，不污染 `Scheduler`
3. **可替换**：离线模式下可以覆盖 Mixin 的方法（`LLM` 类覆盖了 `offline_receive_msg`）
4. **可测试**：可以单独测试 I/O 逻辑

---

### Q5: 消息类型如何支持自动序列化/反序列化？

#### 7.5.1 序列化机制的整体架构

Mini-SGLang 的消息序列化分为三层：

```
┌──────────────────────────────────────────┐
│  传输层: ZeroMQ + msgpack                  │
│  ZmqPushQueue.put() → msgpack.packb()     │
│  ZmqPullQueue.get() → msgpack.unpackb()   │
├──────────────────────────────────────────┤
│  编码层: serialize_type / deserialize_type  │
│  dataclass → Dict → dataclass              │
├──────────────────────────────────────────┤
│  消息层: BaseBackendMsg / BaseTokenizerMsg  │
│  每个消息类自带 encoder / decoder 方法       │
└──────────────────────────────────────────┘
```

#### 7.5.2 序列化过程（Python 对象 → 字节流）

**第一步：消息对象 → 字典**

`serialize_type()` 函数将任意 dataclass 转为字典：

```python
def serialize_type(self) -> Dict:
    serialized = {}
    # 关键：记录类型名，用于反序列化时恢复
    serialized["__type__"] = self.__class__.__name__
    # 遍历所有成员变量
    for k, v in self.__dict__.items():
        serialized[k] = _serialize_any(v)
    return serialized
```

对于特殊类型（如 `torch.Tensor`）有专门处理：

```python
if isinstance(self, torch.Tensor):
    serialized["__type__"] = "Tensor"
    serialized["buffer"] = self.numpy().tobytes()  # 转为字节
    serialized["dtype"] = str(self.dtype)
    return serialized
```

**第二步：字典 → 字节流**

ZMQ 队列使用 `msgpack` 将字典打包为二进制：

```python
class ZmqPushQueue:
    def put(self, obj):
        event = msgpack.packb(self.encoder(obj), use_bin_type=True)
        self.socket.send(event, zmq.NOBLOCK)
```

#### 7.5.3 反序列化过程（字节流 → Python 对象）

**第一步：字节流 → 字典**

```python
class ZmqPullQueue:
    def get(self):
        event = self.socket.recv()
        return self.decoder(msgpack.unpackb(event, raw=False))
```

**第二步：字典 → 消息对象**

`deserialize_type()` 根据 `__type__` 字段恢复对象：

```python
def deserialize_type(cls_map, data):
    type_name = data["__type__"]
    
    # Tensor 特殊处理
    if type_name == "Tensor":
        np_tensor = np.frombuffer(data["buffer"], dtype=np_dtype)
        return torch.from_numpy(np_tensor.copy())
    
    # 普通 dataclass：从 cls_map 中找到类，用 kwargs 构造
    cls = cls_map[type_name]
    kwargs = {k: _deserialize_any(cls_map, v) for k, v in data.items() if k != "__type__"}
    return cls(**kwargs)
```

**关键设计**：`cls_map` 是 `globals()`，即当前模块的全局命名空间。这意味着只要消息类定义在同一个模块中，就能自动找到对应的类进行反序列化。

#### 7.5.4 完整的序列化示例

```python
# 原始消息
msg = UserMsg(uid=42, input_ids=torch.tensor([1, 2, 3], dtype=torch.int32), 
              sampling_params=SamplingParams(temperature=0.6))

# 序列化后的字典
{
    "__type__": "UserMsg",
    "uid": 42,
    "input_ids": {
        "__type__": "Tensor",
        "buffer": b'\x01\x00\x00\x00\x02\x00\x00\x00\x03\x00\x00\x00',
        "dtype": "torch.int32"
    },
    "sampling_params": {
        "__type__": "SamplingParams",
        "temperature": 0.6,
        "top_k": -1,
        "top_p": 1.0,
        "ignore_eos": False,
        "max_tokens": 1024
    }
}

# → msgpack.packb() → 二进制字节流 → ZMQ 发送
# → ZMQ 接收 → msgpack.unpackb() → deserialize_type() → UserMsg 对象
```

这种设计的优点：
1. **零配置**：只要是 dataclass，自动支持序列化
2. **递归支持**：嵌套的 dataclass（如 `SamplingParams` 嵌套在 `UserMsg` 中）自动处理
3. **Tensor 支持**：torch.Tensor 自动转为 numpy bytes 传输
4. **类型安全**：反序列化时通过 `__type__` 恢复为正确的 Python 类

---

### Q6: 自定义 BaseOP 相比 torch.nn.Module 的优势具体在哪里？

#### 7.6.1 torch.nn.Module 的"隐性开销"

`torch.nn.Module` 是一个功能非常丰富的基类，但在**纯推理场景**下，很多功能是多余的：

| 功能 | 是否推理需要 | 开销 |
|------|------------|------|
| `parameters()` 递归收集参数 | ❌ | 额外遍历开销 |
| `buffers()` 管理非参数 tensor | ❌ | 额外字典维护 |
| `register_forward_hook()` 前向钩子 | ❌ | 每次 forward 检查钩子列表 |
| `register_backward_hook()` 反向钩子 | ❌ | 推理不需要反向传播 |
| `training` / `eval()` 模式切换 | ❌ | 额外状态管理 |
| `to()` / `cuda()` 设备转移 | ❌ | 推理时设备已确定 |
| `_modules` 有序字典管理子模块 | ❌ | 额外的 OrderedDict 开销 |
| `__setattr__` 魔法方法拦截 | ❌ | 每次属性赋值都要检查类型 |
| `state_dict()` 带 prefix 和 keep_vars | ✅ 但过于复杂 | 支持了很多推理不需要的选项 |

#### 7.6.2 BaseOP 的精简设计

Mini-SGLang 的 `BaseOP` 只保留了推理必需的功能：

```python
class BaseOP:
    def forward(self, *args, **kwargs): ...      # 前向计算
    def state_dict(self, *, prefix=""): ...       # 导出权重
    def load_state_dict(self, state_dict): ...    # 加载权重
```

**具体优势**：

**1. 无 `__setattr__` 拦截**

`nn.Module` 重写了 `__setattr__`，每次赋值都要检查是否是 Parameter、Module 或 Buffer：

```python
# torch.nn.Module.__setattr__ 的简化逻辑
def __setattr__(self, name, value):
    if isinstance(value, Parameter):
        self._parameters[name] = value
    elif isinstance(value, Module):
        self._modules[name] = value
    else:
        object.__setattr__(self, name, value)
```

`BaseOP` 直接使用 Python 默认的 `__setattr__`，无额外开销。

**2. 轻量的 state_dict**

`BaseOP.state_dict()` 直接遍历 `__dict__`，只收集 Tensor 和嵌套的 BaseOP：

```python
def state_dict(self, *, prefix="", result=None):
    for name, param in self.__dict__.items():
        if name.startswith("_"):
            continue
        if isinstance(param, torch.Tensor):
            result[prefix + name] = param
        elif isinstance(param, BaseOP):
            param.state_dict(prefix=prefix + name, result=result)
```

而 `nn.Module.state_dict()` 需要处理 `_parameters`、`_buffers`、`_modules` 三个字典，还要处理 `persistent_buffers`、`keep_vars` 等选项。

**3. 无 hook 机制**

`nn.Module` 的 `forward` 实际上是通过 `__call__` 调用的，其中包含大量 hook 检查：

```python
# nn.Module.__call__ 的简化逻辑
def __call__(self, *args, **kwargs):
    for hook in self._forward_pre_hooks:   # 前向前钩子
        hook(self, args)
    result = self.forward(*args, **kwargs)
    for hook in self._forward_hooks:       # 前向后钩子
        hook(self, args, result)
    return result
```

`BaseOP` 直接调用 `forward()`，没有任何额外检查。

**4. 更好的 CUDA Graph 兼容性**

`nn.Module` 的各种动态特性（hook、autograd）可能与 CUDA Graph 产生冲突。`BaseOP` 的纯粹性使其天然兼容 CUDA Graph。

**5. 约 `_` 前缀的私有约定**

`BaseOP` 约定以 `_` 开头的属性不参与 state_dict，这提供了一种简单的方式来存储非权重的辅助数据（如 RoPE 的 cos/sin 缓存）。

---

### Q7: `dataclass(frozen=True)` + `cached_property` 的优化在哪里？

#### 7.7.1 `frozen=True` 的作用

`@dataclass(frozen=True)` 使得 dataclass 的实例**不可变（immutable）**：

```python
@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    tp_info: DistributedInfo
    dtype: torch.dtype
    max_running_req: int = 256
    ...
```

创建后不能修改任何属性：

```python
config = EngineConfig(model_path="/data/Qwen3-8B", ...)
config.model_path = "other"  # ❌ FrozenInstanceError!
```

**好处**：

1. **线程安全**：配置在多进程/多线程环境下不会被意外修改。在 Mini-SGLang 的多进程架构中，`SchedulerConfig` 会被传递给不同的 Scheduler 进程，frozen 确保所有进程看到的配置一致。

2. **可哈希**：frozen dataclass 自动实现 `__hash__`，可以作为字典的 key 或放入 set 中。

3. **意图明确**：配置一旦创建就不应该被修改，frozen 在语言层面强制了这一约束，避免 bug。

4. **防御性编程**：在复杂系统中，配置被传递到很多地方（Engine、Scheduler、CacheManager 等），frozen 防止任何一处意外修改影响全局。

#### 7.7.2 `cached_property` 的作用

`cached_property` 是 Python 内置的装饰器，使得属性**只计算一次，之后缓存结果**：

```python
@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    
    @cached_property
    def hf_config(self):
        return cached_load_hf_config(self.model_path)  # 从磁盘加载，耗时操作
    
    @cached_property
    def model_config(self) -> ModelConfig:
        return ModelConfig.from_hf(self.hf_config)  # 依赖 hf_config
```

**好处**：

1. **延迟加载（Lazy Loading）**：`hf_config` 只在第一次访问时才从磁盘加载 HuggingFace 配置文件。如果某些代码路径不需要 `hf_config`，就不会触发加载。

2. **避免重复计算**：`model_config` 依赖 `hf_config`，如果多次访问 `model_config`，底层的 `hf_config` 加载只执行一次。

3. **依赖链自动管理**：`model_config` → `hf_config` → 磁盘文件，这个依赖链通过 `cached_property` 自动管理，无需手动初始化顺序。

#### 7.7.3 `frozen=True` + `cached_property` 的组合技巧

注意一个微妙的点：`frozen=True` 禁止了 `__setattr__`，但 `cached_property` 需要写入缓存值。Python 的 `cached_property` 实际上是通过**实例的 `__dict__` 直接写入**的（绕过 `__setattr__`），所以在 `frozen=True` 的 dataclass 中仍然可以使用。

这个组合在代码仓库中的实际帮助：

```python
# 在 Engine 中多次使用 config 的派生属性
self.model_config = config.model_config    # 第一次访问，触发加载
# ... 后续代码 ...
max_seq_len = config.max_seq_len           # 内部访问 model_config，已缓存
# ... 后续代码 ...
vocab_size = config.model_config.vocab_size  # 再次访问，直接返回缓存
```

如果没有 `cached_property`，要么在 `__init__` 中提前计算所有派生属性（即使不需要），要么每次访问都重新计算。

---

### Q8: 使用不同的 CUDA Stream 为何能隐藏 CPU 调度延迟？

#### 7.8.1 CUDA Stream 的基本概念

**CUDA Stream** 是 GPU 上的一个**有序操作队列**。同一个 stream 中的操作按顺序执行，**不同 stream 中的操作可以并行执行**。

```
Stream A: [op1] → [op2] → [op3]     (顺序执行)
Stream B: [op4] → [op5]             (顺序执行)
                                     
但 Stream A 和 B 之间可以并行：
时间: ──────────────────────────→
Stream A: [op1][op2][op3]
Stream B: [op4][op5]
```

#### 7.8.2 CPU 调度延迟是什么？

在 LLM 推理中，每一轮调度需要 CPU 做以下工作：

```
CPU 工作（scheduler stream 上的操作）:
1. 接收消息 (ZMQ recv)
2. 处理上一轮的结果（检查完成、释放资源）
3. 调度下一个 batch（选择请求、分配 KV cache）
4. 准备元数据（计算索引、准备 attention metadata）
5. 准备采样参数
```

这些 CPU 工作可能需要几百微秒到几毫秒。在此期间，如果 GPU 在等待 CPU 完成，GPU 就处于空闲状态——这就是**CPU 调度延迟**。

#### 7.8.3 单 Stream 的问题

如果只用一个 stream，所有操作必须串行：

```
时间线（单 stream）:
CPU:  [调度 batch N] [等待 GPU] [处理 batch N 结果] [调度 batch N+1] [等待 GPU]
GPU:  [等待 CPU]     [执行 N]  [等待 CPU]          [等待 CPU]       [执行 N+1]
                               ↑                   ↑
                            GPU 空闲！            GPU 空闲！
```

GPU 在 CPU 调度期间完全空闲，浪费了宝贵的计算资源。

#### 7.8.4 双 Stream 如何隐藏延迟

Mini-SGLang 使用两个 stream：

```python
class Scheduler:
    def __init__(self, config):
        self.stream = torch.cuda.Stream(device=self.device)           # scheduler stream
        self.engine_stream_ctx = torch.cuda.stream(self.engine.stream) # engine stream
```

核心循环 `overlap_loop`：

```python
def overlap_loop(self, last_data):
    # ① 在 scheduler stream 上：接收消息 + 调度下一个 batch
    for msg in self.receive_msg(blocking=...):
        self._process_one_msg(msg)
    forward_input = self._schedule_next_batch()
    
    # ② 切换到 engine stream：执行 GPU 计算
    if forward_input:
        with self.engine_stream_ctx:
            self.engine.stream.wait_stream(self.stream)  # 等待调度完成
            ongoing_data = (forward_input, self._forward(forward_input))
    
    # ③ 回到 scheduler stream：处理上一轮结果（与 ② 并行！）
    self._process_last_data(last_data, ongoing_data)
```

时间线变为：

```
时间线（双 stream overlap）:
Scheduler Stream: [处理 N-1 结果][调度 N+1][处理 N 结果][调度 N+2]
Engine Stream:    ────[执行 batch N]────────[执行 batch N+1]──────
                      ↑                     ↑
                  GPU 不再空闲！          GPU 不再空闲！
```

**关键点**：
- 当 engine stream 在执行 batch N 的 GPU 计算时
- scheduler stream 同时在 CPU 上处理 batch N-1 的结果（检查完成、释放资源、发送回复）
- 这些 CPU 操作不需要 GPU，所以不会阻塞 engine stream
- 当 engine stream 完成 batch N 后，scheduler stream 已经准备好了 batch N+1 的调度数据

#### 7.8.5 Stream 同步机制

两个 stream 之间通过 `wait_stream` 和 `Event` 进行同步：

```python
# engine stream 等待 scheduler stream 完成调度
self.engine.stream.wait_stream(self.stream)

# 异步 GPU→CPU 复制，通过 Event 同步
copy_done_event = torch.cuda.Event()
copy_done_event.record(self.stream)
# ... 后续通过 copy_done_event.synchronize() 等待
```

`wait_stream` 是**非阻塞的 GPU 端同步**——它不会阻塞 CPU，只是告诉 GPU："在 scheduler stream 的所有已提交操作完成之前，不要开始 engine stream 的下一个操作"。

#### 7.8.6 为什么是"隐藏"而不是"消除"

严格来说，CPU 调度延迟并没有消失，只是被**隐藏**了——因为它与 GPU 计算重叠执行。只要 CPU 调度时间 < GPU 计算时间（在 LLM 推理中通常如此），GPU 就不会因为等待 CPU 而空闲。

---

### Q9: Scheduler 执行的是什么调度？与 Engine 层级的 all-reduce 并行有什么区别？

#### 7.9.1 Scheduler 的调度职责

Scheduler 执行的"调度"是**请求级别的资源调度**，而非计算并行。具体包括：

**1. 请求选择（Which requests to run?）**

```python
def _schedule_next_batch(self):
    # 优先级：Prefill > Decode
    batch = (
        self.prefill_manager.schedule_next_batch(self.prefill_budget)
        or self.decode_manager.schedule_next_batch()
    )
```

决定哪些请求进入下一个 batch，需要考虑：
- Prefill 预算（`max_extend_tokens`）：控制一次 prefill 处理的最大 token 数
- KV cache 空间：是否有足够的页来存储新请求的 KV
- Table 槽位：是否有空闲的 page table 行

**2. 资源分配（KV cache pages, table slots）**

```python
def _prepare_batch(self, batch):
    batch.out_loc = self.cache_manager.allocate(needed_size)  # 分配 KV cache 页
    self.table_manager.allocate()                              # 分配 table 槽位
```

**3. 元数据准备（Metadata for GPU computation）**

```python
    load_indices = self._make_2d_indices(...)    # 计算 token 加载索引
    write_indices = self._make_2d_indices(...)   # 计算 token 写入索引
    self.engine.attn_backend.prepare_metadata(batch)  # 准备 attention 元数据
    self.engine.sampler.prepare(batch)            # 准备采样参数
```

**4. 结果处理（Post-processing）**

```python
def _process_last_data(self, last_data, ongoing_data):
    # 检查每个请求是否完成
    # 释放已完成请求的资源
    # 发送结果给 tokenizer
```

#### 7.9.2 Engine 的 all-reduce 并行

Engine 层的并行是**数据并行 / 张量并行**，发生在模型计算过程中：

```
GPU 0 (Engine)                    GPU 1 (Engine)
┌─────────────────┐              ┌─────────────────┐
│ QKV Linear (半)  │              │ QKV Linear (半)  │
│ Attention (半)   │              │ Attention (半)   │
│ O Linear (半)    │──all-reduce──│ O Linear (半)    │
│ MLP (半)         │──all-reduce──│ MLP (半)         │
└─────────────────┘              └─────────────────┘
```

每个 GPU 上有一个 Engine，它们执行**相同的模型计算**，但处理**不同的参数分片**。all-reduce 确保所有 GPU 上的中间结果一致。

#### 7.9.3 两个层级的并行对比

| 维度 | Scheduler 层级 | Engine 层级 |
|------|---------------|------------|
| **并行类型** | 请求调度并行（CPU 与 GPU 重叠） | 张量并行（多 GPU 计算） |
| **并行对象** | 调度元数据准备 vs GPU 计算 | 模型参数分片 |
| **通信方式** | ZMQ（Rank0 广播给其他 Rank） | NCCL all-reduce |
| **优化目标** | 隐藏 CPU 调度延迟 | 加速单次前向计算 |
| **硬件资源** | CPU + GPU 时间重叠 | 多 GPU 计算能力叠加 |

#### 7.9.4 Scheduler 层级的并行优化在哪里？

Scheduler 层级的"并行"主要体现在以下方面：

**1. Overlap Scheduling（CPU-GPU 重叠）**

这是最核心的优化。如 Q8 所述，通过双 CUDA Stream 实现调度与计算的重叠。

**2. 多 Rank Scheduler 的消息同步**

在多 GPU 场景中，每个 GPU 上都有一个 Scheduler 进程。它们需要保持同步：

```python
# Rank 0: 接收消息并广播
def _recv_msg_multi_rank0(self, blocking):
    raw = self._recv_from_tokenizer.get_raw()
    self._send_into_ranks.put_raw(raw)        # 通过 ZMQ Pub 广播给其他 Rank
    
    # 同步消息数量
    src_tensor = torch.tensor(len(pending_raw_msgs))
    self.tp_cpu_group.broadcast(src_tensor, root=0).wait()

# Rank 1+: 从 Rank 0 接收
def _recv_msg_multi_rank1(self, blocking):
    dst_tensor = torch.tensor(-1)
    self.tp_cpu_group.broadcast(dst_tensor, root=0).wait()  # 获取消息数量
    for _ in range(dst_length):
        pending_msgs.append(self._recv_from_rank0.get())
```

这确保所有 Rank 的 Scheduler 收到**完全相同的消息**，从而做出**完全相同的调度决策**。

**为什么所有 Rank 要做相同的调度？** 因为 Tensor Parallelism 要求所有 GPU 处理相同的 batch（相同的请求、相同的顺序）。如果 Rank 0 决定处理请求 A、B、C，Rank 1 也必须处理 A、B、C。

**3. Scheduler 调度 vs Engine all-reduce 的协同**

```
完整流程（2 GPU 场景）:

Scheduler Rank 0: [接收消息] → [广播给 Rank 1] → [调度 batch] → [准备元数据]
Scheduler Rank 1:              [接收广播]      → [调度 batch] → [准备元数据]
                                                                    ↓
Engine Rank 0:    ──────────────────────── [forward: QKV → Attn → O_proj ──all-reduce── MLP ──all-reduce──]
Engine Rank 1:    ──────────────────────── [forward: QKV → Attn → O_proj ──all-reduce── MLP ──all-reduce──]
                                                                    ↓
Scheduler Rank 0: [处理结果] → [发送给 Tokenizer]
Scheduler Rank 1: [处理结果] → (不发送，只有 Rank 0 发)
```

**关键洞察**：
- Scheduler 层级的并行优化（Overlap Scheduling）是关于**时间维度的重叠**——让 CPU 和 GPU 同时工作
- Engine 层级的并行（Tensor Parallelism + all-reduce）是关于**空间维度的分片**——让多个 GPU 分担计算
- 两者是**正交的优化**，同时生效，互不冲突

**4. Scheduler 层级还有哪些"并行"思想？**

- **Continuous Batching**：不同请求可以在不同时刻加入/退出 batch，避免等待最慢的请求
- **Chunked Prefill**：长 prompt 分块处理，让 decode 请求可以"插队"，避免 prefill 独占 GPU
- **异步 GPU→CPU 复制**：通过 `non_blocking=True` 和 `Event`，结果复制与下一轮计算重叠

---

> **文档版本**: v1.1
> **更新日期**: 2026-03-06
> **适用项目**: Mini-SGLang v0.1.0
