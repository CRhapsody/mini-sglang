#!/usr/bin/env python3
"""
GSM-8K 推理基准测试脚本（配合 torch.profiler 吞吐量测量）
==========================================================

功能说明:
    使用 mini-sglang 框架在 GSM-8K 数学数据集上进行批量推理，
    并通过 torch.profiler 测量推理过程中的吞吐量和性能指标。

配置参数:
    - 模型: Qwen3-8B (位于 /data/Qwen3-8B)
    - 数据集: GSM-8K (自动从 HuggingFace 下载)
    - 批次大小: 16 个 prompt
    - Rollout 数量: 每个 prompt 生成 4 次结果
    - 上下文大小: 4K tokens
    - EOS 处理: ignore_eos=True (忽略结束符，强制生成指定长度)

使用方法:
    python benchmark/gsm8k_inference.py

输出内容:
    - 控制台: 吞吐量统计、profiler 摘要、示例输出
    - 文件: ./gsm8k_profile/ 目录下的 TensorBoard 日志和文本摘要
"""

# ============================================================================
# GPU 选择（必须在 import torch 之前设置！）
# ============================================================================
# mini-sglang 的 Engine 要求在初始化前 CUDA 未被初始化，
# 因此不能使用 torch.cuda.set_device()。
# 
# 使用环境变量指定 GPU，有以下两种方式：
#   方式 1: 运行时指定 - CUDA_VISIBLE_DEVICES=7 python benchmark/gsm8k_inference.py
#   方式 2: 在此处设置（如下）
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "7")  # 默认使用 GPU 7，可按需修改
# ============================================================================

import time
from typing import List, Tuple

import torch
from torch.profiler import ProfilerActivity, profile, record_function

# ============================================================================
# 依赖检查: 确保 datasets 库可用（用于加载 GSM-8K 数据集）
# ============================================================================
try:
    from datasets import load_dataset
except ImportError:
    raise ImportError("请安装 datasets 库: pip install datasets")

# 导入 mini-sglang 的核心组件
from minisgl.core import SamplingParams  # 采样参数配置类
from minisgl.llm import LLM              # LLM 推理引擎

def load_gsm8k_prompts(num_prompts: int = 16) -> List[str]:
    """
    从 HuggingFace 加载 GSM-8K 数据集并提取问题作为 prompt。
    
    GSM-8K 是一个包含 8.5K 高质量小学数学应用题的数据集，
    每个问题都需要 2-8 步推理才能解答。
    
    参数:
        num_prompts: 需要加载的 prompt 数量（默认: 16）
    
    返回:
        List[str]: 格式化后的 prompt 列表
    
    示例输出 prompt 格式:
        "Please solve the following math problem step by step:
        
        Janet's ducks lay 16 eggs per day. She eats three for breakfast...
        
        Solution:"
    """
    print(f"正在加载 GSM-8K 数据集...")
    
    # 从 HuggingFace Hub 加载数据集
    # "openai/gsm8k" 是数据集名称，"main" 是配置名，"test" 是数据分割
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    
    # 提取问题并格式化为推理 prompt
    prompts = []
    for i, item in enumerate(dataset):
        if i >= num_prompts:
            break
        
        # 获取原始问题文本
        question = item["question"]
        
        # 构建标准的数学推理 prompt 格式
        # 这种格式有助于模型理解需要逐步推理
        prompt = f"Solve step by step:\n\n{question}\n\nSolution:"
        prompts.append(prompt)
    
    print(f"成功加载 {len(prompts)} 个 prompt")
    return prompts


def expand_prompts_for_rollout(prompts: List[str], num_rollouts: int = 4) -> Tuple[List[str], int]:
    """
    将 prompt 列表扩展为多次 rollout。
    
    在强化学习场景中，rollout 指的是对同一个输入多次采样生成不同的输出，
    用于探索策略空间或评估模型的多样性。
    
    参数:
        prompts: 原始 prompt 列表
        num_rollouts: 每个 prompt 的 rollout 次数（默认: 4）
    
    返回:
        Tuple[List[str], int]: (扩展后的 prompt 列表, 总请求数)
    
    示例:
        输入: ["问题1", "问题2"], rollouts=4
        输出: ["问题1", "问题1", "问题1", "问题1", 
               "问题2", "问题2", "问题2", "问题2"], 8
    """
    expanded = []
    for prompt in prompts:
        # 将每个 prompt 复制 num_rollouts 次
        expanded.extend([prompt] * num_rollouts)
    
    print(f"已将 {len(prompts)} 个 prompt 扩展为 {len(expanded)} 个请求 (x{num_rollouts} rollouts)")
    return expanded, len(expanded)


def run_inference_with_profiler(
    llm: LLM,
    prompts: List[str],
    sampling_params: SamplingParams,
    profile_dir: str = "./gsm8k_profile",
) -> Tuple[List[dict], float, int]:
    """
    使用 torch.profiler 执行推理并收集性能数据。
    
    torch.profiler 是 PyTorch 官方的性能分析工具，可以：
    - 记录 CPU 和 CUDA 操作的耗时
    - 分析内存使用情况
    - 生成 TensorBoard 可视化文件
    - 追踪调用堆栈
    - 导出 Chrome Trace JSON 文件
    
    参数:
        llm: LLM 推理引擎实例
        prompts: 待推理的 prompt 列表
        sampling_params: 采样参数配置
        profile_dir: profiler 结果保存目录（默认: ./gsm8k_profile）
    
    返回:
        Tuple[List[dict], float, int]: (推理结果列表, 耗时秒数, 总输出 token 数)
    
    输出文件:
        - {profile_dir}/chrome_trace.json: Chrome Trace 格式，可用 chrome://tracing 查看
        - {profile_dir}/profiler_summary.txt: 文本摘要
        - {profile_dir}/profiler_stacks.txt: 调用堆栈信息
        - {profile_dir}/*.pt.trace.json: TensorBoard 格式的 trace 文件
    """
    # 创建 profiler 输出目录
    os.makedirs(profile_dir, exist_ok=True)
    
    # 初始化结果变量
    results = []
    total_output_tokens = 0
    elapsed_time = 0.0
    
    print(f"\n开始使用 torch.profiler 进行推理...")
    print(f"Profiler 结果将保存到: {profile_dir}")
    
    # ========================================================================
    # Warmup 阶段: 预热 GPU 和相关内核
    # ========================================================================
    # 第一次推理会触发 CUDA 内核的 JIT 编译（如 FlashInfer），
    # 预热可以避免这些一次性开销影响性能测量
    print("执行预热运行...")
    warmup_params = SamplingParams(temperature=0.1, max_tokens=16)
    llm.generate(["Warmup: What is 2+2?"], warmup_params)
    torch.cuda.synchronize()  # 等待 GPU 操作完成
    
    # ========================================================================
    # 主推理阶段: 使用 profiler 包装推理过程
    # ========================================================================
    # 注意: 不使用 schedule，直接记录整个推理过程
    with profile(
        # 指定要分析的活动类型
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        
        # 启用详细的分析选项
        record_shapes=True,     # 记录张量形状（用于分析内存和计算）
        profile_memory=True,    # 分析内存分配和使用
        with_stack=True,        # 记录 Python 调用堆栈
        with_flops=True,        # 估算浮点运算量（FLOPS）
        with_modules=True,      # 记录 nn.Module 层级信息
    ) as prof:
        
        # 使用 record_function 标记推理区间，便于在分析结果中定位
        with record_function("gsm8k_inference"):
            # 记录开始时间（使用高精度计时器）
            start_time = time.perf_counter()
            
            # 执行批量推理
            # llm.generate 会自动处理批处理、KV Cache 管理、采样等
            results = llm.generate(prompts, sampling_params)
            
            # 同步 GPU，确保所有操作完成后再计时
            torch.cuda.synchronize()
            
            # 计算总耗时
            elapsed_time = time.perf_counter() - start_time
    
    # ========================================================================
    # 统计输出 token 数量
    # ========================================================================
    for result in results:
        total_output_tokens += len(result["token_ids"])
    
    # ========================================================================
    # 导出 Trace 文件
    # ========================================================================
    print("\n正在导出 Profiler Trace 文件...")
    
    # 1. 导出 Chrome Trace JSON 文件
    # 可以在 Chrome 浏览器中打开 chrome://tracing 加载查看
    chrome_trace_path = os.path.join(profile_dir, "chrome_trace.json")
    prof.export_chrome_trace(chrome_trace_path)
    print(f"  - Chrome Trace: {chrome_trace_path}")
    print(f"    (使用 chrome://tracing 打开查看)")
    
    # 2. 导出调用堆栈信息（用于火焰图分析）
    stacks_path = os.path.join(profile_dir, "profiler_stacks.txt")
    prof.export_stacks(stacks_path, metric="self_cuda_time_total")
    print(f"  - Stacks (CUDA): {stacks_path}")
    
    # 3. 导出 CPU 时间的堆栈信息
    stacks_cpu_path = os.path.join(profile_dir, "profiler_stacks_cpu.txt")
    prof.export_stacks(stacks_cpu_path, metric="self_cpu_time_total")
    print(f"  - Stacks (CPU): {stacks_cpu_path}")
    
    # ========================================================================
    # 打印 Profiler 摘要
    # ========================================================================
    print("\n" + "=" * 60)
    print("Profiler 摘要 (Top 20 CUDA 操作):")
    print("=" * 60)
    # key_averages() 将相同操作的多次调用合并统计
    # sort_by="cuda_time_total" 按 CUDA 总耗时排序
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
    
    # ========================================================================
    # 打印内存使用摘要
    # ========================================================================
    print("\n" + "=" * 60)
    print("Profiler 摘要 (Top 10 内存使用操作):")
    print("=" * 60)
    print(prof.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=10))
    
    # ========================================================================
    # 保存 Profiler 摘要到文件
    # ========================================================================
    summary_path = os.path.join(profile_dir, "profiler_summary.txt")
    with open(summary_path, "w") as f:
        f.write("GSM-8K 推理 Profiler 摘要\n")
        f.write("=" * 60 + "\n\n")
        
        # 写入配置信息
        f.write(f"配置:\n")
        f.write(f"  - Prompt 数量: {len(prompts)}\n")
        f.write(f"  - 最大生成 token 数: {sampling_params.max_tokens}\n")
        f.write(f"  - 采样温度: {sampling_params.temperature}\n")
        f.write(f"  - 忽略 EOS: {sampling_params.ignore_eos}\n\n")
        
        # 写入性能结果
        f.write(f"结果:\n")
        f.write(f"  - 总输出 token 数: {total_output_tokens}\n")
        f.write(f"  - 总耗时: {elapsed_time:.2f}s\n")
        f.write(f"  - 吞吐量: {total_output_tokens / elapsed_time:.2f} tokens/s\n\n")
        
        # 写入生成的文件列表
        f.write(f"生成的 Trace 文件:\n")
        f.write(f"  - Chrome Trace: {chrome_trace_path}\n")
        f.write(f"  - Stacks (CUDA): {stacks_path}\n")
        f.write(f"  - Stacks (CPU): {stacks_cpu_path}\n\n")
        
        # 写入详细的 profiler 统计
        f.write("Top 20 CUDA 操作:\n")
        f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
        
        f.write("\n\nTop 10 内存使用操作:\n")
        f.write(prof.key_averages().table(sort_by="self_cuda_memory_usage", row_limit=10))
    
    print(f"\nProfiler 摘要已保存到: {summary_path}")
    
    return results, elapsed_time, total_output_tokens


def main():
    """
    主函数: 执行 GSM-8K 推理基准测试的完整流程。
    
    流程:
        1. 配置参数
        2. 加载并扩展 prompt
        3. 初始化 LLM 引擎
        4. 执行推理并收集性能数据
        5. 输出结果统计
    """
    
    # ========================================================================
    # 配置参数定义
    # ========================================================================
    MODEL_PATH = "/data/Qwen3-8B"    # Qwen3-8B 模型路径
    NUM_PROMPTS = 16                  # 每批次 prompt 数量
    NUM_ROLLOUTS = 4                  # 每个 prompt 的 rollout 次数
    MAX_SEQ_LEN = 40               # 最大序列长度（4K 上下文）
    MAX_OUTPUT_TOKENS = 1024         # 每个请求最大生成 token 数
    TEMPERATURE = 0.7                 # 采样温度（非零以获得多样性）
    
    # 打印配置信息
    print("=" * 60)
    print("GSM-8K 推理基准测试 (mini-sglang)")
    print("=" * 60)
    print(f"\n配置参数:")
    print(f"  - 模型路径: {MODEL_PATH}")
    print(f"  - 每批次 prompt 数: {NUM_PROMPTS}")
    print(f"  - 每 prompt rollout 数: {NUM_ROLLOUTS}")
    print(f"  - 总请求数: {NUM_PROMPTS * NUM_ROLLOUTS}")
    print(f"  - 最大上下文长度: {MAX_SEQ_LEN}")
    print(f"  - 最大输出 token 数: {MAX_OUTPUT_TOKENS}")
    print(f"  - 采样温度: {TEMPERATURE}")
    print(f"  - 忽略 EOS: True")
    
    # ========================================================================
    # 步骤 1: 加载并扩展 prompt
    # ========================================================================
    prompts = load_gsm8k_prompts(NUM_PROMPTS)
    expanded_prompts, total_requests = expand_prompts_for_rollout(prompts, NUM_ROLLOUTS)
    
    # ========================================================================
    # 步骤 2: 初始化 LLM 推理引擎
    # ========================================================================
    print(f"\n正在初始化 LLM 引擎，模型路径: {MODEL_PATH}")
    
    llm = LLM(
        model_path=MODEL_PATH,           # 模型路径
        dtype=torch.bfloat16,            # 使用 bfloat16 精度（H100/A100 优化）
        max_seq_len_override=MAX_SEQ_LEN,  # 覆盖默认的最大序列长度
        max_extend_tokens=MAX_SEQ_LEN * 2,  # Prefill 预算（允许更长的输入）
        cuda_graph_max_bs=total_requests,   # CUDA Graph 最大批次大小
    )
    
    # ========================================================================
    # 步骤 3: 配置采样参数
    # ========================================================================
    sampling_params = SamplingParams(
        temperature=TEMPERATURE,    # 采样温度: 控制输出随机性
        ignore_eos=True,           # 忽略 EOS token: 强制生成到 max_tokens
        max_tokens=MAX_OUTPUT_TOKENS,  # 最大生成 token 数
    )
    
    # ========================================================================
    # 步骤 4: 执行推理并使用 profiler 收集性能数据
    # ========================================================================
    results, elapsed_time, total_tokens = run_inference_with_profiler(
        llm=llm,
        prompts=expanded_prompts,
        sampling_params=sampling_params,
        profile_dir="./gsm8k_profile",
    )
    
    # ========================================================================
    # 步骤 5: 打印最终结果统计
    # ========================================================================
    print("\n" + "=" * 60)
    print("最终结果")
    print("=" * 60)
    print(f"总请求数: {total_requests}")
    print(f"总输出 token 数: {total_tokens}")
    print(f"总耗时: {elapsed_time:.2f}s")
    print(f"吞吐量: {total_tokens / elapsed_time:.2f} tokens/s")
    print(f"平均每请求 token 数: {total_tokens / total_requests:.1f}")
    print(f"请求处理速度: {total_requests / elapsed_time:.2f} requests/s")
    
    # ========================================================================
    # 步骤 6: 展示部分推理结果示例
    # ========================================================================
    print("\n" + "=" * 60)
    print("示例输出 (每个 prompt 的第一个 rollout)")
    print("=" * 60)
    
    # 只展示前 3 个 prompt 的结果
    for i in range(min(3, NUM_PROMPTS)):
        idx = i * NUM_ROLLOUTS  # 获取每个 prompt 第一个 rollout 的索引
        print(f"\n--- Prompt {i+1} ---")
        print(f"问题: {prompts[i][:200]}...")  # 截断显示
        print(f"回答: {results[idx]['text'][:500]}...")  # 截断显示
        print(f"输出 token 数: {len(results[idx]['token_ids'])}")


# ============================================================================
# 程序入口
# ============================================================================
if __name__ == "__main__":
    main()
