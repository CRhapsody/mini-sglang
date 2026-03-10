#!/usr/bin/env python3
"""
GSM-8K 推理基准测试脚本 - 可配置版本
=====================================

本脚本提供了一个高度可配置的接口，用于在 GSM-8K 数据集上运行推理基准测试。
支持通过命令行参数自定义各种配置。

使用方法:
    # 使用默认配置运行
    python benchmark/gsm8k_config.py
    
    # 自定义配置运行
    python benchmark/gsm8k_config.py \
        --model /data/Qwen3-8B \
        --num-prompts 16 \
        --num-rollouts 4 \
        --max-seq-len 4096 \
        --max-tokens 1024 \
        --temperature 0.7

命令行参数:
    --model, -m         模型路径 (默认: /data/Qwen3-8B)
    --num-prompts, -n   每批次 prompt 数量 (默认: 16)
    --num-rollouts, -r  每个 prompt 的 rollout 次数 (默认: 4)
    --max-seq-len, -s   最大序列长度 (默认: 4096)
    --max-tokens, -t    最大输出 token 数 (默认: 1024)
    --temperature       采样温度 (默认: 0.7)
    --no-ignore-eos     不忽略 EOS token
    --profile-dir       Profiler 结果保存目录 (默认: ./gsm8k_profile)
    --no-profiler       禁用 torch.profiler
    --dtype             模型数据类型 (默认: bfloat16)
    --quiet, -q         减少输出详细程度
"""

import argparse
import os
import time
from dataclasses import dataclass
from typing import List, Tuple

import torch
from torch.profiler import ProfilerActivity, profile, record_function

# 检查 datasets 库是否可用
try:
    from datasets import load_dataset
except ImportError:
    raise ImportError("请安装 datasets 库: pip install datasets")

# 导入 mini-sglang 核心组件
from minisgl.core import SamplingParams  # 采样参数配置
from minisgl.llm import LLM              # LLM 推理引擎


# ============================================================================
# 配置类定义
# ============================================================================

@dataclass
class BenchmarkConfig:
    """
    基准测试配置类。
    
    使用 dataclass 装饰器自动生成 __init__、__repr__ 等方法，
    提供类型安全和清晰的配置管理。
    
    属性:
        model_path: 模型文件路径
        num_prompts: 每批次的 prompt 数量
        num_rollouts: 每个 prompt 的采样次数（rollout）
        max_seq_len: 最大序列长度（上下文窗口大小）
        max_tokens: 每个请求最大生成的 token 数量
        temperature: 采样温度，控制输出的随机性
        ignore_eos: 是否忽略 EOS token
        profile_dir: Profiler 输出目录
        enable_profiler: 是否启用 torch.profiler
        dtype: 模型计算精度
        verbose: 是否输出详细信息
    """
    model_path: str = "/data/Qwen3-8B"
    num_prompts: int = 16
    num_rollouts: int = 4
    max_seq_len: int = 4096  # 4K 上下文
    max_tokens: int = 1024
    temperature: float = 0.7
    ignore_eos: bool = True
    profile_dir: str = "./gsm8k_profile"
    enable_profiler: bool = True
    dtype: str = "bfloat16"
    verbose: bool = True
    
    @property
    def total_requests(self) -> int:
        """计算总请求数: prompts × rollouts"""
        return self.num_prompts * self.num_rollouts
    
    @property
    def torch_dtype(self) -> torch.dtype:
        """将字符串类型转换为 torch.dtype 枚举"""
        dtype_map = {
            "bfloat16": torch.bfloat16,  # Brain Float 16，H100/A100 优化
            "float16": torch.float16,     # 半精度浮点
            "float32": torch.float32,     # 单精度浮点
        }
        return dtype_map.get(self.dtype, torch.bfloat16)


# ============================================================================
# 命令行参数解析
# ============================================================================

def parse_args() -> BenchmarkConfig:
    """
    解析命令行参数并构建配置对象。
    
    使用 argparse 标准库处理命令行参数，支持：
    - 短选项 (-m, -n, -r 等)
    - 长选项 (--model, --num-prompts 等)
    - 默认值
    - 帮助信息
    
    返回:
        BenchmarkConfig: 解析后的配置对象
    """
    parser = argparse.ArgumentParser(
        description="GSM-8K 推理基准测试 (mini-sglang)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    # 模型相关参数
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="/data/Qwen3-8B",
        help="模型路径 (默认: /data/Qwen3-8B)"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="模型数据类型 (默认: bfloat16)"
    )
    
    # 批处理相关参数
    parser.add_argument(
        "--num-prompts", "-n",
        type=int,
        default=16,
        help="每批次 prompt 数量 (默认: 16)"
    )
    parser.add_argument(
        "--num-rollouts", "-r",
        type=int,
        default=4,
        help="每个 prompt 的 rollout 次数 (默认: 4)"
    )
    
    # 生成相关参数
    parser.add_argument(
        "--max-seq-len", "-s",
        type=int,
        default=4096,
        help="最大序列长度 (默认: 4096)"
    )
    parser.add_argument(
        "--max-tokens", "-t",
        type=int,
        default=1024,
        help="最大输出 token 数 (默认: 1024)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="采样温度 (默认: 0.7)"
    )
    parser.add_argument(
        "--no-ignore-eos",
        action="store_true",
        help="不忽略 EOS token (默认: 忽略 EOS)"
    )
    
    # Profiler 相关参数
    parser.add_argument(
        "--profile-dir",
        type=str,
        default="./gsm8k_profile",
        help="Profiler 结果保存目录 (默认: ./gsm8k_profile)"
    )
    parser.add_argument(
        "--no-profiler",
        action="store_true",
        help="禁用 torch.profiler (默认: 启用)"
    )
    
    # 输出控制参数
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="减少输出详细程度"
    )
    
    # 解析参数
    args = parser.parse_args()
    
    # 构建配置对象
    return BenchmarkConfig(
        model_path=args.model,
        num_prompts=args.num_prompts,
        num_rollouts=args.num_rollouts,
        max_seq_len=args.max_seq_len,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        ignore_eos=not args.no_ignore_eos,  # 注意取反
        profile_dir=args.profile_dir,
        enable_profiler=not args.no_profiler,  # 注意取反
        dtype=args.dtype,
        verbose=not args.quiet,  # 注意取反
    )


# ============================================================================
# 数据集加载和处理
# ============================================================================

def load_gsm8k_prompts(num_prompts: int, verbose: bool = True) -> List[str]:
    """
    从 HuggingFace 加载 GSM-8K 数据集并格式化为推理 prompt。
    
    GSM-8K (Grade School Math 8K) 数据集特点:
    - 包含约 8.5K 个小学数学应用题
    - 每个问题需要 2-8 步推理
    - 广泛用于评估 LLM 的数学推理能力
    
    参数:
        num_prompts: 需要加载的 prompt 数量
        verbose: 是否输出详细信息
    
    返回:
        List[str]: 格式化后的 prompt 列表
    """
    if verbose:
        print(f"正在加载 GSM-8K 数据集...")
    
    # 从 HuggingFace Hub 下载/加载数据集
    # 首次运行会自动下载并缓存到本地
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    
    prompts = []
    for i, item in enumerate(dataset):
        if i >= num_prompts:
            break
        
        # 提取问题文本
        question = item["question"]
        
        # 构建推理 prompt
        # 使用明确的指令格式引导模型进行逐步推理
        prompt = f"Please solve the following math problem step by step:\n\n{question}\n\nSolution:"
        prompts.append(prompt)
    
    if verbose:
        print(f"成功加载 {len(prompts)} 个 prompt")
    
    return prompts


def expand_prompts_for_rollout(
    prompts: List[str], 
    num_rollouts: int, 
    verbose: bool = True
) -> List[str]:
    """
    将 prompt 扩展为多次 rollout。
    
    Rollout 是强化学习中的概念，指对同一输入多次采样以获得不同输出。
    在 LLM 场景中，这允许我们：
    - 评估模型输出的多样性
    - 为 RLHF 训练生成候选回复
    - 通过多数投票提高准确率
    
    参数:
        prompts: 原始 prompt 列表
        num_rollouts: 每个 prompt 的 rollout 次数
        verbose: 是否输出详细信息
    
    返回:
        List[str]: 扩展后的 prompt 列表
    """
    expanded = []
    for prompt in prompts:
        # 将每个 prompt 重复 num_rollouts 次
        expanded.extend([prompt] * num_rollouts)
    
    if verbose:
        print(f"已将 {len(prompts)} 个 prompt 扩展为 {len(expanded)} 个请求 (x{num_rollouts} rollouts)")
    
    return expanded


# ============================================================================
# 推理执行
# ============================================================================

def run_inference(
    llm: LLM,
    prompts: List[str],
    sampling_params: SamplingParams,
    config: BenchmarkConfig,
) -> Tuple[List[dict], float, int]:
    """
    执行推理的主函数。
    
    根据配置决定是否使用 profiler 进行性能分析。
    
    参数:
        llm: LLM 推理引擎实例
        prompts: 待推理的 prompt 列表
        sampling_params: 采样参数
        config: 基准测试配置
    
    返回:
        Tuple[List[dict], float, int]: (结果列表, 耗时, 总 token 数)
    """
    # Warmup: 预热 GPU 和 CUDA 内核
    # 第一次推理会触发 JIT 编译等一次性开销
    if config.verbose:
        print("执行预热运行...")
    warmup_params = SamplingParams(temperature=0.1, max_tokens=16)
    llm.generate(["Warmup: What is 2+2?"], warmup_params)
    torch.cuda.synchronize()  # 确保预热完成
    
    # 根据配置选择是否使用 profiler
    if config.enable_profiler:
        return _run_with_profiler(llm, prompts, sampling_params, config)
    else:
        return _run_without_profiler(llm, prompts, sampling_params, config)


def _run_with_profiler(
    llm: LLM,
    prompts: List[str],
    sampling_params: SamplingParams,
    config: BenchmarkConfig,
) -> Tuple[List[dict], float, int]:
    """
    使用 torch.profiler 执行推理。
    
    torch.profiler 功能:
    - 记录 CPU/CUDA 操作的时间和调用关系
    - 分析内存分配和使用模式
    - 生成 TensorBoard 可视化文件
    - 支持多种分析视图（按操作、按时间线等）
    
    参数:
        llm: LLM 推理引擎
        prompts: prompt 列表
        sampling_params: 采样参数
        config: 配置对象
    
    返回:
        Tuple[List[dict], float, int]: (结果, 耗时, token 数)
    """
    # 创建输出目录
    os.makedirs(config.profile_dir, exist_ok=True)
    
    if config.verbose:
        print(f"\n开始使用 torch.profiler 进行推理...")
        print(f"Profiler 结果将保存到: {config.profile_dir}")
    
    # 配置并运行 profiler
    with profile(
        # 指定要分析的活动类型
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        
        # 调度策略配置
        schedule=torch.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        
        # TensorBoard 输出处理
        on_trace_ready=torch.profiler.tensorboard_trace_handler(config.profile_dir),
        
        # 启用详细分析选项
        record_shapes=True,     # 记录张量形状（用于分析内存）
        profile_memory=True,    # 分析内存分配
        with_stack=True,        # 记录 Python 调用栈
    ) as prof:
        
        # 使用 record_function 标记推理区间
        with record_function("gsm8k_inference"):
            start_time = time.perf_counter()
            results = llm.generate(prompts, sampling_params)
            torch.cuda.synchronize()
            elapsed_time = time.perf_counter() - start_time
        
        # 通知 profiler 完成当前步骤
        prof.step()
    
    # 统计输出 token 数
    total_output_tokens = sum(len(r["token_ids"]) for r in results)
    
    # 打印 profiler 摘要
    if config.verbose:
        print("\n" + "=" * 60)
        print("Profiler 摘要 (Top 20 CUDA 操作):")
        print("=" * 60)
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
    
    # 保存摘要到文件
    _save_profiler_summary(prof, config, len(prompts), sampling_params, 
                           elapsed_time, total_output_tokens)
    
    return results, elapsed_time, total_output_tokens


def _run_without_profiler(
    llm: LLM,
    prompts: List[str],
    sampling_params: SamplingParams,
    config: BenchmarkConfig,
) -> Tuple[List[dict], float, int]:
    """
    不使用 profiler 执行推理。
    
    适用于只需要基本性能数据而不需要详细分析的场景。
    开销更小，速度更快。
    
    参数:
        llm: LLM 推理引擎
        prompts: prompt 列表
        sampling_params: 采样参数
        config: 配置对象
    
    返回:
        Tuple[List[dict], float, int]: (结果, 耗时, token 数)
    """
    if config.verbose:
        print(f"\n开始推理 (profiler 已禁用)...")
    
    # 计时并执行推理
    start_time = time.perf_counter()
    results = llm.generate(prompts, sampling_params)
    torch.cuda.synchronize()
    elapsed_time = time.perf_counter() - start_time
    
    # 统计 token 数
    total_output_tokens = sum(len(r["token_ids"]) for r in results)
    
    return results, elapsed_time, total_output_tokens


def _save_profiler_summary(
    prof,
    config: BenchmarkConfig,
    num_prompts: int,
    sampling_params: SamplingParams,
    elapsed_time: float,
    total_tokens: int,
):
    """
    将 profiler 摘要保存到文本文件。
    
    保存的信息包括:
    - 配置参数
    - 性能统计
    - Top CUDA 操作列表
    
    参数:
        prof: torch.profiler.profile 实例
        config: 配置对象
        num_prompts: prompt 数量
        sampling_params: 采样参数
        elapsed_time: 总耗时
        total_tokens: 总 token 数
    """
    summary_path = os.path.join(config.profile_dir, "profiler_summary.txt")
    
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("GSM-8K 推理 Profiler 摘要\n")
        f.write("=" * 60 + "\n\n")
        
        # 配置信息
        f.write("配置:\n")
        f.write(f"  - 模型: {config.model_path}\n")
        f.write(f"  - Prompt 数量: {config.num_prompts}\n")
        f.write(f"  - Rollout 次数: {config.num_rollouts}\n")
        f.write(f"  - 总请求数: {num_prompts}\n")
        f.write(f"  - 最大序列长度: {config.max_seq_len}\n")
        f.write(f"  - 最大输出 token: {sampling_params.max_tokens}\n")
        f.write(f"  - 采样温度: {sampling_params.temperature}\n")
        f.write(f"  - 忽略 EOS: {sampling_params.ignore_eos}\n\n")
        
        # 性能结果
        f.write("结果:\n")
        f.write(f"  - 总输出 token 数: {total_tokens}\n")
        f.write(f"  - 总耗时: {elapsed_time:.2f}s\n")
        f.write(f"  - 吞吐量: {total_tokens / elapsed_time:.2f} tokens/s\n\n")
        
        # Profiler 详细统计
        f.write("Top 20 CUDA 操作:\n")
        f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
    
    if config.verbose:
        print(f"\nProfiler 摘要已保存到: {summary_path}")


# ============================================================================
# 结果输出
# ============================================================================

def print_results(
    config: BenchmarkConfig,
    results: List[dict],
    prompts: List[str],
    elapsed_time: float,
    total_tokens: int,
):
    """
    打印基准测试结果。
    
    输出内容:
    - 配置参数摘要
    - 性能统计（吞吐量、延迟等）
    - 示例输出（可选）
    
    参数:
        config: 配置对象
        results: 推理结果列表
        prompts: 原始 prompt 列表
        elapsed_time: 总耗时
        total_tokens: 总 token 数
    """
    print("\n" + "=" * 60)
    print("最终结果")
    print("=" * 60)
    
    # 配置摘要
    print(f"配置:")
    print(f"  - 模型: {config.model_path}")
    print(f"  - Prompt 数量: {config.num_prompts}")
    print(f"  - Rollout 次数: {config.num_rollouts}")
    print(f"  - 最大序列长度: {config.max_seq_len}")
    print(f"  - 忽略 EOS: {config.ignore_eos}")
    print()
    
    # 性能统计
    print(f"性能:")
    print(f"  - 总请求数: {config.total_requests}")
    print(f"  - 总输出 token 数: {total_tokens}")
    print(f"  - 总耗时: {elapsed_time:.2f}s")
    print(f"  - 吞吐量: {total_tokens / elapsed_time:.2f} tokens/s")
    print(f"  - 平均每请求 token 数: {total_tokens / config.total_requests:.1f}")
    print(f"  - 请求处理速度: {config.total_requests / elapsed_time:.2f} requests/s")
    
    # 示例输出（仅在 verbose 模式下）
    if config.verbose:
        print("\n" + "=" * 60)
        print("示例输出 (每个 prompt 的第一个 rollout)")
        print("=" * 60)
        
        # 获取原始（未扩展）的 prompt 列表
        original_prompts = prompts[::config.num_rollouts][:3]  # 每隔 rollout 数取一个
        
        for i, prompt in enumerate(original_prompts):
            idx = i * config.num_rollouts  # 第一个 rollout 的索引
            print(f"\n--- Prompt {i+1} ---")
            print(f"问题: {prompt[:200]}...")
            print(f"回答: {results[idx]['text'][:500]}...")
            print(f"输出 token 数: {len(results[idx]['token_ids'])}")


# ============================================================================
# 主函数
# ============================================================================

def main():
    """
    主函数: 执行完整的基准测试流程。
    
    流程:
        1. 解析命令行参数
        2. 打印配置信息
        3. 加载并扩展数据集
        4. 初始化 LLM 引擎
        5. 配置采样参数
        6. 执行推理
        7. 输出结果
    """
    # Step 1: 解析命令行参数
    config = parse_args()
    
    # Step 2: 打印配置信息
    if config.verbose:
        print("=" * 60)
        print("GSM-8K 推理基准测试 (mini-sglang)")
        print("=" * 60)
        print(f"\n配置参数:")
        print(f"  - 模型: {config.model_path}")
        print(f"  - 每批次 prompt 数: {config.num_prompts}")
        print(f"  - 每 prompt rollout 数: {config.num_rollouts}")
        print(f"  - 总请求数: {config.total_requests}")
        print(f"  - 最大上下文长度: {config.max_seq_len}")
        print(f"  - 最大输出 token 数: {config.max_tokens}")
        print(f"  - 采样温度: {config.temperature}")
        print(f"  - 忽略 EOS: {config.ignore_eos}")
        print(f"  - Profiler 启用: {config.enable_profiler}")
    
    # Step 3: 加载并扩展 prompt
    prompts = load_gsm8k_prompts(config.num_prompts, config.verbose)
    expanded_prompts = expand_prompts_for_rollout(
        prompts, config.num_rollouts, config.verbose
    )
    
    # Step 4: 初始化 LLM 引擎
    if config.verbose:
        print(f"\n正在初始化 LLM 引擎，模型路径: {config.model_path}")
    
    llm = LLM(
        model_path=config.model_path,              # 模型路径
        dtype=config.torch_dtype,                  # 计算精度
        max_seq_len_override=config.max_seq_len,   # 最大序列长度
        max_extend_tokens=config.max_seq_len * 2,  # Prefill 预算
        cuda_graph_max_bs=config.total_requests,   # CUDA Graph 批次大小
    )
    
    # Step 5: 配置采样参数
    sampling_params = SamplingParams(
        temperature=config.temperature,   # 采样温度
        ignore_eos=config.ignore_eos,    # 是否忽略 EOS
        max_tokens=config.max_tokens,    # 最大生成长度
    )
    
    # Step 6: 执行推理
    results, elapsed_time, total_tokens = run_inference(
        llm=llm,
        prompts=expanded_prompts,
        sampling_params=sampling_params,
        config=config,
    )
    
    # Step 7: 输出结果
    print_results(config, results, expanded_prompts, elapsed_time, total_tokens)


# ============================================================================
# 程序入口
# ============================================================================
if __name__ == "__main__":
    main()
