"""
量化模型评估脚本（改进版）
对比不同量化方法的翻译质量、推理速度和模型大小
支持加载 .pt 格式的原始模型，并在推理时应用量化
"""

import torch
import torch.nn as nn
import time
import json
import os
import numpy as np
from transformers import MarianMTModel, MarianTokenizer, MarianConfig
from datetime import datetime

# 配置
TEST_DATA_PATH = "test_data/zh_en_test.json"
MODEL_DIRS = {
    "FP32 (原始)": "opus-mt-zh-en",
    "FP16": "quantized_models/fp16",
    "INT8 动态": "quantized_models/int8_dynamic",
    "INT4": "quantized_models/int4",
}

# 测试配置
WARMUP_RUNS = 2
BENCHMARK_RUNS = 5
MAX_LENGTH = 128


def load_test_data():
    """加载测试数据"""
    with open(TEST_DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def check_bitsandbytes():
    """检查 bitsandbytes 是否可用"""
    try:
        import bitsandbytes as bnb
        try:
            version = bnb.__version__
        except AttributeError:
            version = "unknown (bitsandbytes-windows)"
        print(f"    bitsandbytes 版本: {version}")
        return True
    except ImportError:
        print("    警告: bitsandbytes 未安装")
        return False


def load_model(model_dir, quantize_type=None):
    """
    加载模型 - 支持多种格式和量化
    quantize_type: None, 'int8_dynamic', 'int4', 'fp16'
    """
    tokenizer = MarianTokenizer.from_pretrained(model_dir)

    # 检查模型文件格式
    pt_file = os.path.join(model_dir, "model.pt")
    safetensors_file = os.path.join(model_dir, "model.safetensors")
    bin_file = os.path.join(model_dir, "pytorch_model.bin")
    config_file = os.path.join(model_dir, "config.json")

    # 加载配置
    with open(config_file, "r", encoding="utf-8") as f:
        config_dict = json.load(f)

    # 移除 quantization_config（如果存在）
    if "quantization_config" in config_dict:
        del config_dict["quantization_config"]

    config = MarianConfig(**config_dict)

    # 根据量化类型选择加载方式
    if quantize_type == 'int4':
        # INT4 需要 bitsandbytes，在加载时配置量化
        has_bnb = check_bitsandbytes()
        if has_bnb:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            print(f"    使用 bitsandbytes 加载 INT4 量化模型...")
            model = MarianMTModel.from_pretrained(
                model_dir,
                quantization_config=quantization_config,
                device_map="cpu",
                low_cpu_mem_usage=True
            )
            model.eval()
            return model, tokenizer
        else:
            print(f"    警告: bitsandbytes 不可用，回退到 FP16...")
            quantize_type = 'fp16'

    # 非 INT4 量化的加载逻辑
    if os.path.exists(pt_file):
        print(f"    加载 .pt 格式模型...")
        state_dict = torch.load(pt_file, map_location="cpu")
        model = MarianMTModel(config)
        model.load_state_dict(state_dict, strict=False)
    elif os.path.exists(safetensors_file):
        print(f"    加载 safetensors 格式模型...")
        model = MarianMTModel.from_pretrained(model_dir)
    elif os.path.exists(bin_file):
        print(f"    加载 .bin 格式模型...")
        state_dict = torch.load(bin_file, map_location="cpu")
        model = MarianMTModel(config)
        model.load_state_dict(state_dict, strict=False)
    else:
        print(f"    使用 from_pretrained 加载...")
        model = MarianMTModel.from_pretrained(model_dir)

    # 应用量化
    if quantize_type == 'int8_dynamic':
        print(f"    应用 INT8 动态量化...")
        model = torch.quantization.quantize_dynamic(
            model, {nn.Linear}, dtype=torch.qint8
        )
    elif quantize_type == 'fp16':
        print(f"    转换为 FP16...")
        model = model.half()

    model.eval()
    return model, tokenizer


def calculate_bleu(references, hypotheses):
    """计算 BLEU 分数"""
    def get_ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

    def precision(reference, hypothesis, n):
        ref_ngrams = set(get_ngrams(reference, n))
        hyp_ngrams = get_ngrams(hypothesis, n)
        if not hyp_ngrams:
            return 0
        matches = sum(1 for ng in hyp_ngrams if ng in ref_ngrams)
        return matches / len(hyp_ngrams)

    def tokenize(text):
        return text.lower().split()

    scores = []
    for ref, hyp in zip(references, hypotheses):
        ref_tokens = tokenize(ref)
        hyp_tokens = tokenize(hyp)

        p1 = precision(ref_tokens, hyp_tokens, 1)
        p2 = precision(ref_tokens, hyp_tokens, 2)
        p3 = precision(ref_tokens, hyp_tokens, 3)
        p4 = precision(ref_tokens, hyp_tokens, 4)

        if min(p1, p2, p3, p4) > 0:
            geo_mean = np.exp(np.mean([np.log(p1), np.log(p2), np.log(p3), np.log(p4)]))
        else:
            geo_mean = 0

        ref_len = len(ref_tokens)
        hyp_len = len(hyp_tokens)
        bp = 1 if hyp_len <= ref_len else np.exp(1 - ref_len / hyp_len)

        bleu = bp * geo_mean * 100
        scores.append(bleu)

    return np.mean(scores)


def calculate_chrf(references, hypotheses):
    """计算 chrF 分数"""
    def get_char_ngrams(text, n):
        text = text.replace(" ", "")
        return [text[i:i+n] for i in range(len(text)-n+1)]

    def char_precision(ref, hyp, n):
        ref_ngrams = set(get_char_ngrams(ref, n))
        hyp_ngrams = get_char_ngrams(hyp, n)
        if not hyp_ngrams:
            return 0
        matches = sum(1 for ng in hyp_ngrams if ng in ref_ngrams)
        return matches / len(hyp_ngrams)

    scores = []
    for ref, hyp in zip(references, hypotheses):
        ps = [char_precision(ref, hyp, n) for n in range(1, 7)]
        ps = [p for p in ps if p > 0]
        if ps:
            score = np.exp(np.mean([np.log(p) for p in ps])) * 100
        else:
            score = 0
        scores.append(score)

    return np.mean(scores)


def calculate_ter(references, hypotheses):
    """计算 TER 分数"""
    def edit_distance(ref, hyp):
        ref = ref.split()
        hyp = hyp.split()
        m, n = len(ref), len(hyp)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if ref[i-1] == hyp[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1]) + 1

        return dp[m][n]

    scores = []
    for ref, hyp in zip(references, hypotheses):
        ed = edit_distance(ref, hyp)
        ref_len = len(ref.split())
        ter = (ed / ref_len) * 100 if ref_len > 0 else 0
        scores.append(ter)

    return np.mean(scores)


def translate_batch(model, tokenizer, texts, max_length=128):
    """批量翻译"""
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_length=max_length)
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)


def measure_inference_time(model, tokenizer, texts, warmup=2, runs=5):
    """测量推理时间"""
    # 预热
    for _ in range(warmup):
        _ = translate_batch(model, tokenizer, texts[:2])

    # 正式测量
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        _ = translate_batch(model, tokenizer, texts)
        end = time.perf_counter()
        times.append(end - start)

    return {
        "mean_ms": np.mean(times) * 1000,
        "std_ms": np.std(times) * 1000,
        "min_ms": np.min(times) * 1000,
        "max_ms": np.max(times) * 1000,
        "mean_per_sample_ms": np.mean(times) * 1000 / len(texts),
    }


def get_model_size(model_dir):
    """获取模型大小"""
    if not os.path.exists(model_dir):
        return 0
    total_size = 0
    for root, dirs, files in os.walk(model_dir):
        for file in files:
            filepath = os.path.join(root, file)
            total_size += os.path.getsize(filepath)
    return total_size / (1024 * 1024)  # MB


def get_model_dtype(model):
    """获取模型数据类型"""
    return str(next(model.parameters()).dtype)


def evaluate_model(model_dir, test_data, name="Model", quantize_type=None):
    """评估单个模型"""
    print(f"\n{'='*60}")
    print(f"评估: {name}")
    print(f"模型路径: {model_dir}")
    if quantize_type:
        print(f"量化类型: {quantize_type}")
    print(f"{'='*60}")

    # 检查模型是否存在
    if not os.path.exists(model_dir):
        print(f"警告: 模型目录不存在 - {model_dir}")
        return None

    # 加载模型
    print("加载模型...")
    try:
        model, tokenizer = load_model(model_dir, quantize_type)
    except Exception as e:
        print(f"加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None

    # 模型信息
    model_size = get_model_size(model_dir)
    model_dtype = get_model_dtype(model)
    total_params = sum(p.numel() for p in model.parameters())

    print(f"\n模型信息:")
    print(f"  参数量: {total_params / 1e6:.2f}M")
    print(f"  模型大小: {model_size:.2f} MB")
    print(f"  数据类型: {model_dtype}")

    # 准备测试文本
    src_texts = [item["zh"] for item in test_data]
    ref_texts = [item["en"] for item in test_data]

    # 翻译
    print("\n翻译测试数据...")
    hyp_texts = translate_batch(model, tokenizer, src_texts)

    # 计算翻译质量指标
    print("计算翻译质量指标...")
    bleu = calculate_bleu(ref_texts, hyp_texts)
    chrf = calculate_chrf(ref_texts, hyp_texts)
    ter = calculate_ter(ref_texts, hyp_texts)

    # 推理速度
    print("测量推理速度...")
    inference_time = measure_inference_time(
        model, tokenizer, src_texts,
        warmup=WARMUP_RUNS,
        runs=BENCHMARK_RUNS
    )

    # 整理结果
    results = {
        "name": name,
        "model_dir": model_dir,
        "dtype": model_dtype,
        "params_m": round(total_params / 1e6, 2),
        "size_mb": round(model_size, 2),
        "bleu": round(bleu, 2),
        "chrf": round(chrf, 2),
        "ter": round(ter, 2),
        "inference_time_ms": round(inference_time["mean_ms"], 2),
        "inference_time_per_sample_ms": round(inference_time["mean_per_sample_ms"], 2),
        "num_samples": len(test_data),
    }

    # 打印结果
    print(f"\n结果:")
    print(f"  BLEU: {results['bleu']:.2f}")
    print(f"  chrF: {results['chrf']:.2f}")
    print(f"  TER:  {results['ter']:.2f}")
    print(f"  推理时间 (batch): {results['inference_time_ms']:.2f} ms")
    print(f"  推理时间 (单句): {results['inference_time_per_sample_ms']:.2f} ms")

    # 打印翻译样例
    print(f"\n翻译样例:")
    for i in range(min(3, len(test_data))):
        print(f"  [{i+1}] 输入: {test_data[i]['zh']}")
        print(f"      参考: {test_data[i]['en']}")
        print(f"      输出: {hyp_texts[i]}")
        print()

    return results


def main():
    print("=" * 70)
    print("量化模型评估工具 - 对比不同量化方法的指标和性能")
    print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # 加载测试数据
    print(f"\n加载测试数据: {TEST_DATA_PATH}")
    test_data = load_test_data()
    print(f"测试样本数: {len(test_data)}")

    # 定义评估配置（模型目录和量化类型）
    eval_configs = [
        ("FP32 (原始)", "opus-mt-zh-en", None),
        ("FP16", "quantized_models/fp16", None),  # 已经是 FP16
        ("INT8 动态", "quantized_models/int8_dynamic", 'int8_dynamic'),
        ("INT4 (FP16回退)", "quantized_models/int4", 'int4'),
    ]

    # 评估每个模型
    all_results = []
    for name, model_dir, quantize_type in eval_configs:
        result = evaluate_model(model_dir, test_data, name, quantize_type)
        if result:
            all_results.append(result)

    # 对比分析
    if len(all_results) >= 2:
        print("\n" + "=" * 70)
        print("对比分析")
        print("=" * 70)

        # 以第一个模型（FP32）作为基准
        baseline = all_results[0]

        print(f"\n基准模型: {baseline['name']}")
        print(f"\n{'模型':<18} {'精度':>12} {'大小(MB)':>10} {'BLEU':>8} {'chrF':>8} {'TER':>8} {'时间(ms)':>10}")
        print("-" * 85)

        for r in all_results:
            print(f"{r['name']:<18} {r['dtype']:>12} {r['size_mb']:>10.2f} {r['bleu']:>8.2f} "
                  f"{r['chrf']:>8.2f} {r['ter']:>8.2f} {r['inference_time_ms']:>10.2f}")

        # 计算相对变化
        print(f"\n相对变化 (相对于 {baseline['name']}):")
        print(f"{'模型':<18} {'大小变化':>12} {'BLEU变化':>10} {'chrF变化':>10} {'TER变化':>10} {'时间变化':>12}")
        print("-" * 85)

        for r in all_results:
            if r['name'] != baseline['name']:
                size_diff = ((r['size_mb'] / baseline['size_mb']) - 1) * 100
                bleu_diff = r['bleu'] - baseline['bleu']
                chrf_diff = r['chrf'] - baseline['chrf']
                ter_diff = r['ter'] - baseline['ter']
                time_diff = ((r['inference_time_ms'] / baseline['inference_time_ms']) - 1) * 100

                print(f"{r['name']:<18} {size_diff:>+11.1f}% {bleu_diff:>+9.2f} "
                      f"{chrf_diff:>+9.2f} {ter_diff:>+9.2f} {time_diff:>+11.1f}%")

        # 保存结果
        output_file = f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump({
                "test_date": datetime.now().isoformat(),
                "test_samples": len(test_data),
                "results": all_results
            }, f, indent=2, ensure_ascii=False)

        print(f"\n结果已保存到: {output_file}")

        # 打印总结
        print("\n" + "=" * 70)
        print("总结")
        print("=" * 70)
        print("""
注意：
1. FP16 在 CPU 环境下推理可能比 FP32 慢（CPU 无原生 FP16 加速）
2. INT8 动态量化在推理时动态量化权重，理论上有 4x 压缩
3. INT4 需要 bitsandbytes 库，当前环境未安装，回退到 FP16
4. 翻译质量指标（BLEU/chrF/TER）在小数据集上可能波动较大
        """)

    print("\n评估完成!")


if __name__ == "__main__":
    main()
