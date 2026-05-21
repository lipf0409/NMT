"""
FP16 量化脚本
将 OPUS-MT 中文到英文模型量化为 FP16 半精度
这是最简单的量化方法，几乎不影响精度，但能显著减少模型大小
"""

import torch
from transformers import MarianMTModel, MarianTokenizer, MarianConfig
import os
import json

# 配置路径
MODEL_DIR = "opus-mt-zh-en"
OUTPUT_DIR = "quantized_models/fp16"


def load_model():
    """加载原始模型"""
    print("加载分词器...")
    tokenizer = MarianTokenizer.from_pretrained(MODEL_DIR)

    print("加载模型配置...")
    with open(os.path.join(MODEL_DIR, "config.json"), "r", encoding="utf-8") as f:
        config_dict = json.load(f)
    config = MarianConfig(**config_dict)

    print("加载模型权重...")
    state_dict = torch.load(os.path.join(MODEL_DIR, "model.pt"), map_location="cpu")

    print("创建模型...")
    model = MarianMTModel(config)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    return model, tokenizer


def quantize_fp16():
    print("=" * 60)
    print("FP16 量化演示")
    print("=" * 60)

    # 加载原始模型
    model, tokenizer = load_model()

    # 打印原始模型信息
    print("\n原始模型信息 (FP32):")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {total_params / 1e6:.2f}M")

    # 计算原始模型大小
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    original_size_mb = param_size / (1024 * 1024)
    print(f"  模型大小: {original_size_mb:.2f} MB")
    print(f"  数据类型: {next(model.parameters()).dtype}")

    # FP16 量化
    print("\n执行 FP16 量化...")
    model_fp16 = model.half()
    print(f"  量化后数据类型: {next(model_fp16.parameters()).dtype}")

    # 计算量化后大小
    param_size_fp16 = sum(p.numel() * p.element_size() for p in model_fp16.parameters())
    fp16_size_mb = param_size_fp16 / (1024 * 1024)
    print(f"  量化后大小: {fp16_size_mb:.2f} MB")
    print(f"  压缩率: {original_size_mb / fp16_size_mb:.2f}x")

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 保存 FP16 模型
    print(f"\n保存模型到 {OUTPUT_DIR}...")
    model_fp16.save_pretrained(OUTPUT_DIR, safe_serialization=False)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # 保存量化信息
    quant_info = {
        "quantization_type": "fp16",
        "description": "FP16 半精度量化",
        "method": "将 FP32 转换为 FP16",
        "original_dtype": "float32",
        "quantized_dtype": "float16",
        "compression_ratio": round(original_size_mb / fp16_size_mb, 2),
        "original_size_mb": round(original_size_mb, 2),
        "quantized_size_mb": round(fp16_size_mb, 2)
    }
    with open(os.path.join(OUTPUT_DIR, "quant_info.json"), "w", encoding="utf-8") as f:
        json.dump(quant_info, f, indent=2, ensure_ascii=False)

    # 测试翻译
    print("\n测试翻译功能...")
    src_text = ["你好，世界！"]
    inputs = tokenizer(src_text, return_tensors="pt", padding=True)
    with torch.no_grad():
        generated_ids = model_fp16.generate(**inputs)
    result = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    print(f"  输入: {src_text[0]}")
    print(f"  输出: {result[0]}")

    print("\nFP16 量化完成!")
    print(f"  原始大小: {original_size_mb:.2f} MB")
    print(f"  FP16 大小: {fp16_size_mb:.2f} MB")
    print(f"  输出目录: {OUTPUT_DIR}")

    return {
        "original_size": original_size_mb,
        "fp16_size": fp16_size_mb,
        "compression_ratio": original_size_mb / fp16_size_mb
    }


if __name__ == "__main__":
    quantize_fp16()
