"""
INT8 动态量化脚本
将 OPUS-MT 中文到英文模型量化为 INT8 动态精度
动态量化：权重在推理时动态量化，激活值在运行时量化
特点：对精度影响较小，推理速度提升明显
"""

import torch
import torch.nn as nn
from transformers import MarianMTModel, MarianTokenizer, MarianConfig
import os
import json

# 配置路径
MODEL_DIR = "opus-mt-zh-en"
OUTPUT_DIR = "quantized_models/int8_dynamic"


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


def quantize_int8_dynamic():
    print("=" * 60)
    print("INT8 动态量化演示")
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

    # INT8 动态量化
    print("\n执行 INT8 动态量化...")
    print("  说明: 权重在推理时动态量化，激活值在运行时量化")

    # 动态量化
    model_int8 = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8
    )

    # 计算量化后大小（INT8 是 4 倍压缩）
    int8_size_mb = original_size_mb / 4
    print(f"  量化后大小（理论值）: {int8_size_mb:.2f} MB")
    print(f"  压缩率（理论值）: {original_size_mb / int8_size_mb:.2f}x")

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 保存原始模型（量化在推理时动态应用）
    print(f"\n保存模型到 {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR, safe_serialization=False)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # 保存量化信息
    quant_info = {
        "quantization_type": "int8_dynamic",
        "description": "INT8 动态量化",
        "method": "权重在推理时动态量化，激活值在运行时量化",
        "quantized_layers": ["nn.Linear"],
        "inference_quantize": True,
        "original_dtype": "float32",
        "quantized_dtype": "qint8",
        "compression_ratio": 4.0,
        "original_size_mb": round(original_size_mb, 2),
        "quantized_size_mb": round(int8_size_mb, 2),
        "note": "保存的是 FP32 模型，量化在推理时自动应用"
    }
    with open(os.path.join(OUTPUT_DIR, "quant_info.json"), "w", encoding="utf-8") as f:
        json.dump(quant_info, f, indent=2, ensure_ascii=False)

    # 测试翻译（使用量化后的模型）
    print("\n测试翻译功能（动态量化）...")
    src_text = ["你好，世界！"]
    inputs = tokenizer(src_text, return_tensors="pt", padding=True)
    with torch.no_grad():
        generated_ids = model_int8.generate(**inputs)
    result = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    print(f"  输入: {src_text[0]}")
    print(f"  输出: {result[0]}")

    # 验证量化
    print("\n验证量化结果:")
    quantized_count = 0
    for name, module in model_int8.named_modules():
        if isinstance(module, nn.quantized.dynamic.Linear):
            quantized_count += 1
    print(f"  量化层数量: {quantized_count}")

    print("\nINT8 动态量化完成!")
    print(f"  原始大小: {original_size_mb:.2f} MB")
    print(f"  理论压缩后大小: {int8_size_mb:.2f} MB")
    print(f"  输出目录: {OUTPUT_DIR}")

    return {
        "original_size": original_size_mb,
        "int8_size": int8_size_mb,
        "compression_ratio": 4.0
    }


if __name__ == "__main__":
    quantize_int8_dynamic()
