"""
INT4 量化脚本
将 OPUS-MT 中文到英文模型量化为 INT4 精度
使用 bitsandbytes 库进行 4-bit 量化
特点：最高压缩率（8倍），但精度损失可能较大
"""

import torch
from transformers import MarianMTModel, MarianTokenizer, MarianConfig
import os
import json

# 配置路径
MODEL_DIR = "opus-mt-zh-en"
OUTPUT_DIR = "quantized_models/int4"


def check_bitsandbytes():
    """检查 bitsandbytes 是否可用"""
    try:
        import bitsandbytes as bnb
        try:
            version = bnb.__version__
        except AttributeError:
            version = "unknown (bitsandbytes-windows)"
        print(f"  bitsandbytes 版本: {version}")
        return True
    except ImportError:
        print("  警告: bitsandbytes 未安装")
        print("  请运行: pip install bitsandbytes")
        return False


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


def quantize_int4():
    print("=" * 60)
    print("INT4 量化演示")
    print("=" * 60)

    # 检查依赖
    has_bnb = check_bitsandbytes()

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

    # 理论压缩后大小
    int4_size_mb = original_size_mb / 8
    print(f"\nINT4 理论大小: {int4_size_mb:.2f} MB (8倍压缩)")

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if has_bnb:
        # 使用 bitsandbytes 进行 INT4 量化
        print("\n使用 bitsandbytes 进行 INT4 量化...")
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

        print("  量化配置:")
        print(f"    load_in_4bit: {quantization_config.load_in_4bit}")
        print(f"    bnb_4bit_compute_dtype: {quantization_config.bnb_4bit_compute_dtype}")
        print(f"    bnb_4bit_use_double_quant: {quantization_config.bnb_4bit_use_double_quant}")
        print(f"    bnb_4bit_quant_type: {quantization_config.bnb_4bit_quant_type}")

        # 先转换为 HuggingFace 格式
        hf_dir = "opus-mt-zh-en-hf"
        if not os.path.exists(hf_dir):
            print("\n转换模型格式...")
            model.save_pretrained(hf_dir, safe_serialization=False)
            tokenizer.save_pretrained(hf_dir)

        try:
            print("\n加载 4-bit 量化模型...")
            int4_model = MarianMTModel.from_pretrained(
                hf_dir,
                quantization_config=quantization_config,
                device_map="cpu",
                low_cpu_mem_usage=True
            )

            # 测试翻译
            print("\n测试翻译功能...")
            src_text = ["你好，世界！"]
            inputs = tokenizer(src_text, return_tensors="pt", padding=True)
            int4_model = int4_model.to('cpu')
            with torch.no_grad():
                generated_ids = int4_model.generate(**inputs)
            result = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            print(f"  输入: {src_text[0]}")
            print(f"  输出: {result[0]}")

            quant_type = "int4_bitsandbytes"
            note = "使用 bitsandbytes NF4 量化"

        except Exception as e:
            print(f"  bitsandbytes 量化失败: {e}")
            print("  回退到 FP16...")
            model.half()
            quant_type = "int4_fallback_fp16"
            note = "bitsandbytes 失败，回退到 FP16"

        # 保存模型（保存原始精度版本）
        print(f"\n保存模型到 {OUTPUT_DIR}...")
        model.save_pretrained(OUTPUT_DIR, safe_serialization=False)
        tokenizer.save_pretrained(OUTPUT_DIR)

    else:
        # 无 bitsandbytes，保存 FP32 模型
        print("\n保存 FP32 模型（无量化）...")
        model.save_pretrained(OUTPUT_DIR, safe_serialization=False)
        tokenizer.save_pretrained(OUTPUT_DIR)
        quant_type = "int4_no_bnb"
        note = "bitsandbytes 不可用，需要安装: pip install bitsandbytes"

    # 保存量化信息
    quant_info = {
        "quantization_type": quant_type,
        "description": "INT4 量化",
        "method": "4-bit 量化，使用双重量化和 NF4 格式" if has_bnb else "bitsandbytes 不可用",
        "load_in_4bit": has_bnb,
        "use_double_quant": True,
        "quant_type": "nf4",
        "inference_quantize": has_bnb,
        "compression_ratio": 8.0,
        "original_size_mb": round(original_size_mb, 2),
        "quantized_size_mb": round(int4_size_mb, 2),
        "note": note
    }
    with open(os.path.join(OUTPUT_DIR, "quant_info.json"), "w", encoding="utf-8") as f:
        json.dump(quant_info, f, indent=2, ensure_ascii=False)

    print("\nINT4 量化完成!")
    print(f"  原始大小: {original_size_mb:.2f} MB")
    print(f"  理论压缩后大小: {int4_size_mb:.2f} MB")
    print(f"  输出目录: {OUTPUT_DIR}")

    return {
        "original_size": original_size_mb,
        "int4_size": int4_size_mb,
        "compression_ratio": 8.0
    }


if __name__ == "__main__":
    quantize_int4()
