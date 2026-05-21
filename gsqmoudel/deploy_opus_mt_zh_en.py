#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
opus-mt-zh-en 离线部署脚本
功能：加载本地 .pt 模型进行中文到英文的翻译

使用方法:
    python deploy_opus_mt_zh_en.py                    # 交互式翻译
    python deploy_opus_mt_zh_en.py --batch file.txt   # 批量翻译文件
    python deploy_opus_mt_zh_en.py --serve            # 启动HTTP服务
    python deploy_opus_mt_zh_en.py --quantized        # 使用 INT4 量化模型
"""

import os
import sys
import argparse
import torch
from transformers import MarianMTModel, MarianTokenizer

# 模型配置
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "opus-mt-zh-en")
MODEL_PT_PATH = os.path.join(MODEL_DIR, "model.pt")
TOKENIZER_DIR = MODEL_DIR  # tokenizer 文件夹

# 量化模型配置
QUANTIZED_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quantized_models", "int4")

# 全局变量
model = None
tokenizer = None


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
        print("  请运行: pip install bitsandbytes (Linux) 或 pip install bitsandbytes-windows (Windows)")
        return False


def load_quantized_model():
    """加载 INT4 量化模型"""
    global model, tokenizer

    has_bnb = check_bitsandbytes()
    if not has_bnb:
        print("[错误] 需要 bitsandbytes 才能加载量化模型")
        print("请安装: pip install bitsandbytes-windows")
        sys.exit(1)

    from transformers import BitsAndBytesConfig

    print(f"正在加载量化模型 from: {QUANTIZED_MODEL_DIR}")

    # 检查必要文件
    if not os.path.exists(QUANTIZED_MODEL_DIR):
        print(f"[错误] 量化模型目录不存在: {QUANTIZED_MODEL_DIR}")
        sys.exit(1)

    # 加载 tokenizer
    print("加载 Tokenizer...")
    tokenizer = MarianTokenizer.from_pretrained(QUANTIZED_MODEL_DIR)

    # 配置量化
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    print("加载 4-bit 量化模型...")
    try:
        model = MarianMTModel.from_pretrained(
            QUANTIZED_MODEL_DIR,
            quantization_config=quantization_config,
            device_map="cpu",
            low_cpu_mem_usage=True
        )
        model.eval()
        print("量化模型加载完成!")
    except Exception as e:
        print(f"[错误] 加载量化模型失败: {e}")
        sys.exit(1)

    return model, tokenizer


def load_model(quantized=False):
    """加载离线模型"""
    global model, tokenizer

    print(f"正在加载模型 from: {MODEL_DIR}")

    # 检查必要文件
    if not os.path.exists(MODEL_DIR):
        print(f"[错误] 模型目录不存在: {MODEL_DIR}")
        print("请先运行 download_model.py 下载模型")
        sys.exit(1)

    # 加载 tokenizer
    tokenizer_path = os.path.join(TOKENIZER_DIR, "tokenizer_config.json")
    if not os.path.exists(tokenizer_path):
        print(f"[错误] Tokenizer 文件不存在: {tokenizer_path}")
        sys.exit(1)

    print("加载 Tokenizer...")
    tokenizer = MarianTokenizer.from_pretrained(TOKENIZER_DIR)

    # 加载模型 - 优先使用 .pt 格式
    if os.path.exists(MODEL_PT_PATH):
        print(f"加载 .pt 模型: {MODEL_PT_PATH}")
        # 从 config.json 加载配置创建模型
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(TOKENIZER_DIR)
        model = MarianMTModel(config)
        # 加载 .pt 权重
        state_dict = torch.load(MODEL_PT_PATH, map_location="cpu")
        model.load_state_dict(state_dict)
    else:
        # 回退到使用 transformers 格式的模型
        print("未找到 .pt 文件，尝试加载 transformers 格式模型...")
        model = MarianMTModel.from_pretrained(MODEL_DIR)

    model.eval()
    print("模型加载完成!")

    return model, tokenizer


def translate(text, max_length=512):
    """
    翻译单个文本（中文 -> 英文）

    Args:
        text: 要翻译的中文文本
        max_length: 最大生成长度

    Returns:
        翻译后的英文文本
    """
    global model, tokenizer

    if model is None or tokenizer is None:
        load_model()

    # 编码输入
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=max_length)

    # 翻译
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=max_length)

    # 解码输出
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return result


def translate_batch(texts, batch_size=32, max_length=512):
    """
    批量翻译

    Args:
        texts: 中文文本列表
        batch_size: 批处理大小
        max_length: 最大生成长度

    Returns:
        英文文本列表
    """
    global model, tokenizer

    if model is None or tokenizer is None:
        load_model()

    results = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        # 编码
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)

        # 翻译
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=max_length)

        # 解码
        batch_results = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        results.extend(batch_results)

        print(f"进度: {min(i + batch_size, len(texts))}/{len(texts)}")

    return results


def interactive_mode():
    """交互式翻译模式"""
    print("\n" + "=" * 50)
    print(" opus-mt-zh-en 离线翻译器")
    print(" 输入中文文本，输出英文翻译")
    print(" 输入 'quit' 或 'exit' 退出")
    print("=" * 50 + "\n")

    load_model()

    while True:
        try:
            text = input("中文> ").strip()

            if text.lower() in ['quit', 'exit', 'q']:
                print("再见!")
                break

            if not text:
                continue

            result = translate(text)
            print(f"英文> {result}\n")

        except KeyboardInterrupt:
            print("\n再见!")
            break
        except Exception as e:
            print(f"[错误] {e}")


def batch_file_mode(input_file, output_file=None):
    """批量文件翻译模式"""
    if not os.path.exists(input_file):
        print(f"[错误] 输入文件不存在: {input_file}")
        sys.exit(1)

    # 读取输入文件
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 过滤空行
    texts = [line.strip() for line in lines if line.strip()]
    print(f"读取到 {len(texts)} 行待翻译文本")

    # 加载模型
    load_model()

    # 翻译
    print("开始翻译...")
    results = translate_batch(texts)

    # 写入输出
    if output_file is None:
        output_file = input_file + ".translated.txt"

    with open(output_file, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(result + '\n')

    print(f"翻译完成! 结果已保存到: {output_file}")


def serve_mode(host="0.0.0.0", port=8080, use_quantized=False):
    """HTTP 服务模式"""
    try:
        from flask import Flask, request, jsonify
    except ImportError:
        print("[错误] 需要安装 flask: pip install flask")
        sys.exit(1)

    print(f"启动 HTTP 服务: http://{host}:{port}")

    # 预热模型
    if use_quantized:
        load_quantized_model()
    else:
        load_model()
    # 预热翻译一次
    translate("你好")

    print("模型预热完成，服务就绪")

    app = Flask(__name__)

    @app.route('/translate', methods=['POST'])
    def translate_api():
        data = request.get_json()
        text = data.get('text', '')

        if not text:
            return jsonify({'error': 'text is required'}), 400

        try:
            result = translate(text)
            return jsonify({'translation': result})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/health', methods=['GET'])
    def health():
        return jsonify({'status': 'ok'})

    app.run(host=host, port=port, threaded=True)


def benchmark_mode():
    """性能测试模式"""
    import time

    print("性能测试模式")
    load_model()

    test_texts = [
        "你好",
        "今天天气很好",
        "我喜欢学习人工智能和机器学习",
        "深度学习是人工智能的一个重要分支，它在计算机视觉、自然语言处理等领域有着广泛的应用。",
    ]

    print("\n测试文本:")
    for i, text in enumerate(test_texts, 1):
        print(f"  {i}. {text}")

    # 预热
    print("\n预热...")
    for _ in range(3):
        translate(test_texts[0])

    # 测试
    print("\n执行测试...")
    total_time = 0

    for text in test_texts:
        start = time.time()
        result = translate(text)
        elapsed = time.time() - start
        total_time += elapsed

        print(f"\n输入: {text}")
        print(f"输出: {result}")
        print(f"耗时: {elapsed*1000:.2f}ms")

    avg_time = total_time / len(test_texts)
    print(f"\n平均耗时: {avg_time*1000:.2f}ms")


def main():
    parser = argparse.ArgumentParser(description="opus-mt-zh-en 离线部署脚本")

    parser.add_argument("--batch", type=str, help="批量翻译文件路径")
    parser.add_argument("--output", type=str, help="输出文件路径（与 --batch 配合使用）")
    parser.add_argument("--serve", action="store_true", help="启动 HTTP 服务")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="HTTP 服务监听地址")
    parser.add_argument("--port", type=int, default=8080, help="HTTP 服务监听端口")
    parser.add_argument("--benchmark", action="store_true", help="运行性能测试")
    parser.add_argument("--interactive", action="store_true", help="交互式翻译模式")
    parser.add_argument("--quantized", action="store_true", help="使用 INT4 量化模型")

    args = parser.parse_args()

    # 设置全局变量
    global model, tokenizer
    if args.quantized:
        model, tokenizer = load_quantized_model()
    else:
        model, tokenizer = load_model()

    if args.batch:
        batch_file_mode(args.batch, args.output)
    elif args.serve:
        serve_mode(args.host, args.port, args.quantized)
    elif args.benchmark:
        benchmark_mode()
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
