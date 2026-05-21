from transformers import MarianMTModel, MarianTokenizer

# ========================================
# 模型配置
# ========================================
MODEL_NAME = r"E:\PY_CODE\NMT\gsqmoudel\opus-mt-zh-en-hf"  # 请替换为实际模型路径

def load_model(model_name: str = MODEL_NAME):
    """加载翻译模型和分词器"""
    print(f"正在加载模型: {model_name}")
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    print("模型加载完成！")
    return tokenizer, model

# ========================================
# 翻译函数
# ========================================
def translate(text: str, tokenizer, model) -> str:
    """单句翻译（中文 → 英文）"""
    inputs = tokenizer(text, return_tensors="pt", padding=True)
    translated = model.generate(**inputs)
    result = tokenizer.decode(translated[0], skip_special_tokens=True)
    return result

def translate_batch(texts: list[str], tokenizer, model) -> list[str]:
    """批量翻译"""
    inputs = tokenizer(texts, return_tensors="pt", padding=True)
    translated = model.generate(**inputs)
    results = tokenizer.batch_decode(translated, skip_special_tokens=True)
    return results

# ========================================
# 测试
# ========================================
def main():
    tokenizer, model = load_model()
    
    test_sentences = [
        "你好世界",
        "机器翻译很有趣",
        "今天天气很好",
        "我喜欢学习人工智能",
        "神经机器翻译是深度学习的重要应用"
    ]
    
    # 单句翻译
    print("\n" + "=" * 30)
    print("单句翻译测试")
    print("=" * 30)
    for text in test_sentences:
        result = translate(text, tokenizer, model)
        print(f"原文: {text}")
        print(f"译文: {result}\n")
    
    # 批量翻译
    print("=" * 30)
    print("批量翻译测试")
    print("=" * 30)
    results = translate_batch(test_sentences, tokenizer, model)
    for src, tgt in zip(test_sentences, results):
        print(f"{src} -> {tgt}")

if __name__ == "__main__":
    main()