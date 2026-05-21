# NMT - Neural Machine Translation

神经机器翻译项目集合，包含多个翻译模型的训练、量化与部署代码。

## 项目结构

本项目包含以下子项目：

### 1. gsqmoudel - OPUS-MT 模型量化

基于 HuggingFace Transformers 的 OPUS-MT-ZH-EN 模型量化与部署。

**功能：**
- INT4/INT8/FP16 模型量化
- 量化效果评估（BLEU、推理速度）
- ONNX 模型导出

**目录：**
```
gsqmoudel/
├── deploy_opus_mt_zh_en.py    # 模型部署脚本
├── evaluate_quantization.py   # 量化评估脚本
├── quantize_fp16.py           # FP16 量化
├── quantize_int4.py           # INT4 量化
├── quantize_int8_dynamic.py   # INT8 动态量化
├── requirements.txt
├── opus-mt-zh-en/             # 原始模型
├── opus-mt-zh-en-hf/          # HuggingFace 格式模型
└── quantized_models/          # 量化后模型
```

### 2. bigmoudel - 大模型推理

基于 MarianMT 的中英翻译模型推理示例。

**功能：**
- 单句翻译
- 批量翻译

### 3. joeynmt-main - Joey NMT 框架

Joey NMT 是一个教育目的的神经机器翻译框架，支持 RNN 和 Transformer 架构。

**功能：**
- RNN Encoder-Decoder (GRU/LSTM)
- Transformer Encoder-Decoder
- 多种注意力机制
- BLEU、ChrF 评估
- Beam Search 解码

### 4. lesson - 学习资料

机器翻译课程学习代码和资料。

### 5. datasets - 数据集

翻译数据集存储目录。

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+

## 安装依赖

```bash
# gsqmoudel 依赖
pip install -r gsqmoudel/requirements.txt

# joeynmt 依赖
pip install -r joeynmt-main/requirements.txt
```

## 使用示例

### OPUS-MT 翻译

```python
from transformers import MarianMTModel, MarianTokenizer

model_name = "Helsinki-NLP/opus-mt-zh-en"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

text = "你好世界"
inputs = tokenizer(text, return_tensors="pt")
translated = model.generate(**inputs)
result = tokenizer.decode(translated[0], skip_special_tokens=True)
print(result)  # Hello world
```

### Joey NMT 训练

```bash
cd joeynmt-main
python -m joeynmt train configs/transformer.yaml
```

## 模型下载

OPUS-MT-ZH-EN 模型可从 HuggingFace 下载：

```bash
# 使用 huggingface-cli
huggingface-cli download Helsinki-NLP/opus-mt-zh-en --local-dir ./gsqmoudel/opus-mt-zh-en-hf
```

## 注意事项

1. 模型文件较大（约 300MB），请使用 Git LFS 或单独下载
2. 量化需要 GPU 环境支持
3. `datasets/` 和 `en-zh.txt/` 目录不包含在 Git 中

## 参考资料

- [OPUS-MT](https://github.com/Helsinki-NLP/Opus-MT)
- [Joey NMT](https://github.com/joeynmt/joeynmt)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)

## 许可证

MIT License
