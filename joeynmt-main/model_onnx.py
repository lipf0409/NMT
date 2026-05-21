#!/usr/bin/env python3
import torch
import yaml
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def find_checkpoint(model_dir=r"E:\PY_CODE\NMT\joeynmt-main\ch_en\models\zh_en_lstm_attention"):
    """自动查找可用的检查点文件"""
    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"目录不存在: {model_dir}")

    ckpt_files = list(model_path.glob("*.ckpt"))
    if not ckpt_files:
        raise FileNotFoundError(f"在 {model_dir} 中未找到 .ckpt 文件")

    ckpt_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)

    print(f"找到 {len(ckpt_files)} 个检查点文件:")
    for i, f in enumerate(ckpt_files[:5]):
        size_mb = f.stat().st_size / 1024 / 1024
        marker = " <-- 使用此文件" if i == 0 else ""
        print(f"  {i + 1}. {f.name} ({size_mb:.2f} MB){marker}")

    return str(ckpt_files[0])


def export_encoder_onnx(config_path, ckpt_path=None, output_path="model.onnx"):
    """导出编码器部分供 Netron 查看"""

    if ckpt_path is None:
        ckpt_path = find_checkpoint()

    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    print(f"\n加载检查点: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint["model_state"]

    print("\n=== 模型结构信息 ===")
    print(f"训练步数: {checkpoint.get('steps', 'N/A')}")
    print(f"验证分数: {checkpoint.get('valid_scores', 'N/A')}")
    print(f"\n模型参数 (前10个):")
    for key, tensor in list(state_dict.items())[:10]:
        print(f"  {key}: {tensor.shape}")
    print(f"  ... 共 {len(state_dict)} 个参数张量")

    # 修正参数名：使用 lut 而非 embedding
    vocab_size = state_dict['src_embed.lut.weight'].shape[0]
    embed_dim = state_dict['src_embed.lut.weight'].shape[1]
    hidden_size = state_dict['encoder.rnn.weight_ih_l0'].shape[0] // 4

    print(f"\n词汇表大小: {vocab_size}")
    print(f"嵌入维度: {embed_dim}")
    print(f"隐藏层大小: {hidden_size}")

    class SimpleEncoder(torch.nn.Module):
        def __init__(self, vocab_size, embed_dim, hidden_size, state_dict):
            super().__init__()
            self.embedding = torch.nn.Embedding(vocab_size, embed_dim)
            self.lstm = torch.nn.LSTM(embed_dim, hidden_size, batch_first=True, bidirectional=True)

            # 加载权重（使用正确的参数名）
            self.embedding.weight.data = state_dict['src_embed.lut.weight']
            self.lstm.weight_ih_l0.data = state_dict['encoder.rnn.weight_ih_l0']
            self.lstm.weight_hh_l0.data = state_dict['encoder.rnn.weight_hh_l0']
            self.lstm.bias_ih_l0.data = state_dict['encoder.rnn.bias_ih_l0']
            self.lstm.bias_hh_l0.data = state_dict['encoder.rnn.bias_hh_l0']

            # 双向 LSTM 的反向权重
            if 'encoder.rnn.weight_ih_l0_reverse' in state_dict:
                self.lstm.weight_ih_l0_reverse.data = state_dict['encoder.rnn.weight_ih_l0_reverse']
                self.lstm.weight_hh_l0_reverse.data = state_dict['encoder.rnn.weight_hh_l0_reverse']
                self.lstm.bias_ih_l0_reverse.data = state_dict['encoder.rnn.bias_ih_l0_reverse']
                self.lstm.bias_hh_l0_reverse.data = state_dict['encoder.rnn.bias_hh_l0_reverse']

        def forward(self, x):
            embedded = self.embedding(x)
            output, _ = self.lstm(embedded)
            return output

    encoder = SimpleEncoder(vocab_size, embed_dim, hidden_size, state_dict)
    encoder.eval()

    # 导出 ONNX
    dummy_input = torch.randint(0, vocab_size, (1, 10), dtype=torch.long)

    try:
        torch.onnx.export(
            encoder,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=11,
            input_names=['input_tokens'],
            output_names=['encoder_output'],
            dynamic_axes={
                'input_tokens': {0: 'batch_size', 1: 'sequence_length'},
                'encoder_output': {0: 'batch_size', 1: 'sequence_length'}
            }
        )

        print(f"\n✅ 编码器模型已导出到: {output_path}")
        print(f"✅ 文件大小: {Path(output_path).stat().st_size / 1024:.2f} KB")
        print(f"\n🌐 现在可以在 https://netron.app/ 中打开此文件")
        print("   你将看到: Embedding -> BiLSTM 的网络结构图")

    except Exception as e:
        print(f"\n❌ 导出失败: {e}")


if __name__ == "__main__":
    export_encoder_onnx(
        "configs/rnn_reverse.yaml",
        None,  # 自动查找
        "reverse_model/encoder.onnx"
    )