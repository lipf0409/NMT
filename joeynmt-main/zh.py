#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JoeyNMT 中英翻译脚本
用法:
    python zh.py "中文句子"      # 直接翻译
    python zh.py -i             # 交互模式
    python zh.py -d "中文句子"   # 调试模式
"""

import os
import sys
import torch
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ==================== 【配置区域】 ====================
CONFIG_PATH = r"E:\PY_CODE\NMT\joeynmt-main\configs\zh_en_news_commentary_attention.yaml"
CHECKPOINT_PATH = r"E:\PY_CODE\NMT\joeynmt-main\ch_en\models\zh_en_lstm_attention\46100.ckpt"
SPM_MODEL_PATH = r"E:\PY_CODE\NMT\joeynmt-main\ch_en\test\data\spm_zh_en.model"
SRC_VOCAB_PATH = r"E:\PY_CODE\NMT\joeynmt-main\ch_en\models\zh_en_lstm_attention\src_vocab.txt"
TRG_VOCAB_PATH = r"E:\PY_CODE\NMT\joeynmt-main\ch_en\models\zh_en_lstm_attention\trg_vocab.txt"
DEVICE = "cuda"
# ====================================================

JOEY_NMT_PATH = r"E:\PY_CODE\NMT\joeynmt-main"
sys.path.insert(0, JOEY_NMT_PATH)

import sentencepiece as spm
from joeynmt.config import load_config
from joeynmt.model import build_model


class Translator:
    """中英翻译器"""

    def __init__(self):
        self.device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

        # 加载配置
        self.cfg = load_config(CONFIG_PATH)

        # 提取model子配置
        if "model" in self.cfg:
            model_cfg = self.cfg["model"]
            if "encoder" in model_cfg:
                self.cfg["encoder"] = model_cfg["encoder"]
            if "decoder" in model_cfg:
                self.cfg["decoder"] = model_cfg["decoder"]

        # 关闭FP16
        if "training" not in self.cfg:
            self.cfg["training"] = {}
        self.cfg["training"]["fp16"] = False

        # 加载SPM分词器
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(SPM_MODEL_PATH)
        logger.info(f"SPM加载完成: {self.sp.GetPieceSize()} 词")

        # 加载词汇表
        self.src_vocab, self.trg_vocab = self._load_vocab_from_checkpoint()

        # 移除vocab_size避免冲突
        for key in ["encoder", "decoder"]:
            if key in self.cfg and "embeddings" in self.cfg[key]:
                if "vocab_size" in self.cfg[key]["embeddings"]:
                    del self.cfg[key]["embeddings"]["vocab_size"]

        # 构建模型
        logger.info("构建模型...")
        self.model = build_model(self.cfg, self.src_vocab, self.trg_vocab)

        # 加载权重
        self._load_checkpoint()

        self.model.eval().to(self.device)
        logger.info("✓ 模型加载完成！")

    def _load_vocab_from_checkpoint(self):
        """从checkpoint推断词汇表大小并加载词汇表"""
        logger.info("加载词汇表...")
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
        state = ckpt.get("model_state", ckpt)

        src_vocab_size = state["src_embed.lut.weight"].shape[0]
        trg_vocab_size = state["trg_embed.lut.weight"].shape[0]

        logger.info(f"源语言词汇表: {src_vocab_size} 词")
        logger.info(f"目标语言词汇表: {trg_vocab_size} 词")

        src_vocab = self._create_vocab(SRC_VOCAB_PATH, src_vocab_size)
        trg_vocab = self._create_vocab(TRG_VOCAB_PATH, trg_vocab_size)

        return src_vocab, trg_vocab

    def _create_vocab(self, vocab_path, vocab_size):
        """从词汇表文件创建词汇表对象"""

        class Vocab:
            def __init__(self, vocab_path, size):
                self.itos = {}
                self.stoi = {}

                with open(vocab_path, 'r', encoding='utf-8') as f:
                    for i, line in enumerate(f):
                        if i >= size:
                            break
                        token = line.strip()
                        self.itos[i] = token
                        self.stoi[token] = i

                self.unk_index = 0
                self.pad_index = 1
                self.bos_index = 2
                self.eos_index = 3
                self.sep_index = 3

                self.unk_token = "<unk>"
                self.pad_token = "<pad>"
                self.bos_token = "<s>"
                self.eos_token = "</s>"
                self.sep_token = "</s>"

                self.specials = ["<unk>", "<pad>", "<s>", "</s>"]
                self.lang_tags = []
                self.language = "zh"

            def __len__(self):
                return len(self.itos)

            def lookup(self, token):
                return self.stoi.get(token, self.unk_index)

            def __call__(self, token):
                return self.lookup(token)

        return Vocab(vocab_path, vocab_size)

    def _load_checkpoint(self):
        """加载checkpoint权重"""
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
        state = ckpt.get("model_state", ckpt)

        new_state = {}
        for k, v in state.items():
            if isinstance(v, torch.Tensor) and v.dtype == torch.float16:
                new_state[k] = v.float()
            else:
                new_state[k] = v

        self.model.load_state_dict(new_state, strict=True)
        logger.info("Checkpoint加载完成")

    def translate(self, text, max_length=100, debug=False):
        """翻译中文到英文"""
        # SPM分词
        pieces = self.sp.EncodeAsPieces(text.strip())

        if debug:
            logger.info(f"输入pieces: {pieces}")

        # 将pieces转换为词汇表ID
        piece_ids = []
        for p in pieces:
            if p in self.src_vocab.stoi:
                piece_ids.append(self.src_vocab.stoi[p])
            else:
                piece_ids.append(self.src_vocab.unk_index)

        if debug:
            logger.info(f"输入token IDs: {piece_ids}")

        bos_id, eos_id = 2, 3
        indices = [bos_id] + piece_ids + [eos_id]

        return self._decode(indices, max_length, debug=debug)

    def _decode(self, indices, max_length, debug=False):
        """解码：使用编码器-解码器模型进行翻译"""
        # 转换为tensor
        src = torch.LongTensor(indices).unsqueeze(0).to(self.device)
        src_len = torch.LongTensor([len(indices)]).to(self.device)

        # 创建mask: 1 for valid tokens, 0 for padding
        src_mask = (src != self.src_vocab.pad_index).unsqueeze(1)

        with torch.no_grad():
            # 编码
            encoder_output, encoder_hidden = self.model._encode(src, src_len, src_mask)

            # 预先计算attention的projection keys
            self.model.decoder.attention.compute_proj_keys(encoder_output)

            # 初始化decoder hidden state
            hidden = self.model.decoder._init_hidden(encoder_hidden)

            # 初始化attention vector
            prev_att_vector = torch.zeros(1, 1, self.model.decoder.hidden_size, device=self.device)

            outputs = []
            current = torch.LongTensor([[2]]).to(self.device)  # BOS

            for _ in range(max_length):
                # 解码一步
                att_vector, hidden, _ = self.model.decoder._forward_step(
                    prev_embed=self.model.trg_embed(current),
                    prev_att_vector=prev_att_vector,
                    encoder_output=encoder_output,
                    src_mask=src_mask,
                    hidden=hidden,
                )

                # 获取输出token
                logit = self.model.decoder.output_layer(att_vector.squeeze(1))
                _, next_tok = torch.max(logit, dim=-1)
                idx = next_tok.item()

                if idx == 3:  # EOS
                    break
                outputs.append(idx)
                current = torch.LongTensor([[idx]]).to(self.device)
                prev_att_vector = att_vector

            if debug:
                output_tokens = [self.trg_vocab.itos.get(i, f"<{i}>") for i in outputs]
                logger.info(f"输出token IDs: {outputs}")
                logger.info(f"输出tokens: {output_tokens}")

            # 使用目标语言词汇表解码
            result = ''.join([self.trg_vocab.itos.get(i, '') for i in outputs])
            # 清理特殊标记（▁表示空格）
            result = result.replace('▁', ' ').strip()
            return result

    def interactive(self):
        """交互式翻译模式"""
        print("\n" + "=" * 50)
        print("中英翻译系统（输入 quit 或 q 退出）")
        print("=" * 50)
        while True:
            try:
                text = input("\n中文> ").strip()
                if text.lower() in ['quit', 'q']:
                    print("再见！")
                    break
                if not text:
                    continue
                result = self.translate(text)
                print(f"英文> {result}")
            except KeyboardInterrupt:
                print("\n再见！")
                break
            except Exception as e:
                print(f"错误: {e}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="中英翻译系统")
    parser.add_argument("text", nargs="?", help="要翻译的中文文本")
    parser.add_argument("-i", "--interactive", action="store_true", help="交互模式")
    parser.add_argument("-d", "--debug", action="store_true", help="调试模式")
    args = parser.parse_args()

    # 检查必要文件
    for path in [CONFIG_PATH, CHECKPOINT_PATH, SPM_MODEL_PATH, SRC_VOCAB_PATH, TRG_VOCAB_PATH]:
        if not os.path.exists(path):
            print(f"错误: 文件不存在 {path}")
            return 1

    try:
        translator = Translator()

        # 直接翻译模式
        if args.text:
            result = translator.translate(args.text, debug=args.debug)
            print(f"中文: {args.text}")
            print(f"英文: {result}")
            return 0

        # 交互模式
        translator.interactive()
    except Exception as e:
        logger.error(f"错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
