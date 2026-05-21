#!/usr/bin/env python3
import yaml
import tempfile
import subprocess
import os
import sys


def main():
    base_config = "configs/rnn_reverse.yaml"
    ckpt = ("reverse_model/2100.ckpt")

    # 预加载并修改配置
    with open(base_config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # 关键：在配置中指定模型路径
    cfg['load_model'] = ckpt
    cfg['use_cuda'] = True

    # 创建临时配置文件
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8') as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)
        temp_config = f.name

    print("JoeyNMT Interactive Translator")
    print("提示：数字请用空格分隔，输入 'quit' 退出\n")

    try:
        while True:
            try:
                src = input("Please enter a source sentence:\n> ")
                if src.strip().lower() in ["quit", "exit", "q"]:
                    print("Goodbye!")
                    break

                # 处理中文逗号
                src = src.replace('，', ' ').replace(',', ' ')

                # 使用管道直接传入数据（无需文件参数）
                cmd = [sys.executable, '-m', 'joeynmt', 'translate', temp_config]

                result = subprocess.run(
                    cmd,
                    input=src + '\n',
                    capture_output=True,
                    text=True,
                    encoding='utf-8'
                )

                if result.returncode == 0:
                    output = result.stdout.strip()
                    print(f"JoeyNMT: {output}\n")
                else:
                    error_msg = result.stderr.strip().split('\n')[-1] if result.stderr else "Error"
                    print(f"Error: {error_msg}\n")

            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}\n")
    finally:
        # 清理临时配置文件
        if os.path.exists(temp_config):
            os.remove(temp_config)


if __name__ == '__main__':
    main()