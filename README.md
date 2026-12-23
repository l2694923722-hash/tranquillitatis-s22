# 静海 S22 · Omega 2.55M 流式参考实现

**白月壤 Ω-Lab · Omega 2.55M · 每路 512 字节递归状态**

白月壤官网与合作联系 · [whitemoonsoil.com](https://whitemoonsoil.com/) · [whitemoonsoil@163.com](mailto:whitemoonsoil@163.com)

[English](README.en.md) · [模型卡](MODEL_CARD.md) · [网络结构与方程](docs/architecture.md) · [复核数据](docs/resumption.json) · [Apache-2.0](LICENSE)

**v1.0.0** · [源码](https://github.com/l2694923722-hash/tranquillitatis-s22) · [模型下载](https://huggingface.co/WhiteMoonsoil-OmegaLab/tranquillitatis-s22) · [完整压缩包](https://github.com/l2694923722-hash/tranquillitatis-s22/releases/download/v1.0.0/Tranquillitatis-S22-v1.0.0.zip)

随包权重和分词器从零训练，训练材料由本仓库生成。它们用于验证 S22 的计算过程，与论文实验权重分开。

一个进程读完一段文字，存下 512 字节状态后退出。另一个进程加载相同权重和这份状态，继续处理给定的后续文字。两次计算能否对上？这个小模型提供了一次可在 CPU 上独立运行的实验。

## 先跑一次

在本目录运行。已验证环境为 Windows x64、Python 3.12 和 PyTorch 2.8 CPU。全新环境建议先创建虚拟环境并激活。首次安装依赖需要可用的软件包源。装好后，运行示例无需网络或显卡。

```bash
python verify.py
python -m pip install -r requirements.txt
python demo.py --quick
python demo.py
```

`verify.py` 只检查文件摘要。`demo.py` 实际执行两个进程。默认把随包中英文样文分词后循环使用，开头只放一次 BOS。每次测试都把相同的后续 32 个词元交给连续路径和恢复路径，比较每个位置的 8,192 个输出分数和最终状态，并将历史清零作为对照。

|已读词元|每路状态|恢复后分数及末态|清零后首选发生变化|
|---:|---:|---|---:|
|1,024|512 B|完全一致|8 / 32|
|8,192|512 B|完全一致|4 / 32|
|32,768|512 B|完全一致|9 / 32|
|131,072|512 B|完全一致|9 / 32|

这些数字来自随包样文，在同一 CPU 环境、同一分块顺序下实测。连续与恢复一致说明状态足以接续这次计算。它不表示能还原原文或准确回忆任意事实。跨硬件或不同算子版本可能有舍入差异。

## 换成自己的输入

```bash
python demo.py --file my_book.txt --output runs/my-book
python score.py examples/field-notes.txt --chunk 64
python -m unittest discover -s tests -v
```

- 长文使用 UTF-8。完整演示要求连同 BOS 至少 131,104 个词元，`--quick` 要求至少 1,056 个。`--output` 指向新目录，保留原始状态和验证材料。其中含后续词元编号，处理私有文字时请妥善保管。省略该参数时使用临时目录。
- `score.py` 在同一份文本上比较持续传递状态和每块清零的每字节比特数 BPB。两路都预测全部文本词元，不计 BOS，不另预测 EOS。数值越小越好，差值可以为负。
- 测试包含归档对照、因果性、分块、逐步递归、批内隔离、补齐、状态序列化、梯度和词表检查。

## 调用模型

```python
import torch
from tranquillitatis import BOS, load_model, pack, tokenizer, unpack

model = load_model()
tok = tokenizer()
prefix = [BOS] + tok.encode("夜里，山顶下起了雨。").ids
suffix = tok.encode("清晨，雨停了。").ids

with torch.inference_mode():
    _, carry = model(torch.tensor([prefix]), last_only=True)
    snapshot = pack(carry)
    assert len(snapshot) == 512
    scores, next_state = model(torch.tensor([suffix]), unpack(snapshot))
    print(scores.shape, next_state.shape)
```

原始状态按小端 FP32 保存，每路 128 个值。调用者另行管理模型版本、会话和输入位置。模型权重、共享表、分词器和计算临时空间都在这 512 字节之外。严格比较分块结果时请先对全文分词，再按词元切块，避免在字符串边界改变分词。

## 从零训练一个小模型

```bash
python train.py --output runs/toy.safetensors
python score.py examples/field-notes.txt --weights runs/toy.safetensors
```

默认用短样文做 8 次更新，可用 `--file`、`--steps`、`--batch` 和 `--length` 指定语料及预算。示例验证训练与加载流程。训练材料上的损失不能作为泛化成绩。

## 重建随包权重

先生成 6,400 条中英文观测记录和分词器，再用同一份词表训练。训练器默认读取随包 `assets/tokenizer.json`。可将重建出的文件与[模型卡](MODEL_CARD.md)中的 SHA-256 对照。

```bash
python make_data.py --folder runs/rebuild
python train.py --file runs/rebuild/reports.txt --output runs/rebuild/repeat.safetensors --seed 2201 --steps 512 --batch 8 --length 128
```

## 引用

使用本实现时请注明软件版本和检查点，见 [CITATION.cff](CITATION.cff)。[相关论文](https://doi.org/10.5281/zenodo.25366858) 与 [实验结果仓库](https://github.com/l2694923722-hash/omega-streaming-results) 另含 Omega-1B 的研究。2 KiB 历史状态与混合精度吞吐属于其他配置，不能拿来描述本包。
