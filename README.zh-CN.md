# JLR 共享联合局部重观察

[English](README.md) · [JLR 权重下载](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) · [VGGish 下载](https://github.com/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth) · [数据目录](DATA.md) · [权重校验清单](weights.json) · [复现记录](REPRODUCTION.md)

本仓库提供论文 *Look Twice When Needed: Elastic Audio-Visual Segmentation via Shared Joint Local Re-Observation* 表 1 中 AVSegFormer + JLR 的推理与测试代码。训练代码暂不公开。数据与权重需单独准备。

每个任务与骨干组合只需一份 JLR 权重。**JLR-Global** 返回第一遍全图预测。**JLR-Refined** 在 224 × 224 的预测图上，以步幅 1 选取平均预测熵最大的 112 × 112 区域，从原始 RGB 图像重新采样至 224 × 224。第二遍复用音频查询和模型权重，在窗口边缘做 8 像素渐变，按 0.5 系数叠加局部 logit 修正。两种模式的推理都不读取标注。

## 表 1 的复现目标

各单元格按 J / F 排列，单位为 %。点击数据集名称即可打开 JLR 权重文件夹。测试划分参与过方法设计，本地结果标为 DEV。此处复现精度，采用 FP32 即时执行。论文另表的 CUDA Graph 延迟、对照方法、COMBO 实验均不在本包范围内。

| 骨干 | 模式 | [MS3](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | [S4](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | [AVSS](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) |
|---|---|---:|---:|---:|
| ResNet-50 | Global | 52.28 / 63.92 | 75.02 / 85.36 | 28.81 / 33.11 |
| ResNet-50 | Refined | **54.60 / 66.25** | **76.72 / 86.50** | **31.67 / 36.78** |
| PVTv2-B5 | Global | 62.09 / 73.13 | 82.45 / 90.17 | 37.68 / 42.47 |
| PVTv2-B5 | Refined | **64.34 / 75.09** | **83.95 / 91.33** | **41.41 / 46.61** |

## 安装和自检

验证环境为 Linux x86-64、Python 3.8.18、PyTorch 2.0.1+cu118、torchvision 0.15.2+cu118、CUDA Toolkit 11.8、GCC/G++ 9.4 和 RTX 4090 24 GB。先安装 NVIDIA 驱动和包含 `nvcc` 的完整 CUDA 工具包，并将编译器加入 `PATH`。请在解压后的项目根目录执行命令。

```bash
conda create -n jlr python=3.8.18 pip=23.3.2 -y
conda activate jlr
nvcc --version
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
```

模型首次调用时，进程会在临时目录编译自带的 CUDA 前向采样算子。请确保临时目录可写且允许加载动态库。无需安装原始 AVSegFormer 工程或其扩展。单元测试不依赖数据和权重，纯 CPU 环境会跳过 CUDA 测试。实际推理和评测需要 CUDA 显卡。

## 准备权重与数据

1. 点击下表中的数据集名称，或打开 [Google Drive](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link)，下载对应的 JLR 权重。复现全表需下载全部 6 个模型。
2. 从 [TorchVGGish 官方发布页直接下载 `vggish-10086976.pth`](https://github.com/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth)。六个模型共用这一份音频权重，无需下载 PCA 参数。
3. 保留原文件名，直接放入项目根目录的 `weights/`，或用 `--weights /path/to/weights` 指定同一目录。例如，复现 MS3 上的 PVTv2-B5 只需 `ms3_b5.pth` 和 `vggish-10086976.pth`。

加载前会根据 [校验清单](weights.json) 核对文件大小和 SHA-256。旧版 `vggish.pth` 仍可单独使用。两份音频权重只需保留一份，同时存在时优先使用官方文件。无需另行下载 ImageNet 骨干权重。

| 任务 | ResNet-50 | PVTv2-B5 |
|---|---|---|
| [MS3](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | `ms3_r50.pth` | `ms3_b5.pth` |
| [S4](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | `s4_r50.pth` | `s4_b5.pth` |
| [AVSS](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | `avss_r50.pth` | `avss_b5.pth` |

从 [AVSBench](https://github.com/OpenNLPLab/AVSBench) 获取数据，按 [DATA.md](DATA.md) 放置文件。MS3 和 S4 的第二遍预测需要原始视频，AVSS 使用原尺寸 JPEG 和语义索引图。请保留官方 CSV 的顺序，不要用重新编码的视频或全图输入的放大版本替代原图。仅使用可信来源的音频张量和权重。

## 测试与推理

先复现 MS3 上的 PVTv2-B5，再按需跑全表。指定单项任务时，`--data` 指向含该任务 CSV 的目录。运行全表时，指向三个任务的共同父目录。

```bash
python evaluate.py --task ms3 --backbone b5 --data data/AVSBench_data/Multi-sources
CUDA_VISIBLE_DEVICES=0 python evaluate.py --data data --weights weights --output results
```

每个模型生成一份 `results/<任务>_<骨干>.json`，包含两种模式的实测指标、样本数量、权重摘要与环境信息。程序完成计分后才读取 [table1.csv](table1.csv)，按论文保留两位小数逐项比较。出现差异会保留实测值并以非零状态退出。容器共享内存不足可加 `--workers 0`。不要通过更改推理批大小或打乱视频顺序排查内存问题。

仅推理时无需标注，`--index` 从 0 开始。可选 `--mode global`、`--mode refined` 或 `--mode both`。自备视频样本请在 `clip/frames/` 放置按时间排序的五张原图（如 `00.jpg` 到 `04.jpg`），在 `clip/audio.wav` 放置同步的 5 秒 PCM 音频。AVSS 也支持十帧和 10 秒音频。每秒取一帧，每帧对应一个完整的 0.96 秒 log-mel 块。

```bash
python infer.py --task ms3 --backbone b5 --data data/AVSBench_data/Multi-sources \
  --index 0 --mode both --save-logits
python infer.py --task ms3 --backbone b5 --clip clip --output predictions
```

`predictions/` 下按任务、骨干、视频和模式保存 224 × 224 的 PNG 掩码。MS3 和 S4 像素值为 0 或 255。AVSS 像素值为 0–70，背景为 0，数据集 `label2idx.json` 中的编号需减 1。使用 `--save-logits` 可保留 FP32 数组，维度依次为有效帧数、通道数、高、宽。主表 F 值需要概率曲线和固定视频分组，请用 `evaluate.py` 复现。
