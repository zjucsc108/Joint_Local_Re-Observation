# JLR · Joint Local Re-Observation

[中文说明](README.zh-CN.md) · [JLR weights](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) · [VGGish](https://github.com/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth) · [Data layout](DATA.md) · [Weight manifest](weights.json) · [Reproduction record](REPRODUCTION.md)

Inference and test code for the **AVSegFormer + JLR** rows of Table 1 in *Look Twice When Needed: Elastic Audio-Visual Segmentation via Shared Joint Local Re-Observation*.

One checkpoint supports two outputs. **JLR-Global** segments the full frame in one pass. **JLR-Refined** finds the 112 × 112 window with the largest mean predictive entropy on the 224 × 224 grid. It resamples that region from the original RGB frame, reuses the audio queries and applies the same predictor again. The correction tapers over eight pixels at the crop boundary and receives half weight in logit space. Neither pass uses ground truth.

This release covers accuracy on MS3, S4 and semantic AVSS. It contains no training code, data, model files, external baselines or COMBO experiments. The implementation runs in eager FP32. The separate CUDA graph timing study is outside its scope.

## Table 1

Each cell reports J / F in percent. Click a dataset name to open the JLR weights folder. Global and Refined share one checkpoint per task and backbone.

| Backbone | Output | [MS3](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | [S4](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | [AVSS](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) |
|---|---|---:|---:|---:|
| ResNet-50 | Global | 52.28 / 63.92 | 75.02 / 85.36 | 28.81 / 33.11 |
| ResNet-50 | Refined | **54.60 / 66.25** | **76.72 / 86.50** | **31.67 / 36.78** |
| PVTv2-B5 | Global | 62.09 / 73.13 | 82.45 / 90.17 | 37.68 / 42.47 |
| PVTv2-B5 | Refined | **64.34 / 75.09** | **83.95 / 91.33** | **41.41 / 46.61** |

The test splits informed method development. Local evaluations carry the **DEV** designation. No submission to a benchmark server is involved.

## Install

The reference setup uses 64-bit Linux, Python 3.8.18, PyTorch 2.0.1+cu118, torchvision 0.15.2+cu118, CUDA Toolkit 11.8, GCC/G++ 9.4 and an NVIDIA RTX 4090 (24 GB). Use an isolated environment, a compatible NVIDIA driver and the full CUDA toolkit. Put `nvcc` on `PATH`. OpenCV may require the system OpenGL and GLib runtime libraries. Run commands from this directory.

```bash
conda create -n jlr python=3.8.18 pip=23.3.2 -y
conda activate jlr
nvcc --version
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
```

The first model call compiles [the forward-only CUDA sampler](jlr/sampling.cu) in a temporary directory once per process and GPU architecture. It requires a writable temporary location that allows loading shared libraries. No external AVSegFormer checkout or compiled attention module is needed. The unit tests use synthetic data. The sampler test is skipped on CPU-only systems. Prediction and evaluation require CUDA.

## Weights and data

1. Click a dataset name below or open [Google Drive](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) to download the JLR checkpoint for your task and backbone. Download all six to reproduce the full table.
2. Download [`vggish-10086976.pth` from the official TorchVGGish release](https://github.com/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth) once for all six models. No PCA file is required.
3. Keep the original filenames and put the files directly in `weights/`, or use `--weights /path/to/weights` with either script. For example, MS3 with PVTv2-B5 needs only `ms3_b5.pth` and `vggish-10086976.pth`.

| Task | ResNet-50 | PVTv2-B5 |
|---|---|---|
| [MS3](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | `ms3_r50.pth` | `ms3_b5.pth` |
| [S4](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | `s4_r50.pth` | `s4_b5.pth` |
| [AVSS](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | `avss_r50.pth` | `avss_b5.pth` |

The loader checks byte counts and SHA-256 against [weights.json](weights.json), then strictly loads the tensor dictionaries. The earlier `vggish.pth` export is also supported. Only one audio file is needed. If both are present, the loader uses the official file. No additional ImageNet initialization is needed.

Follow [DATA.md](DATA.md) for the [AVSBench](https://github.com/OpenNLPLab/AVSBench) files. Keep the original test metadata in CSV order. MS3 and S4 require the source videos for refinement. Use only trusted files, including the precomputed audio tensors.

## Reproduce the table

Start with the 64 MS3 clips and PVTv2-B5. The expected Global result is 62.09 / 73.13 and Refined is 64.34 / 75.09.

```bash
python evaluate.py --task ms3 --backbone b5 --data data/AVSBench_data/Multi-sources
```

Run the six settings sequentially on one visible GPU with the common parent directory.

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py --data data --weights weights --output results
```

With a specific task, pass its directory containing the CSV. Omitting `--backbone` evaluates both networks.

```bash
python evaluate.py --task s4 --data data/AVSBench_data/Single-source
python evaluate.py --task avss --data data/AVSBench_Semantic --backbone r50
```

Read `results/<task>_<backbone>.json` for the actual scores, counts, runtime and weight hashes. The evaluator checks the complete split and compares both scores of both modes to [table1.csv](table1.csv) at two decimal places. A mismatch produces a nonzero exit code and preserves the measured scores. The reference CSV is read only after scoring. Use `--workers 0` on machines with limited shared memory. Changing the inference batch size, precision, CUDA stack or original media can affect the results.

## Predict masks without labels

Use a zero-based test clip index. Inference defaults to both outputs. Select `--mode global` for only the first pass or `--mode refined` to save only the refined mask.

```bash
python infer.py --task ms3 --backbone b5 --data data/AVSBench_data/Multi-sources \
  --index 0 --mode both --save-logits
```

For a custom clip, put five time-ordered images in `clip/frames/` and a synchronized five-second PCM file in `clip/audio.wav`. AVSS also accepts ten images and ten seconds. Use zero-padded names such as `00.jpg`, `01.jpg` and one image per second. The audio frontend expects one complete 0.96 s log-mel block per image. This option bypasses all benchmark metadata and annotations.

```bash
python infer.py --task ms3 --backbone b5 --clip clip --output predictions
```

Masks are written to `predictions/<task>_<backbone>/<clip>/<Global|Refined>/` at 224 × 224. Binary pixels are 0 or 255. AVSS PNGs store class IDs 0–70 with background 0, so they may look dark in an image viewer. Subtract one from the IDs in the dataset's one-based `label2idx.json` when looking up names. Optional `logits.npy` files use FP32 with shape `[valid_frames, channels, 224, 224]`. Use `evaluate.py` for table scores, since the F-measure uses probabilities and fixed clip pairs.

## Acknowledgments

JLR uses the [AVSegFormer architecture](https://github.com/vvvb-github/AVSegFormer/tree/7083cb6586d1bc06d174a34be3c34bb5814cf0c3), [multi-scale deformable attention](https://github.com/fundamentalvision/Deformable-DETR), [PVTv2](https://github.com/whai362/PVT), torchvision ResNet-50 and [VGGish](https://github.com/tensorflow/models/tree/master/research/audioset/vggish). Please cite the relevant model and dataset publications when using their work. The respective providers' terms apply to data and third-party assets.
