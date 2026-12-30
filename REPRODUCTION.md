# Table 1 reproduction record

The original full evaluation used the six JLR checkpoints and the shared VGGish export over the complete AVSBench test splits. Both modes use the same global prediction. All 24 measured percentages round to the corresponding Table 1 entries. These are local **DEV** results. The test splits informed development.

| Task | Backbone | Epoch | Output | Measured J (%) | Measured F (%) |
|---|---|---:|---|---:|---:|
| MS3 | ResNet-50 | 51 | Global | 52.27714307 | 63.92091140 |
| MS3 | ResNet-50 | 51 | Refined | 54.59692776 | 66.24961137 |
| S4 | ResNet-50 | 10 | Global | 75.02391482 | 85.35517449 |
| S4 | ResNet-50 | 10 | Refined | 76.72474437 | 86.49954937 |
| AVSS | ResNet-50 | 21 | Global | 28.81388664 | 33.10884237 |
| AVSS | ResNet-50 | 21 | Refined | 31.66959584 | 36.78494394 |
| MS3 | PVTv2-B5 | 41 | Global | 62.08556676 | 73.12746346 |
| MS3 | PVTv2-B5 | 41 | Refined | 64.34326414 | 75.09170007 |
| S4 | PVTv2-B5 | 25 | Global | 82.44638526 | 90.17403276 |
| S4 | PVTv2-B5 | 25 | Refined | 83.94725310 | 91.33486461 |
| AVSS | PVTv2-B5 | 11 | Global | 37.67542541 | 42.47056544 |
| AVSS | PVTv2-B5 | 11 | Refined | 41.41454101 | 46.61400020 |

All 24 values also matched the unrounded reference scores in the authors’ evaluation records on this setup.

## Protocol

| Task | Test clips | Scored frames | ResNet-50 batch | PVTv2-B5 batch | Clips per scoring group |
|---|---:|---:|---:|---:|---:|
| MS3 | 64 | 320 | 2 | 1 | 2 |
| S4 | 740 | 3,700 | 2 | 1 | 2 |
| AVSS | 1,554 | 11,520 | 4 | 1 | 4 |

- The epoch is the continuation epoch selected by the first maximum of validation Global J. Selection is shared by both outputs. Test order follows the supplied CSV, with a fixed ID digest for each split.
- MS3 and S4 use foreground IoU after a strict probability threshold of 0.5. Empty targets use background accuracy. Each consecutive clip pair has a region F curve averaged over its nonempty frames at 255 thresholds with β² = 0.3. F is the mean of the pairwise maxima.
- AVSS uses softmax and argmax on 71 channels, including background. Padding and ignored pixels are excluded. Framewise class scores contribute when the ground-truth or predicted area is nonzero. The final result averages the per-class means across all 71 classes. The last two clips form a shorter group.
- The run used Linux, RTX 4090 GPUs with one GPU per process, CUDA 11.8 and PyTorch 2.0.1+cu118. Computation used FP32, deterministic cuDNN and disabled TF32, automatic mixed precision and cuDNN benchmarking. The full runs used five loader workers. Each command evaluates one backbone over all tasks.

```bash
python evaluate.py --data data --weights weights --backbone r50 --workers 5
python evaluate.py --data data --weights weights --backbone b5 --workers 5
```

The original release passed all 11 unit tests in an isolated Python environment. Both MS3 models were also evaluated again from an extracted copy. Inference checks compared Global alone with the first output of the two-pass path and verified padding removal on a five-frame AVSS clip.

## TorchVGGish download check

The [upstream PyTorch file](https://github.com/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth) and the earlier `vggish.pth` export have different file hashes. All 18 tensors were compared by name, shape, dtype and value. Their FP32 contents are bitwise identical. The loader checks the digest for the selected filename and records it in the evaluation JSON.

With the original `vggish-10086976.pth`, a repeat evaluation of all 64 MS3 test clips on PVTv2-B5 reproduced the four unrounded J and F scores exactly. The other five settings retain their full evaluation results above. All 12 tests passed, including a new check for audio file selection and corruption.

## Interpreting differences

The evaluator compares scores rounded to two decimal places and saves the unrounded measurements. Inspect the weight and split hashes in the JSON report, then check the source videos, decoder, precision and batch settings. Very small FP32 changes can move an entropy maximum to a different crop. During porting, using scalar division for normalized attention centers changed the MS3 refined scores. The released implementation uses tensor division to preserve the reference FP32 rounding.
