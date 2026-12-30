# AVSBench inputs for Table 1

Click a task name in the table for its [JLR weights](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link). Download the [shared VGGish checkpoint](https://github.com/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth) separately.

Obtain the MS3, S4 and AVSS data from the [AVSBench project](https://github.com/OpenNLPLab/AVSBench) under its data terms. Keep the original metadata and file names. Only files for the test clips are read. The splits also informed method development, so the evaluation uses the DEV designation.

| Task | Suggested dataset directory | Test clips | Scored frames |
|---|---|---:|---:|
| [MS3](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | `AVSBench_data/Multi-sources` | 64 | 320 |
| [S4](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | `AVSBench_data/Single-source` | 740 | 3,700 |
| [AVSS](https://drive.google.com/drive/folders/1d8clul-KVZs7qn7OFK0n7yj6WVAR2NHj?usp=drive_link) | `AVSBench_Semantic` | 1,554 | 11,520 |

For `python evaluate.py --task all --data data`, put the three directories shown above under `data/`. For a single task, pass the directory containing its CSV, for example `--task ms3 --data data/AVSBench_data/Multi-sources`. The loader checks the test IDs in CSV order. Sorting the IDs changes which clips are scored together.

## MS3 and S4

Use the original precomputed audio tensors from a trusted copy of AVSBench. The loader uses a restricted pickle reader for their PyTorch storage format. The frame number `i` runs from 1 through 5. The MS3 ID is `video_id` and the S4 ID is `name`.

```text
AVSBench_data/Multi-sources/
  ms3_meta_data.csv
  ms3_data/
    visual_frames/<id>/<id>.mp4_<i>.png
    audio_log_mel/test/<id>.pkl
    raw_videos/<id>.mp4
    gt_masks/test/<id>/<id>_<i>.png

AVSBench_data/Single-source/
  s4_meta_data.csv
  s4_data/
    visual_frames/test/<category>/<id>/<id>_<i>.png
    audio_log_mel/test/<category>/<id>.pkl
    raw_videos/test/<category>/<id>.mp4
    gt_masks/test/<category>/<id>/<id>_<i>.png
```

The global pass uses the supplied PNGs. Refinement requires the corresponding original videos. Both dimensions of an MS3 source frame must exceed 224 pixels. For each slot, OpenCV seeks to zero-based frame `ceil(i * fps) - 2`. S4 additionally checks each resized frame against its supplied PNG. For variable-rate videos, a failed match triggers a search for the nearest exact RGB match, with ties going to the earlier frame. If alignment fails, check the original video files and the pinned OpenCV version. Re-encoding videos can change the sampled pixels.

## AVSS

Use the semantic release with indexed label PNGs. For each metadata row, `<label>` is `v1s`, `v1m` or `v2`, and `<uid>` identifies the clip. Numbering starts at zero.

```text
AVSBench_Semantic/
  metadata.csv
  <label>/<uid>/
    frames/<i>.jpg
    audio.wav
    labels_semantic/<i>.png
```

For `v1s` and `v1m`, use frames 0–4. For `v2`, use frames 0–9. The loader resizes global images bilinearly and class indices with nearest-neighbor interpolation. Refinement reads the original JPEG pixels. Label IDs run from 0 (background) through 70, with 255 ignored. The class names in the distributed `label2idx.json` use one-based IDs, so subtract one when reading the name mapping.

The audio frontend follows VGGish. It averages channels, resamples to 16 kHz, and computes 64 log-mel bins using a 25 ms periodic Hann window with a 10 ms hop. Each complete non-overlapping 96-frame block gives one audio example. The loader pads audio to ten slots independently of video length. Short video clips use five real slots followed by five padded slots excluded from scoring.

## Inspect a clip

From the repository root, adjust the task and path as needed.

```python
from jlr.data import Dataset, collate

clips = Dataset("ms3", "data/AVSBench_data/Multi-sources")
batch = collate([clips[0]])
print(len(clips), batch["name"], batch["valid"])
print(batch["images"].shape, batch["audio"].shape, batch["target"].shape)
print(batch["native"][0][0].shape)
```

The batch has `B` clips and `T` temporal slots. Images have shape `B × T × 3 × 224 × 224`, log-mels have shape `B × T × 1 × 96 × 64`, and targets have shape `B × T × 1 × 224 × 224`. The native arrays are RGB bytes in height, width, channel order. Set `labels=False` to skip masks for inference and `native=False` to skip original-resolution inputs for Global alone. No local frame or audio caches are required.
