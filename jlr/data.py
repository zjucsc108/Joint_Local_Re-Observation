"""AVSBench test clips for JLR. All file access is read-only."""
import csv
import hashlib
import io
import math
import pickle
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF


# Inference batch size can differ from the metric group size. Both rely on
# the same original CSV order. Hash one ID per line, without a final newline.
_SPLIT = {
    "ms3": ("ms3_meta_data.csv", "video_id", 64,
            "7952a82aa5a1d8cee6f7422f05d95aa6bfecdae6d0190a74fcc05ca028086598"),
    "s4": ("s4_meta_data.csv", "name", 740,
           "620d4f978c8101aca1663bba08745a279b4da49e77991de553a717e324d73e49"),
    "avss": ("metadata.csv", "uid", 1554,
             "2c53877fff531823c405133fd88cc1f5430ee747c4521330fe32dbe4555ff253"),
}


def _component(value):
    if not value or value in (".", "..") or "/" in value or "\\" in value:
        raise ValueError(f"Invalid path component in metadata: {value!r}")
    return value


class _LogMelReader(pickle.Unpickler):
    """Read only the tensor representation used by official MS3/S4 files."""

    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return torch._utils._rebuild_tensor_v2
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        raise pickle.UnpicklingError(f"Unexpected object in log-mel input: {module}.{name}")


@lru_cache(maxsize=1)
def _mel_filters():
    """VGGish magnitude filters with triangular weights on the HTK mel scale."""
    def mel(hz):
        return 1127.0 * np.log(1.0 + hz / 700.0)

    bins = mel(np.linspace(0., 8000., 257))[:, None]
    edges = np.linspace(mel(125.), mel(7500.), 66)
    rising = (bins - edges[:-2]) / np.diff(edges)[:-1]
    falling = (edges[2:] - bins) / np.diff(edges)[1:]
    weights = np.maximum(0., np.minimum(rising, falling))
    weights[0] = 0.
    return weights


def _semantic_audio(path):
    """Recreate the VGGish input from the released AVSS PCM audio."""
    import soundfile as sf

    pcm, sample_rate = sf.read(str(path), dtype="int16")
    wave = pcm / 32768.
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if sample_rate != 16000:
        import resampy
        wave = resampy.resample(wave, sample_rate, 16000)
    # 25 ms windows at 10 ms intervals, periodic Hann and a 512-point FFT.
    frames = np.lib.stride_tricks.sliding_window_view(wave, 400)[::160]
    hann = .5 - .5 * np.cos(2 * np.pi / 400 * np.arange(400))
    spectrum = np.abs(np.fft.rfft(frames * hann, 512))
    features = np.log(np.dot(spectrum, _mel_filters()) + .01)
    windows = len(features) // 96
    return torch.from_numpy(features[:96 * windows].reshape(windows, 1, 96, 64)).float()


def _audio(path, semantic):
    if semantic:
        audio = _semantic_audio(path)
    else:
        with path.open("rb") as f:
            audio = _LogMelReader(f).load()
    if (not isinstance(audio, torch.Tensor) or audio.dtype != torch.float32
            or audio.shape[1:] != (1, 96, 64) or not torch.isfinite(audio).all()
            or not (1 <= len(audio) <= 10 if semantic else len(audio) == 5)):
        raise ValueError(f"Invalid log-mel tensor for {path}")
    if semantic and len(audio) < 10:
        # Audio and video can have different lengths. Keep every audio window.
        audio = torch.cat((audio, audio.new_zeros(10 - len(audio), 1, 96, 64)))
    return audio.detach()


def _video_frames(path, match_paths):
    """Decode MS3/S4 originals. S4 also checks the distributed RGB frames."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video or frame rate: {path}")
        offsets = [math.ceil(slot * fps) - 2 for slot in range(1, 6)]
        if offsets[0] < 0:
            raise ValueError(f"Invalid sampling positions for {path}")
        samples = [cv2.imread(str(p)) for p in match_paths]
        if any(img is None for img in samples):
            raise ValueError(f"Missing reference frame for {path}")
        frames = []
        for i, offset in enumerate(offsets):
            cap.set(cv2.CAP_PROP_POS_FRAMES, offset)
            ok, bgr = cap.read()
            if samples and (not ok or not np.array_equal(cv2.resize(bgr, (224, 224)), samples[i])):
                break
            if not ok:
                raise ValueError(f"Missing video frame {offset} in {path}")
            if not samples and min(bgr.shape[:2]) <= 224:
                raise ValueError(f"MS3 refinement requires the original video above 224 pixels: {path}")
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if len(frames) == 5:
            return frames

        # Variable-rate S4 clips can miss the nominal offsets. Find the
        # nearest exact match for each supplied PNG, taking earlier ties.
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frames, distances = [None] * 5, [math.inf] * 5
        position = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            small = cv2.resize(bgr, (224, 224))
            for i, ref in enumerate(samples):
                distance = abs(position - offsets[i])
                if distance < distances[i] and np.array_equal(small, ref):
                    frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    distances[i] = distance
            position += 1
        if any(image is None for image in frames):
            raise ValueError(f"Cannot exactly align S4 native frames: {path}. Check videos and OpenCV version.")
        return frames
    finally:
        cap.release()


def _target(path, task):
    with Image.open(path) as mask:
        if task == "avss":
            mask = np.asarray(mask.resize((224, 224), Image.Resampling.NEAREST), dtype=np.int64)
            if mask.ndim != 2 or not np.all(((0 <= mask) & (mask <= 70)) | (mask == 255)):
                raise ValueError(f"Expected AVSS class indices at {path}")
            return torch.from_numpy(mask.copy()).unsqueeze(0)
        mode = "P" if task == "ms3" else "1"
        y = TF.to_tensor(TF.resize(mask.convert(mode), [224, 224]))
        if not ((y == 0) | (y == 1)).all():
            raise ValueError(f"Expected binary mask at {path}")
        return y


class Dataset(torch.utils.data.Dataset):
    """One test clip per item. Disable labels for inference or native RGB for Global."""

    def __init__(self, task, root, *, labels=True, native=True):
        if task not in _SPLIT:
            raise ValueError("Expected task ms3, s4 or avss")
        self.task, self.root = task, Path(root)
        self.labels, self.native = labels, native
        filename, key, count, digest = _SPLIT[task]
        with (self.root / filename).open(encoding="utf-8-sig", newline="") as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
        self.ids = [_component(row[key]) for row in self.rows]
        self.order_sha256 = hashlib.sha256("\n".join(self.ids).encode()).hexdigest()
        if len(self.ids) != count or self.order_sha256 != digest:
            raise ValueError(f"Expected the original {count} test IDs in CSV order. Check {filename}.")
        if task == "avss":
            subsets = [r["label"] for r in self.rows]
            if not set(subsets) <= {"v1s", "v1m", "v2"} or subsets.count("v2") != 750:
                raise ValueError("Unexpected AVSS subset composition")

    def __len__(self):
        return len(self.ids)

    def _paths(self, index):
        row, name = self.rows[index], self.ids[index]
        if self.task == "avss":
            folder = self.root / row["label"] / name
            slots = range(10 if row["label"] == "v2" else 5)
            images = [folder / "frames" / f"{i}.jpg" for i in slots]
            masks = [folder / "labels_semantic" / f"{i}.png" for i in slots]
            return images, masks, folder / "audio.wav", None

        folder = self.root / (self.task + "_data")
        if self.task == "s4":
            suffix = Path("test") / _component(row["category"])
            visual, videos, stem = suffix, suffix, name
        else:
            suffix = Path("test")
            visual, videos, stem = Path(), Path(), name + ".mp4"
        frames = [folder / "visual_frames" / visual / name / f"{stem}_{i}.png" for i in range(1, 6)]
        masks = [folder / "gt_masks" / suffix / name / f"{name}_{i}.png" for i in range(1, 6)]
        audio = folder / "audio_log_mel" / suffix / (name + ".pkl")
        video = folder / "raw_videos" / videos / (name + ".mp4")
        return frames, masks, audio, video

    def __getitem__(self, index):
        paths, masks, audio, video = self._paths(index)
        semantic = self.task == "avss"
        length = 10 if semantic else 5
        n = len(paths)
        images = torch.zeros(length, 3, 224, 224, dtype=torch.float32)
        originals = []
        for i, path in enumerate(paths):
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                if semantic and self.native:
                    originals.append(np.array(rgb))
                pixels = TF.to_tensor(TF.resize(rgb, [224, 224]))
                images[i] = TF.normalize(pixels, [.485, .456, .406], [.229, .224, .225])

        result = {
            "name": self.ids[index], "images": images, "audio": _audio(audio, semantic),
            "valid": torch.arange(length) < n,
            "paths": [str(p if semantic else video) for p in paths] + [""] * (length - n),
        }
        if self.native:
            if semantic:
                originals.extend(np.zeros((224, 224, 3), np.uint8) for _ in range(length - n))
            else:
                originals = _video_frames(video, paths if self.task == "s4" else [])
            result["native"] = originals
        if self.labels:
            targets = [_target(p, self.task) for p in masks]
            if len(targets) != n:
                raise ValueError(f"Missing frame labels for {self.ids[index]}")
            targets.extend(torch.full_like(targets[0], 255) for _ in range(length - n))
            result["target"] = torch.stack(targets)
        return result


def collate(samples):
    """Stack fixed-shape tensors. Keep source RGB in clip and frame order."""
    return {
        key: torch.stack([s[key] for s in samples]) if isinstance(value, torch.Tensor)
        else [s[key] for s in samples]
        for key, value in samples[0].items()
    }
