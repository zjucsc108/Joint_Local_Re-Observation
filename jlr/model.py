"""Joint local re-observation with one shared AVSegFormer predictor."""
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .encoders import PVTv2B5, ResNet50, VGGish
from .head import Head

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = json.loads((ROOT / "weights.json").read_text())
VGGISH = "vggish-10086976.pth"


def verify(directory, name):
    path = Path(directory) / name
    spec = WEIGHTS[name]
    digest = sha256()
    if not path.is_file():
        raise FileNotFoundError(f"Place {name} in {directory} (see README).")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if path.stat().st_size != spec["bytes"] or digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"Wrong size or SHA-256 for {path}")
    return path


def verify_audio(directory):
    """Prefer the original TorchVGGish file. Accept the previous export on its own."""
    if not (Path(directory) / VGGISH).exists() and (Path(directory) / "vggish.pth").is_file():
        return verify(directory, "vggish.pth")
    return verify(directory, VGGISH)


def select(logits):
    """Return top-left (y, x) for each maximum mean entropy window."""
    if logits.size(1) == 1:
        p = logits[:, 0].sigmoid().clamp(1e-7, 1 - 1e-7)
        entropy = -(p * p.log() + (1 - p) * (1 - p).log()) / math.log(2)
    else:
        # Keep the class reduction framewise to bound peak memory on AVSS.
        maps = []
        for frame in logits:
            logp = frame.log_softmax(0)
            maps.append(-(logp.exp() * logp).sum(0) / math.log(71))
        entropy = torch.stack(maps)
    scores = F.avg_pool2d(entropy[:, None], 112, stride=1)
    flat = scores.flatten(1).argmax(1)
    return torch.stack([flat // 113, flat % 113], dim=1)


def crop(native, origins):
    """Sample the selected square from native RGB in one bilinear operation."""
    device = origins.device
    offset = (torch.arange(224, device=device) + .5) / 224 * 112
    ys, xs = ((origins[..., None] + offset) / 224 * 2 - 1).unbind(1)
    grid = torch.stack(torch.broadcast_tensors(xs[:, None, :], ys[:, :, None]), -1)
    # Match the CPU normalization table exactly, including rounding.
    table = torch.arange(256, dtype=torch.float32).div_(255).to(device)
    frames = (frame for clip in native for frame in clip)
    start, patches = 0, []
    for _, group in groupby(frames, key=lambda x: x.shape):
        packed = torch.from_numpy(np.stack(list(group))).to(device)
        end = start + len(packed)
        rgb = table.index_select(0, packed.flatten().int()).view_as(packed)
        patches.append(F.grid_sample(rgb.permute(0, 3, 1, 2), grid[start:end],
                                     padding_mode="border", align_corners=False))
        start = end
    if start != len(origins):
        raise ValueError("One native frame per temporal slot is required")
    pixels = torch.cat(patches)
    mean = pixels.new_tensor([.485, .456, .406])[:, None, None]
    std = pixels.new_tensor([.229, .224, .225])[:, None, None]
    return (pixels - mean) / std


def refine(first, local, origins):
    """Feather the correction over eight pixels and apply 0.5 in logit space."""
    axis = torch.arange(112, device=first.device, dtype=first.dtype)
    edge = torch.minimum(axis, 111 - axis)
    feather = (torch.minimum(edge[:, None], edge[None, :]) / 8).clamp(max=1)
    small = F.interpolate(local, size=(112, 112), mode="bilinear", align_corners=False)
    result = first.clone()
    for i, (y, x) in enumerate(origins.tolist()):
        window = result[i, :, y:y+112, x:x+112]
        raw = window + feather * (small[i] - window)
        window.add_(.5 * (raw - window))
    return result


class JLR(nn.Module):
    def __init__(self, task, backbone):
        super().__init__()
        self.backbone = {"b5": PVTv2B5, "r50": ResNet50}[backbone]()
        self.vggish = VGGish()
        self.audio_proj = nn.Linear(128, 256)
        self.head = Head(self.backbone.channels, 71 if task == "avss" else 1)

    @torch.inference_mode()
    def forward(self, images, audio, valid, native=None):
        """Pass normalized B,T,3,224,224 images, log-mels and a B,T validity mask."""
        device = self.audio_proj.weight.device
        frames = images.flatten(0, 1).to(device)
        flags = valid.to(device, dtype=torch.float32).reshape(-1, 1, 1, 1)
        sound = self.vggish(audio.flatten(0, 1).to(device))
        projected = self.audio_proj(sound.unsqueeze(1))
        queries = self.head.queries(projected)
        geometry = self.head.geometry()

        def predict(x):
            pyramid = [level * flags for level in self.backbone(x)]
            return self.head(pyramid, projected, queries, geometry) * flags

        first = predict(frames)
        outputs = {"Global": first.unflatten(0, valid.shape)}
        if native is not None:
            origins = select(first)
            local = predict(crop(native, origins) * flags)
            corrected = refine(first, local, origins)
            outputs["Refined"] = corrected.unflatten(0, valid.shape)
        return outputs


def load_model(task, backbone, directory):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    task_file = verify(directory, f"{task}_{backbone}.pth")
    audio_file = verify_audio(directory)
    state = torch.load(task_file, map_location="cpu", weights_only=True)
    audio = torch.load(audio_file, map_location="cpu", weights_only=True)
    state.update({"vggish." + key: value for key, value in audio.items()})
    model = JLR(task, backbone)
    model.load_state_dict(state, strict=True)
    model.weight_files = (task_file.name, audio_file.name)
    return model.eval().requires_grad_(False).cuda()
