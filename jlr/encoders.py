"""Feature extractors for the six JLR checkpoints."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50


class VGGish(nn.Module):
    def __init__(self):
        super().__init__()
        stages = []
        channels = 1
        for width, count in [(64, 1), (128, 1), (256, 2), (512, 2)]:
            for _ in range(count):
                stages.extend([nn.Conv2d(channels, width, 3, padding=1), nn.ReLU()])
                channels = width
            stages.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*stages)
        self.embeddings = nn.Sequential(
            nn.Linear(12288, 4096), nn.ReLU(),
            nn.Linear(4096, 4096), nn.ReLU(),
            nn.Linear(4096, 128), nn.ReLU(),
        )

    def forward(self, audio):
        # VGGish's first dense layer consumes NHWC order.
        features = self.features(audio).permute(0, 2, 3, 1).contiguous()
        return self.embeddings(features.flatten(1))


class ResNet50(nn.Module):
    channels = (256, 512, 1024, 2048)

    def __init__(self):
        super().__init__()
        net = resnet50(weights=None)
        self.conv1, self.bn1 = net.conv1, net.bn1
        self.relu, self.maxpool = net.relu, net.maxpool
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3_1, self.layer4_1 = net.layer3, net.layer4

    def forward(self, images):
        x = self.maxpool(self.relu(self.bn1(self.conv1(images))))
        pyramid = []
        for stage in (self.layer1, self.layer2, self.layer3_1, self.layer4_1):
            x = stage(x)
            pyramid.append(x)
        return pyramid


def _tokens(x):
    return x.flatten(2).transpose(1, 2)


def _map(x, side):
    return x.transpose(1, 2).reshape(x.size(0), -1, side, side)


class SpatialAttention(nn.Module):
    def __init__(self, width, reduction):
        super().__init__()
        self.heads = width // 64
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.proj = nn.Linear(width, width)
        if reduction > 1:
            self.sr = nn.Conv2d(width, width, reduction, stride=reduction)
            self.norm = nn.LayerNorm(width)

    def forward(self, x, side):
        n = len(x)
        q = self.q(x).reshape(n, -1, self.heads, 64).transpose(1, 2)
        source = self.norm(_tokens(self.sr(_map(x, side)))) if hasattr(self, "sr") else x
        k, v = self.kv(source).reshape(n, -1, 2, self.heads, 64).permute(2, 0, 3, 1, 4)
        weights = ((q @ k.transpose(-2, -1)) / 8).softmax(-1)
        return self.proj((weights @ v).transpose(1, 2).reshape_as(x))


class PyramidBlock(nn.Module):
    def __init__(self, width, reduction):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.attn = SpatialAttention(width, reduction)
        hidden = width * 4
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(width, hidden)
        self.mlp.dwconv = nn.Module()
        self.mlp.dwconv.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.mlp.fc2 = nn.Linear(hidden, width)

    def forward(self, x, side):
        x = x + self.attn(self.norm1(x), side)
        expanded = _map(self.mlp.fc1(self.norm2(x)), side)
        mixed = _tokens(self.mlp.dwconv.dwconv(expanded))
        return x + self.mlp.fc2(F.gelu(mixed))


class PVTv2B5(nn.Module):
    channels = (64, 128, 320, 512)

    def __init__(self):
        super().__init__()
        previous = 3
        for i, (width, depth) in enumerate(zip(self.channels, (3, 6, 40, 3)), 1):
            embed = nn.Module()
            k, stride = (7, 4) if i == 1 else (3, 2)
            embed.proj = nn.Conv2d(previous, width, k, stride=stride, padding=k // 2)
            embed.norm = nn.LayerNorm(width)
            blocks = nn.ModuleList(PyramidBlock(width, 16 >> i) for _ in range(depth))
            setattr(self, f"patch_embed{i}", embed)
            setattr(self, f"block{i}", blocks)
            setattr(self, f"norm{i}", nn.LayerNorm(width, eps=1e-6))
            previous = width

    def forward(self, images):
        pyramid = []
        for i in range(1, 5):
            embed = getattr(self, f"patch_embed{i}")
            grid = embed.proj(images)
            side = grid.size(-1)
            x = embed.norm(_tokens(grid))
            for layer in getattr(self, f"block{i}"):
                x = layer(x, side)
            images = _map(getattr(self, f"norm{i}")(x), side).contiguous()
            pyramid.append(images)
        return pyramid
