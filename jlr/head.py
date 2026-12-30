"""AVSegFormer inference at 224 pixels. Queries are shared across JLR passes."""
import torch
from torch import nn
from torch.nn import functional as F

from .sampling import sample


class DeformableAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.sampling_offsets = nn.Linear(256, 192)
        self.attention_weights = nn.Linear(256, 96)
        self.value_proj = nn.Linear(256, 256)
        self.output_proj = nn.Linear(256, 256)

    def forward(self, tokens, positions, centers, scales):
        keys = tokens + positions
        offset = self.sampling_offsets(keys).reshape(len(keys), -1, 8, 3, 4, 2)
        points = centers + offset / scales
        weights = self.attention_weights(keys).reshape(len(keys), -1, 8, 12).softmax(-1)
        return self.output_proj(sample(self.value_proj(tokens), points, weights))


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = DeformableAttention()
        self.norm1 = nn.LayerNorm(256)
        self.norm2 = nn.LayerNorm(256)
        self.linear1 = nn.Linear(256, 2048)
        self.linear2 = nn.Linear(2048, 256)

    def forward(self, tokens, positions, centers, scales):
        x = self.norm1(tokens + self.self_attn(tokens, positions, centers, scales))
        return self.norm2(x + self.linear2(F.gelu(self.linear1(x))))


class QueryLayer(nn.Module):
    """The audio and visual stacks use different biases and feedforward widths."""
    def __init__(self, audio):
        super().__init__()
        self.audio = audio
        self.self_attn = nn.MultiheadAttention(256, 8, bias=not audio, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(256, 8, bias=not audio, batch_first=True)
        self.norm1 = nn.LayerNorm(256)
        self.norm2 = nn.LayerNorm(256)
        self.norm3 = nn.LayerNorm(256)
        if audio:
            self.ffn = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256))
        else:
            self.linear1 = nn.Linear(256, 2048)
            self.linear2 = nn.Linear(2048, 256)

    def forward(self, q, context, mask=None):
        # Distinct key avoids the bias-dependent self-attention path in PyTorch 2.0.
        key = q.clone() if self.audio else q
        q = self.norm1(q + self.self_attn(q, key, q)[0])
        q = self.norm2(q + self.cross_attn(q, context, context, key_padding_mask=mask)[0])
        update = self.ffn(q) if self.audio else self.linear2(F.gelu(self.linear1(q)))
        return self.norm3(q + update)


def _stack(factory):
    module = nn.Module()
    module.layers = nn.ModuleList(factory() for _ in range(6))
    return module


class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(256, 256, bias=False)
        self.kv_proj = nn.Linear(256, 512, bias=False)
        self.proj = nn.Linear(256, 256)

    def forward(self, features, audio):
        n = len(audio)
        pixels = features.flatten(2).transpose(1, 2)
        k, v = self.kv_proj(pixels).reshape(n, -1, 2, 8, 32).permute(2, 0, 3, 1, 4)
        q = self.q_proj(audio).reshape(n, 8, 1, 32)
        weights = ((q @ k.transpose(-2, -1)) * (32 ** -0.5)).softmax(-1)
        gates = self.proj((weights @ v).reshape(n, 1, 256)).sigmoid()
        return features * gates.reshape(n, 256, 1, 1)


def _projection(width):
    return nn.Sequential(nn.Conv2d(width, 256, 1), nn.GroupNorm(32, 256))


class Head(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.level_embed = nn.Parameter(torch.empty(3, 256))
        self.in_proj = nn.ModuleList(map(_projection, channels))
        self.query_generator = _stack(lambda: QueryLayer(audio=True))
        self.query_generator.query = nn.Embedding(300, 256)
        self.learnable_query = nn.Embedding(300, 256)
        self.transformer = nn.Module()
        self.transformer.encoder = _stack(EncoderLayer)
        self.transformer.decoder = _stack(lambda: QueryLayer(audio=False))

        self.lateral_conv = _projection(256)
        self.out_conv = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1),
                                      nn.GroupNorm(32, 256), nn.ReLU())
        self.fusion_block = Mixer()
        self.mlp = nn.Module()
        self.mlp.layers = nn.ModuleList([
            nn.Conv2d(300, 2048, 1), nn.Conv2d(2048, 2048, 1), nn.Conv2d(2048, 256, 1)
        ])
        self.fc = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, classes, 1, bias=False),
        )

    def geometry(self):
        """Coordinates refer to pixel centers, sine positions are one-based."""
        device = self.level_embed.device
        positions, centers = [], []
        freq = 10000 ** (torch.arange(64, device=device, dtype=torch.float32) / 64)
        for index, side in enumerate((28, 14, 7)):
            axis = torch.arange(1, side + 1, device=device, dtype=torch.float32)
            y, x = torch.meshgrid(axis, axis, indexing="ij")
            angles = torch.stack([y, x], dim=-1).reshape(-1, 2, 1) / freq
            code = torch.stack([angles.sin(), angles.cos()], dim=-1)
            positions.append(code.reshape(-1, 256) + self.level_embed[index])
            # Use tensor division. Scalar division can round to a different FP32
            # center and change the winning entropy window.
            coords = torch.stack([x, y], dim=-1).reshape(-1, 2) - .5
            centers.append(coords / axis[-1:])
        scales = self.level_embed.new_tensor([28, 14, 7]).reshape(3, 1, 1)
        return torch.cat(positions), torch.cat(centers).reshape(1, -1, 1, 1, 1, 2), scales

    def queries(self, audio):
        q = self.query_generator.query.weight.repeat(len(audio), 1, 1)
        for layer in self.query_generator.layers:
            q = layer(q, audio)
        return q

    def forward(self, pyramid, audio, queries, geometry):
        fine, *coarse = [proj(x) for proj, x in zip(self.in_proj, pyramid)]
        memory = torch.cat([x.flatten(2).transpose(1, 2) for x in coarse], dim=1)
        for layer in self.transformer.encoder.layers:
            memory = layer(memory, *geometry)

        q = queries + self.learnable_query.weight
        mask = torch.zeros(memory.shape[:2], dtype=torch.bool, device=memory.device)
        for layer in self.transformer.decoder.layers:
            q = layer(q, memory, mask)

        spatial = memory[:, :784].transpose(1, 2).reshape(len(audio), 256, 28, 28)
        fine = self.lateral_conv(fine) + F.interpolate(
            spatial, size=(56, 56), mode="bilinear", align_corners=False)
        fused = self.fusion_block(self.out_conv(fine), audio)
        maps = torch.einsum("bqc,bchw->bqhw", q, fused)
        a, b, c = self.mlp.layers
        return self.fc(fused + c(F.relu(b(F.relu(a(maps))))))
