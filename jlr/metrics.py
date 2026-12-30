"""Table 1 AVSBench metrics, grouped by clip order independently of model batch size."""

import torch


def _fscore(precision, recall):
    f = 1.3 * precision * recall / (0.3 * precision + recall)
    return f.masked_fill(torch.isnan(f), 0.0)


def _binary(logits, target):
    # Sigmoid, threshold construction and the reductions are all CPU FP32.
    probability = logits[:, 0].cpu().sigmoid()
    target = target.cpu()
    if not ((target == 0) | (target == 1)).all():
        raise ValueError("Expected binary masks with labels 0 and 1")
    truth = target.bool()
    fg = probability > 0.5
    area = truth.sum((1, 2))
    empty = area == 0
    intersection = torch.where(empty, (~fg).sum((1, 2)), (fg & truth).sum((1, 2)))
    union = torch.where(empty, truth[0].numel(), (fg | truth).sum((1, 2)))
    j = (intersection.float() / (union.float() + 1e-7)).mean()

    if empty.all():
        return float(j), 0.0

    # Each pixel contributes to every threshold <= its probability. A reverse
    # cumulative histogram recovers all 255 counts without expanding the masks.
    thresholds = torch.linspace(0, 1 - 1e-10, 255, dtype=torch.float32)
    bins = torch.searchsorted(thresholds, probability.contiguous(), right=True)
    n = len(probability)
    bins += torch.arange(n)[:, None, None] * 256

    def counts(values):
        histogram = torch.bincount(values.flatten(), minlength=n * 256).reshape(n, 256)
        return histogram.flip(1).cumsum(1).flip(1)[~empty, 1:].float()

    tp = counts(bins[truth])
    precision = tp / (counts(bins) + 1e-20)
    recall = tp / (area[~empty, None].float() + 1e-20)
    curves = _fscore(precision, recall)
    total = torch.zeros_like(thresholds)
    for curve in curves:
        total += curve
    return float(j), float((total / len(curves)).max())


def _semantic(logits, target):
    # Keep softmax on the inference device for the same FP32 tie behavior.
    prediction = logits.softmax(dim=1).argmax(dim=1).cpu()
    target = target.cpu()
    if target.is_floating_point() and not torch.equal(target, target.round()):
        raise ValueError("AVSS labels must be integer class IDs")
    target = target.long()
    valid = target != 255
    if ((target[valid] < 0) | (target[valid] >= 71)).any():
        raise ValueError("Expected AVSS labels 0 to 70 or ignore index 255")

    totals = torch.zeros(3, 71, dtype=torch.float32)
    for pred, truth, keep in zip(prediction, target, valid):
        pred, truth = pred[keep], truth[keep]
        overlap = torch.bincount(pred[pred == truth], minlength=71).float()
        positives = torch.bincount(pred, minlength=71).float()
        labels = torch.bincount(truth, minlength=71).float()
        union = positives + labels - overlap
        totals[0] += overlap / (2.220446049250313e-16 + union)
        totals[1] += _fscore(overlap / positives, overlap / labels)
        totals[2] += (union != 0).float()
    return totals


class Meter:
    """Accumulate one output mode. Call compute() once all clips have arrived.

    Pass clips in split order. Binary tasks score pairs, AVSS scores groups of
    four, including the final shorter group. Results are percentages.
    """

    def __init__(self, task):
        if task not in ("ms3", "s4", "avss"):
            raise ValueError("Unknown AVSBench task")
        self.task = task
        self.group_size = 4 if task == "avss" else 2
        self.pending = []
        self.binary = []
        self.semantic = torch.zeros(3, 71, dtype=torch.float32)
        self.frames = 0
        self.finished = False

    @torch.no_grad()
    def update(self, logits, target, valid):
        """Use FP32 B,T,C,H,W logits, B,T,[1,]H,W labels and B,T validity."""
        if self.finished:
            raise RuntimeError("Metric is already finalized")
        if logits.ndim != 5 or logits.dtype != torch.float32:
            raise ValueError("Expected FP32 B,T,C,H,W logits")
        b, t, c, h, w = logits.shape
        if not b or c != (71 if self.task == "avss" else 1):
            raise ValueError("Incorrect batch size or channel count")
        if target.shape == (b, t, 1, h, w):
            target = target[:, :, 0]
        if target.shape != (b, t, h, w) or valid.shape != (b, t) or valid.dtype != torch.bool:
            raise ValueError("Target or valid frame mask does not match predictions")
        valid = valid.cpu()
        if not valid.any(dim=1).all():
            raise ValueError("Each clip needs at least one valid labelled frame")
        target = target.cpu()
        for clip, mask, keep in zip(logits, target, valid):
            # Select before buffering so padded logits cannot enter any metric.
            idx = keep.nonzero().flatten()
            self.pending.append((clip.index_select(0, idx.to(clip.device)), mask[idx]))
            self.frames += len(idx)
            if len(self.pending) == self.group_size:
                self._reduce()

    def _reduce(self):
        if not self.pending:
            return
        outputs, labels = zip(*self.pending)
        logits = torch.cat(outputs)
        target = torch.cat(labels)
        self.pending.clear()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite logits on valid frames")
        if self.task == "avss":
            self.semantic += _semantic(logits, target)
        else:
            self.binary.append(_binary(logits, target))

    @torch.no_grad()
    def compute(self):
        if not self.frames:
            raise ValueError("No frames to score")
        self._reduce()
        self.finished = True
        if self.task == "avss":
            # Absent classes count as zero in the fixed 71-class mean.
            j, f = (self.semantic[:2] / self.semantic[2].clamp_min(1)).mean(dim=1)
        else:
            j, f = (sum(column) / len(self.binary) for column in zip(*self.binary))
        return {"J": 100.0 * float(j), "F": 100.0 * float(f)}
