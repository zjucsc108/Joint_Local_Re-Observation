"""Small checks that require no weights, clips or network access."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import wave

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from evaluate import compare
from infer import load_clip, save
from jlr.model import VGGISH, WEIGHTS, crop, refine, select, verify, verify_audio
from jlr.sampling import sample


class TestLocalPass(unittest.TestCase):
    def test_entropy_argmax_and_ties(self):
        for channels in (1, 71):
            # A certain background except for a 112-square uniform prediction.
            x = torch.zeros(2, channels, 224, 224)
            x[0, 0] = 20
            x[0, 0, 30:142, 85:197] = 0
            self.assertEqual(select(x).tolist(), [[30, 85], [0, 0]])

    def test_native_sampling(self):
        # At twice the nominal resolution, every sample lands on a pixel center.
        image = np.indices((448, 448)).sum(0).astype(np.uint8)
        native = [[np.repeat(image[..., None], 3, axis=2)]]
        actual = crop(native, torch.tensor([[10, 70]]))
        # FP32 grid coordinates round slightly at discontinuities. Recover bytes.
        red = ((actual[0, 0] * .229 + .485) * 255).round().byte()
        self.assertTrue(torch.equal(red, torch.from_numpy(image[20:244, 140:364])))

    def test_feather_and_half(self):
        first = torch.full((1, 1, 224, 224), -2.)
        origins = torch.tensor([[100, 12]])
        result = refine(first, torch.full_like(first, 6.), origins)
        self.assertTrue((first == -2.).all())
        self.assertEqual(result[0, 0, 99:110, 62].tolist(),
                         [-2., -2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2., 2.])
        self.assertEqual(result[0, 0, 211, 62].item(), -2.)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_sampler(self):
        # Reference implementation for the three pyramid levels.
        torch.manual_seed(2026)
        x = torch.randn(1, 1029, 256, device="cuda")
        coords = torch.rand(1, 1029, 8, 3, 4, 2, device="cuda") * 1.2 - .1
        weights = torch.randn(1, 1029, 8, 12, device="cuda").softmax(-1)
        result = sample(x, coords, weights)
        parts = []
        for level, (side, values) in enumerate(zip((28, 14, 7), x.split([784, 196, 49], 1))):
            values = values.transpose(1, 2).reshape(8, 32, side, side)
            grid = coords[0, :, :, level].transpose(0, 1) * 2 - 1
            parts.append(F.grid_sample(values, grid, align_corners=False))
        points = torch.cat(parts, -1).permute(2, 0, 1, 3)
        expected = (points * weights[0, :, :, None]).sum(-1).reshape_as(result)
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)


class TestFiles(unittest.TestCase):
    def test_custom_clip_and_semantic_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "frames").mkdir()
            for i in range(5):
                Image.new("RGB", (320, 256), (i, i, 0)).save(folder / "frames" / f"{i}.png")
            with wave.open(str(folder / "audio.wav"), "wb") as audio:
                audio.setparams((1, 2, 48000, 0, "NONE", ""))
                audio.writeframes(bytes(48000 * 2 * 5))
            item = load_clip(folder, "avss", True)
            self.assertEqual(item["valid"].tolist(), [True] * 5 + [False] * 5)
            self.assertEqual(item["audio"].shape, (10, 1, 96, 64))
            self.assertEqual(item["native"][4][0, 0].tolist(), [4, 4, 0])
            self.assertNotIn("target", item)
            x = torch.zeros(5, 71, 2, 3)
            x[:, 70] = 1
            save(x, folder / "masks", True)
            with Image.open(folder / "masks/00.png") as image:
                self.assertEqual(image.getpixel((0, 0)), 70)
            self.assertTrue(np.array_equal(np.load(folder / "masks/logits.npy"), x.numpy()))

    def test_reject_wrong_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                verify(tmp, "ms3_b5.pth")
            (Path(tmp) / "ms3_b5.pth").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                verify(tmp, "ms3_b5.pth")

    def test_vggish_file_selection(self):
        from hashlib import sha256

        files = {VGGISH: b"original", "vggish.pth": b"legacy"}
        specs = {name: {"bytes": len(data), "sha256": sha256(data).hexdigest()}
                 for name, data in files.items()}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(WEIGHTS, specs):
            original = Path(tmp) / VGGISH
            legacy = Path(tmp) / "vggish.pth"
            with self.assertRaisesRegex(FileNotFoundError, "vggish-10086976"):
                verify_audio(tmp)
            legacy.write_bytes(files[legacy.name])
            self.assertEqual(verify_audio(tmp), legacy)
            original.write_bytes(files[original.name])
            self.assertEqual(verify_audio(tmp), original)
            original.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                verify_audio(tmp)

    def test_table_requires_both_metrics(self):
        scores = {"Global": {"J": 62.0856, "F": 73.1275},
                  "Refined": {"J": 64.3433, "F": 75.0917}}
        self.assertTrue(compare("ms3", "b5", scores))
        scores["Refined"]["F"] += .01
        self.assertFalse(compare("ms3", "b5", scores))


if __name__ == "__main__":
    unittest.main()
