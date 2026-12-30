"""FP32 multi-scale deformable attention, fixed 28/14/7 feature pyramid."""
import ctypes
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import torch


@lru_cache(None)
def _compile(major, minor):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("Install the CUDA toolkit and put nvcc on PATH (see README).")
    source = Path(__file__).with_suffix(".cu")
    with TemporaryDirectory() as directory:
        library = str(Path(directory) / "sampling.so")
        subprocess.run([nvcc, "-O3", "--shared", "-Xcompiler", "-fPIC",
                        f"-arch=sm_{major}{minor}", str(source), "-o", library], check=True)
        fn = ctypes.CDLL(library).sample_pyramid
        fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5
        fn.restype = ctypes.c_int
        return fn


def sample(features, coords, coeff):
    n = features.size(0)
    tensors = features, coords, coeff
    shapes = [(n, 1029, 256), (n, 1029, 8, 3, 4, 2), (n, 1029, 8, 12)]
    if not (0 < n <= 40 and features.is_cuda):
        raise ValueError("Sampling requires 1 to 40 frames on CUDA")
    for t, shape in zip(tensors, shapes):
        if (t.shape != shape or t.device != features.device or not t.is_contiguous()
                or t.dtype != torch.float32 or t.data_ptr() % 8):
            raise ValueError(f"Expected contiguous, aligned CUDA float32 of shape {shape}")
    with torch.cuda.device(features.device):
        fn = _compile(*torch.cuda.get_device_capability())
        out = torch.empty_like(features)
        err = fn(n, features.data_ptr(), coords.data_ptr(), coeff.data_ptr(),
                 out.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"CUDA sampling error {err}")
        return out
