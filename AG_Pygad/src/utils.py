
import os
import math
import time
from typing import Tuple

import numpy as np
from PIL import Image


def load_target_image(path: str, size: Tuple[int, int] | None = None):
    """
    Abre imagen RGB desde 'path' y opcionalmente redimensiona a 'size'.
    Retorna (np.uint8 array, PIL.Image).
    """
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize(size, Image.LANCZOS)
    arr = np.asarray(img, dtype=np.uint8)
    return arr, img


def flatten_rgb(arr: np.ndarray) -> np.ndarray:
    """Achata HxWxC a vector float32 en [0,255]."""
    return arr.reshape(-1).astype(np.float32)


def solution_to_image(solution, shape: Tuple[int, int, int]) -> Image.Image:
    """
    Convierte un individuo del GA a imagen PIL RGB con la forma dada.
    Redondea y recorta a [0,255].
    """
    sol = np.rint(solution).clip(0, 255).astype(np.uint8).reshape(shape)
    return Image.fromarray(sol, mode="RGB")


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Error cuadrático medio entre dos arrays de igual forma."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return float(np.mean((a - b) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    """PSNR en dB."""
    m = mse(a, b)
    if m == 0.0:
        return float("inf")
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(m)


def ensure_dir(path: str) -> None:
    """Crea directorio si no existe (idempotente)."""
    os.makedirs(path, exist_ok=True)


def timestamp() -> str:
    """Marca de tiempo YYYYMMDD-HHMMSS."""
    return time.strftime("%Y%m%d-%H%M%S")
