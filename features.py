from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2lab


def read_image(path, mode="RGB"):
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def write_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


@dataclass(frozen=True)
class BlockGrid:
    height: int
    width: int
    size: int = 8

    def __post_init__(self):
        if self.height < 1 or self.width < 1 or self.size < 2:
            raise ValueError("Positive image dimensions and block size >= 2 required")

    @property
    def shape(self):
        return tuple((length + self.size - 1) // self.size for length in (self.height, self.width))

    def blocks(self, image):
        if image.shape[:2] != (self.height, self.width):
            raise ValueError("Image dimensions do not match grid")
        rows, cols = self.shape
        side = self.size
        # NaNs exclude padding from statistics for partial edge blocks.
        padding = [(0, rows * side - self.height), (0, cols * side - self.width)]
        padding.extend([(0, 0)] * (image.ndim - 2))
        padded = np.pad(image.astype(np.float32), padding, constant_values=np.nan)
        return padded.reshape(rows, side, cols, side, *image.shape[2:]).swapaxes(1, 2)

    def expand(self, values):
        pixels = np.asarray(values).reshape(self.shape)
        pixels = pixels.repeat(self.size, axis=0).repeat(self.size, axis=1)
        return pixels[:self.height, :self.width]

    def water_fractions(self, mask):
        return np.nanmean(self.blocks(mask), axis=(2, 3)).ravel()


def extract_features(image, grid):
    """Five block features: mean Lab, lightness std, lightness gradient."""
    rgb = image.astype(np.float32) / 255.0
    lab = rgb2lab(rgb)
    lab_blocks = grid.blocks(lab)
    lab_means = np.nanmean(lab_blocks, axis=(2, 3))
    lightness = lab_blocks[..., 0]
    lightness_std = np.nanstd(lightness, axis=(2, 3))
    horizontal = np.abs(np.diff(lightness, axis=3))
    vertical = np.abs(np.diff(lightness, axis=2))
    total = sum(np.nansum(delta, axis=(2, 3)) for delta in (horizontal, vertical))
    count = sum(np.isfinite(delta).sum(axis=(2, 3)) for delta in (horizontal, vertical))
    gradient = np.divide(total, count, out=np.zeros_like(total), where=count != 0)
    values = np.concatenate(
        (lab_means, lightness_std[..., None], gradient[..., None]), axis=-1
    )
    return values.reshape(-1, values.shape[-1]).astype(np.float64)


def training_labels(fractions):
    labels = np.full(fractions.shape, -1, dtype=np.int8)
    labels[fractions <= 0.2] = 0
    labels[fractions >= 0.8] = 1
    return labels
