"""Retinal crop, aspect-preserving letterbox, and inverse mapping."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Geometry:
    original_size: tuple[int, int]
    crop: tuple[int, int, int, int]
    resized_size: tuple[int, int]
    offset: tuple[int, int]
    size: int

    def apply(self, image: Image.Image, *, binary: bool = False) -> Image.Image:
        if image.size != self.original_size:
            raise ValueError("Image and geometry dimensions differ")
        if binary:
            image = image.convert("L").point(lambda value: 255 if value else 0)
        method = Image.Resampling.NEAREST if binary else Image.Resampling.BILINEAR
        resized = image.crop(self.crop).resize(self.resized_size, method)
        canvas = Image.new(image.mode, (self.size, self.size))
        canvas.paste(resized, self.offset)
        return canvas

    def restore(self, image: Image.Image, *, binary: bool = False) -> Image.Image:
        if image.size != (self.size, self.size):
            raise ValueError("Image and padded size differ")
        x, y = self.offset
        width, height = self.resized_size
        left, top, right, bottom = self.crop
        method = Image.Resampling.NEAREST if binary else Image.Resampling.BILINEAR
        region = image.crop((x, y, x + width, y + height))
        canvas = Image.new(image.mode, self.original_size)
        canvas.paste(region.resize((right - left, bottom - top), method), (left, top))
        return canvas


def preprocess(
    path: Path, size: int, threshold: int = 12, *, clahe: bool = False
) -> tuple[Image.Image, Image.Image, Geometry]:
    if size <= 0 or not 0 <= threshold < 255:
        raise ValueError("Expected positive size and a threshold between 0 and 254")
    with Image.open(path, formats=["PNG", "JPEG", "TIFF", "BMP", "WEBP"]) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError("Multiple image frames")
        image = source.convert("RGB")
    # Use the foreground bounds for cropping, then fill enclosed dark areas in the mask.
    foreground = Image.fromarray(np.max(np.asarray(image), axis=2) > threshold).convert("L")
    crop = foreground.getbbox()
    if crop is None:
        raise ValueError("No retinal field of view detected")
    padded = Image.new("L", (image.width + 2, image.height + 2))
    padded.paste(foreground, (1, 1))
    ImageDraw.floodfill(padded, (0, 0), 127)
    foreground = padded.crop((1, 1, image.width + 1, image.height + 1)).point(
        lambda value: 0 if value == 127 else 255
    )
    left, top, right, bottom = crop
    scale = size / max(right - left, bottom - top)
    width, height = max(1, round((right - left) * scale)), max(1, round((bottom - top) * scale))
    geometry = Geometry(
        image.size, crop, (width, height), ((size - width) // 2, (size - height) // 2), size
    )
    image = geometry.apply(image)
    fov = geometry.apply(foreground, binary=True)
    if clahe:
        image = _equalize(image, fov)
    return image, fov, geometry


def _equalize(image: Image.Image, fov: Image.Image) -> Image.Image:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Install the contrast extra to enable CLAHE") from error
    lab = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    rgb[np.asarray(fov) == 0] = 0
    return Image.fromarray(rgb)


def normalize(image: Image.Image, model: str) -> np.ndarray:
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    if model == "gan":
        pixels = 2 * pixels - 1
    elif model == "classification":
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        pixels = (pixels - mean) / std
    elif model != "segmentation":
        raise ValueError(f"Unknown normalization: {model}")
    return pixels.transpose(2, 0, 1)


def prepare_input(path: Path, model: str, config: dict) -> tuple[np.ndarray, Image.Image, Geometry]:
    """Apply a configured model's geometry and return a CHW tensor and its mapping."""
    size = config["resolutions"][model]
    image, fov, geometry = preprocess(path, size, **config.get("preprocessing", {}))
    return normalize(image, model), fov, geometry
