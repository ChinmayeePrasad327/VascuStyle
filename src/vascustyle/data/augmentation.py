"""Seeded, mild training-time transformations with shared geometry."""

from random import Random

from PIL import Image, ImageEnhance


def augment_training(
    image: Image.Image,
    *,
    split: str,
    rng: Random,
    masks: tuple[Image.Image, ...] = (),
) -> tuple[Image.Image, tuple[Image.Image, ...]]:
    if split != "train":
        raise ValueError("Conventional augmentation requires a training image")
    if any(mask.size != image.size for mask in masks):
        raise ValueError("Paired masks and image must have the same dimensions")
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        masks = tuple(mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for mask in masks)
    angle = rng.uniform(-5, 5)
    image = image.convert("RGB").rotate(angle, Image.Resampling.BILINEAR)
    masks = tuple(mask.rotate(angle, Image.Resampling.NEAREST) for mask in masks)
    for enhancer, deviation in (
        (ImageEnhance.Brightness, 0.10),
        (ImageEnhance.Contrast, 0.10),
        (ImageEnhance.Color, 0.05),
    ):
        image = enhancer(image).enhance(rng.uniform(1 - deviation, 1 + deviation))
    gamma = rng.uniform(0.9, 1.1)
    lookup = [round(255 * (value / 255) ** gamma) for value in range(256)]
    return image.point(lookup * 3), masks
