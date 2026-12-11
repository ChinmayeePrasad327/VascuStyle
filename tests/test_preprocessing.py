from random import Random

import numpy as np
import pytest
from PIL import Image, ImageDraw

from vascustyle.data.augmentation import augment_training
from vascustyle.data.preprocessing import normalize, preprocess


@pytest.mark.parametrize("clahe", [False, True])
def test_preprocessing_and_inverse_geometry(tmp_path, clahe):
    source = Image.new("RGB", (100, 64))
    ImageDraw.Draw(source).ellipse((10, 12, 89, 51), fill=(192, 74, 66))
    ImageDraw.Draw(source).rectangle((45, 28, 54, 35), fill="black")
    path = tmp_path / "source.png"
    source.save(path)
    image, fov, geometry = preprocess(path, 80, clahe=clahe)
    assert image.size == fov.size == (80, 80)
    assert geometry.crop == (10, 12, 90, 52)
    assert geometry.resized_size == (80, 40)
    assert fov.getpixel((40, 40)) == 255
    assert fov.getpixel((40, 0)) == 0
    mask = Image.new("L", source.size)
    ImageDraw.Draw(mask).rectangle((30, 24, 40, 30), fill=255)
    restored = geometry.restore(geometry.apply(mask, binary=True), binary=True)
    assert restored.tobytes() == mask.tobytes()
    for profile in ("classification", "segmentation", "gan"):
        result = normalize(image, profile)
        assert result.shape == (3, 80, 80)
        assert result.dtype == np.float32
        assert np.isfinite(result).all()
    assert normalize(image, "gan").min() == -1


def test_geometric_augmentation_is_shared_and_training_only():
    mask = Image.new("L", (64, 64))
    ImageDraw.Draw(mask).rectangle((22, 20, 40, 42), fill=255)
    image, (paired, fov) = augment_training(
        mask.convert("RGB"), split="train", rng=Random(42), masks=(mask, mask)
    )
    assert paired.tobytes() == fov.tobytes()
    assert set(np.unique(np.asarray(paired))) == {0, 255}
    agreement = (np.asarray(image)[:, :, 0] > 127) == (np.asarray(paired) > 0)
    assert agreement.mean() > 0.99
    with pytest.raises(ValueError, match="training"):
        augment_training(image, split="test", rng=Random(42))


def test_configured_model_input(tmp_path):
    from vascustyle.data.preprocessing import prepare_input

    path = tmp_path / "source.png"
    Image.new("RGB", (64, 32), "white").save(path)
    config = {"resolutions": {"gan": 128}, "preprocessing": {"threshold": 24}}
    tensor, fov, geometry = prepare_input(path, "gan", config)
    assert tensor.shape == (3, 128, 128)
    assert fov.size == (128, 128)
    assert geometry.resized_size == (128, 64)
    assert set(np.unique(tensor)) == {-1, 1}
