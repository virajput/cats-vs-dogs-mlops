"""Unit tests for the data pre-processing function (M3 requirement).

Covers src.data_preprocessing.resize_and_normalize: the function every
other stage (training and the /predict endpoint) relies on to turn an
arbitrary image into a standard 224x224x3 float array.
"""
import numpy as np
import pytest
from PIL import Image

from src.data_preprocessing import IMAGE_SIZE, resize_and_normalize, split_dataset, Sample


@pytest.mark.parametrize("orig_size,mode", [((100, 150), "RGB"), ((500, 500), "L"), ((224, 224), "RGBA")])
def test_resize_and_normalize_shape_and_range(orig_size, mode):
    image = Image.new(mode, orig_size, color=128)
    result = resize_and_normalize(image)

    assert result.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert result.dtype == np.float32
    assert result.min() >= 0.0
    assert result.max() <= 1.0


def test_resize_and_normalize_known_pixel_value():
    # A uniform gray image should normalize to a uniform value.
    image = Image.new("RGB", (50, 50), color=(255, 0, 0))
    result = resize_and_normalize(image)
    assert np.allclose(result[..., 0], 1.0)
    assert np.allclose(result[..., 1], 0.0)
    assert np.allclose(result[..., 2], 0.0)


def test_split_dataset_respects_fractions_and_class_balance():
    samples = [Sample(path=f"/tmp/cat_{i}.jpg", label=0) for i in range(100)]
    samples += [Sample(path=f"/tmp/dog_{i}.jpg", label=1) for i in range(100)]

    train, val, test = split_dataset(samples, train_frac=0.8, val_frac=0.1, test_frac=0.1, seed=1)

    assert len(train) == 160
    assert len(val) == 20
    assert len(test) == 20

    # No overlap across splits.
    train_paths = {s.path for s in train}
    val_paths = {s.path for s in val}
    test_paths = {s.path for s in test}
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)


def test_split_dataset_is_deterministic_given_seed():
    samples = [Sample(path=f"/tmp/cat_{i}.jpg", label=0) for i in range(20)]
    split_a = split_dataset(samples, seed=7)
    split_b = split_dataset(samples, seed=7)
    assert [s.path for s in split_a[0]] == [s.path for s in split_b[0]]
