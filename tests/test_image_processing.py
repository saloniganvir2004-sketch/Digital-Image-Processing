import numpy as np
import pytest
from image_processing import gray, enhance, quality_metrics

@pytest.fixture
def sample():
    return np.random.default_rng(42).integers(
        0, 256, (80, 100, 3), dtype=np.uint8
    )

@pytest.mark.parametrize("method", [
    "Adaptive Contrast",
    "Automatic Gamma",
    "Illumination Correction",
    "Noise Reduction",
    "Detail Sharpening"
])
def test_enhancement_methods(sample, method):
    result = enhance(sample, method)
    assert result.shape == sample.shape
    assert result.dtype == np.uint8

def test_grayscale(sample):
    assert gray(sample).shape == (80, 100)

def test_quality_metrics(sample):
    metrics = quality_metrics(sample)
    assert len(metrics) == 4
    assert all(np.isfinite(v) for v in metrics.values())

def test_invalid_image():
    with pytest.raises(ValueError):
        gray(None)

def test_invalid_method(sample):
    with pytest.raises(ValueError):
        enhance(sample, "invalid")
