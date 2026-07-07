import numpy as np

from reconstruction.image_quality import brightness_stats, duplicate_similarity


def test_brightness_stats_for_dark_image():
    image = np.zeros((8, 8), dtype=np.uint8)
    stats = brightness_stats(image)
    assert stats["mean_brightness"] == 0
    assert stats["dark_ratio"] == 1


def test_duplicate_similarity_handles_missing_hashes():
    assert duplicate_similarity(None, None) == 0.0
