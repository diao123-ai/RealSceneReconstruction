from pathlib import Path

from reconstruction.config import load_config


def test_config_loads_and_resolves_paths():
    config = load_config("config/scene01.yaml")
    assert config.project.name == "RealSceneReconstruction"
    assert config.paths.input_video.is_absolute()
    assert config.paths.input_video.name == "scene01.mp4"
