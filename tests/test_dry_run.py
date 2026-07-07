from reconstruction.config import load_config
from reconstruction.video_processing import build_ffmpeg_extract_command


def test_ffmpeg_command_contains_input_and_pattern():
    config = load_config("config/scene01.yaml")
    cmd = build_ffmpeg_extract_command(config, "ffmpeg")
    joined = " ".join(cmd)
    assert "scene01.mp4" in joined
    assert "frame_%06d" in joined
