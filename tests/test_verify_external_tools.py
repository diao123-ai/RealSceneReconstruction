from scripts.verify_external_tools import first_line


def test_first_line_returns_first_nonempty_line():
    assert first_line("\n\nUsage: tool --help\nmore") == "Usage: tool --help"
