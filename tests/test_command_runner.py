import sys

from reconstruction.command_runner import CommandRunner


def test_dry_run_does_not_execute():
    result = CommandRunner(dry_run=True).run([sys.executable, "-c", "raise SystemExit(99)"])
    assert result.ok
    assert result.dry_run
