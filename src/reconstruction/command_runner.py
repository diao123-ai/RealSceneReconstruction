"""Safe subprocess command execution."""

from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .utils import ensure_parent


@dataclass(frozen=True)
class CommandResult:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    elapsed_seconds: float
    log_file: Path | None = None
    dry_run: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class CommandRunner:
    """Runs external commands with list arguments only."""

    def __init__(self, logger: logging.Logger | None = None, dry_run: bool = False) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.dry_run = dry_run

    def run(
        self,
        command: Sequence[str | Path],
        cwd: Path | None = None,
        log_file: Path | None = None,
        check: bool = False,
    ) -> CommandResult:
        cmd = [str(part) for part in command]
        start = time.perf_counter()
        self.logger.info("Command: %s", " ".join(cmd))
        if self.dry_run:
            result = CommandResult(cmd, 0, "", "", 0.0, log_file, True)
            self._write_log(result, cwd)
            return result
        proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, encoding="utf-8", errors="replace")
        elapsed = time.perf_counter() - start
        result = CommandResult(cmd, proc.returncode, proc.stdout, proc.stderr, elapsed, log_file, False)
        self._write_log(result, cwd)
        if check and not result.ok:
            raise RuntimeError(f"Command failed with code {result.returncode}. Log: {log_file}")
        return result

    def _write_log(self, result: CommandResult, cwd: Path | None) -> None:
        if result.log_file is None:
            return
        ensure_parent(result.log_file)
        text = [
            f"cwd: {cwd or Path.cwd()}",
            f"dry_run: {result.dry_run}",
            f"command: {' '.join(result.command)}",
            f"returncode: {result.returncode}",
            f"elapsed_seconds: {result.elapsed_seconds:.3f}",
            "",
            "[stdout]",
            result.stdout,
            "",
            "[stderr]",
            result.stderr,
        ]
        result.log_file.write_text("\n".join(text), encoding="utf-8")
