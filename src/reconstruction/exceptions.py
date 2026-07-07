"""Project-specific exceptions."""


class ReconstructionError(Exception):
    """Base exception for controlled pipeline failures."""


class ConfigError(ReconstructionError):
    """Raised when configuration is invalid."""


class ToolMissingError(ReconstructionError):
    """Raised when a required external tool is missing."""


class VideoMissingError(ReconstructionError):
    """Raised when a real stage needs an input video that is not present."""
