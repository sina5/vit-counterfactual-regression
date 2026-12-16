"""Project-level exception types."""


class VitCfError(Exception):
    """Base class for every error this package raises on purpose."""


class ConfigError(VitCfError):
    """A configuration value is invalid or inconsistent with another value."""


class CheckpointError(VitCfError):
    """A checkpoint file is missing or does not hold the expected content."""
