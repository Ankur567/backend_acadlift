"""Domain exceptions shared across API, OCR, analysis, and storage."""

from __future__ import annotations


class AnalyzeError(RuntimeError):
    """Local input or Bedrock analysis failure."""


class MathpixError(RuntimeError):
    """Mathpix API or local input failure."""


class S3ConfigError(RuntimeError):
    """S3 bucket is not configured or an object could not be stored."""


class UploadRejected(ValueError):
    """The multipart upload cannot be processed."""
