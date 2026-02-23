"""Custom exception hierarchy shared by the src codebase.

The goal of exposing dedicated exception types is to provide predictable error
handling paths for the LangGraph workflow orchestrator as well as for the
command-line interface.  The MVP scenario primarily orchestrates a single-patient
pipeline, but later deployments (privacy-preserving pilots or production-grade
rollouts) also need to aggregate errors across batches.  Keeping the hierarchy
small yet descriptive makes it easier to map remediation actions (retry,
fallback, or fail-fast) to specific issues.
"""
from __future__ import annotations


class M3CDiagError(Exception):
    """Base class for all domain-specific exceptions.

    The base class allows downstream modules to distinguish between expected
    pipeline failures (e.g., missing modality files) and unexpected runtime
    errors.  This is preferable to catching broad ``Exception`` instances which
    could hide programming bugs.
    """


class ConfigurationError(M3CDiagError):
    """Raised when configuration files or environment variables are invalid."""


class DataValidationError(M3CDiagError):
    """Raised when patient payloads fail schema or boundary validations."""


class ModelInvocationError(M3CDiagError):
    """Raised when external AI/ML services return errors or empty payloads."""


class VisualizationError(M3CDiagError):
    """Raised when explainability artifacts cannot be rendered or stored."""
