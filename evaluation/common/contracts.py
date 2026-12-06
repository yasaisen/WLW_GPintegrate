from __future__ import annotations

from typing import Any, Mapping

from contracts.runtime import ContractError, validate_artifact as _validate_artifact

from .constants import STATUS_VALUES


def validate_pipeline_artifact(
    artifact: Mapping[str, Any], expected_contract: str | None = None
) -> None:
    """Validate a pipeline artifact with the repository's canonical schemas."""

    _validate_artifact(artifact, expected_contract)


def validate_status(status: str) -> str:
    """Reject evaluator statuses outside the documented output vocabulary."""

    if status not in STATUS_VALUES:
        raise ValueError(f"Unknown evaluation status: {status}")
    return status


__all__ = ["ContractError", "validate_pipeline_artifact", "validate_status"]
