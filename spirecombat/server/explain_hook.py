"""Pluggable explainability hook interface for future teaching / rationale extensions.

Default implementation returns ``None`` so ``infer`` responses carry ``"explain": null``
with zero runtime overhead while preserving a stable contract for future panels
(e.g., exact mechanics, encounter radar, counterfactual rationale).
"""
from __future__ import annotations

from typing import Any, Mapping, Protocol


class ExplainProvider(Protocol):
    """Optional sidecar explainability provider invoked after policy inference."""

    def explain(
        self,
        *,
        frame: Any,
        actions: list[dict[str, Any]],
        response_meta: Mapping[str, Any],
    ) -> dict[str, Any] | None: ...


class NullExplainProvider:
    """Default zero-cost provider returning ``None`` (``"explain": null`` on wire)."""

    def explain(
        self,
        *,
        frame: Any,
        actions: list[dict[str, Any]],
        response_meta: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        return None
