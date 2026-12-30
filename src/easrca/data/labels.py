"""Loading and validating evidence-sufficiency supervision labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping

from easrca.data.schema import INSUFFICIENT, SUFFICIENT, UNDECIDED


VALID_LABELS = {SUFFICIENT, INSUFFICIENT, UNDECIDED}


def load_sufficiency_annotations(path: str | Path) -> Dict[str, str]:
    """Load a JSON mapping of ``view_id`` (or case id) to a label.

    Both a plain mapping and ``{"labels": {...}}`` are accepted so that the
    file produced by the annotation workflow can be used directly. Invalid
    labels fail early instead of silently changing the training target.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Sufficiency annotation file not found: {p}")
    payload = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("labels"), dict):
        payload = payload["labels"]
    if not isinstance(payload, dict):
        raise ValueError("Sufficiency annotations must be a JSON object mapping IDs to labels.")

    labels: Dict[str, str] = {}
    for key, value in payload.items():
        if isinstance(value, dict):
            value = value.get("label")
        if not isinstance(key, str) or value not in VALID_LABELS:
            raise ValueError(
                f"Invalid sufficiency annotation for {key!r}: {value!r}; "
                f"expected one of {sorted(VALID_LABELS)}."
            )
        labels[key] = str(value)
    return labels


def require_human_label(
    labels: Mapping[str, str],
    *identifiers: str,
) -> str:
    """Resolve a human label from the first matching view/case identifier."""
    for identifier in identifiers:
        if identifier and identifier in labels:
            return labels[identifier]
    joined = ", ".join(repr(i) for i in identifiers if i)
    raise ValueError(
        "Human-adjudicated sufficiency was requested but no label was found for "
        f"any of: {joined}. Add the complete annotation mapping before running the experiment."
    )
