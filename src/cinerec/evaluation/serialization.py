"""Convert evaluation reports to plain data and save standards-compliant JSON."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import json
import math
from pathlib import Path

from cinerec.evaluation.results import EvaluationRunReport, ExperimentReport


def _to_json_value(value: object) -> object:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("reports must not contain NaN or infinity")
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _to_json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings")
        return {key: _to_json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_to_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        # Item-ID sets are written in numeric order, unlike JSON string order.
        try:
            items = sorted(value)
        except TypeError:
            items = sorted(value, key=lambda item: json.dumps(_to_json_value(item), sort_keys=True))
        return [_to_json_value(item) for item in items]
    raise ValueError(f"unsupported report value type: {type(value).__name__}")


def report_to_dict(report: EvaluationRunReport | ExperimentReport) -> dict[str, object]:
    """Keep field names, status, support counts and None (JSON null) intact."""
    if not isinstance(report, (EvaluationRunReport, ExperimentReport)):
        raise ValueError("report must be an EvaluationRunReport or ExperimentReport")
    return _to_json_value(report)


def save_experiment_report(report: ExperimentReport, path: str | Path) -> None:
    """Write UTF-8 JSON; validate the entire payload before touching the file."""
    if not isinstance(report, ExperimentReport):
        raise ValueError("report must be an ExperimentReport")
    payload = json.dumps(report_to_dict(report), ensure_ascii=False, allow_nan=False, indent=2)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(payload + "\n", encoding="utf-8")
