"""Exported research results: headline figures, leaderboard, final results and per-class metrics.

Files are parsed once at start-up and cached. Column names come from the files themselves; values
are taken from the exports first, then model_metadata.json, then the bundle. The hard-coded
fallbacks below are used only when none of those sources provides a value (and that is logged).
"""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .artifact_service import ArtifactPaths, BundleInfo
from .knowledge_service import display_name as disease_display_name
from .ml_service import model_display_name

logger = logging.getLogger(__name__)

FALLBACK_VALUES: dict[str, Any] = {
    "deployment_model": "bernoulli_nb",
    "explainability_model": "lightgbm_tuned",
    "disease_classes": 41,
    "symptom_features": 132,
    "model_features": 136,
    "unique_patterns": 304,
    "train_records": 3450,
    "test_records": 1110,
    "accuracy": 0.9793,
    "balanced_accuracy": 0.9780,
    "macro_f1": 0.9783,
    "top_3_accuracy": 0.9973,
    "top_5_accuracy": 0.9982,
    "log_loss": 0.0724,
    "macro_roc_auc": 0.9998,
    "cv_mean": 0.9761,
    "cv_std": 0.0038,
    "p95_latency_ms": 2.0,
}

# From the project's data audit. The exported artifacts do not include the raw row count, so this
# documented figure is used to describe the de-duplication (percentage derived from exported counts).
DATASET_AUDIT = {"original_rows": 4920, "source": "project data audit (documented, not in exported files)"}

HEADLINE_ITEMS = {
    "deployment model": "deployment_model",
    "explainability model": "explainability_model",
    "unique symptom patterns": "unique_patterns",
    "synthesised training records": "train_records",
    "synthesized training records": "train_records",
    "synthesised testing records": "test_records",
    "synthesized testing records": "test_records",
    "features": "model_features",
    "disease classes": "disease_classes",
    "holdout top-1 accuracy": "accuracy",
    "holdout top-3 accuracy": "top_3_accuracy",
    "holdout macro f1": "macro_f1",
    "holdout log loss": "log_loss",
    "cross validated accuracy": "cv_accuracy",
    "p95 inference latency ms": "p95_latency_ms",
}

# key -> (label, kind, better) ; better is "high", "low" or None
COLUMN_SPECS: dict[str, tuple[str, str, str | None]] = {
    "rank": ("Rank", "int", None),
    "model": ("Model", "text", None),
    "disease": ("Disease", "text", None),
    "accuracy": ("Accuracy", "pct", "high"),
    "balanced_accuracy": ("Balanced acc.", "pct", "high"),
    "macro_precision": ("Macro precision", "pct", "high"),
    "macro_recall": ("Macro recall", "pct", "high"),
    "macro_f1": ("Macro F1", "pct", "high"),
    "top_3_accuracy": ("Top-3 acc.", "pct", "high"),
    "top_5_accuracy": ("Top-5 acc.", "pct", "high"),
    "log_loss": ("Log loss", "decimal", "low"),
    "macro_roc_auc": ("Macro ROC-AUC", "pct", "high"),
    "fit_seconds": ("Fit time", "seconds", "low"),
    "predict_seconds": ("Predict time", "seconds", "low"),
    "precision": ("Precision", "pct", "high"),
    "recall": ("Recall", "pct", "high"),
    "f1-score": ("F1-score", "pct", "high"),
    "support": ("Test records", "int", None),
}

_MEAN_STD_RE = re.compile(r"^\s*([-+]?\d*\.?\d+)\s*(?:\+/-|±|\+-)\s*([-+]?\d*\.?\d+)\s*$")


def _parse_number(raw: str) -> Any:
    text = (raw or "").strip()
    if text == "":
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    return int(number) if number.is_integer() and "." not in text and "e" not in text.lower() else number


def format_value(value: Any, kind: str) -> str:
    """Human-readable formatting for a metric value of a given kind."""
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    if kind == "pct":
        return f"{value * 100:.2f}%"
    if kind == "decimal":
        return f"{value:.4f}"
    if kind == "seconds":
        if value < 1:
            return f"{value * 1000:.1f} ms"
        return f"{value:.1f} s"
    if kind == "int":
        return f"{int(round(value)):,}"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


@dataclass(frozen=True)
class Column:
    key: str
    label: str
    kind: str
    better: str | None


@dataclass
class Table:
    name: str
    source: str
    columns: list[Column]
    rows: list[dict[str, Any]]
    best: dict[str, Any] = field(default_factory=dict)  # column key -> best value

    @property
    def available(self) -> bool:
        return bool(self.rows)


@dataclass(frozen=True)
class Metric:
    key: str
    value: Any
    source: str

    @property
    def is_fallback(self) -> bool:
        return self.source == "fallback"


def _column_for(key: str) -> Column:
    label, kind, better = COLUMN_SPECS.get(key, (key.replace("_", " ").capitalize(), "auto", None))
    return Column(key=key, label=label, kind=kind, better=better)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
        return list(reader.fieldnames or []), rows


class MetricsService:
    def __init__(
        self,
        paths: ArtifactPaths | None,
        metadata: dict[str, Any] | None = None,
        bundle_info: BundleInfo | None = None,
        n_classes: int | None = None,
        n_symptoms: int | None = None,
    ) -> None:
        self.paths = paths
        self.metadata = metadata or {}
        self.bundle_info = bundle_info
        self._counts = {"disease_classes": n_classes, "symptom_features": n_symptoms}
        self.file_status: list[dict[str, Any]] = []

        self.headlines = self._read_headlines()
        self.leaderboard = self._read_table("model_leaderboard")
        self.final_results = self._read_table("final_results_table")
        self.per_class = self._read_per_class()
        self.metrics = self._resolve_metrics()

    # -- file readers -------------------------------------------------------------------
    def _table_path(self, stem: str) -> Path | None:
        if self.paths is None:
            return None
        path = self.paths.tables.get(stem)
        if path is None:
            unsupported = self.paths.unsupported_tables.get(stem)
            note = f"unsupported format ({unsupported.suffix})" if unsupported else "not found"
            self.file_status.append({"name": stem, "found": False, "note": note, "rows": 0})
            logger.warning("Research file '%s' %s.", stem, note)
        return path

    def _read_headlines(self) -> dict[str, Any]:
        path = self._table_path("headline_figures")
        if path is None:
            return {}
        try:
            columns, rows = _read_csv(path)
        except (OSError, csv.Error) as exc:
            logger.warning("Could not read %s: %s", path.name, exc)
            self.file_status.append({"name": path.name, "found": False, "note": "unreadable", "rows": 0})
            return {}
        item_col, value_col = (columns + ["", ""])[:2]
        headlines: dict[str, Any] = {}
        for row in rows:
            item = re.sub(r"\s+", " ", (row.get(item_col) or "").strip().lower())
            key = HEADLINE_ITEMS.get(item, item.replace(" ", "_"))
            raw = (row.get(value_col) or "").strip()
            match = _MEAN_STD_RE.match(raw)
            headlines[key] = (float(match.group(1)), float(match.group(2))) if match else _parse_number(raw)
        self.file_status.append({"name": path.name, "found": True, "note": "headline figures", "rows": len(rows)})
        return headlines

    def _read_table(self, stem: str) -> Table:
        path = self._table_path(stem)
        if path is None:
            return Table(name=stem, source="", columns=[], rows=[])
        try:
            columns, raw_rows = _read_csv(path)
        except (OSError, csv.Error) as exc:
            logger.warning("Could not read %s: %s", path.name, exc)
            return Table(name=stem, source=path.name, columns=[], rows=[])
        rows = [{c: _parse_number(r.get(c, "")) for c in columns} for r in raw_rows]
        for row in rows:
            if "model" in row:
                row["model_display"] = model_display_name(str(row["model"]))
        table = Table(name=stem, source=path.name, columns=[_column_for(c) for c in columns], rows=rows)
        table.best = self._best_values(table)
        self.file_status.append({"name": path.name, "found": True, "note": f"{len(columns)} columns", "rows": len(rows)})
        return table

    def _read_per_class(self) -> Table:
        table = self._read_table("per_class_metrics")
        if not table.columns:
            return table
        first = table.columns[0]
        if first.key in ("", "Unnamed: 0", "index", "class", "label"):
            for row in table.rows:
                row["disease"] = row.pop(first.key)
            table.columns[0] = _column_for("disease")
        for row in table.rows:
            row["disease_display"] = disease_display_name(str(row.get("disease", "")))
        return table

    @staticmethod
    def _best_values(table: Table) -> dict[str, Any]:
        best: dict[str, Any] = {}
        for column in table.columns:
            values = [r[column.key] for r in table.rows if isinstance(r.get(column.key), (int, float))]
            if values and column.better == "high":
                best[column.key] = max(values)
            elif values and column.better == "low":
                best[column.key] = min(values)
        return best

    # -- metric resolution --------------------------------------------------------------
    def _resolve_metrics(self) -> dict[str, Metric]:
        meta = self.metadata
        holdout = meta.get("holdout_metrics") or {}
        cv = meta.get("cross_validation") or {}
        info = self.bundle_info
        bundle_holdout = info.holdout_metrics if info else {}
        bundle_cv = info.cross_validation if info else {}
        cv_pair = self.headlines.get("cv_accuracy")
        cv_pair = cv_pair if isinstance(cv_pair, tuple) else (None, None)
        meta_name = "model_metadata.json"
        headline_name = self.paths.tables["headline_figures"].name if self.paths and "headline_figures" in self.paths.tables else "headline_figures"

        def holdout_sources(key: str) -> list[tuple[str, Callable[[], Any]]]:
            return [
                (headline_name, lambda: self.headlines.get(key)),
                (meta_name, lambda: holdout.get(key)),
                ("bundle", lambda: bundle_holdout.get(key)),
                ("model_leaderboard", lambda: self._deployed_row_value(key)),
            ]

        sources: dict[str, list[tuple[str, Callable[[], Any]]]] = {
            "deployment_model": [
                (headline_name, lambda: self.headlines.get("deployment_model")),
                (meta_name, lambda: meta.get("deployment_model_name")),
                ("bundle", lambda: info.deployment_model_name if info else None),
            ],
            "explainability_model": [
                (headline_name, lambda: self.headlines.get("explainability_model")),
                (meta_name, lambda: meta.get("shap_model_name")),
                ("bundle", lambda: info.research_model_name if info else None),
            ],
            "disease_classes": [
                (headline_name, lambda: self.headlines.get("disease_classes")),
                (meta_name, lambda: len(meta["classes"]) if meta.get("classes") else None),
                ("bundle", lambda: self._counts["disease_classes"]),
            ],
            "symptom_features": [
                (meta_name, lambda: meta.get("n_binary_features")),
                ("bundle", lambda: self._counts["symptom_features"]),
            ],
            "model_features": [
                (headline_name, lambda: self.headlines.get("model_features")),
                (meta_name, lambda: meta.get("n_model_features")),
            ],
            "unique_patterns": [(headline_name, lambda: self.headlines.get("unique_patterns"))],
            "train_records": [(headline_name, lambda: self.headlines.get("train_records"))],
            "test_records": [(headline_name, lambda: self.headlines.get("test_records"))],
            "p95_latency_ms": [(headline_name, lambda: self.headlines.get("p95_latency_ms"))],
            "cv_mean": [
                (headline_name, lambda: cv_pair[0]),
                (meta_name, lambda: cv.get("mean_accuracy")),
                ("bundle", lambda: bundle_cv.get("mean_accuracy")),
            ],
            "cv_std": [
                (headline_name, lambda: cv_pair[1]),
                (meta_name, lambda: cv.get("std_accuracy")),
                ("bundle", lambda: bundle_cv.get("std_accuracy")),
            ],
            "cv_splits": [(meta_name, lambda: cv.get("splits")), ("bundle", lambda: bundle_cv.get("splits"))],
            "cv_repeats": [(meta_name, lambda: cv.get("repeats")), ("bundle", lambda: bundle_cv.get("repeats"))],
        }
        for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
                    "top_3_accuracy", "top_5_accuracy", "log_loss", "macro_roc_auc", "fit_seconds", "predict_seconds"):
            sources[key] = holdout_sources(key)

        resolved: dict[str, Metric] = {}
        for key, candidates in sources.items():
            for source, getter in candidates:
                try:
                    value = getter()
                except (KeyError, TypeError, IndexError):
                    value = None
                if value is not None and value != "":
                    resolved[key] = Metric(key, value, source)
                    break
            else:
                if key in FALLBACK_VALUES:
                    logger.warning("Metric '%s' not found in exported files; using documented fallback.", key)
                    resolved[key] = Metric(key, FALLBACK_VALUES[key], "fallback")
        return resolved

    def _deployed_row_value(self, key: str) -> Any:
        deployed = self.metadata.get("deployment_model_name") or (self.bundle_info.deployment_model_name if self.bundle_info else None)
        for table in (self.leaderboard, self.final_results):
            for row in table.rows:
                if row.get("model") == deployed and row.get(key) is not None:
                    return row[key]
        return None

    # -- accessors used by the views ----------------------------------------------------
    def get(self, key: str) -> Metric | None:
        return self.metrics.get(key)

    def value(self, key: str, default: Any = None) -> Any:
        metric = self.metrics.get(key)
        return metric.value if metric else default

    @property
    def deployment_model_name(self) -> str:
        return str(self.value("deployment_model", "bernoulli_nb"))

    def dataset_story(self) -> dict[str, Any]:
        original = DATASET_AUDIT["original_rows"]
        unique = self.value("unique_patterns")
        duplicate_pct = (1 - unique / original) if isinstance(unique, (int, float)) and original else None
        config = self.metadata.get("training_config") or (self.bundle_info.training_config if self.bundle_info else {})
        n_symptoms = self.value("symptom_features")
        n_features = self.value("model_features")
        return {
            "original_rows": original,
            "original_rows_source": DATASET_AUDIT["source"],
            "unique_patterns": unique,
            "duplicate_pct": duplicate_pct,
            "train_records": self.value("train_records"),
            "test_records": self.value("test_records"),
            "n_symptoms": n_symptoms,
            "n_features": n_features,
            "n_engineered": (n_features - n_symptoms) if isinstance(n_features, int) and isinstance(n_symptoms, int) else None,
            "config": config,
        }

    def selection_summary(self) -> list[dict[str, Any]]:
        """How the deployed model ranks on each leaderboard metric (computed from the real file)."""
        table = self.leaderboard if self.leaderboard.available else self.final_results
        deployed = self.deployment_model_name
        row = next((r for r in table.rows if r.get("model") == deployed), None)
        if row is None:
            return []
        summary = []
        for column in table.columns:
            if column.better is None or column.key not in table.best or not isinstance(row.get(column.key), (int, float)):
                continue
            best_value = table.best[column.key]
            best_models = [r.get("model_display") for r in table.rows if r.get(column.key) == best_value]
            summary.append({
                "label": column.label,
                "phrase": column.label[:1].lower() + column.label[1:],
                "kind": column.kind,
                "better": column.better,
                "value": row[column.key],
                "best_value": best_value,
                "best_models": best_models,
                "is_best": row[column.key] == best_value,
                "n_models": len(table.rows),
            })
        return summary

    def per_class_summary(self) -> dict[str, Any]:
        rows = [r for r in self.per_class.rows if isinstance(r.get("f1-score"), (int, float))]
        if not rows:
            return {}
        f1 = [r["f1-score"] for r in rows]
        hardest = sorted(rows, key=lambda r: r["f1-score"])[:5]
        return {
            "n_classes": len(rows),
            "mean_f1": sum(f1) / len(f1),
            "min_f1": min(f1),
            "perfect": sum(1 for v in f1 if v >= 0.99995),
            "hardest": hardest,
        }
