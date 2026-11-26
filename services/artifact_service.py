"""Locate, deserialize and validate the exported ML artifacts.

The artifacts are read-only inputs produced by the completed research notebook. Nothing in
this module writes to, moves or retrains them. Validation is strict: if an essential key is
missing the application must not silently continue with fabricated data.
"""
from __future__ import annotations

import json
import logging
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn

logger = logging.getLogger(__name__)

BUNDLE_FILENAME = "medication_recommender_bundle.joblib"
METADATA_FILENAME = "model_metadata.json"
RESULT_TABLE_STEMS = ("headline_figures", "final_results_table", "model_leaderboard", "per_class_metrics")
SUPPORTED_TABLE_SUFFIXES = (".csv",)

# Keys the application cannot work without, with a developer-facing explanation of each.
REQUIRED_BUNDLE_KEYS: dict[str, str] = {
    "deployment_model": "the fitted deployment classifier (expected sklearn BernoulliNB)",
    "label_encoder": "the fitted LabelEncoder that maps class indices to disease names",
    "classes": "the list of disease class names",
    "binary_feature_columns": "the ordered list of the binary symptom feature columns",
    "model_feature_names": "the full ordered list of model input feature names",
    "symptom_vocabulary": "the mapping of official symptom names to feature column indices",
    "severity_vector": "the per-symptom severity weights used for engineered features",
    "knowledge_base": "the disease description/medication/diet/precaution/workout dictionary",
}


class ArtifactError(RuntimeError):
    """Raised when an artifact is missing, unreadable or structurally invalid."""


@dataclass(frozen=True)
class ArtifactPaths:
    directory: Path
    bundle: Path
    metadata: Path | None
    tables: dict[str, Path] = field(default_factory=dict)
    unsupported_tables: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class BundleInfo:
    schema_version: Any
    created_utc: str | None
    project: str | None
    deployment_model_name: str
    deployment_model_class: str
    research_model_name: str | None
    research_model_class: str | None
    sklearn_version: str | None
    training_config: dict[str, Any]
    tuning_reports: dict[str, Any]
    holdout_metrics: dict[str, Any]
    cross_validation: dict[str, Any]


@dataclass
class ModelArtifacts:
    """Validated, read-only view of the deployment bundle."""

    model: Any
    label_encoder: Any
    class_labels: list[str]  # decoded disease labels, aligned with model.classes_ order
    binary_feature_columns: list[str]
    hybrid_feature_names: list[str]
    model_feature_names: list[str]
    severity_vector: np.ndarray
    default_severity: float | None
    use_severity_features: bool
    symptom_vocabulary: dict[str, int]
    inference_synonyms: dict[str, str]
    knowledge_base: dict[str, dict[str, Any]]
    research_model: Any | None
    info: BundleInfo
    source_path: Path
    load_seconds: float
    load_warnings: list[str] = field(default_factory=list)

    @property
    def n_binary_features(self) -> int:
        return len(self.binary_feature_columns)

    @property
    def n_features(self) -> int:
        return len(self.model_feature_names)

    @property
    def n_classes(self) -> int:
        return len(self.class_labels)


def locate_artifacts(base_dir: Path, configured_dir: str | None = None) -> ArtifactPaths:
    """Find the artifact directory, preferring an explicit ARTIFACTS_DIR setting."""
    base_dir = base_dir.resolve()
    if configured_dir:
        configured = Path(configured_dir)
        candidates = [configured if configured.is_absolute() else (base_dir / configured)]
    else:
        candidates = [
            base_dir / "artifacts",
            base_dir / "medication_recommender_outputs" / "artifacts",
            base_dir / "medication_recommender_outputs",
            base_dir,
        ]

    for candidate in candidates:
        candidate = candidate.resolve()
        bundle = candidate / BUNDLE_FILENAME
        if bundle.is_file():
            return _describe_directory(candidate, bundle)

    searched = "\n  - ".join(str(c) for c in candidates)
    raise ArtifactError(
        f"Could not find '{BUNDLE_FILENAME}'. Searched:\n  - {searched}\n"
        "Place the exported artifacts in one of these folders or set ARTIFACTS_DIR in .env."
    )


def _describe_directory(directory: Path, bundle: Path) -> ArtifactPaths:
    metadata = directory / METADATA_FILENAME
    tables: dict[str, Path] = {}
    unsupported: dict[str, Path] = {}
    for stem in RESULT_TABLE_STEMS:
        matches = sorted(p for p in directory.glob(f"{stem}.*") if p.is_file())
        supported = [p for p in matches if p.suffix.lower() in SUPPORTED_TABLE_SUFFIXES]
        if supported:
            tables[stem] = supported[0]
        elif matches:
            unsupported[stem] = matches[0]
    return ArtifactPaths(
        directory=directory,
        bundle=bundle,
        metadata=metadata if metadata.is_file() else None,
        tables=tables,
        unsupported_tables=unsupported,
    )


def read_metadata(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read %s: %s", path.name, exc)
        return {}
    return data if isinstance(data, dict) else {}


def load_model_artifacts(bundle_path: Path) -> ModelArtifacts:
    """Deserialize the joblib bundle once and validate its structure."""
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            bundle = joblib.load(bundle_path)
        except ModuleNotFoundError as exc:
            raise ArtifactError(
                f"Deserializing '{bundle_path.name}' requires the Python package '{exc.name}', which is "
                "not installed. Run: pip install -r requirements.txt"
            ) from exc
        except Exception as exc:  # corrupted file, incompatible library versions, ...
            raise ArtifactError(f"Could not deserialize '{bundle_path.name}': {type(exc).__name__}: {exc}") from exc
    load_warnings = [f"{w.category.__name__}: {w.message}" for w in caught]
    for message in load_warnings:
        logger.warning("Artifact load warning: %s", message)

    # scikit-learn drops the pickled version on load and only warns when it differs from the
    # running version, so no warning means the bundle was pickled with this exact version.
    pickled_version = next(
        (getattr(w.message, "original_sklearn_version", None) for w in caught
         if type(w.message).__name__ == "InconsistentVersionWarning"),
        None,
    )
    artifacts = _validate_bundle(bundle, bundle_path, load_warnings, pickled_version or sklearn.__version__)
    artifacts.load_seconds = time.perf_counter() - started
    return artifacts


def _validate_bundle(bundle: Any, path: Path, load_warnings: list[str], sklearn_version: str | None = None) -> ModelArtifacts:
    if not isinstance(bundle, dict):
        raise ArtifactError(f"'{path.name}' must contain a dict, found {type(bundle).__name__}.")

    missing = [f"  - '{key}': {why}" for key, why in REQUIRED_BUNDLE_KEYS.items() if key not in bundle]
    if missing:
        raise ArtifactError(
            f"'{path.name}' is missing required keys:\n" + "\n".join(missing)
            + f"\nKeys present: {sorted(bundle.keys())}"
        )

    problems: list[str] = []
    model = bundle["deployment_model"]
    label_encoder = bundle["label_encoder"]
    classes = [str(c) for c in bundle["classes"]]
    binary_columns = [str(c) for c in bundle["binary_feature_columns"]]
    feature_names = [str(c) for c in bundle["model_feature_names"]]
    hybrid_names = [str(c) for c in bundle.get("hybrid_feature_names", feature_names[len(binary_columns):])]
    vocabulary = bundle["symptom_vocabulary"]
    severity = np.asarray(bundle["severity_vector"], dtype=float)
    knowledge_base = bundle["knowledge_base"]

    for attr in ("predict_proba", "classes_", "n_features_in_"):
        if not hasattr(model, attr):
            problems.append(f"deployment_model has no '{attr}' (is it a fitted classifier?)")
    if not hasattr(label_encoder, "inverse_transform") or not hasattr(label_encoder, "classes_"):
        problems.append("label_encoder is not a fitted LabelEncoder")

    if getattr(model, "n_features_in_", None) != len(feature_names):
        problems.append(
            f"model expects {getattr(model, 'n_features_in_', '?')} features but model_feature_names "
            f"has {len(feature_names)}"
        )
    if feature_names[: len(binary_columns)] != binary_columns:
        problems.append("model_feature_names does not start with binary_feature_columns in the same order")
    if feature_names[len(binary_columns):] != hybrid_names:
        problems.append("model_feature_names does not end with hybrid_feature_names in the same order")
    if severity.shape != (len(binary_columns),):
        problems.append(f"severity_vector has shape {severity.shape}, expected ({len(binary_columns)},)")
    if not isinstance(vocabulary, dict) or sorted(vocabulary.values()) != list(range(len(binary_columns))):
        problems.append("symptom_vocabulary must map each binary feature column index exactly once")
    if not isinstance(knowledge_base, dict):
        problems.append("knowledge_base must be a dict keyed by disease name")

    class_labels: list[str] = []
    if not problems:
        encoder_classes = [str(c) for c in label_encoder.classes_]
        if encoder_classes != classes:
            problems.append("label_encoder.classes_ does not match the bundle 'classes' list")
        try:
            class_labels = [str(c) for c in label_encoder.inverse_transform(np.asarray(model.classes_))]
        except Exception as exc:
            problems.append(f"model.classes_ cannot be decoded by label_encoder: {exc}")

    if problems:
        raise ArtifactError(f"'{path.name}' failed validation:\n" + "\n".join(f"  - {p}" for p in problems))

    synonyms_raw = bundle.get("inference_synonyms") or {}
    synonyms = {str(k): str(v) for k, v in synonyms_raw.items() if str(v) in vocabulary}
    dropped = sorted(set(synonyms_raw) - set(synonyms))
    if dropped:
        logger.warning("Ignoring %d synonyms whose targets are not in the vocabulary: %s", len(dropped), dropped)

    missing_kb = [c for c in classes if c not in knowledge_base]
    if missing_kb:
        logger.warning("Knowledge base has no entry for %d classes: %s", len(missing_kb), missing_kb)

    research_model = bundle.get("shap_model")
    info = BundleInfo(
        schema_version=bundle.get("schema_version"),
        created_utc=bundle.get("created_utc"),
        project=bundle.get("project"),
        deployment_model_name=str(bundle.get("deployment_model_name") or type(model).__name__),
        deployment_model_class=f"{type(model).__module__}.{type(model).__name__}",
        research_model_name=bundle.get("shap_model_name"),
        research_model_class=(
            f"{type(research_model).__module__}.{type(research_model).__name__}" if research_model is not None else None
        ),
        sklearn_version=sklearn_version,
        training_config=dict(bundle.get("training_config") or {}),
        tuning_reports=_to_builtin(bundle.get("tuning_reports") or {}),
        holdout_metrics=_to_builtin(bundle.get("holdout_metrics") or {}),
        cross_validation=_to_builtin(bundle.get("cross_validation") or {}),
    )

    default_severity = bundle.get("default_severity")
    return ModelArtifacts(
        model=model,
        label_encoder=label_encoder,
        class_labels=class_labels,
        binary_feature_columns=binary_columns,
        hybrid_feature_names=hybrid_names,
        model_feature_names=feature_names,
        severity_vector=severity,
        default_severity=float(default_severity) if default_severity is not None else None,
        use_severity_features=bool(bundle.get("use_severity_features", bool(hybrid_names))),
        symptom_vocabulary={str(k): int(v) for k, v in vocabulary.items()},
        inference_synonyms=synonyms,
        knowledge_base=knowledge_base,
        research_model=research_model,
        info=info,
        source_path=path,
        load_seconds=0.0,
        load_warnings=load_warnings,
    )


def _to_builtin(value: Any) -> Any:
    """Convert numpy scalars inside nested dicts/lists to plain Python values (JSON/Jinja friendly)."""
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def describe_bundle_structure(bundle_path: Path) -> dict[str, str]:
    """Top-level key -> type summary of a bundle (a documentation helper; not used at runtime)."""
    bundle = joblib.load(bundle_path)
    summary: dict[str, str] = {}
    for key, value in bundle.items():
        if isinstance(value, (dict, list, tuple)):
            summary[key] = f"{type(value).__name__}[{len(value)}]"
        elif isinstance(value, np.ndarray):
            summary[key] = f"ndarray{value.shape} {value.dtype}"
        elif isinstance(value, (str, int, float, bool)) or value is None:
            summary[key] = f"{type(value).__name__} = {value!r}"
        else:
            summary[key] = f"{type(value).__module__}.{type(value).__name__}"
    return summary
