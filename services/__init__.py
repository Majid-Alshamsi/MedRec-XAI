"""Service layer. ``build_services`` loads the artifacts once and wires every service together."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping

from .analysis_service import AnalysisService
from .artifact_service import (
    ArtifactError,
    ArtifactPaths,
    ModelArtifacts,
    load_model_artifacts,
    locate_artifacts,
    read_metadata,
)
from .examples import validated_examples
from .explanation_service import ExplanationService
from .knowledge_service import KnowledgeService
from .metrics_service import MetricsService
from .ml_service import PredictionService
from .research_insights import ResearchShapService
from .symptom_parser import SymptomParser, SymptomVocabulary

logger = logging.getLogger(__name__)

EXTENSION_KEY = "medrec"


@dataclass
class ServiceRegistry:
    metrics: MetricsService
    paths: ArtifactPaths | None = None
    artifacts: ModelArtifacts | None = None
    vocabulary: SymptomVocabulary | None = None
    parser: SymptomParser | None = None
    predictor: PredictionService | None = None
    explainer: ExplanationService | None = None
    knowledge: KnowledgeService | None = None
    analysis: AnalysisService | None = None
    research: ResearchShapService | None = None
    examples: list[dict[str, Any]] = field(default_factory=list)
    load_error: str | None = None

    @property
    def model_ready(self) -> bool:
        return self.analysis is not None and self.load_error is None

    @property
    def knowledge_ready(self) -> bool:
        return self.knowledge is not None


def build_services(config: Mapping[str, Any]) -> ServiceRegistry:
    """Create all services. Artifact problems are reported loudly but do not stop the web server."""
    paths: ArtifactPaths | None = None
    try:
        paths = locate_artifacts(config["BASE_DIR"], config.get("ARTIFACTS_DIR"))
        artifacts = load_model_artifacts(paths.bundle)
    except ArtifactError as exc:
        logger.error("\n%s\nMODEL UNAVAILABLE - %s\n%s", "=" * 78, exc, "=" * 78)
        metrics = MetricsService(paths, read_metadata(paths.metadata) if paths else {})
        return ServiceRegistry(metrics=metrics, paths=paths, load_error=str(exc))

    metadata = read_metadata(paths.metadata)
    vocabulary = SymptomVocabulary(
        artifacts.symptom_vocabulary,
        artifacts.binary_feature_columns,
        artifacts.severity_vector,
        artifacts.inference_synonyms,
    )
    parser = SymptomParser(vocabulary)
    knowledge = KnowledgeService(artifacts.knowledge_base, artifacts.class_labels)
    try:
        predictor = PredictionService(artifacts, vocabulary, knowledge.display_name)
    except ArtifactError as exc:
        logger.error("\n%s\nMODEL UNAVAILABLE - %s\n%s", "=" * 78, exc, "=" * 78)
        metrics = MetricsService(paths, metadata, artifacts.info, artifacts.n_classes, artifacts.n_binary_features)
        return ServiceRegistry(metrics=metrics, paths=paths, load_error=str(exc))

    explainer = ExplanationService(predictor)
    if not explainer.supported:
        logger.warning("No faithful explainer for model type %s; explanations disabled.", explainer.model_type)

    metrics = MetricsService(paths, metadata, artifacts.info, artifacts.n_classes, artifacts.n_binary_features)
    analysis = AnalysisService(
        vocabulary, parser, predictor, explainer, knowledge,
        max_selected=int(config.get("MAX_SELECTED_SYMPTOMS", 40)),
    )
    research = ResearchShapService(predictor, artifacts.research_model, artifacts.info.research_model_name)

    coverage = knowledge.coverage()
    logger.info(
        "Model initialized: %s (%s) | %d classes | %d symptoms | %d features | %d synonyms | "
        "knowledge base %d/%d complete | loaded in %.2fs from %s",
        artifacts.info.deployment_model_name,
        artifacts.info.deployment_model_class,
        artifacts.n_classes,
        artifacts.n_binary_features,
        artifacts.n_features,
        len(artifacts.inference_synonyms),
        coverage["complete"],
        coverage["total"],
        artifacts.load_seconds,
        paths.directory,
    )
    return ServiceRegistry(
        metrics=metrics,
        paths=paths,
        artifacts=artifacts,
        vocabulary=vocabulary,
        parser=parser,
        predictor=predictor,
        explainer=explainer,
        knowledge=knowledge,
        analysis=analysis,
        research=research,
        examples=validated_examples(parser),
    )
