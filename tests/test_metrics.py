"""Model Insights data: exported research files are loaded, parsed and shown honestly."""
import csv

import pytest

from services.metrics_service import FALLBACK_VALUES, MetricsService, format_value


def test_headline_figures_come_from_exported_files(services):
    metrics = services.metrics
    assert metrics.get("accuracy").source == "headline_figures.csv"
    assert metrics.value("accuracy") == pytest.approx(0.9793)
    assert metrics.value("top_3_accuracy") == pytest.approx(0.9973)
    assert metrics.value("unique_patterns") == 304
    assert metrics.value("train_records") == 3450
    assert metrics.value("test_records") == 1110
    assert metrics.value("p95_latency_ms") == pytest.approx(2.0)
    assert metrics.value("cv_mean") == pytest.approx(0.9761)
    assert metrics.value("cv_std") == pytest.approx(0.0038)
    assert metrics.get("top_5_accuracy").source == "model_metadata.json"
    assert not [key for key, metric in metrics.metrics.items() if metric.is_fallback]


def test_leaderboard_columns_come_from_the_file(services):
    table = services.metrics.leaderboard
    with services.paths.tables["model_leaderboard"].open(encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert [column.key for column in table.columns] == header
    assert len(table.rows) == 19
    assert table.rows[0]["model"] == "bernoulli_nb"
    assert table.best["accuracy"] == table.rows[0]["accuracy"]
    assert table.best["log_loss"] == min(row["log_loss"] for row in table.rows)


def test_final_results_and_per_class_files_load(services):
    assert len(services.metrics.final_results.rows) == 19
    per_class = services.metrics.per_class
    assert len(per_class.rows) == 41
    assert per_class.columns[0].key == "disease"
    names = {row["disease_display"] for row in per_class.rows}
    assert "Peptic Ulcer Disease" in names and "Hepatitis D" in names
    assert all(0 <= row["f1-score"] <= 1 for row in per_class.rows)


def test_selection_summary_is_computed_from_the_leaderboard(services):
    by_label = {item["label"]: item for item in services.metrics.selection_summary()}
    assert by_label["Accuracy"]["is_best"]
    assert by_label["Macro F1"]["is_best"]
    assert by_label["Log loss"]["is_best"]
    assert by_label["Top-5 acc."]["is_best"] is False  # reported honestly


def test_dataset_story(services):
    story = services.metrics.dataset_story()
    assert story["original_rows"] == 4920
    assert story["duplicate_pct"] == pytest.approx(0.9382, abs=1e-4)
    assert story["n_engineered"] == 4


def test_missing_files_use_documented_fallbacks():
    metrics = MetricsService(None)
    assert metrics.value("accuracy") == FALLBACK_VALUES["accuracy"]
    assert metrics.get("accuracy").is_fallback
    assert metrics.leaderboard.rows == [] and metrics.per_class.rows == []
    assert metrics.selection_summary() == []


@pytest.mark.parametrize(
    ("value", "kind", "expected"),
    [(0.97928, "pct", "97.93%"), (0.0724198, "decimal", "0.0724"), (0.0107, "seconds", "10.7 ms"), (12.0157, "seconds", "12.0 s"), (30.0, "int", "30"), (None, "pct", "—")],
)
def test_value_formatting(value, kind, expected):
    assert format_value(value, kind) == expected


def test_research_shap_analysis_is_labelled_as_lightgbm(services):
    shap = services.research.global_importance(10)
    assert shap["model_name"] == "LightGBM (tuned)"
    assert shap["n_profiles"] == 41
    assert len(shap["features"]) == 10
    assert all(0 < feature["width"] <= 100 for feature in shap["features"])


def test_insights_page_shows_exported_results(client):
    page = client.get("/model-insights").get_data(as_text=True)
    for fragment in (
        "Model leaderboard",
        "Stacking Ensemble",
        "Per-class performance",
        "Hepatitis D",
        "Research SHAP analysis using the LightGBM explanation model",
        "4,920",
        "93.82%",
        "97.93%",
    ):
        assert fragment in page, fragment


def test_removed_methodology_and_research_notice_are_absent(client):
    page = client.get("/model-insights").get_data(as_text=True)
    for removed in (
        "Why the earlier 100% accuracy was not used",
        "Pattern-level split with simulated imperfect reporting",
        "Each pattern was expanded with",
        "These values explain the LightGBM research model",
        "shown for research comparison only",
    ):
        assert removed not in page
