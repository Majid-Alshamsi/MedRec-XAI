"""Regression coverage for the local interpretation and session flow."""
from services.analysis_service import Interpretation


def test_natural_language_is_parsed_locally(services):
    result = services.analysis.interpret("I have had a high fever, chills and I vomited twice")
    assert result.recognized == ["high_fever", "chills", "vomiting"]
    assert result.method_label == "Local parser"
    assert all(sources == ["text"] for sources in result.sources.values())


def test_local_text_merges_with_selected_symptoms_and_excludes_negation(services):
    result = services.analysis.interpret("I have chills but no headache", ["high_fever", "chills", "unknown"])
    assert result.recognized == ["high_fever", "chills"]
    assert result.sources["chills"] == ["selected", "text"]
    assert result.negated == ["headache"]


def test_local_interpretation_survives_session_round_trip(services):
    original = services.analysis.interpret("high fever, chills", ["vomiting"])
    restored = Interpretation.from_session(original.to_session(), services.vocabulary)
    assert restored.recognized == original.recognized
    assert restored.sources == original.sources
    assert restored.method_label == original.method_label


def test_previous_session_schema_requires_fresh_analysis(services):
    assert Interpretation.from_session({"v": 1, "s": ["high_fever"]}, services.vocabulary) is None
