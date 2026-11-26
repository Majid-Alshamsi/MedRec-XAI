"""Dataset knowledge base: lookups, display names and safe handling of missing information."""
import math

from services.knowledge_service import UNAVAILABLE_MESSAGE, KnowledgeService, display_name


def test_complete_record_lookup(services):
    info = services.knowledge.get("Malaria")
    assert info.description.startswith("Malaria is a mosquito-borne")
    assert "Antimalarial drugs" in info.medications
    assert info.diets and info.precautions and info.workouts
    assert info.is_complete


def test_coverage_matches_the_audit(services):
    coverage = services.knowledge.coverage()
    assert coverage["total"] == 41
    assert coverage["complete"] == 39
    incomplete = {item["label"]: item["missing"] for item in coverage["incomplete"]}
    assert incomplete == {
        "(vertigo) Paroymsal  Positional Vertigo": ["description", "medications", "diets"],
        "Peptic ulcer diseae": ["description", "medications", "diets", "workouts"],
    }


def test_missing_fields_do_not_crash(services):
    info = services.knowledge.get("Peptic ulcer diseae")
    assert info.description is None
    assert info.medications == [] and info.diets == [] and info.workouts == []
    assert info.precautions  # the precautions that do exist are still shown


def test_display_names_fix_dataset_typos_without_changing_labels():
    assert display_name("Peptic ulcer diseae") == "Peptic Ulcer Disease"
    assert display_name("(vertigo) Paroymsal  Positional Vertigo") == "Vertigo (Paroxysmal Positional Vertigo)"
    assert display_name("Osteoarthristis") == "Osteoarthritis"
    assert display_name("hepatitis A") == "Hepatitis A"
    assert display_name("Malaria") == "Malaria"


def test_malformed_and_absent_records_are_handled():
    knowledge = KnowledgeService(
        {
            "A": {"description": float("nan"), "medications": "['Drug X', 'Drug Y', 'Drug X']", "diets": None, "precautions": "rest", "workouts": []},
            "B": "not a dict",
        },
        ["A", "B", "C"],
    )
    a = knowledge.get("A")
    assert a.description is None
    assert a.medications == ["Drug X", "Drug Y"]
    assert a.precautions == ["Rest"]
    assert a.diets == [] and a.workouts == []
    for label in ("B", "C"):
        record = knowledge.get(label)
        assert record.missing_sections == ["description", "medications", "diets", "precautions", "workouts"]
    assert knowledge.coverage()["complete"] == 0
    assert not any(isinstance(v, float) and math.isnan(v) for v in a.medications)


def test_result_page_shows_unavailable_state_for_missing_information(client, services):
    position = services.artifacts.class_labels.index("Peptic ulcer diseae")
    profile = [key for key, _ in services.predictor.class_symptom_profile(position)]
    response = client.post("/analyze", data={"symptom_text": "", "selected_symptoms": profile})
    assert response.status_code == 303
    page = client.get("/result").get_data(as_text=True)
    assert "Peptic Ulcer Disease" in page
    assert page.count(UNAVAILABLE_MESSAGE) >= 4  # description, medications, diet, workout
    assert "This is not a medical prescription" in page
