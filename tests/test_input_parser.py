"""Local symptom parsing: separators, normalisation, bundle synonyms, negation and suggestions."""
import pytest


@pytest.fixture()
def parse(services):
    return services.parser.parse


def test_comma_separated_symptoms(parse):
    result = parse("itching, skin rash, nodal skin eruptions, dischromic patches")
    assert result.recognized == ["itching", "skin_rash", "nodal_skin_eruptions", "dischromic_patches"]
    assert result.unrecognized == []
    assert result.is_free_text is False


@pytest.mark.parametrize(
    "text",
    [
        "itching; skin rash",
        "itching\nskin rash",
        "ITCHING,  Skin Rash ",
        "itching, skin-rash",
        "itching, skin_rash",
    ],
)
def test_separators_case_spacing_hyphens_and_underscores(parse, text):
    assert parse(text).recognized == ["itching", "skin_rash"]


def test_quirky_dataset_column_names_resolve(services):
    vocab = services.vocabulary
    assert vocab.resolve("spotting urination") == "spotting_urination"
    assert vocab.resolve("foul smell of urine") == "foul_smell_of_urine"
    assert vocab.resolve("toxic look (typhos)") == "toxic_look_(typhos)"
    assert vocab.resolve("cold hands and feet") == "cold_hands_and_feets"
    assert vocab.resolve("swollen extremities") == "swollen_extremeties"


def test_every_official_symptom_and_dataset_column_resolves(services):
    vocab = services.vocabulary
    for key, info in vocab.symptoms.items():
        expected = vocab.redirects.get(key, key)
        assert vocab.resolve(key) == expected
        assert vocab.resolve(info.column) == expected
        assert vocab.resolve(info.label) == expected


def test_all_bundle_synonyms_are_supported(services):
    synonyms = services.artifacts.inference_synonyms
    assert len(synonyms) == 57
    for synonym, target in synonyms.items():
        assert services.vocabulary.resolve(synonym.replace("_", " ")) == services.vocabulary.redirects.get(target, target)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("fever", ["high_fever"]),
        ("diarrhea", ["diarrhoea"]),
        ("throwing up", ["vomiting"]),
        ("shortness of breath", ["breathlessness"]),
        ("can't breathe", ["breathlessness"]),
        ("tired, dizzy", ["fatigue", "dizziness"]),
        ("high temperature", ["high_fever"]),
    ],
)
def test_manual_synonyms(parse, text, expected):
    assert parse(text).recognized == expected


def test_natural_language_sentence(parse):
    result = parse("I have had a very high temperature since yesterday, chills, headache and I vomited twice.")
    assert result.recognized == ["high_fever", "chills", "headache", "vomiting"]
    assert result.unrecognized == []
    assert result.is_free_text is True


def test_negated_symptoms_are_excluded(parse):
    result = parse("I have a headache but no fever or chills")
    assert result.recognized == ["headache"]
    assert result.negated == ["high_fever", "chills"]


def test_unknown_terms_are_reported_not_discarded(parse):
    result = parse("banana, teleport, quantum")
    assert result.recognized == []
    assert result.unrecognized == ["banana", "teleport", "quantum"]


def test_empty_input(parse):
    for text in ("", "   ", "\n", ",,;"):
        result = parse(text)
        assert result.recognized == [] and result.unrecognized == []


def test_numbers_and_units_are_not_reported_as_unknown_terms(parse):
    result = parse("fever of 102 F")
    assert result.recognized == ["high_fever"]
    assert result.unrecognized == []


def test_suggestions_are_offered_but_never_applied(services):
    parser = services.parser
    assert parser.parse("pain in my chest").recognized == []
    assert parser.suggest("pain in my chest")[0] == "chest_pain"
    assert parser.suggest("diarhea") == ["diarrhoea"]
    assert parser.suggest("sneezing") == ["continuous_sneezing"]
    assert parser.suggest("banana") == []


def test_validate_keys_accepts_only_vocabulary(services):
    valid, rejected = services.vocabulary.validate_keys(["high_fever", "brain_pain", "fluid_overload", "", "chills"])
    assert valid == ["high_fever", "fluid_overload1", "chills"]
    assert rejected == ["brain_pain"]


def test_catalog_hides_duplicate_column(services):
    keys = [item["key"] for item in services.vocabulary.catalog()]
    assert len(keys) == 131
    assert "fluid_overload" not in keys and "fluid_overload1" in keys
