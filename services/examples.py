"""Example inputs for the Analyze page. Each one is checked against the model vocabulary at start-up."""
from __future__ import annotations

import logging

from .symptom_parser import SymptomParser

logger = logging.getLogger(__name__)

EXAMPLE_INPUTS: tuple[dict[str, str], ...] = (
    {
        "id": "fever",
        "label": "Fever & chills",
        "icon": "thermometer",
        "text": "I have had a high fever, chills, headache and vomiting since yesterday.",
    },
    {
        "id": "digestive",
        "label": "Digestive symptoms",
        "icon": "stomach",
        "text": "Stomach pain, acidity, ulcers on tongue, vomiting, cough, chest pain",
    },
    {
        "id": "allergy",
        "label": "Allergy",
        "icon": "flower",
        "text": "Continuous sneezing, shivering, chills, watering from eyes",
    },
    {
        "id": "skin",
        "label": "Skin condition",
        "icon": "droplet",
        "text": "Itching, skin rash, nodal skin eruptions, dischromic patches",
    },
    {
        "id": "metabolic",
        "label": "Metabolic symptoms",
        "icon": "activity",
        "text": "Fatigue, weight loss, restlessness, lethargy, irregular sugar level, increased appetite, polyuria, excessive hunger",
    },
)


def validated_examples(parser: SymptomParser) -> list[dict[str, object]]:
    """Keep only examples whose every term maps onto the model vocabulary."""
    valid = []
    for example in EXAMPLE_INPUTS:
        parsed = parser.parse(example["text"])
        if parsed.recognized and not parsed.unrecognized and not parsed.negated:
            valid.append({**example, "symptoms": [parser.vocabulary.label(k) for k in parsed.recognized]})
        else:
            logger.warning("Example '%s' does not fully match the vocabulary and is hidden", example["id"])
    return valid
