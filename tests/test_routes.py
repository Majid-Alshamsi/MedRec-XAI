"""Pages, API endpoints, security behaviour and accessibility wiring."""
import logging
import re

import pytest

from tests.helpers import make_app

MAIN_PAGES = ["/", "/analyze", "/model-insights", "/how-it-works", "/about"]
FORBIDDEN_WORDING = ("Confirmed Diagnosis", "Your Prescription", "You definitely have", "Guaranteed", "Take this medication")


def _result_page(client, text="high fever, chills, headache, vomiting"):
    assert client.post("/analyze", data={"symptom_text": text}).status_code == 303
    return client.get("/result").get_data(as_text=True)


@pytest.mark.parametrize("path", MAIN_PAGES)
def test_main_pages_render(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert response.content_type.startswith("text/html")


def test_custom_404_page(client):
    response = client.get("/definitely-missing")
    assert response.status_code == 404
    assert "This page could not be found" in response.get_data(as_text=True)


def test_api_errors_are_json(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.get_json()["code"] == 404


def test_health_endpoint(client):
    assert client.get("/api/health").get_json() == {
        "status": "ok",
        "model_loaded": True,
        "disease_count": 41,
        "symptom_count": 132,
        "deployment_model": "bernoulli_nb",
    }


def test_analysis_flow_renders_all_result_components(client):
    page = _result_page(client)
    for fragment in (
        "Model Prediction",
        "Model confidence",
        "Malaria",
        "Symptoms Recognized by the System",
        "Alternative",
        "Typhoid",
        "Why did the model choose this prediction?",
        "Symptoms you did not report that mattered",
        "Evidence balance",
        "Show technical details",
        "Medication Information from the Dataset",
        "This is not a medical prescription",
        "Not a medical diagnosis",
        "Academic prototype",
    ):
        assert fragment in page, fragment


def test_no_prescription_or_diagnosis_wording(client):
    pages = [client.get(path).get_data(as_text=True) for path in MAIN_PAGES] + [_result_page(client)]
    for page in pages:
        for phrase in FORBIDDEN_WORDING:
            assert phrase not in page


def test_unknown_input_does_not_run_a_prediction(client, services, monkeypatch):
    calls = []
    monkeypatch.setattr(services.predictor, "predict", lambda *a, **k: calls.append(a))
    response = client.post("/analyze", data={"symptom_text": "banana, teleport, quantum"})
    assert response.status_code == 422
    page = response.get_data(as_text=True)
    assert "couldn't match your description to the symptoms supported by this model" in page
    for term in ("banana", "teleport", "quantum"):
        assert term in page
    assert calls == []


def test_empty_input_is_rejected(client):
    response = client.post("/analyze", data={"symptom_text": "   "})
    assert response.status_code == 400
    assert "Please describe at least one symptom" in response.get_data(as_text=True)


def test_overlong_input_is_rejected(client):
    response = client.post("/analyze", data={"symptom_text": "fever " * 300})
    assert response.status_code == 400
    assert "shorten your description" in response.get_data(as_text=True)


def test_user_input_is_html_escaped(client):
    response = client.post("/analyze", data={"symptom_text": "<script>alert(1)</script>"})
    assert response.status_code == 422
    page = response.get_data(as_text=True)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page


def test_invalid_selected_symptoms_are_ignored(client):
    response = client.post("/analyze", data={"selected_symptoms": ["<b>bad</b>", "itching", "skin_rash"]})
    assert response.status_code == 303
    page = client.get("/result").get_data(as_text=True)
    assert "<b>bad</b>" not in page
    assert "Fungal Infection" in page


def test_result_requires_an_analysis(client):
    response = client.get("/result")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/analyze")


def test_result_expires(app):
    client = app.test_client()
    client.post("/analyze", data={"symptom_text": "itching, skin rash"})
    with client.session_transaction() as session:
        data = session["analysis"]
        data["t"] -= app.config["RESULT_TTL_SECONDS"] + 5
        session["analysis"] = data
    assert client.get("/result").status_code == 302


def test_clear_result(client):
    client.post("/analyze", data={"symptom_text": "itching, skin rash"})
    assert client.post("/result/clear").status_code == 303
    assert client.get("/result").status_code == 302


def test_refine_prefills_previous_symptoms(client):
    client.post("/analyze", data={"symptom_text": "itching, skin rash"})
    page = client.get("/analyze?refine=1").get_data(as_text=True)
    attribute = re.search(r"data-initial-selected='([^']*)'", page).group(1)
    assert "itching" in attribute and "skin_rash" in attribute


def test_csrf_is_enforced_when_enabled():
    client = make_app(WTF_CSRF_ENABLED=True).test_client()
    response = client.post("/analyze", data={"symptom_text": "itching"})
    assert response.status_code == 400
    assert "Your session has expired" in response.get_data(as_text=True)
    page = client.get("/analyze").get_data(as_text=True)
    token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    assert client.post("/analyze", data={"symptom_text": "itching, skin rash", "csrf_token": token}).status_code == 303


def test_security_headers(client):
    response = client.get("/")
    assert "default-src 'self'" in response.headers["Content-Security-Policy"]
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    client.post("/analyze", data={"symptom_text": "itching, skin rash"})
    assert client.get("/result").headers["Cache-Control"] == "no-store"


def test_static_assets_resolve(client):
    html = "".join(client.get(path).get_data(as_text=True) for path in MAIN_PAGES) + _result_page(client)
    references = set(re.findall(r'(?:href|src)="(/static/[^"]+)"', html))
    assert len(references) >= 12
    for reference in references:
        assert client.get(reference).status_code == 200, reference


def test_accessibility_references_resolve(client):
    pages = {path: client.get(path).get_data(as_text=True) for path in MAIN_PAGES}
    pages["result"] = _result_page(client)
    pages["no-match"] = client.post("/analyze", data={"symptom_text": "banana"}).get_data(as_text=True)
    for name, html in pages.items():
        ids = set(re.findall(r'\sid="([^"]+)"', html))
        references = re.findall(r'(?:aria-labelledby|aria-describedby|aria-controls|for)="([^"]+)"', html)
        missing = {ref for value in references for ref in value.split() if ref not in ids}
        assert not missing, f"{name}: unresolved references {missing}"
        assert html.count("<h1") == 1, f"{name}: expected exactly one h1"
        assert 'lang="en"' in html and 'class="skip-link"' in html


def test_symptom_text_is_never_logged(client, caplog):
    with caplog.at_level(logging.DEBUG):
        client.post("/analyze", data={"symptom_text": "zebra-unique-phrase, itching, skin rash"})
        client.get("/result")
    assert "zebra" not in caplog.text
    assert "Prediction completed" in caplog.text


def test_analysis_is_rate_limited():
    client = make_app(RATELIMIT_ENABLED=True, ANALYZE_RATE_LIMIT="2 per minute").test_client()
    responses = [client.post("/analyze", data={"symptom_text": "itching, skin rash"}) for _ in range(3)]
    assert [r.status_code for r in responses] == [303, 303, 429]


def test_removed_language_features_and_disclaimer_are_absent(client):
    pages = [client.get(path).get_data(as_text=True) for path in MAIN_PAGES] + [_result_page(client)]
    for page in pages:
        for removed in (
            "OpenAI", "AI Explanation", "Ask about this result", "data-ai-explanation",
            "data-assistant", "data-token", "AI language understanding unavailable",
            "Its predictions and dataset information do not constitute",
            "Medical disclaimer",
        ):
            assert removed not in page, removed


@pytest.mark.parametrize("endpoint", ["/api/openai-status", "/api/ai-explanation", "/api/result-assistant"])
def test_removed_language_endpoints_are_not_registered(client, endpoint):
    assert client.get(endpoint).status_code == 404
    assert client.post(endpoint, json={}).status_code == 404
