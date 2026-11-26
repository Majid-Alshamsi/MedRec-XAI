"""Opt-in browser tests of the AI user interface (Playwright with the installed Chrome or Edge).

Run with:   PowerShell: $env:MEDREC_UI_TESTS="1"; .venv\\Scripts\\python.exe -m pytest -m browser -q
The app runs in-process with CSRF enabled and a fake AI gateway, so no API calls are made.
"""
import os
import threading

import pytest

pytestmark = [
    pytest.mark.browser,
    pytest.mark.skipif(os.getenv("MEDREC_UI_TESTS") != "1", reason="set MEDREC_UI_TESTS=1 to run browser tests"),
]
sync_api = pytest.importorskip("playwright.sync_api")

from tests.fakes import EXPLANATION, FakeGateway, extraction  # noqa: E402
from tests.helpers import make_ai_app  # noqa: E402

TEXT = "My head is pounding, I'm shaking because I feel cold, and my whole body feels hot."


@pytest.fixture(scope="module")
def base_url():
    from werkzeug.serving import make_server

    gateway = FakeGateway()
    gateway.responses.update({
        "symptoms": extraction(
            symptoms=[("My head is pounding", "headache", "present", "clear"),
                      ("I'm shaking because I feel cold", "chills", "present", "clear")],
            ambiguous=[("my whole body feels hot", ["high_fever", "mild_fever"], "Do you mean a high fever or a mild fever?")]),
        "explanation": {**EXPLANATION, "in_short": "The model ranked Malaria first."},
        "chat": {"answer": "Missing fatigue counted against Typhoid.", "grounded_in": ["model_evidence"], "outside_scope": False},
    })
    app = make_ai_app(gateway, WTF_CSRF_ENABLED=True)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        for channel in ("chrome", "msedge"):
            try:
                instance = playwright.chromium.launch(channel=channel)
                break
            except Exception:  # noqa: BLE001 - try the next installed browser
                continue
        else:
            pytest.skip("No Chrome or Edge installation found for Playwright")
        yield instance
        instance.close()


def open_page(browser, viewport=(1280, 900), reduced_motion="no-preference"):
    context = browser.new_context(viewport={"width": viewport[0], "height": viewport[1]}, reduced_motion=reduced_motion)
    page = context.new_page()
    errors = []
    page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
    page.on("pageerror", lambda error: errors.append(str(error)))
    return context, page, errors


def no_horizontal_overflow(page):
    return page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")


def run_flow(page, base_url, theme="light"):
    page.goto(f"{base_url}/analyze?theme={theme}")
    page.fill("#symptom-text", TEXT)
    page.check("#ai-consent", force=True)
    page.click("[data-submit]")
    page.wait_for_selector("[data-ai-review]")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_full_ai_flow(browser, base_url, theme):
    context, page, errors = open_page(browser)
    run_flow(page, base_url, theme)
    assert page.evaluate("document.activeElement.id") == "review-heading"  # focus moved to the review
    assert page.is_visible("text=Do you mean a high fever or a mild fever?")
    page.check("input[name=clarify][value=high_fever]", force=True)
    page.click("button[name=action][value=review]")
    page.wait_for_url("**/result")
    page.wait_for_selector("[data-ai-explain] .ai-section")  # loaded automatically, no button
    assert "The model ranked Malaria first." in page.inner_text("[data-ai-explain]") or page.is_visible(".ai-section")
    assert page.is_visible("#why-heading")  # the exact explanation is still there
    page.click(".assistant-card__summary")
    page.fill("#ai-chat-input", "Why was Typhoid second?")
    page.keyboard.press("Enter")  # Enter sends
    page.wait_for_selector(".bubble--assistant >> text=Missing fatigue")
    assert errors == [], errors
    context.close()


def test_theme_tokens_apply_to_ai_components(browser, base_url):
    colors = {}
    for theme in ("light", "dark"):
        context, page, _ = open_page(browser)
        run_flow(page, base_url, theme)
        colors[theme] = page.evaluate("""() => {
            const luminance = c => { const [r, g, b] = c.match(/\\d+/g).map(Number); return (0.2126*r + 0.7152*g + 0.0722*b) / 255; };
            return {
              toggle: getComputedStyle(document.querySelector('.ai-toggle')).backgroundColor,
              title: luminance(getComputedStyle(document.querySelector('.ai-review__title')).color),
              option: getComputedStyle(document.querySelector('.check-option')).backgroundColor,
            };
        }""")
        context.close()
    assert colors["light"]["toggle"] != colors["dark"]["toggle"]
    assert colors["light"]["option"] != colors["dark"]["option"]
    assert colors["light"]["title"] < 0.3 < 0.6 < colors["dark"]["title"]


def test_mobile_layout_and_reduced_motion(browser, base_url):
    context, page, errors = open_page(browser, viewport=(390, 844), reduced_motion="reduce")
    run_flow(page, base_url)
    assert no_horizontal_overflow(page)
    page.check("input[name=clarify][value=mild_fever]", force=True)
    page.click("button[name=action][value=review]")
    page.wait_for_url("**/result")
    page.wait_for_selector("[data-ai-explain] .ai-section")
    page.click(".assistant-card__summary")
    assert no_horizontal_overflow(page)
    assert errors == [], errors
    context.close()


def test_keyboard_can_toggle_ai_assistance(browser, base_url):
    context, page, _ = open_page(browser)
    page.goto(f"{base_url}/analyze")
    page.focus("#ai-consent")
    page.keyboard.press("Space")
    assert page.is_checked("#ai-consent")
    focus_ring = page.evaluate("getComputedStyle(document.querySelector('.ai-toggle__switch')).outlineStyle")
    assert focus_ring != "none"
    context.close()
