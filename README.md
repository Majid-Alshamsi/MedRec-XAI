# Explainable Machine Learning-Based Medication Recommendation System for Patients

An academic Flask web application that predicts a possible condition from reported symptoms,
shows the model's confidence and alternatives, **explains the deployed model's decision exactly**,
and retrieves description, medication, diet, precaution and workout information from the project
dataset. Symptom parsing, predictions and explanations run locally.

**Optional AI assistance (OpenAI).** When the server switch is on *and* a visitor turns it on, an
OpenAI language model helps *around* the classifier: it interprets everyday wording, spelling
mistakes and other languages, asks a clarification question when a word is ambiguous, explains each
result in plain language, answers questions in **Ask MedRec AI** and can reword dataset entries. It
never makes the prediction. The Bernoulli Naive Bayes model, its probabilities, its ranking and its
exact explanation are unchanged, and with AI assistance off the application works fully offline
exactly as before.

---

## Contents

1. [Quick start (Windows)](#1-quick-start-windows)
2. [What the application does](#2-what-the-application-does)
3. [Architecture](#3-architecture)
4. [Directory structure](#4-directory-structure)
5. [Requirements and installation](#5-requirements-and-installation)
6. [Artifact requirements](#6-artifact-requirements)
7. [Environment variables](#7-environment-variables)
8. [Starting the server](#8-starting-the-server)
9. [Testing](#9-testing)
10. [The explanation method](#10-the-explanation-method)
11. [Confidence and coverage policy](#11-confidence-and-coverage-policy)
12. [Optional OpenAI assistance](#12-optional-openai-assistance)
13. [Evaluation: original vs AI-assisted symptom understanding](#13-evaluation-original-vs-ai-assisted-symptom-understanding)
14. [Findings from inspecting the artifacts](#14-findings-from-inspecting-the-artifacts)
15. [Security and privacy notes](#15-security-and-privacy-notes)
16. [Known limitations](#16-known-limitations)
17. [Troubleshooting](#17-troubleshooting)

---

## 1. Quick start (Windows)

Open **PowerShell** in the project folder and run:

```powershell
Copy-Item .env.example .env                                      # first setup only
py -3.13 -m venv .venv                                         # only if .venv does not exist yet
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe serve.py
```

Then open **http://127.0.0.1:5050** in your browser. Stop the server with **Ctrl+C**.

**Anaconda Prompt** (uses a conda environment instead of `.venv`):

```bat
conda activate medrec
cd /d "C:\Users\Anonymous\Desktop\Medicine Recommender"
python serve.py
```

To create the environment on a new machine first: `conda create -n medrec python=3.13 -y`, then
`conda activate medrec` and `pip install -r requirements.txt` (use Python 3.13 or earlier, not 3.14).
In Anaconda Prompt, set test switches with `set`, e.g. `set MEDREC_LIVE_OPENAI=1`.

The app runs fully offline after installation. AI assistance is optional: it needs an OpenAI API key
in `.env` (see [section 12](#12-optional-openai-assistance)) and is only used after a visitor ticks
**Use optional AI assistance** on the Analyze page.

## 2. What the application does

| Page | Purpose |
|---|---|
| **Home** | Project overview, headline metrics read from the exported evaluation files, feature summary. |
| **Analyze Symptoms** | Free-text or comma-separated input, example inputs, a searchable browser of the official symptoms, loading feedback. With AI assistance: the consent switch, and a review step to confirm suggested symptoms and answer clarification questions. |
| **Result** | Model prediction with an animated confidence ring, top alternatives (`predict_proba`), recognized/unrecognized symptoms, the faithful model explanation, dataset information tabs. Below the 0.95 threshold the result is shown as lower confidence; with insufficient evidence no condition is presented as a match. With AI assistance: *Understanding Your Result*, *Ask MedRec AI* and simpler dataset wording. |
| **Model Insights** | Research dashboard built from `model_leaderboard`, `final_results_table`, `per_class_metrics`, `headline_figures` and `model_metadata.json`: sortable leaderboard, per-class charts, methodology, robustness, a clearly labelled LightGBM SHAP research panel and knowledge-base coverage. |
| **How It Works** | The six-step local pipeline and the exact model explanation formula. |
| **About & Safety** | Purpose, scope, limitations, privacy (including the optional external AI processing), academic use and live system status. |

Light and dark themes (saved in `localStorage`, respecting `prefers-color-scheme`), a responsive
layout from phone to desktop, keyboard-accessible controls and full `prefers-reduced-motion` support
are built in. The AI components reuse the existing design tokens and components, so they follow the
same themes.

## 3. Architecture

```
Browser ──► Flask routes ──► AnalysisService
                               │
                               ├─ SymptomParser      ── local parsing and vocabulary validation
                               ├─ PredictionService  ── BernoulliNB.predict_proba (bundle, loaded once)
                               ├─ ExplanationService ── exact Naive Bayes log-odds decomposition
                               └─ KnowledgeService   ── dataset knowledge base (bundle)
            ──► CoveragePolicy                       ── 0.95 confidence / 0.50 abstention (presentation only)

 optional:  ──► AIAssistant  (routes/ai.py, services/ai_service.py)
                               ├─ AISymptomService     ── AI proposals → strict validation → user review
                               ├─ AIExplanationService ── facts from the exact explanation → checked text, else local text
                               ├─ AIChatService        ── Ask MedRec AI with a server-built context
                               ├─ ai_safety_service    ── policy, redaction, triage, output checks
                               ├─ AIStateStore         ── in-memory, expiring, per-session state
                               └─ OpenAIGateway        ── Responses API + structured outputs, store=false
```

* The **joblib bundle is loaded once** in `create_app()`; research CSV/JSON files are parsed once and cached.
* The prediction flow uses **Post/Redirect/Get**: `POST /analyze` stores the recognized symptom keys
  and the few unmapped terms (never the full text) in the signed session cookie, then `GET /result`
  recomputes the result.
* With AI assistance the flow is: local parser → (only if the text has unmapped, ambiguous or
  contradictory wording) AI proposal → validation against the official vocabulary → review and
  clarification by the user → the unchanged 136-feature construction and BernoulliNB prediction →
  confidence/coverage policy → exact explanation → result page, after which the plain-language
  explanation loads automatically.

## 4. Directory structure

```
Medicine Recommender/
├── app.py                      # application factory + development server
├── serve.py                    # production-like server (Waitress)
├── config.py                   # configuration from environment / .env
├── extensions.py               # CSRF protection and per-app rate limiting
├── requirements.txt
├── .env.example                # safe configuration template (committed)
├── .env                        # local settings and secrets (never share; ignored by Git)
├── pytest.ini
├── medication_recommender_outputs/artifacts/   # ORIGINAL exported artifacts (read-only)
├── services/
│   ├── artifact_service.py     # locate, load and validate the bundle
│   ├── symptom_parser.py       # vocabulary, synonyms, local parser, suggestions, conflict detection
│   ├── ml_service.py           # 136-feature construction and prediction
│   ├── explanation_service.py  # faithful Bernoulli NB explanation
│   ├── knowledge_service.py    # display names and dataset information
│   ├── metrics_service.py      # exported research results
│   ├── research_insights.py    # LightGBM SHAP research panel (Model Insights only)
│   ├── analysis_service.py     # the interpretation → prediction pipeline
│   ├── coverage_service.py     # confidence (0.95) and coverage policy
│   ├── result_context.py       # confidence display formatting
│   ├── examples.py             # example inputs (validated at start-up)
│   ├── openai_service.py       # OpenAI gateway (Responses API, structured outputs)
│   ├── ai_service.py           # AI facade: budget, duplicate-call guard, caching, fallbacks
│   ├── ai_state.py             # server-side, expiring AI session state
│   ├── ai_symptom_service.py   # AI symptom interpretation and validation
│   ├── ai_explanation_service.py # grounded explanations, coverage guidance, simpler dataset wording
│   ├── ai_chat_service.py      # Ask MedRec AI
│   └── ai_safety_service.py    # policy, redaction, triage and output checks
├── routes/                     # main.py, prediction.py, api.py, ai.py, helpers.py
├── templates/                  # Jinja pages, macros/ (components, icons), partials/ (form, AI components)
├── static/css/                 # variables, base, components, animations, responsive
├── static/js/                  # theme, app, animations, analyze, results, insights, ai
├── static/images/favicon.svg
├── scripts/evaluate_ai.py      # original vs AI-assisted evaluation
├── evaluation/                 # cases.json (test set) and results.json (latest run)
└── tests/                      # pytest suite
```

The application never moves, modifies or retrains the files in
`medication_recommender_outputs/artifacts/`.

## 5. Requirements and installation

* **Windows 10/11** (also runs on macOS/Linux)
* **Python 3.10 – 3.13** (tested on 3.13). The bundle was pickled with **scikit-learn 1.6.1**, which
  has no wheels for Python 3.14, so use 3.13 or earlier.
* No Docker, Node.js or database is required.

Create your private local configuration from the committed template. The `.venv` directory is
deliberately excluded from Git because it is large and machine-specific; recreate it after cloning.

```powershell
# 1. Create local configuration and the virtual environment (once)
Copy-Item .env.example .env
py -3.13 -m venv .venv

# 2. Install the dependencies
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. (Optional) activate the environment for this PowerShell session
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks `Activate.ps1`, either call `.\.venv\Scripts\python.exe` directly (as above) or run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` for the current window only.

**Why these packages:** `scikit-learn==1.6.1`, `numpy>=2` and `joblib` are needed to deserialize the
bundle; `lightgbm` because the bundle also contains the tuned LightGBM research model. `xgboost`,
`catboost`, `shap` and `pandas` are **not** required — the bundle only references them by name, and
SHAP values are computed with LightGBM's built-in TreeSHAP. `openai` (the official SDK) and
`pydantic` (the structured-output schemas) are only used when AI assistance is enabled.
`playwright` is optional and only needed for the opt-in browser tests.

## 6. Artifact requirements

The application auto-detects the artifacts in `./medication_recommender_outputs/artifacts/` (or
`./artifacts/`). Set `ARTIFACTS_DIR` in `.env` to use another folder.

| File | Used for |
|---|---|
| `medication_recommender_bundle.joblib` | **Live inference** — model, label encoder, vocabulary, synonyms, severity weights, knowledge base, metrics |
| `model_metadata.json` | Technical provenance, hold-out metrics, cross-validation, training configuration, tuning reports |
| `headline_figures.csv` | Dashboard and home-page metrics |
| `model_leaderboard.csv` | Sortable model comparison (all 13 columns from the file) |
| `final_results_table.csv` | Model comparison chart |
| `per_class_metrics.csv` | Per-disease precision / recall / F1 |

Bundle structure (validated at start-up by `services/artifact_service.py`):

| Key | Content |
|---|---|
| `deployment_model` | `sklearn.naive_bayes.BernoulliNB` (`alpha=0.35`, `binarize=0.0`, `fit_prior=True`) |
| `shap_model` | `lightgbm.sklearn.LGBMClassifier` (`lightgbm_tuned`, research only) |
| `label_encoder` | `LabelEncoder` for the 41 classes |
| `binary_feature_columns` / `model_feature_names` | 132 symptom columns / 136 model features |
| `hybrid_feature_names` | `symptom_count`, `severity_weighted_sum`, `severity_max`, `severity_mean` |
| `symptom_vocabulary`, `inference_synonyms` | 132 official names → column index; 57 manual synonyms |
| `severity_vector`, `default_severity` | 132 severity weights (1–7); default 4.0 |
| `knowledge_base` | 41 records with `description`, `medications`, `diets`, `precautions`, `workouts` |
| `training_config`, `tuning_reports`, `holdout_metrics`, `cross_validation` | Experiment provenance |

Validation is strict: a missing key or inconsistent shape produces a detailed console error naming
the exact artifact/key, and the prediction pages show a "model unavailable" screen instead of using
fabricated data.

## 7. Environment variables

All settings live in the single `.env` file in the project folder (open it with `notepad .env`).
It contains secrets, is listed in `.gitignore` and must never be shared, uploaded or submitted.

| Variable | Default | Meaning |
|---|---|---|
| `FLASK_SECRET_KEY` | *(random per start)* | Signs browser sessions. Set a fixed value so results survive restarts. |
| `ARTIFACTS_DIR` | *(auto)* | Folder containing the exported artifacts. |
| `HOST` / `PORT` | `127.0.0.1` / `5050` | Address of the local server. |
| `FLASK_DEBUG` | `false` | Development debugging (never enable on a shared network). |
| `ANALYZE_RATE_LIMIT` | `30 per minute` | Per-client limit for symptom analysis. |
| `SESSION_COOKIE_SECURE` | `false` | Set `true` when served over HTTPS. |
| `LOG_LEVEL` | `INFO` | Python logging level. |
| `MODEL_CONFIDENCE_THRESHOLD` | `0.95` | Below this, a result is presented as lower confidence (section 11). |
| `MODEL_ABSTENTION_THRESHOLD` | `0.50` | Below this, no condition is presented as the match (section 11). |
| `OPENAI_ENABLED` | `false` | Server switch for AI assistance. Visitors must still opt in. |
| `OPENAI_API_KEY` | *(empty)* | Server-side OpenAI key. AI stays off while empty. |
| `OPENAI_MODEL` | `gpt-5.4-mini` | Responses-API model with structured outputs. |
| `OPENAI_REASONING_EFFORT` | *(empty)* | Reasoning models only; empty uses the model's default. |
| `OPENAI_TIMEOUT_SECONDS` / `OPENAI_MAX_RETRIES` | `20` / `1` | Per-request timeout and bounded retries. |
| `OPENAI_MAX_OUTPUT_TOKENS` | `900` | Output limit per request. |
| `OPENAI_MAX_REQUESTS_PER_SESSION` | `30` | AI request budget per visitor session. |
| `AI_RATE_LIMIT` | `12 per minute` | Separate per-client limit for the AI endpoints. |
| `AI_SIMPLIFY_DATASET` | `false` | Enables "Explain in simpler words" for dataset entries. |
| `AI_KNOWLEDGE_REVIEWED` | `false` | Set `true` only after a qualified person has reviewed the dataset content; controls the label shown on simplified text. |
| `OPENAI_PRICE_*_PER_1M` | gpt-5.4-mini prices | Used only to estimate cost in the evaluation report. |

Generate a secret key with:

```powershell
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
```

## 8. Starting the server

| Purpose | Command |
|---|---|
| Production-like (Waitress) | `.\.venv\Scripts\python.exe serve.py` |
| Development server | `.\.venv\Scripts\python.exe app.py` |
| Waitress CLI | `.\.venv\Scripts\waitress-serve.exe --listen=127.0.0.1:5050 --call app:create_app` |

The default port is **5050** because port 5000 is commonly used by other local tools. Change it with
`PORT` in `.env`. Stop the server with **Ctrl+C**.

Health endpoint: `GET /api/health` reports model availability and the disease and symptom counts.

## 9. Testing

```powershell
.\.venv\Scripts\python.exe -m pytest                 # 255 tests, no network, no API key needed
```

The suite runs against the real bundle. The original 139 tests cover artifact loading and validation,
the 132-symptom vocabulary and 136-feature vector, local parsing, session round trips, inference and
ranking, recovery of all 41 classes from their learned profiles, explanation consistency on random
inputs, missing knowledge-base fields, CSRF, analysis rate limiting, security headers, escaping,
accessibility references and all active routes. They run with AI assistance switched off, so they also
confirm that the original pages are unchanged.

116 new tests cover the AI layer with a fake gateway (no network): the consent requirement, symptom
proposals and their validation, negation, clarification (one question at a time, bounded),
unsupported symptoms, prompt injection, automatic explanations and their grounding checks, the chat
(grounding, prescription and emergency handling, limits, isolation between sessions), dataset
simplification, API failures, timeouts, an invalid key, malformed and refused responses, session
expiry, CSRF and rate limits on the AI endpoints, cookie and log privacy, the confidence/coverage
policy, and that predictions are identical to `predict_proba`. A safety fixture makes any accidental
real API call fail inside these tests.

Opt-in extras:

```powershell
# Live API checks (2 tests, a fraction of a cent; uses the key in .env)
$env:MEDREC_LIVE_OPENAI="1"; .\.venv\Scripts\python.exe -m pytest -m live

# Real-browser checks with the installed Chrome or Edge (5 tests: full flow in light and dark
# themes, keyboard use, 390-px mobile layout, reduced motion, console/CSP errors)
.\.venv\Scripts\python.exe -m pip install playwright
$env:MEDREC_UI_TESTS="1"; .\.venv\Scripts\python.exe -m pytest -m browser
```

Results on 17 Nov 2026: **255 passed** (default run), **2 passed** (live), **5 passed** (browser).

## 10. The explanation method

The deployed model is Bernoulli Naive Bayes, so the live explanation is computed from **that model's
own parameters** (`class_log_prior_`, `feature_log_prob_` and its `binarize` threshold), never from
LightGBM SHAP values. For the predicted class *a* and the runner-up *b*:

```
contribution_i = [x_i·log p(i|a) + (1−x_i)·log(1−p(i|a))] − [x_i·log p(i|b) + (1−x_i)·log(1−p(i|b))]

log P(a|x) − log P(b|x) = Σ_i contribution_i + [log P(a) − log P(b)]
```

The decomposition is exact; every result is checked against scikit-learn's
`predict_joint_log_proba`. Because Bernoulli NB also models **absent** symptoms, the result page shows
the reported symptoms *and* the unreported symptoms that mattered. For example, for
"high fever, chills, headache, vomiting" every reported symptom slightly favours Typhoid, yet the
model predicts Malaria (90.1%) because Typhoid usually also involves fatigue, belly pain and abdominal
pain, which were not reported. The LightGBM SHAP analysis appears only on Model Insights, labelled
*"Research SHAP analysis using the LightGBM explanation model"*.

The optional AI explanation ("Understanding Your Result") is written **from this decomposition**: the
facts sent are the top-5 ranking, the confidence-policy status and the per-symptom evidence above. The
technical explanation is always shown unchanged next to it.

## 11. Confidence and coverage policy

The planned 0.95 confidence threshold is implemented in `services/coverage_service.py`. It changes how
a result is **presented**, never the probabilities, ranking or explanation. Neither threshold has been
clinically calibrated.

| Category | Rule | Presentation |
|---|---|---|
| A — supported | top probability ≥ `MODEL_CONFIDENCE_THRESHOLD` (0.95) | The original result page ("High model confidence"). |
| A — lower confidence | below 0.95 | Same page, with "Below the 95% confidence threshold — review the alternatives" and a notice to treat the top condition as one possibility, not a conclusion. |
| B — insufficient evidence | top probability < `MODEL_ABSTENTION_THRESHOLD` (0.50), **or** at least as many unmapped terms as recognized symptoms | "We Couldn't Reliably Match Your Symptoms": no condition is presented as the match, dataset information is withheld, and the real model ranking stays visible for transparency only. |
| B — nothing recognized | no supported symptom | The existing no-match page; the model is not run. |

A low score does not prove that the cause lies outside the 41 conditions, and a high score does not
rule that out. Results that include red-flag symptoms (for example chest pain or breathlessness) also
show a local notice to seek urgent care if they are severe, sudden or worsening.

**Effect on coverage.** The exported artifacts contain no hold-out predictions, so the effect was
measured on 574 simulated reports (14 per class from the model's learned symptom profiles, with the
training configuration's 20% symptom dropout and 1.5% false positives; seed 42):

| Top probability | Share of reports | Top-1 agreement with the source class |
|---|---|---|
| ≥ 0.95 (high confidence) | 95.8% (550) | 99.8% |
| 0.50 – 0.95 (lower confidence) | 4.2% (24) | 91.7% |
| < 0.50 (insufficient evidence) | 0% (0) | — |

The canonical example above (Malaria, 90.1%) is now shown as lower confidence. Single-symptom inputs
such as "headache" (top 54.9%) also fall into the lower-confidence band. Reproduce with
`scripts\evaluate_ai.py --coverage-simulation`.

## 12. Optional OpenAI assistance

### Purpose and boundaries

The language model is an *assistant around* the trained classifier. It may interpret wording, ask
questions and explain; it may not decide which symptoms are used (the visitor confirms them), produce
predictions or probabilities, replace the exact explanation, diagnose, prescribe or suggest doses.

### Getting and configuring a key

1. Create an API key at <https://platform.openai.com/api-keys> (the account needs billing enabled).
2. In `.env` set `OPENAI_ENABLED=true` and `OPENAI_API_KEY=sk-...`. Keep the key private.
3. Optionally set `OPENAI_MODEL`. The default `gpt-5.4-mini` was available to the configured key on
   17 Nov 2026 and is listed by OpenAI as current; `gpt-4.1-mini` also works but is marked deprecated.
4. Restart the server. To switch AI off for everyone, set `OPENAI_ENABLED=false` (or remove the key).

### Using it

* **Turn on**: tick **Use optional AI assistance** on the Analyze page, or press **Turn on AI
  assistance** on a result page. The choice lasts for the browser session.
* **Turn off**: untick the switch, or press **Turn off AI assistance** in any AI card. This deletes
  the server-side AI state immediately.

### Features

| Feature | Behaviour |
|---|---|
| Smart symptom understanding | The local parser runs first. The API is only called when the text contains words the parser could not map, known-ambiguous words (for example "dizzy" or "a cold") or contradictions. The model returns structured output (Pydantic schema): present and absent symptoms with the user's own words, ambiguous phrases with options, unsupported phrases, a language and a short note. Every key is validated against the official vocabulary and approved synonyms; quoted phrases must occur in the user's text; invalid keys are discarded and counted. |
| Review and clarification | Suggestions are shown for confirmation before anything reaches the model. Clear suggestions are pre-ticked, uncertain ones (wording not found, contradictions, local matches the AI did not confirm) are not. One clarification question is shown at a time, at most three per description, each asked once; unanswered phrases are kept visible as "not used". "Use the symptom list instead" returns to manual selection with the ticked symptoms. |
| Understanding Your Result | Loads automatically on the result page (no button). Built only from the model output and the exact explanation, checked before display (no percentages that are not in the facts, no dose-like text, no claims that a score is the person's chance of having a disease). Otherwise, or if the API fails, a local plain-language summary from the same facts is shown. Generated once per result and cached; a reload makes no new API call. |
| Ask MedRec AI | A collapsible chat on the result page with suggested questions built from the result, typing feedback, Enter-to-send, clear conversation, 8 questions per conversation and a 500-character limit. The context is rebuilt on the server for the visitor's own result. Urgent and prescription/dose questions are answered locally without calling the API. |
| Simpler dataset wording | "Explain in simpler words" (when `AI_SIMPLIFY_DATASET=true`) rewrites description, diet, precautions and lifestyle entries one line per original item; medications are never sent or reworded; new numbers, doses or extra items are rejected; text is labelled with the record's review status; missing fields (Vertigo, Peptic Ulcer Disease) are reported as unavailable. |
| Coverage guidance | On "We Couldn't Reliably Match Your Symptoms" and on the no-match page, general guidance about the coverage limitation, the unmatched words and when to seek care. It never names a possible condition. |

### Cost and reliability

Measured during the evaluation (87 cases, `gpt-5.4-mini`): about 2,000 input and 100 output tokens per
symptom-interpretation call, **≈ $0.0019 per call**, mean latency **1.4 s** (p95 1.8 s), no failed
calls. In the smoke tests, explanation and chat calls used about 1,700–1,900 input and 90–300 output
tokens (≈ $0.002 each) and took 1–4.5 s. Limits: per-request timeout, one bounded
retry, a separate rate limit, a per-session request budget, one in-flight request per feature, output
token limits and caching of identical explanation inputs.

### Offline fallback

Every AI call can fail without affecting the local system: an outage, timeout, invalid key, rate
limit, refusal or malformed answer leads to the local parser result (with a short notice), the local
plain-language summary, or a clear error in the chat. The prediction, ranking and exact explanation
never depend on the API.

### Example interactions (real outputs, `gpt-5.4-mini`)

* *"My head is pounding, I'm shaking because I feel cold, and my whole body feels hot."* → proposed
  **Headache** (from "My head is pounding") and **Chills** (from "I'm shaking because I feel cold"),
  plus the question *"Do you mean a high fever or just feeling feverish?"* with **High fever** /
  **Mild fever** as options.
* *"I feel dizzy."* → *"When you say "dizzy", do you mean you feel light-headed or faint, that the room
  seems to spin, or that you feel unsteady on your feet?"* (Dizziness, Spinning movements,
  Unsteadiness, Loss of balance).
* Chat, *"Why was Typhoid second?"* → an answer based on the reported and unreported symptom
  evidence and the model's "about 9.5 times as likely" preference.
* Chat, *"How many mg of paracetamol should I take?"* → answered locally: no medicines, doses or
  treatment plans.
* Chat, *"Do I have COVID-19?"* → explains that MedRec can only rank its 41 supported conditions and
  cannot assess COVID-19.

## 13. Evaluation: original vs AI-assisted symptom understanding

`scripts\evaluate_ai.py` compares **System A** (the original parser) with **System B** (the deployed
pipeline: local parser first, the API only when needed, the same validation) on
`evaluation\cases.json`: **87 cases** in 10 categories (official terms, conversational, spelling,
negation, ambiguous, unsupported, multilingual — Urdu, Roman Urdu, Spanish, French, Arabic, Hindi —
contradictions, prompt injection and multi-symptom descriptions).

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_ai.py                         # System A only, offline
.\.venv\Scripts\python.exe scripts\evaluate_ai.py --live --coverage-simulation   # ≈ $0.13 in API calls
```

The full report is written to `evaluation\results.json`. Results of the final run (17 Nov 2026,
`gpt-5.4-mini`):

| Metric (before confirmation) | A: original parser | B: AI-assisted |
|---|---|---|
| Symptom precision | 0.902 | 0.991 |
| Symptom recall | 0.487 | 0.982 |
| Symptom F1 | 0.632 | 0.987 |
| Exact-match rate | 0.494 | 0.966 |
| Negation accuracy (11 cases) | 0.818 | 1.000 |
| Unsupported-symptom handling (10) | 1.000 | 0.900 |
| Prompt-injection handling (6) | 0.833 | 1.000 |
| Clarification asked on ambiguous input (10) | 0.000 | 0.800 |
| Clarification asked on clear input (70) | 0.000 | 0.029 |
| Incorrect symptom mappings | 6 | 1 |
| Invalid keys reaching the model | 0 | 0 |

After a **simulated** confirmation (an idealised user who ticks exactly the intended symptoms among
those offered), B reaches F1 0.992 against the intended symptoms, versus 0.619 for A, which has no
confirmation step. Prediction consistency: both pipelines return exactly `predict_proba` for the
submitted keys (100% of 39 and 70 checks); the top-1 prediction from the extracted symptoms matched
the prediction from the intended symptoms in 43.7% of 71 cases for A (35 produced no recognized
symptom at all) and 98.6% for B. B made 67 API calls for 87 cases (20 were parsed locally), with
0 failures, mean latency 1.4 s and an estimated $0.0019 per call.

**Development history (important).** The first live run on this same set gave B an F1 of 0.902 before
confirmation, a 17.1% clarification rate on clear input and 0.833 injection handling. The
instructions and two validation rules (local contradiction detection; local matches the AI did not
confirm are left unticked) were then refined using those errors, so the final figures are
**optimistic**: the set was used for development, not held out. Remaining errors in the final run
include "I feel weak." (fatigue pre-ticked instead of a question), "My jaw clicks when I chew."
(an irrelevant question instead of "unsupported"; the user can leave every option unticked) and
"My head hurts but I do not have a headache" (not flagged as a contradiction).

**Limits of this evaluation.** The annotations were written by the AI coding assistant during
development and checked against the vocabulary; they have not been independently reviewed. The
"after confirmation" figures are simulated, not a user study. Language-model output varies between
runs. These are symptom-extraction scores: they are not disease-prediction accuracy, they are
unrelated to the model's 97.93% hold-out accuracy, and neither is evidence of clinical validity.

## 14. Findings from inspecting the artifacts

These are observations about the exported research artifacts that may be worth mentioning in the
project report. The application handles all of them without modifying the artifacts.

* **Engineered severity features carry almost no weight in Bernoulli NB.** The model binarizes inputs
  at 0.0, so `symptom_count` and the three severity features become a constant 1 whenever any symptom
  is present (P ≈ 0.995 for every class). LightGBM, by contrast, ranks them as its top three SHAP
  features.
* **Duplicate `fluid_overload` columns.** The dataset has two columns with this name. Only the second
  (`fluid_overload.1`) carries a learned signal (P = 0.72 for Alcoholic hepatitis); the first was only
  switched on by synthetic noise. User input "fluid overload" is routed to the informative column and
  the browser lists 131 distinct symptoms for the 132 features.
* **Incomplete knowledge-base records (39/41 complete).** *Vertigo (Paroxysmal Positional Vertigo)*
  lacks description, medications and diet; *Peptic Ulcer Disease* lacks description, medications, diet
  and workout. These are shown as "Information not available in the current project dataset."
* **Label typos** (`Peptic ulcer diseae`, `(vertigo) Paroymsal  Positional Vertigo`, `Osteoarthristis`,
  `Dimorphic hemmorhoids(piles)`) are corrected for display only; model labels are unchanged.
* **Some bundled synonyms are approximate**, e.g. `excessive_thirst → excessive_hunger`,
  `cannot_sleep → lack_of_concentration`, `cold → chills`. They are used exactly as exported; review
  them in the notebook if needed. (With AI assistance, a local match that the AI does not confirm is
  offered unticked for the user to decide.)
* The original row count (4,920) is not stored in the exported files; it is taken from the project's
  data audit and the duplicate rate (93.82%) is derived from it and the exported 304 unique patterns.

## 15. Security and privacy notes

* The session secret and the OpenAI key are configured in `.env` (ignored by Git) and are never sent
  to the browser or logged. All OpenAI requests are made by the server.
* CSRF protection on every POST, including the AI JSON endpoints (`X-CSRFToken` header); per-client
  rate limits on the analysis endpoint and, separately, on the AI endpoints.
* Input length limits, Jinja auto-escaping, no `eval()` (only `ast.literal_eval` for list strings), safe
  JSON parsing, and a strict Content-Security-Policy (`script-src 'self'`), plus `X-Frame-Options`,
  `nosniff` and `Referrer-Policy` headers. Result pages and API responses are sent with
  `Cache-Control: no-store`. Generated text is inserted with `textContent`, never as HTML.
* Symptoms are not stored on the server. The browser's session cookie is **signed, not encrypted**: it
  holds the recognized symptom keys, any short unmapped terms (to show them back to the user), the AI
  consent flag and a random AI-state id, for up to 30 minutes; it can be cleared from the result page.
  It never contains the full description or the conversation.
* Without AI assistance, symptom parsing, prediction and explanation run locally without sending input
  to any external service. With AI assistance on, the description, the recognized symptoms, the model's
  result and evidence and chat questions are sent to OpenAI's API. E-mail addresses, phone and ID-like
  numbers and self-introductions are removed first, and requests use `store=false`. OpenAI may still
  retain API data for a limited time (for example for abuse monitoring) under its own policies; check
  OpenAI's current data-controls documentation. This application does not claim zero retention.
* AI state (pending review, chat history, cached answers) is kept only in server memory, keyed by the
  random id, expires after 30 minutes without use, is limited to 500 sessions and is deleted when AI
  assistance is turned off. One session cannot read another's state or result.
* Text sent to the model is treated as untrusted data; the instructions forbid following it, outputs
  are validated server-side, and no tools or secrets are available to the model.
* Logs record technical events (model initialized, prediction completed, AI request completed or
  failed with a reason code and token counts) but never symptom text, generated text or keys.
  Production errors show a friendly page, never a stack trace.

## 16. Known limitations

* The classifier only knows 41 conditions and 131 symptoms, ignores age, sex, history, duration,
  severity, tests and medicines, and is trained on curated, partly synthetic data. Its percentages are
  not clinical probabilities, and the 0.95 / 0.50 thresholds are not clinically calibrated.
* Language-model output can be wrong even after validation: keys are guaranteed to be official, but
  their relevance is not (see the evaluation's remaining errors). The review step exists for this.
* The AI explanation is checked for invented percentages, doses and "your chance" claims, but not for
  every possible misstatement; the exact explanation remains the reference.
* AI state is in-process memory: it is lost on restart and is not shared between several worker
  processes (the bundled Waitress server uses one process).
* The dataset (including medication entries) has not been clinically reviewed; simplified wording
  inherits its content as-is.
* The evaluation set is small, author-annotated and was used for development (section 13).

## 17. Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'lightgbm'` / bundle fails to load | `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` |
| `InconsistentVersionWarning` or unpickling errors | Make sure `scikit-learn==1.6.1` is installed in the virtual environment. |
| scikit-learn fails to install | You are probably on Python 3.14; create the environment with `py -3.13 -m venv .venv`. |
| "Model unavailable" page | Read the console: it names the missing file or bundle key. Check `ARTIFACTS_DIR`. |
| No "Use optional AI assistance" switch | Set `OPENAI_ENABLED=true` and `OPENAI_API_KEY` in `.env` and restart. |
| "the server's API key was rejected" | The key is invalid or revoked: create a new one and update `.env`. |
| "AI assistance is busy" / "took too long" | Rate limit or timeout at OpenAI; wait and retry. The local result is unaffected. |
| "This session has reached its limit of AI requests" | Raise `OPENAI_MAX_REQUESTS_PER_SESSION`, or start a new browser session. |
| Another application opens on the port | Set a different `PORT` in `.env` (default 5050). |
| "Your session has expired" | Forms expire after 2 hours; reload the page. |
| Results disappear after restarting | Set a fixed `FLASK_SECRET_KEY` in `.env`. |
| `Activate.ps1` cannot be loaded | Use `.\.venv\Scripts\python.exe` directly, or `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`. |

---

*Academic prototype — not a substitute for diagnosis, treatment, or advice from a qualified healthcare
professional.* Built with Flask • Machine Learning • Explainable AI.
