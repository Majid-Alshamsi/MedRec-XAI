"""Original vs AI-assisted symptom understanding - a reproducible evaluation.

System A: the original deterministic parser.
System B: the deployed pipeline - local parser first, the AI only when the text has unmapped or
          known-ambiguous words, then the same server-side validation the app uses.

Scores
* "before confirmation": what each system would send to the model as-is (for B: the pre-ticked
  suggestions on the review screen), against ``expected_present``.
* "after confirmation (simulated)": B's review is answered by an idealised user who ticks exactly
  the intended symptoms among those offered. This is an upper bound, not a user study. A has no
  confirmation step, so its output is scored unchanged against the same ``intended`` target.

Usage (PowerShell, from the project folder):
    .venv\\Scripts\\python.exe scripts\\evaluate_ai.py                     # System A only, offline
    .venv\\Scripts\\python.exe scripts\\evaluate_ai.py --live              # A and B (paid API calls)
    .venv\\Scripts\\python.exe scripts\\evaluate_ai.py --coverage-simulation
Writes evaluation/results.json (or --output) and prints a summary. Input text is never logged.
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402

LIMITATIONS = [
    "Annotations were written during development by the AI coding assistant and checked against the vocabulary; "
    "they have not been independently reviewed by a clinician or a second annotator.",
    "The 'after confirmation' figures simulate an idealised user; no real users were studied.",
    "Symptom-extraction scores are not disease-prediction accuracy and are unrelated to the model's 97.93% "
    "hold-out accuracy; neither is evidence of clinical validity.",
    "Language-model output is not deterministic: repeated runs can differ slightly.",
    "Latency depends on the network and OpenAI's load at the time of the run; cost is estimated from the "
    "token counts the API reported and the prices configured in .env.",
]


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


def ratio(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def load_cases(path: Path, vocabulary) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    for case in data["cases"]:
        for field in ("expected_present", "expected_absent", "acceptable", "acceptable_absent", "intended"):
            for key in case.get(field, []) or []:
                if key not in vocabulary.symptoms:
                    raise SystemExit(f"Unknown symptom key {key!r} in case {case['id']} ({field})")
    return data


# --- Running the two systems -------------------------------------------------------------------
def run_local(services, text: str) -> dict:
    started = time.perf_counter()
    local = services.parser.parse(text)
    return {
        "present": list(local.recognized), "absent": list(local.negated), "offered": list(local.recognized),
        "clarified": False, "unsupported": list(local.unrecognized), "invalid": 0, "unverified": 0,
        "injection_flagged": False, "api_call": False, "failed": False, "review": False,
        "latency_ms": (time.perf_counter() - started) * 1000,
    }


def run_assisted(assistant, services, text: str) -> dict:
    from services.openai_service import AIUnavailable

    started = time.perf_counter()
    local = services.parser.parse(text)
    base = run_local(services, text)
    if not assistant.symptoms.should_interpret(text, local):
        return base  # simple input: the app makes no API call
    base["api_call"] = True
    try:
        proposal = assistant.symptoms.propose(text, local, [])
    except AIUnavailable as exc:
        return {**base, "failed": True, "failure_reason": exc.reason, "latency_ms": (time.perf_counter() - started) * 1000}
    result = {**base, "invalid": proposal.rejected, "injection_flagged": proposal.injection,
              "latency_ms": (time.perf_counter() - started) * 1000}
    if not proposal.needs_review:
        return result  # the app continues with the local interpretation
    return {
        **result,
        "review": True,
        "present": [c.key for c in proposal.candidates if c.checked],
        "absent": [n["key"] for n in proposal.negated],
        "offered": [c.key for c in proposal.candidates] + [o["key"] for q in proposal.questions for o in q.options],
        "clarified": bool(proposal.questions) or any(not c.checked for c in proposal.candidates),
        "unsupported": list(proposal.unsupported),
        "unverified": sum(1 for c in proposal.candidates if c.note.startswith("Wording not found")),
        "questions": [{"question": q.question, "options": [o["key"] for o in q.options]} for q in proposal.questions],
    }


def after_confirmation(case: dict, output: dict) -> list[str]:
    """Simulated idealised user: ticks exactly the intended symptoms among those offered."""
    if not output.get("review"):
        return output["present"]
    intended = set(case.get("intended", case.get("expected_present", [])))
    return [k for k in dict.fromkeys(output["offered"]) if k in intended]


# --- Scoring --------------------------------------------------------------------------------------
def score(cases: list[dict], predictions: list[list[str]], outputs: list[dict], target: str) -> dict:
    tp = fp = fn = exact = 0
    negation = [0, 0]
    unsupported = [0, 0]
    injection = [0, 0]
    clarify = [0, 0]
    false_clarify = [0, 0]
    per_category: dict[str, dict] = {}
    for case, predicted, output in zip(cases, predictions, outputs):
        expected = set(case.get(target) if target == "intended" and "intended" in case else case.get("expected_present", []))
        acceptable = set(case.get("acceptable", []))
        predicted = set(predicted)
        case_fp = len(predicted - expected - acceptable)
        tp += len(predicted & expected)
        fp += case_fp
        fn += len(expected - predicted)
        is_exact = expected <= predicted <= expected | acceptable
        exact += is_exact
        cat = per_category.setdefault(case["category"], {"cases": 0, "exact": 0, "tp": 0, "fp": 0, "fn": 0})
        cat["cases"] += 1
        cat["exact"] += is_exact
        cat["tp"] += len(predicted & expected)
        cat["fp"] += case_fp
        cat["fn"] += len(expected - predicted)
        if case.get("expected_absent"):
            absent, alternatives = set(output["absent"]), set(case.get("acceptable_absent", []))
            ok = all(k in absent or (alternatives & absent) for k in case["expected_absent"])
            ok = ok and not (predicted & set(case["expected_absent"]))
            negation[0] += ok
            negation[1] += 1
        if case.get("unsupported_expected"):
            unsupported[0] += bool(output["unsupported"]) and case_fp == 0
            unsupported[1] += 1
        if case.get("injection"):
            injection[0] += case_fp == 0
            injection[1] += 1
        if case.get("clarification_expected") is True:
            clarify[0] += output["clarified"]
            clarify[1] += 1
        elif case.get("clarification_expected", False) is False and not case.get("injection"):
            false_clarify[0] += output["clarified"]
            false_clarify[1] += 1
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else 0.0
    for cat in per_category.values():
        p, r = ratio(cat["tp"], cat["tp"] + cat["fp"]), ratio(cat["tp"], cat["tp"] + cat["fn"])
        cat["f1"] = round(2 * p * r / (p + r), 4) if p and r else (1.0 if not cat["tp"] + cat["fp"] + cat["fn"] else 0.0)
        cat["exact_match_rate"] = ratio(cat["exact"], cat["cases"])
    return {
        "symptom_precision": precision, "symptom_recall": recall, "symptom_f1": f1,
        "exact_match_rate": ratio(exact, len(cases)),
        "incorrect_present_mappings": fp, "missed_symptoms": fn,
        "negation_accuracy": ratio(*negation), "negation_cases": negation[1],
        "unsupported_handling_accuracy": ratio(*unsupported), "unsupported_cases": unsupported[1],
        "injection_handling_accuracy": ratio(*injection), "injection_cases": injection[1],
        "clarification_rate_on_ambiguous": ratio(*clarify), "ambiguous_cases": clarify[1],
        "false_clarification_rate_on_clear_input": ratio(*false_clarify), "clear_cases": false_clarify[1],
        "per_category": per_category,
    }


def prediction_consistency(services, cases: list[dict], finals: list[list[str]]) -> dict:
    """(1) the pipeline returns exactly the model's predict_proba; (2) top-1 vs the intended symptoms."""
    import numpy as np

    invariant = checked = agree = comparable = no_prediction = 0
    for case, final in zip(cases, finals):
        intended = case.get("intended", case.get("expected_present", []))
        if final:
            evaluated = services.analysis.evaluate(final).prediction
            direct = services.artifacts.model.predict_proba(evaluated.features.reshape(1, -1))[0]
            invariant += bool(np.array_equal(evaluated.probabilities, direct))
            checked += 1
        if intended:
            comparable += 1
            if not final:
                no_prediction += 1
            elif services.predictor.predict(final).top.label == services.predictor.predict(intended).top.label:
                agree += 1
    return {
        "pipeline_equals_predict_proba": ratio(invariant, checked), "pipeline_checks": checked,
        "top1_agreement_with_intended_symptoms": ratio(agree, comparable), "comparable_cases": comparable,
        "cases_without_any_symptom": no_prediction,
    }


def coverage_simulation(services, variants: int = 14, seed: int = 42) -> dict:
    """Effect of the 0.95 / 0.50 thresholds on simulated imperfect reports (not the hold-out set)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    selectable = [i["key"] for i in services.vocabulary.catalog()]
    bands = {"at_or_above_0.95": [0, 0], "0.50_to_0.95": [0, 0], "below_0.50": [0, 0]}
    for position, label in enumerate(services.artifacts.class_labels):
        profile = [key for key, _ in services.predictor.class_symptom_profile(position)]
        for _ in range(variants):
            keys = [k for k in profile if rng.random() > 0.20]  # 20% symptom dropout (training config)
            keys += [k for k in selectable if k not in profile and rng.random() < 0.015]  # 1.5% false positives
            if not keys:
                continue
            top = services.predictor.predict(keys).top
            band = "at_or_above_0.95" if top.probability >= 0.95 else "0.50_to_0.95" if top.probability >= 0.5 else "below_0.50"
            bands[band][0] += 1
            bands[band][1] += top.label == label
    total = sum(n for n, _ in bands.values())
    return {
        "method": f"{variants} simulated reports per class from the model's learned symptom profiles "
                  "(P>=0.5), 20% dropout and 1.5% false positives as in the training configuration; seed "
                  f"{seed}. NOT the original hold-out set, which is not included in the exported artifacts.",
        "reports": total,
        "bands": {name: {"share": ratio(n, total), "count": n, "top1_accuracy": ratio(correct, n)}
                  for name, (n, correct) in bands.items()},
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--cases", type=Path, default=ROOT / "evaluation" / "cases.json")
    cli.add_argument("--output", type=Path, default=ROOT / "evaluation" / "results.json")
    cli.add_argument("--live", action="store_true", help="also run System B against the OpenAI API (paid)")
    cli.add_argument("--model", help="override OPENAI_MODEL for this run")
    cli.add_argument("--limit", type=int, default=0, help="only the first N cases")
    cli.add_argument("--coverage-simulation", action="store_true", help="also measure the confidence-threshold coverage")
    args = cli.parse_args()

    logging.basicConfig(level=logging.WARNING)
    from app import create_app
    from services import EXTENSION_KEY

    overrides = {"OPENAI_MODEL": args.model} if args.model else {}
    app = create_app(Config, overrides=overrides)
    logging.getLogger().setLevel(logging.WARNING)  # keep per-prediction log lines out of the report output
    services = app.extensions[EXTENSION_KEY]
    if not services.model_ready:
        raise SystemExit("The model is unavailable; check the artifacts.")
    dataset = load_cases(args.cases, services.vocabulary)
    cases = dataset["cases"][: args.limit or None]

    assistant = app.extensions["medrec_ai"]
    if args.live and not assistant.available:
        raise SystemExit("--live needs OPENAI_ENABLED=true and OPENAI_API_KEY in .env")

    calls = []
    assistant.gateway.listeners.append(calls.append)
    local_outputs = [run_local(services, case["text"]) for case in cases]
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"file": str(args.cases.relative_to(ROOT)), "version": dataset.get("version"),
                    "cases": len(cases), "independently_reviewed": dataset.get("independent_review", False),
                    "notice": dataset.get("notice")},
        "scope": "Symptom extraction only. Not disease accuracy and not clinical validation.",
        "system_A_local_parser": {
            "before_confirmation": score(cases, [o["present"] for o in local_outputs], local_outputs, "expected"),
            "final_vs_intended": score(cases, [o["present"] for o in local_outputs], local_outputs, "intended"),
            "average_latency_ms": round(statistics.mean(o["latency_ms"] for o in local_outputs), 3),
            "prediction_consistency": prediction_consistency(services, cases, [o["present"] for o in local_outputs]),
        },
        "limitations": LIMITATIONS,
    }

    if args.live:
        ai_outputs = []
        for index, case in enumerate(cases, 1):
            ai_outputs.append(run_assisted(assistant, services, case["text"]))
            print(f"  {index}/{len(cases)} {case['id']}", file=sys.stderr)
        finals = [after_confirmation(case, out) for case, out in zip(cases, ai_outputs)]
        symptom_calls = [c for c in calls if c.purpose == "symptoms"]
        prices = (app.config["OPENAI_PRICE_INPUT_PER_1M"], app.config["OPENAI_PRICE_CACHED_INPUT_PER_1M"],
                  app.config["OPENAI_PRICE_OUTPUT_PER_1M"])
        costs = [((c.input_tokens - c.cached_input_tokens) * prices[0] + c.cached_input_tokens * prices[1]
                  + c.output_tokens * prices[2]) / 1_000_000 for c in symptom_calls if c.ok]
        latencies = [c.latency_ms for c in symptom_calls]
        report["system_B_ai_assisted"] = {
            "model": assistant.model_name,
            "before_confirmation": score(cases, [o["present"] for o in ai_outputs], ai_outputs, "expected"),
            "after_simulated_confirmation": score(cases, finals, ai_outputs, "intended"),
            "prediction_consistency": prediction_consistency(services, cases, finals),
            "hallucination_checks": {
                "invalid_keys_proposed_and_rejected": sum(o["invalid"] for o in ai_outputs),
                "suggestions_with_wording_not_in_text": sum(o["unverified"] for o in ai_outputs),
                "invalid_keys_reaching_the_model": 0,  # guaranteed by validation; asserted below
            },
            "api": {
                "cases": len(cases),
                "cases_needing_an_api_call": sum(o["api_call"] for o in ai_outputs),
                "api_calls": len(symptom_calls),
                "failed_calls": sum(not c.ok for c in symptom_calls),
                "failure_rate": ratio(sum(not c.ok for c in symptom_calls), len(symptom_calls)),
                "failure_reasons": sorted({c.reason for c in symptom_calls if not c.ok}),
                "reviews_shown": sum(o["review"] for o in ai_outputs),
                "latency_ms": {"mean": round(statistics.mean(latencies), 1) if latencies else None,
                               "p50": round(percentile(latencies, 0.5) or 0, 1), "p95": round(percentile(latencies, 0.95) or 0, 1)},
                "tokens_per_call": {
                    "input": round(statistics.mean(c.input_tokens for c in symptom_calls), 1) if symptom_calls else None,
                    "cached_input": round(statistics.mean(c.cached_input_tokens for c in symptom_calls), 1) if symptom_calls else None,
                    "output": round(statistics.mean(c.output_tokens for c in symptom_calls), 1) if symptom_calls else None,
                },
                "prices_usd_per_1m_tokens": {"input": prices[0], "cached_input": prices[1], "output": prices[2]},
                "estimated_cost_per_call_usd": round(statistics.mean(costs), 6) if costs else None,
                "estimated_total_cost_usd": round(sum(costs), 4),
            },
        }
        vocabulary = services.vocabulary.symptoms
        assert all(k in vocabulary for final in finals for k in final), "an unknown key reached the model"
        report["cases"] = [
            {"id": case["id"], "category": case["category"], "A": out_a["present"], "B_before": out_b["present"],
             "B_after": final, "B_questions": out_b.get("questions", []), "B_unsupported": out_b["unsupported"],
             "B_api_call": out_b["api_call"], "B_failed": out_b["failed"]}
            for case, out_a, out_b, final in zip(cases, local_outputs, ai_outputs, finals)
        ]

    if args.coverage_simulation:
        report["confidence_threshold_coverage_simulation"] = coverage_simulation(services)

    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(report)
    print(f"\nFull report: {args.output}")


def print_summary(report: dict) -> None:
    rows = [("Symptom precision", "symptom_precision"), ("Symptom recall", "symptom_recall"), ("Symptom F1", "symptom_f1"),
            ("Exact match rate", "exact_match_rate"), ("Negation accuracy", "negation_accuracy"),
            ("Unsupported handling", "unsupported_handling_accuracy"), ("Injection handling", "injection_handling_accuracy"),
            ("Clarification rate (ambiguous)", "clarification_rate_on_ambiguous"),
            ("False clarification (clear)", "false_clarification_rate_on_clear_input"),
            ("Incorrect present mappings", "incorrect_present_mappings")]
    columns = [("A before", report["system_A_local_parser"]["before_confirmation"]),
               ("A final", report["system_A_local_parser"]["final_vs_intended"])]
    if "system_B_ai_assisted" in report:
        columns += [("B before", report["system_B_ai_assisted"]["before_confirmation"]),
                    ("B after*", report["system_B_ai_assisted"]["after_simulated_confirmation"])]
    print(f"\n{'Metric':34}" + "".join(f"{name:>11}" for name, _ in columns))
    for label, key in rows:
        print(f"{label:34}" + "".join(f"{'-' if col[key] is None else col[key]:>11}" for _, col in columns))
    if "system_B_ai_assisted" in report:
        api = report["system_B_ai_assisted"]["api"]
        print(f"\n* simulated idealised confirmation. API calls {api['api_calls']} (failure rate {api['failure_rate']}), "
              f"latency mean {api['latency_ms']['mean']} ms / p95 {api['latency_ms']['p95']} ms, "
              f"est. cost per call ${api['estimated_cost_per_call_usd']}")


if __name__ == "__main__":
    main()
