"""Model-faithful explanation of the deployed Bernoulli Naive Bayes prediction.

Bernoulli NB scores each class c with the joint log-likelihood

    jll(c) = log P(c) + sum_i [ x_i * log p_ci + (1 - x_i) * log(1 - p_ci) ]

where x is the input after the model's own binarization (threshold ``binarize``) and p_ci are the
learned feature probabilities (``feature_log_prob_``). The log posterior odds between the predicted
class a and the runner-up b therefore decompose *exactly* into one additive term per feature plus
the prior difference:

    log P(a|x) - log P(b|x) = [log P(a) - log P(b)] + sum_i (term_ai - term_bi)

Each (term_ai - term_bi) is that feature's contribution. Because Bernoulli NB explicitly models a
symptom being *absent*, unreported symptoms contribute too, and are shown alongside reported ones.

This explains the deployed model only. LightGBM SHAP values (research model) are never used here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from sklearn.naive_bayes import BernoulliNB

from .ml_service import ENGINEERED_FEATURE_LABELS, ClassScore, Prediction, PredictionService

METHOD_NAME = "Exact Bernoulli Naive Bayes log-odds decomposition (predicted class vs. runner-up)"
STRENGTH_LEVELS = ((3.0, "very strong"), (1.5, "strong"), (0.5, "moderate"), (0.1, "slight"))
MEANINGFUL_CONTRIBUTION = 0.1
UNREPORTED_LIMIT = 5
PROFILE_THRESHOLD = 0.5
CONSISTENCY_TOLERANCE = 1e-6


def strength_label(value: float) -> str:
    magnitude = abs(value)
    for threshold, label in STRENGTH_LEVELS:
        if magnitude >= threshold:
            return label
    return "minimal"


def format_odds(ratio: float) -> str:
    if not math.isfinite(ratio) or ratio >= 1000:
        return "more than 1,000"
    if ratio >= 100:
        return f"{ratio:,.0f}"
    if ratio >= 10:
        return f"{ratio:.0f}"
    return f"{ratio:.1f}"


def _join(names: list[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


@dataclass(frozen=True)
class FeatureContribution:
    index: int
    key: str
    label: str
    kind: str  # "symptom" or "engineered"
    present: bool  # state after the model's binarization
    raw_value: float  # value before binarization
    contribution: float  # log-odds contribution: predicted vs runner-up
    p_predicted: float  # P(feature = 1 | predicted class)
    p_runner_up: float  # P(feature = 1 | runner-up class)

    @property
    def strength(self) -> str:
        return strength_label(self.contribution)

    @property
    def supports_prediction(self) -> bool:
        return self.contribution > 0

    @property
    def is_meaningful(self) -> bool:
        return abs(self.contribution) >= MEANINGFUL_CONTRIBUTION


@dataclass(frozen=True)
class ProfileItem:
    key: str
    label: str
    probability: float
    reported: bool


@dataclass(frozen=True)
class Explanation:
    method: str
    model_name: str
    predicted: ClassScore
    runner_up: ClassScore
    reported: tuple[FeatureContribution, ...]
    unreported: tuple[FeatureContribution, ...]
    engineered: tuple[FeatureContribution, ...]
    prior_difference: float
    reported_total: float
    unreported_total: float
    engineered_total: float
    log_odds: float
    model_log_odds: float
    binarize: float | None
    alpha: float | None
    profile: tuple[ProfileItem, ...]
    summary: str

    @property
    def odds_ratio(self) -> float:
        return math.exp(min(self.log_odds, 700.0))

    @property
    def odds_text(self) -> str:
        return format_odds(self.odds_ratio)

    @property
    def is_consistent(self) -> bool:
        return abs(self.log_odds - self.model_log_odds) <= CONSISTENCY_TOLERANCE

    @property
    def max_abs_contribution(self) -> float:
        values = [abs(c.contribution) for c in (*self.reported, *self.unreported)]
        return max(values, default=0.0) or 1.0

    def bar_width(self, contribution: FeatureContribution) -> float:
        """Bar length as a percentage of the largest displayed contribution."""
        return round(min(100.0, abs(contribution.contribution) / self.max_abs_contribution * 100), 1)

    @property
    def profile_reported_count(self) -> int:
        return sum(1 for item in self.profile if item.reported)


class ExplanationService:
    """Builds faithful explanations for the deployed model (Bernoulli NB only)."""

    def __init__(self, predictor: PredictionService) -> None:
        self.predictor = predictor
        self.model = predictor.model
        self.vocabulary = predictor.vocabulary
        self.supported = isinstance(self.model, BernoulliNB)
        self.model_type = type(self.model).__name__
        if self.supported:
            log_p = np.asarray(self.model.feature_log_prob_, dtype=float)
            self._log_p = log_p
            # Same expression sklearn uses internally, so the decomposition matches it exactly.
            self._log_not_p = np.log(1.0 - np.exp(log_p))
            self._log_prior = np.asarray(self.model.class_log_prior_, dtype=float)
            self._binarize = self.model.binarize
            self._alpha = float(self.model.alpha) if self.model.alpha is not None else None

    def explain(self, prediction: Prediction) -> Explanation | None:
        if not self.supported:
            return None

        x = prediction.features
        x_model = (x > self._binarize).astype(float) if self._binarize is not None else x
        a, b = prediction.top.position, prediction.runner_up.position
        terms_a = x_model * self._log_p[a] + (1.0 - x_model) * self._log_not_p[a]
        terms_b = x_model * self._log_p[b] + (1.0 - x_model) * self._log_not_p[b]
        contributions = terms_a - terms_b
        prior_difference = float(self._log_prior[a] - self._log_prior[b])

        jll = self.model.predict_joint_log_proba(x.reshape(1, -1))[0]
        model_log_odds = float(jll[a] - jll[b])

        n_binary = self.predictor.artifacts.n_binary_features
        p_a, p_b = np.exp(self._log_p[a]), np.exp(self._log_p[b])

        def make(index: int) -> FeatureContribution:
            if index < n_binary:
                info = self.vocabulary.by_index(index)
                key, label, kind = info.key, info.label, "symptom"
            else:
                key = self.predictor.artifacts.model_feature_names[index]
                label, kind = ENGINEERED_FEATURE_LABELS.get(key, key.replace("_", " ").capitalize()), "engineered"
            return FeatureContribution(
                index=index,
                key=key,
                label=label,
                kind=kind,
                present=bool(x_model[index] > 0),
                raw_value=float(x[index]),
                contribution=float(contributions[index]),
                p_predicted=float(p_a[index]),
                p_runner_up=float(p_b[index]),
            )

        symptom_range = range(n_binary)
        reported = sorted(
            (make(i) for i in symptom_range if x_model[i] > 0),
            key=lambda c: c.contribution,
            reverse=True,
        )
        absent = [i for i in symptom_range if x_model[i] <= 0]
        unreported_total = float(contributions[absent].sum()) if absent else 0.0
        unreported = [
            c
            for c in sorted((make(i) for i in absent), key=lambda c: abs(c.contribution), reverse=True)
            if c.is_meaningful
        ][:UNREPORTED_LIMIT]
        engineered = [make(i) for i in range(n_binary, len(x))]

        profile_keys = {k for k in prediction.symptom_keys}
        profile = tuple(
            ProfileItem(key=key, label=self.vocabulary.label(key), probability=p, reported=key in profile_keys)
            for key, p in self.predictor.class_symptom_profile(a, PROFILE_THRESHOLD)
        )

        reported_total = float(sum(c.contribution for c in reported))
        engineered_total = float(sum(c.contribution for c in engineered))
        log_odds = prior_difference + float(contributions.sum())

        explanation = Explanation(
            method=METHOD_NAME,
            model_name=self.model_type,
            predicted=prediction.top,
            runner_up=prediction.runner_up,
            reported=tuple(reported),
            unreported=tuple(unreported),
            engineered=tuple(engineered),
            prior_difference=prior_difference,
            reported_total=reported_total,
            unreported_total=unreported_total,
            engineered_total=engineered_total,
            log_odds=log_odds,
            model_log_odds=model_log_odds,
            binarize=self._binarize,
            alpha=self._alpha,
            profile=profile,
            summary="",
        )
        return _with_summary(explanation)


def _with_summary(e: Explanation) -> Explanation:
    pred, alt = e.predicted.display_name, e.runner_up.display_name
    supporters = [c.label.lower() for c in e.reported if c.contribution >= MEANINGFUL_CONTRIBUTION][:3]
    absent_for = [c.label.lower() for c in e.unreported if c.contribution >= MEANINGFUL_CONTRIBUTION][:3]

    if supporters and e.reported_total >= e.unreported_total:
        text = (
            f"Compared with {alt}, the model favoured {pred} mainly because of the symptoms you reported "
            f"— especially {_join(supporters)}, which were much more common among {pred} cases in its "
            "training data."
        )
    elif absent_for:
        if supporters:
            lead = f"{_join(supporters).capitalize()} pointed towards {pred}, but the bigger factor was what was not reported: "
        else:
            leaning = f" (slightly more typical of {alt})" if e.reported_total < 0 else ""
            lead = f"The symptoms you reported are common to both {pred} and {alt}{leaning}. The deciding factor was what was not reported: "
        text = lead + f"{alt} usually also involves {_join(absent_for)}, which were not mentioned."
    else:
        text = f"The reported symptoms only weakly separate {pred} from {alt}."

    text += f" Overall, the model rates {pred} about {e.odds_text} times as likely as {alt}."
    if e.log_odds < 1.0:
        text += " Because the margin is small, the alternative predictions deserve attention."

    return replace(e, summary=text)
