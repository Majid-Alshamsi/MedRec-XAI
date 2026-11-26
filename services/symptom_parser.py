"""Official symptom vocabulary and the local (offline) symptom parser.

The vocabulary, column order and manual synonyms all come from the deployment bundle. The parser
only maps text onto that vocabulary; it never invents symptoms. Fuzzy "did you mean" matches are
offered as suggestions and are never accepted automatically.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

_TOKEN_RE = re.compile(r"[^\W_]+")
_FRAGMENT_SPLIT_RE = re.compile(r"[,;\n\r|•]+")
_APOSTROPHES = str.maketrans("", "", "'’`´")

# The source dataset has two columns called "fluid_overload"; pandas renamed the second one
# "fluid_overload.1" (vocabulary key "fluid_overload1"). In the deployed model only that second
# column carries a learned signal - the first one was only ever switched on by the synthetic
# false-positive noise used during training. User input "fluid overload" is therefore routed to
# the informative column, and the duplicate is hidden from the symptom browser.
DUPLICATE_SYMPTOM_REDIRECTS = {"fluid_overload": "fluid_overload1"}

# Display labels for dataset column names that are misspelled or awkward. Model keys are unchanged.
SYMPTOM_LABEL_OVERRIDES = {
    "fluid_overload1": "Fluid overload",
    "fluid_overload": "Fluid overload (duplicate dataset column)",
    "toxic_look_(typhos)": "Toxic look (typhos)",
    "cold_hands_and_feets": "Cold hands and feet",
    "swollen_extremeties": "Swollen extremities",
    "scurring": "Scurring (scarring)",
    "extra_marital_contacts": "Extra-marital contacts",
}

# Spelling corrections of dataset typos, so users can type the correctly spelled word.
SPELLING_ALIASES = {"scarring": "scurring"}

NEGATION_WORDS = frozenset({
    "no", "not", "without", "never", "denies", "deny", "denied", "dont", "didnt", "doesnt",
    "havent", "hasnt", "hadnt", "isnt", "arent", "wasnt", "werent", "nor", "neither",
})
NEGATION_SCOPE_BREAKERS = frozenset({"but", "however", "although", "though", "yet", "except"})
NEGATION_WINDOW = 4

STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "so", "if", "then", "than", "also", "too", "as", "at", "by",
    "for", "from", "in", "into", "of", "on", "onto", "to", "with", "within", "about", "over", "under",
    "since", "during", "after", "before", "until", "while", "because", "when", "whenever",
    "i", "im", "ive", "id", "me", "my", "mine", "myself", "we", "our", "us", "you", "your", "he", "she",
    "his", "her", "they", "their", "it", "its", "this", "that", "these", "those", "there", "here",
    "have", "has", "had", "having", "am", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "doing", "get", "gets", "got", "getting", "feel", "feels", "feeling", "felt",
    "experience", "experiencing", "experienced", "suffer", "suffering", "suffered", "notice", "noticed",
    "noticing", "start", "started", "starting", "began", "keep", "keeps", "kept", "seem", "seems",
    "really", "very", "quite", "extremely", "severe", "severely", "mild", "mildly", "slight", "slightly",
    "bit", "little", "lot", "lots", "much", "many", "some", "any", "constant", "constantly",
    "frequent", "frequently", "sometimes", "often", "always", "occasional", "occasionally", "sudden",
    "suddenly", "bad", "badly", "terrible", "awful", "high", "low", "today", "yesterday", "tonight",
    "morning", "evening", "night", "nights", "day", "days", "week", "weeks", "month", "months",
    "year", "years", "hour", "hours", "ago", "last", "past", "now", "recently", "lately", "still",
    "again", "twice", "once", "times", "time", "couple", "few", "several", "one", "two", "three",
    "four", "five", "plus", "along", "both", "which", "what", "who", "can", "cant", "could", "would",
    "should", "will", "just", "only", "even", "like", "symptom", "symptoms", "problem", "problems",
    "issue", "issues", "hi", "hello", "please", "thanks", "thank", "think", "guess", "maybe",
    "probably", "around", "almost", "nearly", "all", "every", "each", "kind", "sort", "type", "etc",
    "currently", "current", "sometime", "yes", "ok", "okay", "doctor", "degrees", "degree",
}) | NEGATION_WORDS | NEGATION_SCOPE_BREAKERS

_SENTENCE_MARKERS = frozenset({
    "i", "im", "ive", "my", "me", "have", "has", "had", "been", "feel", "feeling", "felt", "since",
    "yesterday", "today", "days", "weeks", "because", "when", "am", "is", "was", "were", "getting",
    "keep", "started", "but", "not", "no", "dont", "didnt", "also", "very", "really",
})


def canonical(text: str) -> str:
    """Lower-case, strip punctuation and join words with underscores ("High-Fever " -> "high_fever")."""
    return "_".join(tokenize(text))


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower().translate(_APOSTROPHES))


def _default_label(key: str) -> str:
    words = canonical(key).replace("_", " ")
    return words[:1].upper() + words[1:]


def _word_variants(word: str) -> list[str]:
    """Simple inflection variants ("vomited" -> "vomiting", "rashes" -> "rash")."""
    bases = [word]
    if len(word) > 4 and word.endswith("ies"):
        bases.append(word[:-3] + "y")
    if len(word) > 3 and word.endswith("es"):
        bases.append(word[:-2])
    if len(word) > 3 and word.endswith("s"):
        bases.append(word[:-1])
    if len(word) > 4 and word.endswith("ed"):
        bases.extend([word[:-2], word[:-1]])
    variants: list[str] = []
    for base in bases:
        for candidate in (base, base + "s", base + "ing"):
            if candidate != word and candidate not in variants:
                variants.append(candidate)
    return variants


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    return [x for x in items if not (x in seen or seen.add(x))]


@dataclass(frozen=True)
class SymptomInfo:
    key: str
    index: int
    column: str
    label: str
    severity: float
    selectable: bool


class SymptomVocabulary:
    """The model's official symptom vocabulary plus every accepted spelling of each symptom."""

    def __init__(
        self,
        vocabulary: dict[str, int],
        columns: Sequence[str],
        severity: Sequence[float],
        synonyms: dict[str, str] | None = None,
        redirects: dict[str, str] | None = None,
    ) -> None:
        redirects = DUPLICATE_SYMPTOM_REDIRECTS if redirects is None else redirects
        self.redirects = {src: dst for src, dst in redirects.items() if src in vocabulary and dst in vocabulary}
        self.synonyms = dict(synonyms or {})

        self.symptoms: dict[str, SymptomInfo] = {}
        for key, index in sorted(vocabulary.items(), key=lambda item: item[1]):
            self.symptoms[key] = SymptomInfo(
                key=key,
                index=index,
                column=str(columns[index]),
                label=SYMPTOM_LABEL_OVERRIDES.get(key, _default_label(key)),
                severity=float(severity[index]),
                selectable=key not in self.redirects,
            )
        self._by_index = {info.index: info for info in self.symptoms.values()}

        self._phrases: dict[str, str] = {}
        # Insertion order is the priority order: official names win over every alias.
        for info in self.symptoms.values():
            self._add_phrase(info.key, info.key)
        for info in self.symptoms.values():
            self._add_phrase(info.column, info.key)
        for info in self.symptoms.values():
            self._add_phrase(info.label, info.key)
        for alias, target in SPELLING_ALIASES.items():
            if target in self.symptoms:
                self._add_phrase(alias, target)
        for synonym, target in self.synonyms.items():
            if target in self.symptoms:
                self._add_phrase(synonym, target)
        self.max_phrase_tokens = max(len(p.split("_")) for p in self._phrases)
        self._phrase_list = list(self._phrases)

    def _add_phrase(self, phrase: str, key: str) -> None:
        normalized = canonical(phrase)
        if normalized and normalized not in self._phrases:
            self._phrases[normalized] = self.redirects.get(key, key)

    # -- lookups -------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.symptoms)

    def __contains__(self, key: object) -> bool:
        return key in self.symptoms

    @property
    def phrases(self) -> dict[str, str]:
        return self._phrases

    def lookup_phrase(self, normalized_phrase: str) -> str | None:
        return self._phrases.get(normalized_phrase)

    def info(self, key: str) -> SymptomInfo:
        return self.symptoms[key]

    def by_index(self, index: int) -> SymptomInfo:
        return self._by_index[index]

    def label(self, key: str) -> str:
        info = self.symptoms.get(key)
        return info.label if info else _default_label(key)

    def label_for_index(self, index: int) -> str:
        return self._by_index[index].label

    def resolve(self, term: str) -> str | None:
        """Map one symptom term (official key, dataset spelling, label or synonym) to its official key."""
        tokens = tokenize(term)
        if not tokens:
            return None
        key = self._phrases.get("_".join(tokens))
        if key:
            return key
        for variant in _word_variants(tokens[-1]):
            key = self._phrases.get("_".join(tokens[:-1] + [variant]))
            if key:
                return key
        return None

    def validate_keys(self, keys: Iterable[str]) -> tuple[list[str], list[str]]:
        """Split submitted symptom identifiers into (valid official keys, rejected values)."""
        valid: list[str] = []
        rejected: list[str] = []
        for raw in keys:
            raw = str(raw).strip()
            if not raw:
                continue
            key = self.redirects.get(raw, raw) if raw in self.symptoms else self.resolve(raw)
            (valid if key else rejected).append(key or raw[:60])
        return _dedupe(valid), _dedupe(rejected)

    def indices_for(self, keys: Iterable[str]) -> list[int]:
        return [self.symptoms[k].index for k in keys]

    def keys_for_indices(self, indices: Iterable[int]) -> list[str]:
        return [self._by_index[i].key for i in indices]

    def catalog(self) -> list[dict[str, str]]:
        """Selectable symptoms for the browser UI, sorted by label."""
        items = [{"key": i.key, "label": i.label} for i in self.symptoms.values() if i.selectable]
        return sorted(items, key=lambda item: item["label"].lower())

    def prompt_vocabulary(self) -> list[str]:
        """Official keys offered to the language model (duplicates excluded)."""
        return [i.key for i in self.symptoms.values() if i.selectable]

    @property
    def phrase_list(self) -> list[str]:
        return self._phrase_list


@dataclass
class ParseResult:
    recognized: list[str] = field(default_factory=list)
    unrecognized: list[str] = field(default_factory=list)
    negated: list[str] = field(default_factory=list)
    is_free_text: bool = False

    @property
    def has_symptoms(self) -> bool:
        return bool(self.recognized)


class SymptomParser:
    """Offline parser for comma/semicolon/newline lists and simple natural-language sentences."""

    def __init__(self, vocabulary: SymptomVocabulary) -> None:
        self.vocabulary = vocabulary
        phrase_tokens = {t for phrase in vocabulary.phrases for t in phrase.split("_")}
        # A word that is part of a symptom name (e.g. "and" in "cold hands and feet") is not
        # evidence that the input is a sentence.
        self._sentence_markers = _SENTENCE_MARKERS - phrase_tokens
        self._symptom_tokens = {
            info.key: frozenset(set(canonical(info.key).split("_")) - STOPWORDS)
            for info in vocabulary.symptoms.values()
            if info.selectable
        }

    def parse(self, text: str) -> ParseResult:
        result = ParseResult()
        if not text or not text.strip():
            return result
        for fragment in _FRAGMENT_SPLIT_RE.split(text):
            self._parse_fragment(fragment, result)
        result.recognized = _dedupe(result.recognized)
        result.negated = [k for k in _dedupe(result.negated) if k not in result.recognized]
        result.unrecognized = _dedupe(result.unrecognized)
        result.is_free_text = self._looks_like_free_text(text, result)
        return result

    def conflicts(self, text: str) -> list[str]:
        """Keys the text both asserts and negates ("I have chills. I do not have chills").

        ``parse`` resolves such conflicts in favour of "present"; this reports them so that an
        optional review step can ask the user instead.
        """
        raw = ParseResult()
        for fragment in _FRAGMENT_SPLIT_RE.split(text or ""):
            self._parse_fragment(fragment, raw)
        negated = set(raw.negated)
        return [key for key in _dedupe(raw.recognized) if key in negated]

    def _parse_fragment(self, fragment: str, result: ParseResult) -> None:
        tokens = tokenize(fragment)
        pending: list[str] = []
        previous_negated = False
        i = 0
        while i < len(tokens):
            match = self._match_at(tokens, i)
            if match is None:
                pending.append(tokens[i])
                i += 1
                continue
            key, length = match
            negated = self._is_negated(pending, previous_negated)
            (result.negated if negated else result.recognized).append(key)
            self._flush_unrecognized(pending, result)
            pending = []
            previous_negated = negated
            i += length
        self._flush_unrecognized(pending, result)

    def _match_at(self, tokens: list[str], start: int) -> tuple[str, int] | None:
        longest = min(self.vocabulary.max_phrase_tokens, len(tokens) - start)
        for length in range(longest, 0, -1):
            window = tokens[start:start + length]
            key = self.vocabulary.lookup_phrase("_".join(window))
            if key:
                return key, length
            if window[-1] in STOPWORDS:
                continue
            for variant in _word_variants(window[-1]):
                key = self.vocabulary.lookup_phrase("_".join(window[:-1] + [variant]))
                if key:
                    return key, length
        return None

    @staticmethod
    def _is_negated(pending: list[str], previous_negated: bool) -> bool:
        scope: list[str] = []
        for token in reversed(pending[-NEGATION_WINDOW:]):
            if token in NEGATION_SCOPE_BREAKERS:
                break
            scope.append(token)
        if any(token in NEGATION_WORDS for token in scope):
            return True
        # "no fever or chills": the negation carries across a bare "or"/"nor".
        return previous_negated and bool(pending) and all(t in {"or", "nor"} for t in pending)

    @staticmethod
    def _flush_unrecognized(pending: list[str], result: ParseResult) -> None:
        def ignorable(token: str) -> bool:
            # Numbers and unit letters ("fever of 102 F") carry no symptom information.
            return token in STOPWORDS or token.isdigit() or len(token) == 1

        start, end = 0, len(pending)
        while start < end and ignorable(pending[start]):
            start += 1
        while end > start and ignorable(pending[end - 1]):
            end -= 1
        if start < end:
            result.unrecognized.append(" ".join(pending[start:end])[:80])

    def _looks_like_free_text(self, text: str, result: ParseResult) -> bool:
        if result.unrecognized:
            return True
        if any(token in self._sentence_markers for token in tokenize(text)):
            return True
        return any(len(tokenize(fragment)) > 5 for fragment in _FRAGMENT_SPLIT_RE.split(text))

    def suggest(self, term: str, limit: int = 4) -> list[str]:
        """Possible official symptoms for an unrecognized term. Never applied automatically."""
        term_tokens = {t for t in tokenize(term) if t not in STOPWORDS}
        if not term_tokens:
            return []
        scores: dict[str, float] = {}

        def offer(key: str, score: float) -> None:
            key = self.vocabulary.redirects.get(key, key)
            if score > scores.get(key, 0.0):
                scores[key] = score

        for key, tokens in self._symptom_tokens.items():
            if not tokens:
                continue
            overlap = tokens & term_tokens
            if overlap == tokens:
                offer(key, 3.0 + len(tokens))
            elif overlap and len(overlap) / len(tokens) >= 0.5:
                offer(key, 1.0 + len(overlap) / len(tokens))

        normalized = canonical(term)
        for phrase in difflib.get_close_matches(normalized, self.vocabulary.phrase_list, n=limit, cutoff=0.8):
            ratio = difflib.SequenceMatcher(None, normalized, phrase).ratio()
            offer(self.vocabulary.phrases[phrase], 2.0 + ratio)

        ranked = sorted(scores.items(), key=lambda item: (-item[1], self.vocabulary.label(item[0])))
        return [key for key, _ in ranked[:limit]]
