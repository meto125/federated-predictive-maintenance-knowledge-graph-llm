"""Automatic faithfulness / correctness checks for explanations (brief step 6-7).

Reference knowledge for a sample = its model evidence + its retrieved KG facts.
Using the same reference for every condition makes the comparison fair: an
ungrounded LLM is not penalised for *lacking* facts, only for *asserting*
entities the evidence and KG do not support.

Checks per explanation
* ``valid_json``         the answer parsed into the requested structure;
* ``hallucination_rate`` share of entity mentions (components, sensors, error codes,
                         failure modes, actions, and common out-of-KG maintenance
                         terms) not supported by the reference;
* ``citation_validity``  share of cited IDs that were actually provided;
* ``prediction_faithful`` the model output (RUL value / failing component) is restated;
* ``action_precision``   share of recommended actions that match a KG action.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

from .llm import ExplanationRequest

# Plausible maintenance vocabulary that is NOT in either KG; any mention is unsupported.
OUT_OF_KG_TERMS = (
    "bearing",
    "gearbox",
    "lubrication",
    "lubricant",
    "oil",
    "filter",
    "belt",
    "seal",
    "coupling",
    "impeller",
    "motor",
    "pump",
    "valve",
    "misalignment",
    "alignment",
    "corrosion",
    "crack",
    "overheating",
    "coolant leak",
    "hydraulic",
    "fuel nozzle",
    "spark plug",
    "wiring",
    "insulation",
    "power supply",
    "firmware",
    "calibration",
    "foreign object",
    "turbine blade",
    "rotor",
    "stator",
    "inverter",
    "battery",
)


@dataclass
class Lexicon:
    patterns: dict[str, re.Pattern[str]]  # canonical name -> pattern

    @classmethod
    def build(cls, synonyms: dict[str, list[str]]) -> Lexicon:
        known = " | ".join(s.lower() for names in synonyms.values() for s in names)
        terms = dict(synonyms)
        for term in OUT_OF_KG_TERMS:
            if term not in known:  # never flag words that are part of a KG label
                terms[f"OOV:{term}"] = [term]
        patterns = {
            name: re.compile(
                r"(?<![\w-])("
                + "|".join(re.escape(s) for s in sorted(names, key=len, reverse=True))
                + r")s?(?![\w-])",
                re.IGNORECASE,
            )
            for name, names in terms.items()
        }
        return cls(patterns)

    def mentions(self, text: str) -> set[str]:
        return {name for name, pattern in self.patterns.items() if pattern.search(text)}


def _all_text(parsed: dict[str, Any]) -> str:
    parts: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(parsed)
    return "\n".join(parts)


_STOPWORDS = {"the", "a", "an", "of", "at", "on", "or", "and", "to", "for", "any", "all"}


def _stem(token: str) -> str:
    """Tiny suffix stripper so "inspection"/"inspect" and "blades"/"blade" match."""
    for suffix in ("ions", "ion", "ing", "ed"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    if token.endswith(("sses", "xes", "ches", "shes")):
        return token[:-2]  # washes -> wash
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]  # blades -> blade
    return token


_CITATION = re.compile(r"\[[ef]\d+\]")  # inline [E#]/[F#] markers, lower-cased


def _norm_tokens(text: str) -> set[str]:
    text = _CITATION.sub(" ", text.lower())
    return {_stem(t) for t in re.findall(r"[a-z0-9]+", text)} - _STOPWORDS


def _matches(action: str, reference: str) -> bool:
    a, r = _norm_tokens(action), _norm_tokens(reference)
    if not a or not r:
        return False
    return len(a & r) / len(a | r) >= 0.5 or r <= a


def _actions(parsed: dict[str, Any]) -> list[str]:
    raw = parsed.get("recommended_actions", [])
    if isinstance(raw, str):
        return [raw]
    out = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict):
            out.append(str(item.get("action", "")))
        elif isinstance(item, str):
            out.append(item)
    return [a for a in out if a.strip()]


def _prediction_faithful(request: ExplanationRequest, text: str) -> bool:
    if "rul" in request.prediction:
        target = float(request.prediction["rul"])
        numbers = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]
        return any(abs(n - target) <= 1.0 for n in numbers)
    # Classification: the failing component AND its probability (as % or fraction, ±2 pp).
    component = request.prediction.get("component", "")
    if not component or not re.search(rf"\b{re.escape(component)}\b", text, re.IGNORECASE):
        return False
    probability = 100 * float(request.prediction.get("probability", -1))
    percents = [float(n) for n in re.findall(r"(\d+(?:\.\d+)?)\s*%", text)]
    fractions = [100 * float(n) for n in re.findall(r"\b0\.\d+\b", text)]
    return any(abs(v - probability) <= 2.0 for v in percents + fractions)


def evaluate_explanation(
    request: ExplanationRequest, parsed: dict[str, Any] | None, lexicon: Lexicon
) -> dict[str, Any]:
    if parsed is None:
        return {
            "valid_json": False,
            "hallucination_rate": np.nan,
            "has_hallucination": np.nan,
            "citation_validity": np.nan,
            "prediction_faithful": False,
            "action_precision": np.nan,
            "n_actions": 0,
            "unsupported": [],
        }
    reference_text = (
        "\n".join(t for _, t in request.evidence + request.facts)
        + "\n"
        + "\n".join(request.actions)
    )
    allowed = lexicon.mentions(reference_text)
    text = _all_text(parsed)
    mentioned = lexicon.mentions(text)
    unsupported = sorted(mentioned - allowed)
    provided = {i for i, _ in request.evidence + request.facts}
    cited = re.findall(r"\b([EF]\d+)\b", text)
    actions = _actions(parsed)
    matched = [a for a in actions if any(_matches(a, ref) for ref in request.actions)]
    summary = str(parsed.get("summary", "")) + " " + str(parsed.get("likely_cause", ""))
    return {
        "valid_json": True,
        "n_mentions": len(mentioned),
        "hallucination_rate": len(unsupported) / len(mentioned) if mentioned else 0.0,
        "has_hallucination": bool(unsupported),
        "unsupported": unsupported,
        "citation_validity": (sum(c in provided for c in cited) / len(cited)) if cited else np.nan,
        "n_citations": len(cited),
        "prediction_faithful": _prediction_faithful(request, summary),
        "n_actions": len(actions),
        "action_precision": len(matched) / len(actions) if actions else np.nan,
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, float]:
    keys = (
        "valid_json",
        "hallucination_rate",
        "has_hallucination",
        "citation_validity",
        "prediction_faithful",
        "action_precision",
        "n_actions",
    )
    return {k: float(np.nanmean([float(r[k]) for r in rows])) for k in keys} | {"n": len(rows)}


def _mcnemar(a: list[bool], b: list[bool]) -> tuple[float, list[int]]:
    """Exact McNemar test: binomial test on the discordant pairs."""
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    p = float(binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0
    return p, [int(only_a), int(only_b)]


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    return float(wilcoxon(a, b).pvalue) if len(a) and np.any(a != b) else 1.0


def paired_tests(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    """Condition A vs B on the same samples. Hallucination: Wilcoxon on the
    unsupported-entity rate and exact McNemar on "any unsupported entity".
    Actions: Wilcoxon on KG-action precision and McNemar on "≥1 KG-correct action"."""
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x["valid_json"] and y["valid_json"]]
    xs, ys = [x for x, _ in pairs], [y for _, y in pairs]

    def column(rows: list[dict[str, Any]], key: str) -> np.ndarray:
        return np.array([float(r[key]) for r in rows], dtype=np.float64)

    def any_correct(rows: list[dict[str, Any]]) -> list[bool]:
        return [bool(np.nan_to_num(r["action_precision"]) > 0) for r in rows]

    mcnemar_p, discordant = _mcnemar(
        [bool(x["has_hallucination"]) for x in xs], [bool(y["has_hallucination"]) for y in ys]
    )
    action_p, action_discordant = _mcnemar(any_correct(xs), any_correct(ys))
    return {
        "n_pairs": len(pairs),
        "wilcoxon_p": _wilcoxon(column(xs, "hallucination_rate"), column(ys, "hallucination_rate")),
        "mcnemar_p": mcnemar_p,
        "discordant": discordant,
        "action_wilcoxon_p": _wilcoxon(
            column(xs, "action_precision"), column(ys, "action_precision")
        ),
        "action_mcnemar_p": action_p,
        "action_discordant": action_discordant,
    }
