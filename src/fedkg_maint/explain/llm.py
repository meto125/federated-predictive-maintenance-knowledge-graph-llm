"""Explanation generation: grounded prompts and interchangeable backends.

Three conditions are compared (brief step 6):

* ``kg``       LLM receives the model evidence AND retrieved KG facts, must cite them;
* ``no_kg``    LLM receives only the model evidence (ablation: no grounding);
* ``template`` no LLM: a deterministic sentence template over evidence + facts
               (ablation: no LLM).
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

CONDITIONS = ("kg", "no_kg", "template")

_SYSTEM = (
    "You are an assistant for maintenance engineers. You explain the output of a "
    "predictive-maintenance model and recommend what to do next. Reply with JSON only, "
    "in exactly this shape:\n"
    '{"summary": "<restate the prediction from E1 with its number, then the main drivers>", '
    '"likely_cause": "<one or two full sentences linking the evidence to a failure mode or component>", '
    '"recommended_actions": [{"action": "<one concrete action>", "citations": ["<ID>"]}], '
    '"caveats": "<one sentence on uncertainty>"}\n'
    "Write full sentences (not just IDs) and keep the whole answer under 150 words."
)

_GROUNDED_RULES = """Rules:
1. Use ONLY the EVIDENCE and FACTS below. Do not mention any component, sensor, error code,
   cause or action that does not appear in them.
2. After every claim cite its source IDs in square brackets, e.g. [E1][F3].
3. Recommend only maintenance actions that appear in FACTS (MITIGATED_BY facts). Copy their wording.
4. Restate the model prediction exactly as given in E1."""

_UNGROUNDED_RULES = """Rules:
1. Base the explanation on the EVIDENCE below and your general engineering knowledge.
2. After every claim that uses the evidence, cite it in square brackets, e.g. [E1].
3. Recommend concrete maintenance actions.
4. Restate the model prediction exactly as given in E1."""


@dataclass
class ExplanationRequest:
    sample_id: str
    dataset: str
    factory: str
    asset: str
    prediction: dict[str, Any]  # numbers the explanation must restate
    evidence: list[tuple[str, str]]  # (E-id, text)
    facts: list[tuple[str, str]]  # (F-id, text)
    actions: list[str] = field(default_factory=list)  # KG-grounded actions (reference)


def build_prompt(request: ExplanationRequest, condition: str) -> str:
    evidence = "\n".join(f"[{eid}] {text}" for eid, text in request.evidence)
    header = f"Asset: {request.asset} at factory {request.factory}."
    if condition == "kg":
        facts = "\n".join(f"[{fid}] {text}" for fid, text in request.facts) or "(none)"
        return f"{header}\n\n{_GROUNDED_RULES}\n\nEVIDENCE:\n{evidence}\n\nFACTS:\n{facts}\n"
    if condition == "no_kg":
        return f"{header}\n\n{_UNGROUNDED_RULES}\n\nEVIDENCE:\n{evidence}\n"
    raise ValueError(f"No prompt for condition {condition!r}")


class Backend(Protocol):
    name: str

    def generate(self, request: ExplanationRequest, condition: str) -> str: ...


@dataclass
class OllamaBackend:
    """Local LLM through Ollama's HTTP API; deterministic (temperature 0, fixed seed)."""

    model: str = "qwen2.5:3b"
    url: str = "http://localhost:11434"
    seed: int = 0
    timeout: float = 180.0

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=3) as response:
                tags = json.load(response)
        except OSError:
            return False
        return any(m["name"].startswith(self.model) for m in tags.get("models", []))

    def generate(self, request: ExplanationRequest, condition: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": build_prompt(request, condition)},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0, "seed": self.seed, "num_predict": 400},
        }
        http_request = urllib.request.Request(
            f"{self.url}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(http_request, timeout=self.timeout) as response:
            return json.load(response)["message"]["content"]


@dataclass
class TemplateBackend:
    """No-LLM baseline: fills a fixed template; grounded by construction."""

    name: str = "template"

    def generate(self, request: ExplanationRequest, condition: str) -> str:
        e1 = request.evidence[0]
        drivers = "; ".join(text for _, text in request.evidence[1:4])
        driver_ids = "".join(f"[{eid}]" for eid, _ in request.evidence[1:4])
        # What fails (one fact per predicted mode) and the symptom that best matches
        # the evidence (retrieval puts evidence-matched symptoms first).
        affects = [(fid, t) for fid, t in request.facts if " affects the " in t][:2]
        symptoms = [(fid, t) for fid, t in request.facts if " shows as " in t][:1]
        cause = (
            " ".join(f"{t} [{fid}]" for fid, t in affects + symptoms)
            or "No KG fact links the evidence to a cause."
        )
        actions = [
            {"action": _action_from(text), "citations": [fid]}
            for fid, text in request.facts
            if " is addressed by: " in text
        ]
        return json.dumps(
            {
                "summary": f"{e1[1]} [{e1[0]}] Main drivers: {drivers} {driver_ids}",
                "likely_cause": cause,
                "recommended_actions": actions,
                "caveats": "Template explanation; correlations mined from historical data are not proof of cause.",
            }
        )


def _action_from(fact_text: str) -> str:
    return fact_text.split(" is addressed by: ", 1)[1].rstrip(".")


def parse_response(raw: str) -> dict[str, Any] | None:
    """Parse the JSON answer; tolerate code fences. ``None`` if not valid JSON."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
