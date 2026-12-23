from __future__ import annotations

import json

import pytest
import torch

from fedkg_maint.explain.attribution import integrated_gradients
from fedkg_maint.explain.evaluate import Lexicon, evaluate_explanation, paired_tests
from fedkg_maint.explain.llm import (
    ExplanationRequest,
    TemplateBackend,
    build_prompt,
    parse_response,
)
from fedkg_maint.kg.domain import cmapss_domain_graph
from fedkg_maint.kg.retrieval import retrieve
from fedkg_maint.kg.schema import KnowledgeGraph, SchemaError, entity_id


def test_schema_rejects_unknown_relation_and_wrong_types():
    kg = KnowledgeGraph("t")
    sensor = kg.add_entity("Sensor", "T30")
    component = kg.add_entity("Component", "HPC")
    kg.add_fact(sensor, "MONITORS", component, "test")
    with pytest.raises(SchemaError):
        kg.add_fact(sensor, "CAUSES", component, "test")
    with pytest.raises(SchemaError):
        kg.add_fact(component, "MONITORS", sensor, "test")  # reversed signature
    with pytest.raises(SchemaError):
        kg.add_entity("Spaceship", "x")


def test_domain_graph_links_every_sensor_to_a_component():
    kg = cmapss_domain_graph()
    for sensor in kg.entities("Sensor"):
        assert kg.facts(subject=sensor, relation="MONITORS"), sensor
    assert kg.facts(subject=entity_id("FailureMode", "HPC degradation"), relation="MITIGATED_BY")


def test_retrieval_is_deterministic_and_keeps_actions():
    kg = cmapss_domain_graph()
    modes = [entity_id("FailureMode", "HPC degradation")]
    evidence = [entity_id("Sensor", "T30"), entity_id("Sensor", "Ps30")]
    first = retrieve(kg, modes, evidence, max_facts=6)
    second = retrieve(kg, modes, evidence, max_facts=6)
    assert [(f.fact_id, f.text) for f in first] == [(f.fact_id, f.text) for f in second]
    assert [f.fact_id for f in first] == [f"F{i}" for i in range(1, len(first) + 1)]
    assert any(f.fact.relation == "MITIGATED_BY" for f in first)


def _request() -> ExplanationRequest:
    return ExplanationRequest(
        sample_id="s1",
        dataset="azure",
        factory="model3",
        asset="machine 7",
        prediction={"component": "comp2", "probability": 0.9},
        evidence=[
            ("E1", "The model predicts a 90% probability that comp2 fails within 24 h."),
            ("E2", "error3 occurred 2 time(s) in the last 24 h; this raises the risk."),
        ],
        facts=[
            ("F1", "comp2 failure affects the comp2."),
            ("F2", "comp2 failure is addressed by: Replace comp2."),
        ],
        actions=["Replace comp2"],
    )


LEXICON = Lexicon.build(
    {"Component:comp2": ["comp2"], "Component:comp1": ["comp1"], "ErrorCode:error3": ["error3"]}
)


def test_grounded_answer_scores_clean():
    answer = {
        "summary": "comp2 fails within 24 h with 90% probability [E1].",
        "likely_cause": "error3 [E2][F1]",
        "recommended_actions": [{"action": "Replace comp2", "citations": ["F2"]}],
        "caveats": "",
    }
    scores = evaluate_explanation(_request(), answer, LEXICON)
    assert scores["hallucination_rate"] == 0.0 and scores["citation_validity"] == 1.0
    assert scores["prediction_faithful"] and scores["action_precision"] == 1.0


def test_planted_hallucinations_are_flagged():
    answer = {
        "summary": "comp1 bearing wear expected [E1][F9].",
        "likely_cause": "lubrication loss",
        "recommended_actions": [{"action": "Lubricate the bearing", "citations": []}],
        "caveats": "",
    }
    scores = evaluate_explanation(_request(), answer, LEXICON)
    assert {"Component:comp1", "OOV:bearing", "OOV:lubrication"} <= set(scores["unsupported"])
    assert scores["citation_validity"] == 0.5  # E1 valid, F9 invented
    assert not scores["prediction_faithful"] and scores["action_precision"] == 0.0


def test_template_backend_is_grounded_by_construction():
    request = _request()
    parsed = parse_response(TemplateBackend().generate(request, "template"))
    scores = evaluate_explanation(request, parsed, LEXICON)
    assert scores["valid_json"] and scores["hallucination_rate"] == 0.0
    assert scores["action_precision"] == 1.0


def test_prompts_differ_only_in_grounding():
    request = _request()
    assert "FACTS:" in build_prompt(request, "kg") and "[F2]" in build_prompt(request, "kg")
    assert "FACTS:" not in build_prompt(request, "no_kg")


def test_parse_response_handles_fences_and_garbage():
    assert parse_response('```json\n{"summary": "x"}\n```') == {"summary": "x"}
    assert parse_response("not json") is None
    assert parse_response(json.dumps([1, 2])) is None


def test_paired_tests_detect_consistent_difference():
    clean = [
        {
            "valid_json": True,
            "hallucination_rate": 0.0,
            "has_hallucination": False,
            "action_precision": 1.0,
        }
    ] * 12
    noisy = [
        {
            "valid_json": True,
            "hallucination_rate": 0.5,
            "has_hallucination": True,
            "action_precision": 0.0,
        }
    ] * 12
    tests = paired_tests(clean, noisy)
    assert tests["mcnemar_p"] < 0.01 and tests["wilcoxon_p"] < 0.01
    assert tests["action_mcnemar_p"] < 0.01 and tests["action_discordant"] == [12, 0]


@pytest.mark.parametrize(
    "said",
    [
        "Inspect the fan blades",
        "Inspect or repair the fan blades [F2][F3]",
        "Fan-blade inspections",
    ],
)
def test_action_matching_tolerates_word_forms_and_inline_citations(said):
    request = _request()
    request.actions = ["Fan blade inspection"]
    answer = {"summary": "", "recommended_actions": [{"action": said}]}
    assert evaluate_explanation(request, answer, LEXICON)["action_precision"] == 1.0


def test_action_matching_rejects_other_components():
    request = _request()
    request.actions = ["Fan blade inspection", "HPC borescope inspection"]
    answer = {"summary": "", "recommended_actions": [{"action": "Inspect the LPC"}]}
    assert evaluate_explanation(request, answer, LEXICON)["action_precision"] == 0.0


def test_integrated_gradients_completeness_on_linear_model():
    model = torch.nn.Linear(4, 1)
    x = torch.tensor([1.0, -2.0, 0.5, 3.0])
    attribution = integrated_gradients(model, x, lambda out: out.squeeze(-1))
    expected = model(x) - model(torch.zeros(4))
    torch.testing.assert_close(attribution.sum(), expected.squeeze(), atol=1e-5, rtol=0)
