"""Readable terminal summaries for ``fedkg train`` and ``fedkg explain`` (raw data: ``--json``)."""

from __future__ import annotations

import re
import textwrap
from typing import Any

WIDTH = 78
METHOD_NAMES = {
    "fedavg": "Federated learning (FedAvg)",
    "fedprox": "Federated learning (FedProx)",
    "centralized": "Centralised (all raw data pooled)",
    "local": "Local only (each factory trains alone)",
}
CONDITION_NAMES = {"kg": "LLM + graph", "no_kg": "LLM alone", "template": "Template"}


def _title(text: str) -> str:
    return f"\n{'=' * WIDTH}\n  {text}\n{'=' * WIDTH}"


def _section(text: str) -> str:
    return f"\n{text}\n{'-' * WIDTH}"


def _wrap(label: str, text: str) -> str:
    return textwrap.fill(text, WIDTH, initial_indent=f"  {label:<15}", subsequent_indent=" " * 17)


def train_summary(record: dict[str, Any], reference: dict[str, Any], held_out: str) -> str:
    """Error (or detection score) per factory, on the unseen factory, and the run's cost."""
    is_rul = "rmse" in record["test"]["overall"]
    metric = "rmse" if is_rul else "pr_auc"
    config = record["train_config"]

    def row(name: str, value: float) -> str:
        return f"  {name:<48}{value:>8.2f}{' cycles' if is_rul else ''}"

    lines = [_title(f"TRAINING RESULT: {METHOD_NAMES[record['method']]}")]
    if record["method"] in ("fedavg", "fedprox"):
        lines.append(f"  Rounds: {config['rounds']}   Data exchanged: {record['total_mb']:.1f} MB")
    else:
        lines.append(f"  Epochs: {config['rounds'] * config['local_epochs']}")
    lines.append(
        f"  Model size: {record['n_params']:,} parameters   Time: {record['seconds']:.0f} s"
    )

    lines.append(
        _section(
            "Typical error in predicted remaining life (RMSE, lower is better)"
            if is_rul
            else "Failure detection score (PR-AUC, 0 to 1, higher is better)"
        )
    )
    for name, metrics in record["test"]["by_client"].items():
        lines.append(row(name, metrics[metric]))
    lines.append(row("All test data together", record["test"]["overall"][metric]))
    if "test_personalized" in record:
        lines.append(
            row("  after local fine-tuning", record["test_personalized"]["overall"][metric])
        )

    score, guess = record["held_out"]["mean"][metric], reference["held_out"][metric]
    better = score < guess if is_rul else score > guess
    lines += [
        _section(f"New factory, never used in training: {held_out}"),
        row("This model", score),
        row("Simple guess (no model)", guess),
        f"  --> The model is {'BETTER' if better else 'NOT better'} than a simple guess.",
    ]
    if "mia_auc" in record:
        lines += [
            _section("Privacy check"),
            f"  Can an attacker spot the training engines?      {record['mia_auc']:>8.2f}"
            "  (0.50 = pure guessing)",
        ]
    return "\n".join(lines) + "\n"


def _actions(output: dict[str, Any]) -> str:
    actions = (output["parsed"] or {}).get("recommended_actions")
    if not isinstance(actions, list):
        return "(none)"
    texts = [str(a.get("action", "")) if isinstance(a, dict) else str(a) for a in actions]
    return "; ".join(t.strip().rstrip(".") for t in texts if t.strip()) or "(none)"


def _verdict(output: dict[str, Any]) -> str:
    precision = output["scores"].get("action_precision")
    if precision is None or precision != precision:  # missing or NaN
        return "no action to check"
    return {1.0: "in the graph", 0.0: "NOT in the graph"}.get(precision, "partly in the graph")


def explain_summary(
    summary: dict[str, Any], records: list[dict[str, Any]], new_answers: int, max_examples: int = 3
) -> str:
    """A few explained predictions, then the scores of the three conditions."""
    n = summary["n_samples"]
    lines = [
        _title(f"EXPLANATIONS: {n} predictions explained by {summary['backend'].split(':', 1)[1]}"),
        f"  LLM answers: {new_answers} newly written, {max(2 * n - new_answers, 0)} reused from earlier runs",
    ]
    for record in records[:max_examples]:
        request, outputs = record["request"], record["outputs"]
        lines.append(_section(f"{request['asset'].capitalize()}, factory {request['factory']}"))
        lines.append(_wrap("Prediction:", request["evidence"][0][1]))
        for i, (_, text) in enumerate(request["evidence"][1:]):
            if request["dataset"] == "cmapss":
                match = re.match(
                    r"Sensor (.+?\)) is .*; it (raises|lowers) .*attribution (\S+)", text
                )
                if match:
                    text = f"{match[1]} {match[2]} predicted life by {match[3].lstrip('+-')} cycles"
            lines.append(_wrap("Why:" if i == 0 else "", text))
        for condition, label in (("kg", "With graph:"), ("no_kg", "Without graph:")):
            output = outputs[condition]
            lines.append(_wrap(label, f"{_actions(output)}  [{_verdict(output)}]"))
    if len(records) > max_examples:
        lines.append(f"\n  ... and {len(records) - max_examples} more in the explanations file.")

    conditions = summary["conditions"]
    lines.append(_section("Scores"))
    lines.append(f"  {'':<34}" + "".join(f"{CONDITION_NAMES[c]:>14}" for c in conditions))
    for label, key in (
        ("Actions that match the graph", "action_precision"),
        ("Answers with unsupported items", "has_hallucination"),
        ("Prediction repeated correctly", "prediction_faithful"),
    ):
        values = "".join(f"{conditions[c][key]:>14.0%}" for c in conditions)
        lines.append(f"  {label:<34}{values}")
    if n < 30:
        lines.append(f"\n  Note: only {n} examples, so this is a demo, not evidence.")
    return "\n".join(lines) + "\n"


def predict_summary(
    engines: list[tuple[int, float, float]],
    errors: dict[str, float],
    held_out: str,
    n_held_out: int,
    guess: float,
) -> str:
    """Predicted vs real remaining life for some unseen engines, then the error per factory."""
    lines = [
        _title("INFERENCE: saved model, no training"),
        _section(
            f"{len(engines)} random engines from {held_out}, a factory never used in training"
        ),
        f"  {'Engine':<12}{'Predicted life':>18}{'Real life':>18}{'Off by':>18}",
    ]
    for engine, predicted, real in engines:
        off = f"{abs(predicted - real):.0f} cycles"
        lines.append(f"  {engine:<12}{predicted:>11.0f} cycles{real:>11.0f} cycles{off:>18}")
    lines.append("  (Real life is capped at 125 cycles, meaning 'still healthy'.)")
    lines.append(_section("RESULTS: typical error on all test engines (RMSE, lower is better)"))
    for name, error in errors.items():
        if name != held_out:
            lines.append(f"  {name + ' (took part in training)':<48}{error:>8.2f} cycles")
    new = errors[held_out]
    lines.append(f"  {f'{held_out} (NEW factory, {n_held_out} engines)':<48}{new:>8.2f} cycles")
    lines.append(f"  {f'Simple guess on {held_out} (no model)':<48}{guess:>8.2f} cycles")
    change = 1 - new / guess
    lines.append(
        f"\n  --> On the new factory, the model's error is {abs(change):.0%} "
        f"{'LOWER' if change > 0 else 'HIGHER'} than a simple guess."
    )
    return "\n".join(lines) + "\n"


def predict_failures_summary(
    samples: list[tuple[int, float, str, str]],
    scores: dict[str, float],
    held_out: str,
    threshold: float,
    counts: dict[str, int],
    no_skill: float,
) -> str:
    """Predicted failure risk vs what happened for some unseen checks, then the scores."""
    lines = [
        _title("INFERENCE: saved model, no training"),
        _section(f"Random checks from {held_out}, a factory never used in training"),
        "  Question: will a component fail within the next 24 hours?",
        "  (Half are picked from real failures, half from healthy checks.)",
        f"  The alarm is raised when the risk reaches {threshold:.0%}.",
        "",
        f"  {'Machine':<10}{'Risk':>8}   {'Model says':<22}{'What really happened':<22}",
    ]
    for machine, risk, component, real in samples:
        says = f"ALARM: {component}" if risk >= threshold else "OK"
        lines.append(f"  {machine:<10}{risk:>8.1%}   {says:<22}{real or 'no failure':<22}")
    lines.append(_section(f"RESULTS on all {counts['n']:,} checks at {held_out}"))
    lines += [
        f"  {'Checks with a failure coming, alarm raised':<48}{counts['caught']:>8,} of {counts['failures']:,}",
        f"  {'Healthy checks with a false alarm':<48}{counts['false_alarms']:>8,} of {counts['healthy']:,}",
        _section("Detection score (PR-AUC, 0 to 1, higher is better)"),
    ]
    for name, score in scores.items():
        kind = "NEW factory" if name == held_out else "took part in training"
        lines.append(f"  {f'{name} ({kind})':<48}{score:>8.3f}")
    lines.append(f"  {f'Random guessing on {held_out}':<48}{no_skill:>8.3f}")
    return "\n".join(lines) + "\n"
