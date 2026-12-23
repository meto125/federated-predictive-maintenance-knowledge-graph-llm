"""Build ``presentation.html``: one offline page with this PC's full run and the saved study.

uv run python scripts/results_page.py
"""

from __future__ import annotations

import base64
import json
import re
from html import escape
from pathlib import Path

from fedkg_maint.display import _actions, _verdict

ROOT = Path(__file__).resolve().parents[1]
RUN, STUDY = ROOT / "full_results", ROOT / "results"

CSS = """
*{box-sizing:border-box}body{margin:0;background:#f6f7f8;color:#1b2430;font:18px/1.55 "Segoe UI",Arial,sans-serif}
main{max-width:1080px;margin:auto;padding:40px 28px 80px}h1{font-size:38px;line-height:1.2;margin:0 0 12px}
h2{font-size:28px;margin:56px 0 12px}h3{font-size:20px;margin:0 0 8px}p{max-width:75ch;margin:0 0 14px}
nav a{margin-right:18px;color:#1559a8}table{border-collapse:collapse;width:100%;background:#fff;margin:12px 0}
th,td{text-align:left;padding:10px 14px;border-bottom:1px solid #dde1e6;vertical-align:top}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
tr.key td{background:#e6f4ee;font-weight:600}.card{background:#fff;border:1px solid #dde1e6;border-radius:8px;padding:20px 22px;margin:16px 0}
.two{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:14px}.two>div{border-top:3px solid #0b7a55;padding-top:8px}.two>div.no{border-color:#b4552d}
.tag{font-weight:600;color:#0b7a55}.no .tag{color:#a3441f}img{max-width:100%;background:#fff;border:1px solid #dde1e6;border-radius:8px}
.small{font-size:15px;color:#56616f}ul,ol{padding-left:24px}summary{cursor:pointer;color:#1559a8}
@media(max-width:720px){.two{grid-template-columns:1fr}}@media print{.card{break-inside:avoid}}
"""


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def image(name: str, alt: str) -> str:
    data = base64.b64encode((STUDY / "figures" / name).read_bytes()).decode()
    return f'<img alt="{escape(alt)}" src="data:image/png;base64,{data}">'


def row(name: str, value: float, key: bool = False) -> str:
    return (
        f"<tr{' class=key' if key else ''}><td>{escape(name)}</td><td class=n>{value:.2f}</td></tr>"
    )


def reason(text: str) -> str:
    match = re.match(r"Sensor (.+?\)) is .*; it (raises|lowers) .*attribution (\S+)", text)
    if not match:
        return text
    return f"{match[1]} {match[2]} predicted life by {match[3].lstrip('+-')} cycles"


def headline(request: dict) -> str:
    prediction = request["prediction"]
    if "rul" in prediction:
        return f"{prediction['rul']} cycles left"
    return f"{prediction['probability']:.0%} chance that {prediction['component']} fails within 24 hours"


def azure_rows() -> str:
    """Mean held-out PR-AUC over the saved seeds, per method."""
    rows = ""
    for method, name in (
        ("local", "Each factory trains alone"),
        ("fedavg", "FedAvg"),
        ("fedprox", "FedProx"),
        ("centralized", "All raw data pooled"),
    ):
        files = sorted((STUDY / "runs/azure_main/default").glob(f"{method}_seed*.json"))
        scores = [load(f)["held_out"]["mean"]["pr_auc"] for f in files]
        average = sum(scores) / len(scores)
        key = " class=key" if method == "fedprox" else ""
        rows += f"<tr{key}><td>{name}</td><td class=n>{average:.3f}</td></tr>"
    return rows


def engine_card(entry: dict) -> str:
    request, outputs = entry["request"], entry["outputs"]
    reasons = "".join(f"<li>{escape(reason(t))}</li>" for _, t in request["evidence"][1:])
    sides = "".join(
        f"<div{css}><h3>{title}</h3>{escape(_actions(outputs[c]))}"
        f"<br><span class=tag>{_verdict(outputs[c]).capitalize()}</span></div>"
        for c, title, css in (
            ("kg", "Advice with the graph", ""),
            ("no_kg", "Advice without the graph", " class=no"),
        )
    )
    parsed = outputs["kg"]["parsed"] or {}
    full = " ".join(str(parsed.get(k, "")) for k in ("summary", "likely_cause", "caveats"))
    return (
        f"<div class=card><h3>{escape(request['asset'].capitalize())}, factory {escape(request['factory'])}: "
        f"{escape(headline(request))}</h3>Main sensors behind the prediction:<ul>{reasons}</ul>"
        f"<div class=two>{sides}</div><details><summary>Qwen's full answer with the graph</summary>"
        f"<p>{escape(full)}</p></details></div>"
    )


def build() -> str:
    run = load(RUN / "runs/cmapss_main/default/fedavg_seed0.json")
    guess = load(STUDY / "tables/clients.json")["cmapss"]["reference"]
    explained = RUN / "explanations/cmapss_explanations.jsonl"
    entries = [json.loads(x) for x in explained.read_text(encoding="utf-8").splitlines()]
    saved = (RUN / "explanations/azure_explanations.jsonl").read_text(encoding="utf-8")
    azure = [json.loads(x) for x in saved.splitlines()]
    azure_run = load(RUN / "runs/azure_main/default/fedprox_seed0.json")
    azure_new = azure_run["held_out"]["mean"]
    test, new = run["test"], run["held_out"]["mean"]["rmse"]
    factories = "".join(row(k, v["rmse"]) for k, v in test["by_client"].items())
    new_guess = guess["held_out"]["rmse"]
    head = "<tr><th>{}</th><th class=n>Typical error (cycles)</th></tr>"
    return f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width"><title>FedKG-Maint results</title><style>{CSS}</style></head><body><main>
<h1>Predicting machine failures without sharing factory data</h1>
<p>Several factories train one model together while their raw data stays on site. A knowledge graph and a
local language model then explain each prediction.</p>
<nav><a href="#how">How it works</a><a href="#run">Full run</a><a href="#compare">Comparison</a><a
href="#explain">Explanations</a><a href="#azure">Azure</a><a href="#limits">Limits</a></nav>

<h2 id=how>How it works</h2><ol>
<li>Each factory trains on its own sensor data.</li>
<li>Only model updates go to the server, which averages them (FedAvg).</li>
<li>The improved model goes back to the factories. This repeats for {run["train_config"]["rounds"]} rounds.</li>
<li>For each prediction, we find the sensors that influenced it most.</li>
<li>The knowledge graph supplies related failures and repairs.</li>
<li>Qwen writes the explanation from that evidence and those facts.</li></ol>

<h2 id=run>Our full training run</h2>
<p>On a factory it had never seen, the model's typical error is <b>{new:.2f} cycles</b>, against {new_guess:.2f} for a
simple guess. One cycle is one flight.</p>
<table>{head.format("New factory, never used in training (FD004)")}{row("This model", new, True)}{row("Simple guess: the average life every time", new_guess)}</table>
<table>{head.format("Factories that took part in training")}{factories}{row("All together", test["overall"]["rmse"], True)}{row("Simple guess", guess["test"]["rmse"])}</table>
<p class=small>NASA C-MAPSS, FedAvg, one run (seed 0), {run["train_config"]["rounds"]} rounds, {run["seconds"]:.0f} seconds
including evaluation. {run["total_mb"]:.1f} MB of model updates exchanged. Privacy check (membership inference):
{run["mia_auc"]:.2f}, where 0.50 is pure guessing.</p>

<h2 id=compare>How it compares with other methods</h2>
<p>These are the project's saved results, averaged over five runs. On the new factory (right), training together
beats training alone: 17.40 against 23.90 cycles. FedAvg performs about the same as pooling all the raw data; the
difference is not statistically significant.</p>
{image("cmapss_main.png", "Error by method: on the new factory local-only 23.9, centralised 18.3, FedAvg 17.4, FedProx 18.0")}

<h2 id=explain>Explained predictions</h2>
<p>Made with our fully trained model. "In the graph" means the advice matches a repair listed in the knowledge graph.</p>
{"".join(engine_card(e) for e in entries)}
<h3>Saved study: 30 predictions per dataset</h3>
<p>On the NASA data, 90% of Qwen's recommended actions matched the graph when it was given the graph's facts, and none did
without them.</p>
{image("explanations.png", "Explanation checks for Qwen with the graph, Qwen without it, and a template")}

<h2 id=azure>Second case study: Azure factory machines</h2>
<p>The same method on a different problem: will a component fail within the next 24 hours? Machine models 1, 3 and 4
are the training factories, and model 2 is the new one.</p>
<p>In our own full run with FedProx, the detection score on the new factory is <b>{azure_new["pr_auc"]:.3f}</b>, where 1 is
perfect and random guessing scores {azure_new["positive_rate"]:.3f}. The table shows the project's saved results,
averaged over five runs.</p>
<table><tr><th>New factory, never used in training (model 2)</th><th class=n>Detection score (PR-AUC, 1 is best)</th></tr>{azure_rows()}</table>
<p>Two of the three training factories had never seen component 3 fail. That made plain averaging (FedAvg) do worse than
training alone. FedProx fixed it by keeping each factory close to the shared model.</p>
{image("azure_main.png", "Azure detection scores by method on the training factories and the new factory")}
<h3>Explained predictions from our model</h3>
{"".join(engine_card(e) for e in azure)}

<h2 id=limits>Limits</h2><ul>
<li>The factories are simulated from public datasets.</li>
<li>Our own results are one run per dataset. The comparisons between methods use five.</li>
<li>On Azure's new factory, our run raised the alarm in 134 of the 196 checks where a failure was coming, with 5 false
alarms. Almost all the misses were component 3, which only one training factory had seen fail.</li>
<li>The Azure data is synthetic and fairly easy, so compare the methods rather than the high scores.</li>
<li>Matching the graph does not prove the advice is right. The planned human evaluation was not carried out.</li>
<li>Strong differential privacy made predictions unusable with this few factories.</li></ul>
</main></body></html>"""


if __name__ == "__main__":
    target = ROOT / "presentation.html"
    target.write_text(build(), encoding="utf-8")
    print(f"Wrote {target}")
