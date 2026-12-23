"""Aggregate run records into markdown tables, figures and a summary JSON.

Every number in ``docs/RESULTS.md`` comes from ``results/tables`` produced here,
which in turn only reads ``results/runs/**.json`` and ``results/explanations``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .eval.stats import holm, mean_ci, paired_t
from .utils import get_logger, load_json, results_root, save_json

log = get_logger(__name__)

# Categorical slots in fixed order (validated palette, light surface); text inks.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
DATASET_NAMES = {"cmapss": "C-MAPSS", "azure": "Azure PdM"}
LABELS = {
    "local": "Local-only",
    "centralized": "Centralized (pooled)",
    "fedavg": "FedAvg",
    "fedavg_ft": "FedAvg + FT",
    "fedprox": "FedProx (μ=0.01)",
}
ORDER = ["local", "centralized", "fedavg", "fedavg_ft", "fedprox"]
COLOR = {m: SLOTS[i] for i, m in enumerate(ORDER)}


# ----------------------------------------------------------------------------- io


def runs(study: str) -> list[dict[str, Any]]:
    root = results_root() / "runs" / study
    return [load_json(p) for p in sorted(root.rglob("*.json"))] if root.exists() else []


def _get(record: dict[str, Any], path: str) -> float:
    value: Any = record
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return math.nan
        value = value[key]
    return math.nan if value is None else float(value)


def fmt(values: Iterable[float], digits: int = 2) -> str:
    ci = mean_ci(list(values))
    if ci["n"] == 0:
        return "—"
    return f"{ci['mean']:.{digits}f} ± {ci['std']:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _by(
    records: list[dict[str, Any]], key: Callable[[dict[str, Any]], Any]
) -> dict[Any, list[dict[str, Any]]]:
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[key(r)].append(r)
    for group in groups.values():
        group.sort(key=lambda r: r["seed"])
    return groups


def _paired(
    a: list[dict[str, Any]], b: list[dict[str, Any]], path: str
) -> tuple[list[float], list[float]]:
    """Values of ``path`` for the seeds both groups share, in seed order."""
    by_seed_a = {r["seed"]: _get(r, path) for r in a}
    by_seed_b = {r["seed"]: _get(r, path) for r in b}
    common = sorted(set(by_seed_a) & set(by_seed_b))
    return [by_seed_a[k] for k in common], [by_seed_b[k] for k in common]


def _expand_ft(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expose the personalised evaluation of FedAvg runs as a method of its own."""
    out = list(records)
    for r in records:
        if r["method"] == "fedavg" and "test_personalized" in r:
            out.append(r | {"method": "fedavg_ft", "test": r["test_personalized"]})
    return out


# -------------------------------------------------------------------------- plots


def _style(ax: plt.Axes, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2)


def _save(fig: plt.Figure, name: str, layout: bool = True) -> Path:
    path = results_root() / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout:
        fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def _bars(
    ax: plt.Axes,
    names: list[str],
    means: list[float],
    stds: list[float],
    colors: list[str],
    digits: int = 1,
) -> None:
    x = np.arange(len(names))
    ax.bar(
        x,
        means,
        yerr=stds,
        color=colors,
        width=0.62,
        edgecolor="white",
        linewidth=2,
        error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 3},
    )
    for xi, m, s in zip(x, means, stds, strict=True):
        if np.isfinite(m):
            ax.text(
                xi,
                m + (s if np.isfinite(s) else 0) + 0.01 * max(means),
                f"{m:.{digits}f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=TEXT,
            )
    ax.set_xticks(x, names, rotation=0, fontsize=9)


# ------------------------------------------------------------------------ clients


def clients_section() -> str:
    """Per-factory statistics written by ``fedkg describe`` (evidence of non-IID data)."""
    path = results_root() / "tables" / "clients.json"
    if not path.exists():
        return ""
    info = load_json(path)
    cm = info["cmapss"]
    rows = [
        [
            name,
            ", ".join(meta["fault_modes"]),
            str(len(meta["operating_conditions"])),
            f"{meta['train_engines']}/{meta['val_engines']}/{meta['test_engines']}",
            str(meta["train_windows"]),
            str(len(cm["sensor_votes"][name])),
        ]
        for name, meta in cm["clients"].items()
    ]
    text = "### Factories (non-IID by construction)\n\n**C-MAPSS** (held out: FD004 — six conditions and two fault modes)\n\n"
    text += _table(
        [
            "Factory",
            "Fault modes",
            "Op. conditions",
            "Engines train/val/test",
            "Train windows",
            "Sensors voted informative",
        ],
        rows,
    )
    text += f"\n\nSelected by majority vote: {', '.join(cm['sensors'])}.\n\n"
    rows = [
        [
            name,
            str(meta["machines"]),
            f"{meta['samples']['train']}/{meta['samples']['val']}/{meta['samples']['test']}",
            f"{meta['positive_rate_train']:.3f}",
            ", ".join(f"{c}:{n}" for c, n in meta["failure_windows_by_component"].items()),
        ]
        for name, meta in info["azure"]["clients"].items()
    ]
    text += f"**Azure** (held out: {info['azure']['held_out']})\n\n"
    text += _table(
        [
            "Factory",
            "Machines",
            "Samples train/val/test",
            "Positive rate (train)",
            "Pre-failure samples per component (train)",
        ],
        rows,
    )
    return text + "\n"


# ------------------------------------------------------------------- main studies


def _model_free(dataset: str) -> float | None:
    """Test score of the model-free reference (constant RUL / no-skill PR-AUC)."""
    path = results_root() / "tables" / "clients.json"
    if not path.exists():
        return None
    reference = load_json(path).get(dataset, {}).get("reference")
    if not reference:
        return None
    return reference["test"]["rmse" if dataset == "cmapss" else "pr_auc"]


def _reference_note(dataset: str) -> str:
    """Model-free reference from ``fedkg describe`` (same test assets as the table)."""
    path = results_root() / "tables" / "clients.json"
    reference = load_json(path).get(dataset, {}).get("reference") if path.exists() else None
    if not reference:
        return ""
    if dataset == "cmapss":
        return (
            f"\nModel-free reference — constant prediction of the mean training RUL "
            f"({reference['constant_rul']:.1f} cycles) for every engine: test RMSE "
            f"{reference['test']['rmse']:.2f}, held-out RMSE {reference['held_out']['rmse']:.2f}.\n"
        )
    return (
        f"\nModel-free reference — no-skill PR-AUC (= positive rate): test "
        f"{reference['test']['pr_auc']:.3f}, held-out {reference['held_out']['pr_auc']:.3f}.\n"
    )


def main_study(dataset: str, summary: dict[str, Any]) -> str:
    records = _expand_ft(runs(f"{dataset}_main"))
    if not records:
        return ""
    groups = _by(records, lambda r: r["method"])
    methods = [m for m in ORDER if m in groups]
    if dataset == "cmapss":
        metrics = [
            ("test.overall.rmse", "Test RMSE ↓"),
            ("test.overall.nasa_score", "Test NASA score ↓"),
            ("held_out.mean.rmse", "Held-out FD004 RMSE ↓"),
            ("held_out.mean.nasa_score", "Held-out NASA ↓"),
            ("mia_auc", "MIA AUC (0.5 = none)"),
        ]
        primary, held = "test.overall.rmse", "held_out.mean.rmse"
    else:
        metrics = [
            ("test.overall.pr_auc", "Test PR-AUC ↑"),
            ("test.overall.f1", "Test F1 ↑"),
            ("test.overall.roc_auc", "Test ROC-AUC ↑"),
            ("held_out.mean.pr_auc", "Held-out PR-AUC ↑"),
            ("held_out.mean.f1", "Held-out F1 ↑"),
        ]
        primary, held = "test.overall.pr_auc", "held_out.mean.pr_auc"
    rows = []
    for m in methods:
        group = groups[m]
        row = [LABELS[m]]
        for path, _ in metrics:
            digits = 0 if "nasa" in path else (3 if dataset == "azure" or "mia" in path else 2)
            if m == "fedavg_ft" and path.startswith(("held_out", "mia")):
                row.append("= FedAvg")
            else:
                row.append(fmt([_get(r, path) for r in group], digits))
        mb = [_get(r, "total_mb") for r in group]
        row.append(f"{np.nanmean(mb):.1f}" if m in ("fedavg", "fedprox") else "—")
        rows.append(row)
    counts = sorted({len(groups[m]) for m in methods})
    n_seeds = str(counts[0]) if len(counts) == 1 else f"{counts[0]}–{counts[-1]}"
    name = DATASET_NAMES[dataset]
    text = f"### {name} — main comparison ({n_seeds} seeds, mean ± std)\n\n"
    text += _table(["Method", *[h for _, h in metrics], "Comm. MB"], rows) + "\n"
    text += _reference_note(dataset)

    if dataset == "cmapss" and all("by_source" in r["test"] for r in records):
        sources = sorted(records[0]["test"]["by_source"])
        rows = [
            [
                LABELS[m],
                *[fmt([_get(r, f"test.by_source.{s}.rmse") for r in groups[m]]) for s in sources],
            ]
            for m in methods
        ]
        text += f"\n**Test RMSE per factory** (each factory's official test engines)\n\n{_table(['Method', *sources], rows)}\n"

    # Paired t-tests across seeds (same seed = same split and initialisation).
    comparisons = [
        ("fedavg", "local"),
        ("fedavg", "centralized"),
        ("fedprox", "fedavg"),
        ("fedavg_ft", "fedavg"),
    ]
    pvals, deltas = {}, {}
    for a, b in comparisons:
        if a in groups and b in groups:
            for path, label in ((primary, "test"), (held, "held-out")):
                if a == "fedavg_ft" and label == "held-out":
                    continue
                va, vb = _paired(groups[a], groups[b], path)
                key = f"{LABELS[a]} vs {LABELS[b]} ({label})"
                pvals[key], deltas[key] = paired_t(va, vb), float(np.mean(va) - np.mean(vb))
    if pvals:
        adjusted = holm(pvals)
        rows = [[k, f"{deltas[k]:+.3f}", f"{pvals[k]:.4f}", f"{adjusted[k]:.4f}"] for k in pvals]
        text += f"\n**Paired t-tests across seeds** (Δ = mean difference of {'RMSE' if dataset == 'cmapss' else 'PR-AUC'}; Holm-adjusted)\n\n"
        text += _table(["Comparison", "Δ", "p", "p (Holm)"], rows) + "\n"
    summary[f"{dataset}_main"] = {
        m: {path: mean_ci([_get(r, path) for r in groups[m]]) for path, _ in metrics}
        for m in methods
    } | {"tests": {k: {"delta": deltas[k], "p": pvals[k], "p_holm": holm(pvals)[k]} for k in pvals}}

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (path, label) in zip(
        axes, ((primary, "In-federation test"), (held, "Held-out factory")), strict=True
    ):
        shown = [m for m in methods if not (m == "fedavg_ft" and path == held)]
        means = [np.nanmean([_get(r, path) for r in groups[m]]) for m in shown]
        stds = [np.nanstd([_get(r, path) for r in groups[m]]) for m in shown]
        _bars(
            ax,
            [LABELS[m].replace(" (", "\n(") for m in shown],
            means,
            stds,
            [COLOR[m] for m in shown],
            digits=1 if dataset == "cmapss" else 3,
        )
        _style(ax, "", "RMSE (cycles) ↓" if dataset == "cmapss" else "PR-AUC ↑", label)
    _save(fig, f"{dataset}_main")
    if dataset == "cmapss":
        _convergence(groups)
    return text


def _convergence(groups: dict[str, list[dict[str, Any]]]) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for m in ("fedavg", "fedprox"):
        if m not in groups:
            continue
        curves = np.array(
            [[math.sqrt(h["val_loss"]) * 125 for h in r["history"]] for r in groups[m]]
        )
        rounds = np.arange(1, curves.shape[1] + 1)
        mean = curves.mean(axis=0)
        ax.plot(rounds, mean, color=COLOR[m], linewidth=2, label=LABELS[m])
        ax.fill_between(
            rounds, curves.min(axis=0), curves.max(axis=0), color=COLOR[m], alpha=0.15, linewidth=0
        )
    _style(
        ax,
        "Communication round",
        "Validation RMSE (cycles)",
        "C-MAPSS federated convergence (band = min–max over seeds)",
    )
    ax.legend(frameon=False, fontsize=9)
    _save(fig, "cmapss_convergence")


# ------------------------------------------------------------------------ privacy


def dp_study(dataset: str, summary: dict[str, Any]) -> str:
    records = runs(f"{dataset}_dp")
    if not records:
        return ""
    # The non-private reference is the same strategy as the DP runs (FedProx on Azure).
    method = records[0]["method"]
    reference = [r for r in runs(f"{dataset}_main") if r["method"] == method]
    primary = "test.overall.rmse" if dataset == "cmapss" else "test.overall.pr_auc"
    held = "held_out.mean.rmse" if dataset == "cmapss" else "held_out.mean.pr_auc"
    unit = "RMSE ↓" if dataset == "cmapss" else "PR-AUC ↑"
    groups = _by(records, lambda r: r["variant"])
    rows, series = [], defaultdict(list)
    for variant in sorted(
        groups, key=lambda v: (v.split("_")[0].zfill(10), float(v.split("sigma")[1]))
    ):
        group = groups[variant]
        layout, sigma = variant.split("_sigma")
        eps = group[0]["epsilon"]
        row = [
            _pretty_variant(layout),
            sigma,
            "∞ (clip only)" if eps is None else f"{eps:.1f}",
            fmt([_get(r, primary) for r in group], 3 if dataset == "azure" else 2),
            fmt([_get(r, held) for r in group], 3 if dataset == "azure" else 2),
        ]
        if dataset == "cmapss":
            row.append(fmt([_get(r, "mia_auc") for r in group], 3))
        row.append(
            f"{np.mean([np.mean([h['clipped_fraction'] for h in r['history']]) for r in group]):.2f}"
        )
        rows.append(row)
        series[layout].append(
            (
                float(sigma),
                eps,
                np.mean([_get(r, primary) for r in group]),
                np.std([_get(r, primary) for r in group]),
            )
        )
    header = ["Factories", "σ", "ε (δ=1e-5)", f"Test {unit}", f"Held-out {unit}"]
    header += ["MIA AUC"] if dataset == "cmapss" else []
    header += ["Clipped share"]
    ref = (
        fmt([_get(r, primary) for r in reference], 3 if dataset == "azure" else 2)
        if reference
        else "—"
    )
    text = f"### {DATASET_NAMES[dataset]} — DP {LABELS[method]} with secure aggregation (clip C = {records[0]['train_config']['dp_clip']})\n\n"
    text += (
        f"Non-private {LABELS[method]} reference (no clipping; main study, all seeds): "
        f"test {unit} = {ref}.\n\n" + _table(header, rows) + "\n"
    )
    summary[f"{dataset}_dp"] = {
        layout: [{"sigma": s, "epsilon": e, "mean": m, "std": sd} for s, e, m, sd in pts]
        for layout, pts in series.items()
    }

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (layout, pts) in enumerate(
        sorted(series.items(), key=lambda kv: int(kv[0].replace("clients", "")))
    ):
        pts.sort()
        x = np.arange(len(pts))
        means = np.array([p[2] for p in pts])
        ax.plot(
            x,
            means,
            color=SLOTS[i],
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=2,
            label=layout.replace("clients", " factories"),
        )
        ax.fill_between(
            x,
            means - [p[3] for p in pts],
            means + [p[3] for p in pts],
            color=SLOTS[i],
            alpha=0.12,
            linewidth=0,
        )
        ticks = [f"σ={p[0]:g}\nε={'∞' if p[1] is None else f'{p[1]:.0f}'}" for p in pts]
    baseline = _model_free(dataset)
    if baseline is not None:
        ax.axhline(baseline, color=TEXT_2, linestyle=":", linewidth=1)
        ax.annotate(
            "model-free baseline",
            (0, baseline),
            xytext=(0, 4),
            textcoords="offset points",
            ha="left",
            color=TEXT_2,
            fontsize=8,
        )
    if reference:
        ax.axhline(
            np.mean([_get(r, primary) for r in reference]),
            color=TEXT_2,
            linestyle="--",
            linewidth=1,
        )
        ax.annotate(
            f"non-private {LABELS[method]}",
            (len(ticks) - 1, np.mean([_get(r, primary) for r in reference])),
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            color=TEXT_2,
            fontsize=8,
        )
    ax.set_xticks(np.arange(len(ticks)), ticks, fontsize=8)
    _style(
        ax,
        "Noise multiplier σ and privacy budget ε (lower ε = stronger privacy)",
        f"Test {unit}",
        f"{DATASET_NAMES[dataset]}: privacy–utility trade-off"
        + ("" if len(series) > 1 else f" ({_pretty_variant(next(iter(series)))})"),
    )
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=9)
    _save(fig, f"{dataset}_dp_tradeoff")
    return text


# ----------------------------------------------------------------- sweeps (C-MAPSS)


def sweep_study(
    study: str,
    title: str,
    variant_label: str,
    summary: dict[str, Any],
    short_title: str,
    main_as: str | None = None,
    detail_js: bool = False,
) -> str:
    """One sweep table + a two-panel bar chart (test, held-out). ``main_as`` re-uses
    the main study's FedAvg runs (same seeds) as the sweep's default point instead
    of re-running them; tick labels show communication (MB) or, with ``detail_js``,
    the heterogeneity index."""
    records = runs(study)
    if not records:
        return ""
    if main_as is not None:
        seeds = {r["seed"] for r in records}
        records += [
            r | {"variant": main_as}
            for r in runs("cmapss_main")
            if r["method"] == "fedavg" and r["seed"] in seeds
        ]
    groups = _by(records, lambda r: (r["variant"], r["method"]))
    rows, plot = [], defaultdict(list)
    for (variant, method), group in sorted(
        groups.items(), key=lambda kv: (_variant_key(kv[0][0]), kv[0][1])
    ):
        het = group[0]["setup"].get("heterogeneity_js")
        mb = float(np.nanmean([_get(r, "total_mb") for r in group]))
        test = [_get(r, "test.overall.rmse") for r in group]
        held = [_get(r, "held_out.mean.rmse") for r in group]
        rows.append(
            [
                _pretty_variant(variant),
                LABELS.get(method, method),
                f"{het:.2f}" if het is not None else "—",
                fmt(test),
                fmt(held),
                f"{mb:.1f}" if np.isfinite(mb) else "—",
            ]
        )
        detail = f"JS {het:.2f}" if detail_js and het is not None else f"{mb:.1f} MB"
        plot[method].append((f"{_pretty_variant(variant)}\n{detail}", test, held))
    summary[study] = {
        f"{v}/{m}": {
            "test_rmse": mean_ci([_get(r, "test.overall.rmse") for r in g]),
            "held_out_rmse": mean_ci([_get(r, "held_out.mean.rmse") for r in g]),
        }
        for (v, m), g in groups.items()
    }
    text = (
        f"### {title}\n\n"
        + _table(
            [
                variant_label,
                "Method",
                "Heterogeneity (JS)",
                "Test RMSE ↓",
                "Held-out RMSE ↓",
                "Comm. MB",
            ],
            rows,
        )
        + "\n"
    )

    methods = sorted(plot, key=lambda m: list(COLOR).index(m) if m in COLOR else 99)
    ticks = [t for t, _, _ in plot[methods[0]]]
    width = 0.8 / len(methods)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    for ax, column, panel in ((axes[0], 1, "In-federation test"), (axes[1], 2, "Held-out factory")):
        for i, method in enumerate(methods):
            values = [entry[column] for entry in plot[method]]
            x = np.arange(len(ticks)) + (i - (len(methods) - 1) / 2) * width
            ax.bar(
                x,
                [np.mean(v) for v in values],
                width=width * 0.92,
                yerr=[np.std(v) for v in values],
                color=COLOR.get(method, SLOTS[i]),
                edgecolor="white",
                linewidth=2,
                label=LABELS.get(method, method),
                error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 3},
            )
        ax.set_xticks(np.arange(len(ticks)), ticks, fontsize=8)
        _style(ax, "", "RMSE (cycles) ↓", panel)
    fig.suptitle(short_title, x=0.01, ha="left", fontsize=11, color=TEXT)
    if len(methods) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper right", ncol=len(labels))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, study, layout=False)
    return text


def _pretty_variant(variant: str) -> str:
    """3clients -> 3 factories, alpha0.1 -> α = 0.1, E5 -> E = 5."""
    if variant.endswith("clients"):
        return f"{variant.removesuffix('clients')} factories"
    if variant.startswith("alpha"):
        return f"α = {variant.removeprefix('alpha')}"
    if variant.startswith("E") and variant[1:].isdigit():
        return f"E = {variant[1:]}"
    return variant


def _variant_key(variant: str) -> tuple[float, str]:
    digits = "".join(c for c in variant if c.isdigit() or c == ".")
    try:
        return float(digits), variant
    except ValueError:
        return math.inf, variant


def ablation_study(summary: dict[str, Any]) -> str:
    off = runs("cmapss_ablation")
    on = runs("cmapss_main")
    if not off:
        return ""
    rows = []
    for method in ("centralized", "fedavg"):
        a = [r for r in on if r["method"] == method]
        b = [r for r in off if r["method"] == method]
        for path, label in (
            ("test.overall.rmse", "Test RMSE"),
            ("held_out.mean.rmse", "Held-out RMSE"),
        ):
            va, vb = _paired(a, b, path)
            rows.append([LABELS[method], label, fmt(va), fmt(vb), f"{paired_t(va, vb):.4f}"])
    summary["cmapss_ablation"] = rows
    return (
        "### C-MAPSS — ablation: per-operating-condition normalisation\n\n"
        + _table(["Method", "Metric", "With (default)", "Without", "p (paired t)"], rows)
        + "\n"
    )


# --------------------------------------------------------------------- explanations


def explanation_study(summary: dict[str, Any]) -> str:
    root = results_root() / "explanations"
    names = {"kg": "LLM + KG (grounded)", "no_kg": "LLM, no KG", "template": "Template, no LLM"}
    metrics = [
        ("hallucination_rate", "Unsupported-entity rate ↓"),
        ("has_hallucination", "Answers with ≥1 unsupported entity ↓"),
        ("citation_validity", "Citation validity ↑"),
        ("prediction_faithful", "Restates prediction ↑"),
        ("action_precision", "KG-correct actions ↑"),
        ("valid_json", "Valid JSON ↑"),
    ]
    text, panels = "", []
    for dataset in ("cmapss", "azure"):
        path = root / f"{dataset}_summary.json"
        if not path.exists():
            continue
        s = load_json(path)
        summary[f"{dataset}_explanations"] = s
        rows = [[names[c], *[f"{s['conditions'][c][k]:.2f}" for k, _ in metrics]] for c in names]
        tests = s["tests"]
        text += f"### {DATASET_NAMES[dataset]} — explanation quality ({s['n_samples']} predictions, {s['backend']})\n\n"
        text += _table(["Condition", *[h for _, h in metrics]], rows) + "\n\n"
        text += (
            f"KG vs no-KG: Wilcoxon p = {tests['kg_vs_no_kg']['wilcoxon_p']:.4g} (unsupported-entity rate), "
            f"McNemar p = {tests['kg_vs_no_kg']['mcnemar_p']:.4g} (any unsupported entity); "
            f"KG-correct actions: Wilcoxon p = {tests['kg_vs_no_kg']['action_wilcoxon_p']:.4g}, "
            f"McNemar p = {tests['kg_vs_no_kg']['action_mcnemar_p']:.4g}.\n\n"
        )
        panels.append((dataset, s))
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 3.6), squeeze=False)
        shown = [
            ("hallucination_rate", "Unsupported\nentities ↓"),
            ("action_precision", "KG-correct\nactions ↑"),
            ("citation_validity", "Valid\ncitations ↑"),
            ("prediction_faithful", "Restates\nprediction ↑"),
        ]
        for ax, (dataset, s) in zip(axes[0], panels, strict=True):
            width = 0.8 / len(names)
            for i, condition in enumerate(names):
                x = np.arange(len(shown)) + (i - 1) * width
                values = [s["conditions"][condition][k] for k, _ in shown]
                values = np.nan_to_num(values)
                ax.bar(
                    x,
                    values,
                    width=width * 0.92,
                    color=SLOTS[i],
                    edgecolor="white",
                    linewidth=2,
                    label=names[condition],
                )
                # Label only the informative bars (below 1.0); a full bar needs no number.
                for xi, v in zip(x, values, strict=True):
                    if v < 0.995:
                        ax.annotate(
                            f"{v:.2f}",
                            (xi, v),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha="center",
                            fontsize=7,
                            color=TEXT,
                        )
            ax.set_xticks(np.arange(len(shown)), [h for _, h in shown], fontsize=8)
            ax.set_ylim(0, 1.1)
            _style(ax, "", "Share", f"{DATASET_NAMES[dataset]} explanations")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=8, loc="upper center", ncol=len(labels))
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        _save(fig, "explanations", layout=False)
    return text


# ---------------------------------------------------------------------------- main


def build() -> None:
    summary: dict[str, Any] = {}
    sections = [
        clients_section(),
        main_study("cmapss", summary),
        ablation_study(summary),
        dp_study("cmapss", summary),
        sweep_study(
            "cmapss_scale",
            "C-MAPSS — number of factories (FedAvg, engines split per source)",
            "Factories",
            summary,
            "C-MAPSS: number of factories (FedAvg)",
            main_as="3clients",
        ),
        sweep_study(
            "cmapss_hetero",
            "C-MAPSS — heterogeneity (6 factories, Dirichlet mixing of sources)",
            "Dirichlet α",
            summary,
            "C-MAPSS: heterogeneity (6 factories, lower α = more skewed)",
            detail_js=True,
        ),
        sweep_study(
            "cmapss_comm",
            "C-MAPSS — communication vs local computation (E local epochs × R rounds = 30)",
            "Local epochs",
            summary,
            "C-MAPSS: local epochs E per round (E × rounds = 30 epochs)",
            main_as="E1",
        ),
        main_study("azure", summary),
        dp_study("azure", summary),
        explanation_study(summary),
    ]
    body = "\n\n".join(s for s in sections if s)
    out = results_root() / "tables" / "RESULTS_TABLES.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "# Generated results tables\n\n_Generated by `fedkg report` from `results/runs` — do not edit by hand._\n\n"
        + body
        + "\n"
    )
    save_json(results_root() / "tables" / "summary.json", summary)
    log.info("wrote %s and %d figures", out, len(list((results_root() / "figures").glob("*.png"))))
