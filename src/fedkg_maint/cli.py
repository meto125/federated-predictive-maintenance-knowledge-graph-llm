"""Command-line interface: ``fedkg <command>``.

fedkg describe                      # client statistics (non-IID evidence)
fedkg run cmapss_main --workers 4   # one study (resumable); see `fedkg run --list`
fedkg run all                       # every study
fedkg train --dataset cmapss --method fedavg   # one ad-hoc run, printed
fedkg explain --dataset azure -n 30 # KG + LLM explanation study
fedkg report                        # tables + figures from results/runs
"""

from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .utils import get_logger, results_root, save_json, set_seed

log = get_logger("fedkg")


def _describe(args: argparse.Namespace) -> None:
    from .experiments import azure, cmapss
    from .experiments.common import reference_baselines

    cfg = load_config(args.config)
    info = {}
    for name, setup in (
        ("cmapss", cmapss.prepare(cfg.cmapss, args.seed)),
        ("azure", azure.prepare(cfg.azure, args.seed)),
    ):
        info[name] = setup.info | {"reference": reference_baselines(setup)}
    for dataset in info.values():
        dataset.pop("features", None)
    save_json(results_root() / "tables" / "clients.json", info)
    print(json.dumps(info, indent=2, default=str))


def _run(args: argparse.Namespace) -> None:
    from .experiments.runner import STUDIES, jobs_for, run_jobs

    if args.list or not args.study:
        print("\n".join(STUDIES))
        return
    cfg = load_config(args.config)
    studies = list(STUDIES) if args.study == "all" else [args.study]
    seeds = tuple(args.seeds) if args.seeds else None
    jobs = [job for study in studies for job in jobs_for(study, cfg, seeds)]
    run_jobs(jobs, args.config, args.workers, force=args.force, reverse=args.reverse)


def _train(args: argparse.Namespace) -> None:
    from .display import train_summary
    from .experiments import azure, cmapss
    from .experiments.common import reference_baselines, run_method

    cfg = load_config(args.config)
    set_seed(args.seed)
    setup = (
        cmapss.prepare(cfg.cmapss, args.seed)
        if args.dataset == "cmapss"
        else azure.prepare(cfg.azure, args.seed)
    )
    record, _ = run_method(setup, args.method, cfg.train, args.seed)
    record.pop("history", None)
    record.pop("setup", None)
    if args.json:
        print(json.dumps(record, indent=2, default=str))
    else:
        print(train_summary(record, reference_baselines(setup), setup.held_out.name))


def _predict(args: argparse.Namespace) -> None:
    """Inference only: load the saved model and compare its predictions with the real answers."""
    import numpy as np
    import torch

    from .display import predict_failures_summary, predict_summary
    from .experiments import azure, cmapss
    from .experiments.common import federated_threshold, reference_baselines
    from .experiments.explain import EXPLAINED_STRATEGY

    name = f"{EXPLAINED_STRATEGY[args.dataset]}_seed{args.seed}.pt"
    path = results_root() / "runs" / f"{args.dataset}_main" / "default" / name
    if not path.exists():
        sys.exit(
            f"No saved model at {path}.\n"
            'In PowerShell, first run: $env:FEDKG_RESULTS_DIR = "full_results"'
        )
    cfg = load_config(args.config)
    is_rul = args.dataset == "cmapss"
    setup = cmapss.prepare(cfg.cmapss, args.seed) if is_rul else azure.prepare(cfg.azure, args.seed)
    model = setup.task.build_model(setup.clients[0].n_features)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    scores = {}
    for factory in [*setup.clients, setup.held_out]:
        predictions = setup.task.predict(model, factory.test.x)
        metrics = setup.task.metrics(factory.test, predictions)
        scores[factory.name] = metrics["rmse" if is_rul else "pr_auc"]
    test = setup.held_out.test  # ``predictions`` now holds this factory's values
    held_out = setup.held_out.name
    reference = reference_baselines(setup)["held_out"]
    rng = np.random.default_rng(args.seed)
    if is_rul:
        count = min(max(args.n, 1), len(test))
        picks = np.sort(rng.choice(len(test), count, replace=False))
        engines = [
            (int(test.groups[i]) % 10_000, float(predictions[i]), float(test.y[i])) for i in picks
        ]
        print(predict_summary(engines, scores, held_out, len(test), reference["rmse"]))
        return

    components = setup.info["components"]
    threshold = federated_threshold(setup.task, setup.clients, model.state_dict())
    failing, alarm = test.y.max(axis=1) > 0, predictions.max(axis=1) >= threshold
    half = max(args.n // 2, 1)
    picks = [
        i
        for group in (np.flatnonzero(failing), np.flatnonzero(~failing))
        for i in np.sort(rng.choice(group, min(half, len(group)), replace=False))
    ]
    samples = [
        (
            int(test.groups[i]),
            float(predictions[i].max()),
            components[int(predictions[i].argmax())],
            " + ".join(c for c, y in zip(components, test.y[i], strict=True) if y > 0),
        )
        for i in picks
    ]
    samples = [(m, risk, c, f"{real} failed" if real else "") for m, risk, c, real in samples]
    counts = {
        "n": len(test),
        "failures": int(failing.sum()),
        "healthy": int((~failing).sum()),
        "caught": int((failing & alarm).sum()),
        "false_alarms": int((~failing & alarm).sum()),
    }
    print(
        predict_failures_summary(samples, scores, held_out, threshold, counts, reference["pr_auc"])
    )


def _explain(args: argparse.Namespace) -> None:
    from .display import explain_summary
    from .experiments import explain

    out_dir = results_root() / "explanations"
    cache = out_dir / f"{args.dataset}_raw_cache.jsonl"

    def llm_answers() -> int:
        if not cache.exists():
            return 0
        lines = cache.read_text().splitlines()
        return sum("|ollama:" in json.loads(line)["key"] for line in lines)

    before = llm_answers()
    summary = explain.run(args.dataset, load_config(args.config), args.n, args.seed, args.backend)
    if args.json:
        print(json.dumps(summary, indent=2, default=float))
        return
    path = out_dir / f"{args.dataset}_explanations.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    print(explain_summary(summary, records, llm_answers() - before))
    print(f"Full answers: {path}")


def _report(args: argparse.Namespace) -> None:
    from . import report

    report.build()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="fedkg", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config", default=None, help="TOML file overriding defaults (see configs/)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    describe = sub.add_parser("describe", help="print per-factory statistics")
    describe.add_argument("--seed", type=int, default=0)
    describe.set_defaults(func=_describe)

    run = sub.add_parser("run", help="run a study (skips finished jobs)")
    run.add_argument("study", nargs="?")
    run.add_argument("--list", action="store_true")
    run.add_argument("--seeds", type=int, nargs="*")
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--force", action="store_true", help="re-run finished jobs")
    run.add_argument(
        "--reverse", action="store_true", help="work from the end of the queue (second runner)"
    )
    run.set_defaults(func=_run)

    train = sub.add_parser("train", help="one ad-hoc run, printed to stdout")
    train.add_argument("--dataset", choices=("cmapss", "azure"), default="cmapss")
    train.add_argument(
        "--method", choices=("local", "centralized", "fedavg", "fedprox"), default="fedavg"
    )
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--json", action="store_true", help="print the raw record as JSON")
    train.set_defaults(func=_train)

    predict = sub.add_parser("predict", help="inference with a saved model")
    predict.add_argument("--dataset", choices=("cmapss", "azure"), default="cmapss")
    predict.add_argument("-n", type=int, default=10, help="how many predictions to list")
    predict.add_argument("--seed", type=int, default=0)
    predict.set_defaults(func=_predict)

    explain = sub.add_parser("explain", help="KG-grounded LLM explanation study")
    explain.add_argument("--dataset", choices=("cmapss", "azure"), default="cmapss")
    explain.add_argument("-n", type=int, default=30)
    explain.add_argument("--seed", type=int, default=0)
    explain.add_argument("--backend", choices=("ollama",), default="ollama")
    explain.add_argument("--json", action="store_true", help="print the raw scores as JSON")
    explain.set_defaults(func=_explain)

    report = sub.add_parser("report", help="aggregate results into tables and figures")
    report.set_defaults(func=_report)

    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # LLM text on a non-UTF-8 console
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
