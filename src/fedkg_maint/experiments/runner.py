"""Study definitions and a resumable, parallel job runner.

A *study* is a list of jobs (method x variant x seed). Every job writes one
JSON record to ``results/runs/<study>/<variant>/<method>_seed<k>.json``;
re-running a study skips jobs whose record already exists.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from ..config import ExperimentConfig, load_config
from ..utils import device, get_logger, results_root, save_json, set_seed
from . import azure, cmapss
from .common import METHODS, run_method

log = get_logger(__name__)

SEEDS = (0, 1, 2, 3, 4)
SWEEP_SEEDS = (0, 1, 2)
DP_SIGMAS = (0.0, 0.1, 0.3, 1.0, 3.0)
DP_CLIP = 1.0  # ~median unclipped client-update norm in the first rounds
FT_EPOCHS = 5
FEDPROX_MU = 0.01


@dataclass(frozen=True)
class Job:
    study: str
    dataset: str
    method: str
    variant: str
    seed: int
    overrides: str = "{}"  # JSON: {"train": {...}, "cmapss": {...}, "azure": {...}}

    @property
    def path(self) -> Path:
        return (
            results_root()
            / "runs"
            / self.study
            / self.variant
            / f"{self.method}_seed{self.seed}.json"
        )


def _job(study: str, dataset: str, method: str, variant: str, seed: int, **sections: dict) -> Job:
    return Job(study, dataset, method, variant, seed, json.dumps(sections, sort_keys=True))


def _method_overrides(method: str) -> dict[str, Any]:
    if method == "fedavg":
        return {"finetune_epochs": FT_EPOCHS}
    if method == "fedprox":
        return {"mu": FEDPROX_MU}
    return {}


def _main(dataset: str) -> Callable[[ExperimentConfig, tuple[int, ...]], list[Job]]:
    def build(cfg: ExperimentConfig, seeds: tuple[int, ...]) -> list[Job]:
        return [
            _job(f"{dataset}_main", dataset, m, "default", s, train=_method_overrides(m))
            for s in seeds
            for m in METHODS
        ]

    return build


def _dp(dataset: str, method: str) -> Callable[[ExperimentConfig, tuple[int, ...]], list[Job]]:
    """DP sweep on the dataset's best non-private strategy (FedProx on Azure, where
    FedAvg collapses under label skew)."""

    def build(cfg: ExperimentConfig, seeds: tuple[int, ...]) -> list[Job]:
        layouts: dict[str, dict[str, Any]] = {"3clients": {}}
        if dataset == "cmapss":
            layouts["12clients"] = {"partition": "split", "n_clients": 12}
        train = {"dp_clip": DP_CLIP, "secure_aggregation": True} | _method_overrides(method)
        train.pop("finetune_epochs", None)
        return [
            _job(
                f"{dataset}_dp",
                dataset,
                method,
                f"{layout}_sigma{sigma}",
                s,
                train=train | {"dp_noise_multiplier": sigma},
                **({dataset: data} if data else {}),
            )
            for layout, data in layouts.items()
            for sigma in DP_SIGMAS
            for s in seeds
        ]

    return build


def _cmapss_scale(cfg: ExperimentConfig, seeds: tuple[int, ...]) -> list[Job]:
    return [
        _job(
            "cmapss_scale",
            "cmapss",
            "fedavg",
            f"{n}clients",
            s,
            cmapss={"partition": "split", "n_clients": n},
        )
        for n in (6, 12)  # 3 factories = cmapss_main/fedavg (merged by the report)
        for s in seeds
    ]


def _cmapss_hetero(cfg: ExperimentConfig, seeds: tuple[int, ...]) -> list[Job]:
    return [
        _job(
            "cmapss_hetero",
            "cmapss",
            m,
            f"alpha{alpha}",
            s,
            cmapss={"partition": "dirichlet", "n_clients": 6, "alpha": alpha},
            train=_method_overrides(m) if m == "fedprox" else {},
        )
        for alpha in (0.1, 1.0, 100.0)
        for m in ("fedavg", "fedprox")
        for s in seeds
    ]


def _cmapss_comm(cfg: ExperimentConfig, seeds: tuple[int, ...]) -> list[Job]:
    budget = cfg.train.rounds * cfg.train.local_epochs
    return [
        _job(
            "cmapss_comm",
            "cmapss",
            "fedavg",
            f"E{e}",
            s,
            train={"local_epochs": e, "rounds": budget // e},
        )
        for e in (2, 5)  # E=1 is cmapss_main/fedavg (merged by the report)
        for s in seeds
    ]


def _cmapss_ablation(cfg: ExperimentConfig, seeds: tuple[int, ...]) -> list[Job]:
    return [
        _job(
            "cmapss_ablation", "cmapss", m, "no_condition_norm", s, cmapss={"condition_norm": False}
        )
        for m in ("centralized", "fedavg")
        for s in seeds
    ]


STUDIES: dict[
    str, tuple[Callable[[ExperimentConfig, tuple[int, ...]], list[Job]], tuple[int, ...]]
] = {
    "cmapss_main": (_main("cmapss"), SEEDS),
    "cmapss_ablation": (_cmapss_ablation, SWEEP_SEEDS),
    "cmapss_dp": (_dp("cmapss", "fedavg"), SWEEP_SEEDS),
    "cmapss_scale": (_cmapss_scale, SWEEP_SEEDS),
    "cmapss_hetero": (_cmapss_hetero, SWEEP_SEEDS),
    "cmapss_comm": (_cmapss_comm, SWEEP_SEEDS),
    "azure_main": (_main("azure"), SEEDS),
    "azure_dp": (_dp("azure", "fedprox"), SWEEP_SEEDS),
}


def resolve(job: Job, base: ExperimentConfig) -> ExperimentConfig:
    sections = json.loads(job.overrides)
    return ExperimentConfig(
        train=replace(base.train, **sections.get("train", {})),
        cmapss=replace(base.cmapss, **sections.get("cmapss", {})),
        azure=replace(base.azure, **sections.get("azure", {})),
    )


def execute(
    job: Job, config_path: str | None = None, threads: int = 2, force: bool = False
) -> Path | None:
    """Run one job and write its record. Returns ``None`` if the record appeared in
    the meantime (another runner sharing the queue finished it first)."""
    if job.path.exists() and not force:
        return None
    torch.set_num_threads(threads)
    cfg = resolve(job, load_config(config_path))
    set_seed(job.seed)
    if job.dataset == "cmapss":
        setup = cmapss.prepare(cfg.cmapss, job.seed)
    else:
        setup = azure.prepare(cfg.azure, job.seed)
    record, state = run_method(setup, job.method, cfg.train, job.seed)
    record.update(
        study=job.study,
        variant=job.variant,
        dataset=job.dataset,
        overrides=json.loads(job.overrides),
        device=str(device()),
    )
    save_json(job.path, record)
    if state is not None:
        torch.save(state, job.path.with_suffix(".pt"))  # git-ignored; reused by `fedkg explain`
    return job.path


def jobs_for(study: str, cfg: ExperimentConfig, seeds: tuple[int, ...] | None = None) -> list[Job]:
    build, default_seeds = STUDIES[study]
    return build(cfg, seeds or default_seeds)


def run_jobs(
    jobs: list[Job],
    config_path: str | None,
    workers: int,
    force: bool = False,
    reverse: bool = False,
) -> None:
    """Run jobs in parallel; finished jobs are skipped, so runs are resumable and
    several runners (e.g. one on the GPU, one with ``reverse`` on the CPU) can
    share one queue."""
    pending = [j for j in jobs if force or not j.path.exists()]
    if reverse:
        pending.reverse()
    log.info(
        "%d jobs, %d already done, %d to run", len(jobs), len(jobs) - len(pending), len(pending)
    )
    if not pending:
        return
    if workers <= 1:
        for job in pending:
            log.info("running %s/%s/%s seed=%d", job.study, job.variant, job.method, job.seed)
            execute(job, config_path, threads=os.cpu_count() or 1, force=force)
        return
    threads = max(1, (os.cpu_count() or 2) // workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(execute, job, config_path, threads, force): job for job in pending}
        for done, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                status = "done" if future.result() is not None else "skipped (done elsewhere)"
                log.info(
                    "[%d/%d] %s %s/%s/%s seed=%d",
                    done,
                    len(pending),
                    status,
                    job.study,
                    job.variant,
                    job.method,
                    job.seed,
                )
            except Exception:
                log.exception("job failed: %s", job)
