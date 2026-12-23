# FedKG-Maint

**Privacy-preserving predictive maintenance with federated learning and knowledge-graph-grounded LLM explanations.**

Several factories learn one failure-prediction model without sharing raw data. A
maintenance knowledge graph and a local LLM then explain each prediction, citing the
model evidence and the graph facts. The framework is evaluated on NASA C-MAPSS (remaining
useful life) and Microsoft Azure PdM (component failure within 24 h), each with a
**held-out factory that never takes part in training**.

```text
             ┌──────────── factory k (never shares data) ────────────┐
 raw data ─► │ local scaler ─► windows/features ─► local training     │
             │        │                               │ Δw (clipped,   │
             │        └─► local KG (mined facts)      │ noised, masked)│
             └────────────────────────────────────────┼───────────────┘
                                                       ▼
                      server: secure aggregation ─► FedAvg / FedProx ─► global model
                                                       │
 prediction ─► Integrated Gradients (evidence) ─► KG retrieval [F1..Fn] ─► LLM ─► cited explanation
```

## What is implemented (brief step → module)

| Brief step | Implementation |
|---|---|
| 1 Data & factories | C-MAPSS FD001/FD002/FD003 = factories, **FD004 held out**; Azure machine models model1/3/4 = factories, **model2 held out** (`data/`, `experiments/{cmapss,azure}.py`) |
| 2 Preprocessing | per-factory, **per-operating-condition** z-normalisation; **federated sensor vote** drops uninformative sensors (only 1 bit per sensor leaves a site); RUL windows (30 cycles, cap 125); Azure rolling telemetry/error/maintenance features, chronological splits (`data/cmapss.py`, `data/features.py`, `data/azure.py`) |
| 3 Knowledge graph | shared ontology with typed relations (`kg/schema.py`), literature domain facts with sources (`kg/domain.py`), per-factory graphs mined from local records: symptoms, error→failure lift, repair actions (`kg/builder.py`), retrieval with stable fact IDs (`kg/retrieval.py`) |
| 4 Federated learning | LSTM (C-MAPSS) / MLP (Azure); **FedAvg, FedProx, FedAvg+fine-tuning** vs **local-only** and **centralised** (`federated/`) |
| 5 Privacy | **client-level DP** (clip + Gaussian noise, Rényi-DP accountant), **secure aggregation** (pairwise masking in ℤ₂⁶⁴), **membership-inference** audit (`federated/privacy.py`) |
| 6 LLM explanations | Integrated Gradients evidence + KG facts → local LLM (Ollama, `qwen2.5:3b`), compared with *LLM without KG* and *template without LLM*; automatic hallucination / citation / faithfulness / action checks (`explain/`) |
| 7 Evaluation | RMSE + NASA score, PR-AUC + F1; communication cost; number of factories; heterogeneity (Dirichlet α); ablations; 5 seeds, paired tests with Holm correction (`eval/`, `experiments/runner.py`, `report.py`) |

## Quick start

```bash
uv sync                          # Python ≥ 3.11; uses the Apple GPU (MPS) or CUDA when present
./scripts/download_data.sh       # C-MAPSS from NASA, Azure via Kaggle CLI (see data/README.md)

uv run pytest                    # unit tests (synthetic data, ~10 s)
uv run pytest -m data            # integration tests on the real datasets

uv run fedkg --config configs/quick.toml train --dataset cmapss --method fedavg  # smoke test, < 1 min
uv run fedkg describe            # per-factory statistics (non-IID evidence)
uv run fedkg train --dataset cmapss --method fedavg     # one run, printed as JSON
uv run fedkg run --list          # the studies behind the reported results
uv run fedkg run all --workers 3 # all 121 runs (resumable; ~2–3 h on an M3)
uv run fedkg explain --dataset cmapss -n 30             # needs `ollama serve` + `ollama pull qwen2.5:3b`
uv run fedkg explain --dataset azure -n 30
uv run fedkg report              # results/tables/RESULTS_TABLES.md + results/figures/*.png
```

The LLM answers are cached in `results/explanations/*_raw_cache.jsonl`, so `fedkg explain` replays
offline. Set `FEDKG_DEVICE=cpu` to force CPU and `FEDKG_DATA_DIR` / `FEDKG_RESULTS_DIR` to move data
or results.

## Results

Five seeds for the main comparisons, three for the sweeps; RMSE is in cycles.

- **New-factory generalisation (C-MAPSS).** On the never-trained FD004 site, FedAvg reaches
  RMSE **17.40** against **23.90** for local-only training (Holm-corrected p = 0.0010).
  Centralised training on pooled raw data reaches 18.32; a constant predictor scores 43.25.
- **Label skew (Azure).** Two factories never saw a comp3 failure. FedAvg collapses (held-out
  PR-AUC 0.681); FedProx fixes it (**0.986**, centralised 0.997).
- **Preprocessing matters most.** Without per-operating-condition normalisation, FedAvg's
  held-out RMSE goes from 17.14 to 37.51.
- **Privacy.** Client-level DP at a meaningful ε (10.4) is worse than the constant predictor
  with 3 or 12 factories. More factories tolerate far more noise; clipping alone is free.
- **Explanations.** With KG facts, 0.90 (C-MAPSS) and 1.00 (Azure) of the LLM's recommended
  actions are KG-correct, against 0.00 and 0.40 without. Invented entities are rare either way.

Full tables, figures and discussion: **[docs/RESULTS.md](docs/RESULTS.md)**. Every number there
comes from the generated [`results/tables/RESULTS_TABLES.md`](results/tables/RESULTS_TABLES.md).
Design rationale and likely questions: **[docs/DISCUSSION_NOTES.md](docs/DISCUSSION_NOTES.md)**.

## Layout

```text
src/fedkg_maint/
  config.py  tasks.py  models.py  report.py  cli.py  utils.py
  data/         base.py  cmapss.py  azure.py  features.py  partition.py
  federated/    client.py  server.py  privacy.py  baselines.py
  kg/           schema.py  domain.py  builder.py  retrieval.py
  explain/      attribution.py  llm.py  evaluate.py
  eval/         metrics.py  stats.py
  experiments/  common.py  cmapss.py  azure.py  runner.py  explain.py
configs/        quick.toml (smoke-test overrides; defaults live in config.py)
scripts/        download_data.sh (fetch + checksum-verify the datasets)
tests/          unit tests (synthetic) + integration tests (-m data)
results/        runs/ (per-run JSON), tables/, figures/, kg/, explanations/
```
