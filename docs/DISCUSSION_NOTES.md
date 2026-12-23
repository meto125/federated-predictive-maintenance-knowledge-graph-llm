# Discussion notes: design rationale, threats to validity, likely questions

These notes explain *why* the framework is built the way it is, so each choice can be
defended. The numbers live in [RESULTS.md](RESULTS.md).

---

## 1. The system in one paragraph

Each simulated factory keeps its raw telemetry, labels and preprocessing statistics on site.
It trains the shared model locally and sends back only a parameter update. Under privacy mode
that update is clipped, noised and cryptographically masked. The server aggregates the updates
(FedAvg or FedProx) and broadcasts the new global model. A factory never shares its data, but it
can explain any prediction:
1. Integrated Gradients turns the prediction into *model evidence* (which sensors drove it, and
   in which direction).
2. The factory's *local knowledge graph* supplies the relevant facts: which component a failure
   mode affects, which symptoms and error codes preceded past failures, and which actions fixed
   them. These facts are mined from its own records and enriched with literature knowledge.
3. A local LLM writes the explanation and must cite every claim as `[E#]` (evidence) or `[F#]`
   (fact).

## 2. What crosses the network, and what does not

| Leaves a factory | Stays inside |
|---|---|
| parameter update Δw (float vector; masked under SecAgg) | raw sensor rows, labels, timestamps |
| number of training samples nᵢ (FedAvg weight) | normalisation means/stds (per condition) |
| one validation-loss number per round (model selection) | validation split, class weights |
| one decision threshold (Azure F1 tuning) | local KG statistics (lifts, symptom strengths, failure counts) |
| one informative/uninformative bit per sensor (feature vote) | LLM prompts and explanations |

The shared, public part is the **schema**. It covers the column layout, the six C-MAPSS
operating regimes (simulator constants), sensor semantics, the KG ontology, and the literature
domain facts.

## 3. Design decisions and why

**Factories and the held-out site.**
- C-MAPSS: FD001, FD002 and FD003 are the training factories; FD004 is never trained on.
- FD004 has six operating conditions *and* two fault modes. No single training factory has
  both: FD002 has the conditions, FD003 has the fault modes. So the held-out test measures
  whether federation combines complementary knowledge.
- Azure: machine models are natural sites. model2 is held out because, like model1, it has
  comp3 failures. model3 and model4 never had one, which creates real label skew.

**Per-operating-condition normalisation** (`data/cmapss.py::ConditionScaler`).
- Sensor levels in FD002/FD004 depend on the flight regime far more than on wear.
- Without condition normalisation, a single scaler fitted on one-condition data (FD001) turned
  FD004 readings into z-scores in the thousands. That produced an RMSE of **9,112,840** in the
  previous version of this repo.
- The regime is identified from the three settings, by nearest public regime centre, and each
  factory computes its own per-regime statistics. The ablation in RESULTS shows the effect.

**Federated sensor selection** (`data/features.py`).
- The brief asks to drop constant or uninformative sensors, but FL needs one common input
  layout.
- Each site votes one bit per sensor: is it not quantised within a regime, and does
  |corr(sensor, RUL)| ≥ 0.2? The server keeps the sensors with a majority of votes.
- Result: exactly the 14 sensors used in the literature.
- FD003 votes *against* BPR and the two coolant bleeds (W31, W32), because its two fault modes
  move them in opposite directions. Heterogeneity is visible even in one bit per sensor.

**Targets and protocol.**
- RUL is capped at 125 cycles (piecewise-linear target, Heimes 2008): early-life degradation is
  not observable.
- Windows are 30 cycles long; test engines shorter than 30 cycles are edge-padded.
- Final scores use the **official test trajectories** (last window per engine) and the
  official RUL files, so the numbers are comparable to the literature.
- Validation = 20% of each factory's training engines, split by engine so there is no
  window-level leakage.
- Azure uses chronological splits (train to Aug, validation Sep–Oct, test Nov–Dec), with a
  24 h gap so labels never look across a boundary.

**Fair comparison.**
- Every method gets the same local compute: R rounds × E local epochs = epochs for local-only
  and centralised.
- Every method is scored on the same test engines: each holder evaluates its model on its own
  test set, and the metrics are pooled.
- Model selection uses validation loss: the best epoch for standalone training, and the best
  round for FL, using the clients' reported validation losses.
- Hyperparameters are the same for all methods and not tuned per method (Adam 1e-3, batch 256,
  LSTM 2×64). This is fair, but not optimal for any one method.

**The centralised reference** pools raw data and fits *one* scaler on the pool. It is the
privacy-violating upper reference the brief asks for.

**Why FedProx matters here.**
- On Azure, two of the three factories never saw a comp3 failure.
- With Adam, a parameter whose local gradient is almost zero still moves by about the learning
  rate per step, because Adam normalises step sizes.
- So every round, model3 and model4 drag the comp3 output down, and FedAvg suppresses comp3 at
  model1 and at the held-out model2.
- FedProx's proximal term μ/2‖w − w_global‖² dominates exactly those near-zero-gradient
  coordinates and anchors them. This is the classic client-drift problem FedProx was designed
  for, observed on real label skew.

**Personalisation (FedAvg + FT).** Each factory fine-tunes the global model for 5 epochs on its
own data and keeps the result only if its validation loss improves. The held-out site has no
labels, so it uses the global model.

**Held-out site onboarding.** The new site fits its normalisation statistics on its own
*unlabelled* history and uses the server's decision threshold. That is all it needs from
itself; no labels are used.

## 4. Privacy (brief step 5)

**Threat model.** The server is honest-but-curious: it follows the protocol but would like to
learn about a factory's data. Clients are honest. No outside party sees the traffic (assume TLS).

**Mechanisms.**
1. **Secure aggregation** (`privacy.py`).
   - Each update is fixed-point encoded into ℤ₂⁶⁴.
   - Every pair of clients shares a pseudo-random mask that one adds and the other subtracts.
   - The server sees uniformly random uploads; only their sum is meaningful. A test checks that
     the masked sum equals the plain sum (to 1e-6) and that an individual upload is uncorrelated
     with its update.
   - Simplifications: pair seeds come from a trusted RNG instead of Diffie–Hellman, and there is
     no dropout recovery. Bonawitz et al. (2017) handle both with secret sharing.
2. **Client-level DP** (DP-FedAvg, McMahan et al. 2018).
   - Each update is clipped to L2 ≤ C (C = 1.0). That is roughly the median update norm once
     training settles; the large early-round updates (norms of about 3–5) are clipped.
   - Each client adds N(0, σ²C²/m). The *sum* therefore carries N(0, σ²C²), so one factory's
     whole contribution is hidden.
   - Distributed noise is safe only because SecAgg hides individual noisy updates.
   - A Rényi-DP accountant gives ε at δ = 1e-5 over 30 rounds with full participation: no
     subsampling amplification is claimed.
   - Under DP the released model is the **last** round. Picking the best round from validation
     losses would spend budget that is not accounted for.
3. **Membership-inference audit.**
   - A loss-threshold attack (Yeom et al. 2018) against the released model compares training
     engines with validation engines of the same factories.
   - AUC 0.5 means no measurable leakage.

**Main finding.**
- With 3 factories, client-level DP at a *meaningful* ε (single digits) destroys utility: the
  noise must hide a whole factory.
- The signal-to-noise ratio of the aggregate scales like m / (σ√d), for m clients and d ≈ 55k
  parameters.
- More factories help: compare the 3- and 12-factory curves in RESULTS.
- Client-level DP is designed for cross-device FL with thousands of clients. In cross-silo
  settings the natural privacy unit is usually the *record*: one engine, one machine-day. That
  calls for DP-SGD inside each factory. It is the recommended next step and is not implemented
  here.

**What can still leak** (and what the framework does or doesn't do about it):

| Channel | Risk | Status |
|---|---|---|
| Model updates | Gradient inversion can reconstruct training inputs (Zhu et al. 2019), which is easier for small batches and shallow models | SecAgg hides individual updates; DP bounds what the aggregate reveals |
| Released model | Membership inference, property inference | MIA measured. Centralised training overfits and leaks most |
| Update structure | **Label skew is visible.** A client that never saw comp3 failures always pushes the comp3 output down; its update reveals what it has *not* experienced | Hidden by SecAgg from the server, but not from the final model |
| Sample counts nᵢ | Reveal factory size and production volume | Uniform weights under DP; could be hidden with SecAgg |
| Validation loss, threshold | Reveal how hard a factory's data is, and its alarm calibration | One scalar per round, not accounted in ε (stated limitation) |
| Sensor vote bits | Reveal fleet properties. FD003's vote exposes that it has two fault modes | Coarse but not private; could be computed under SecAgg |
| Local KG, if it were shared | Failure counts per machine, error→failure lifts and repair rates are reliability and business intelligence (warranty, supplier quality) | **Local KGs are never shared**; only the schema and literature facts are common. A federated KG would need SecAgg / DP on the counts |
| LLM explanations | Quote local statistics | Generated and kept on site |

## 5. Knowledge graph (brief step 3)

- **Ontology** (`kg/schema.py`).
  - Entity types: Machine, MachineModel, Component, Sensor, ErrorCode, FailureMode,
    MaintenanceAction, OperatingCondition.
  - Every relation has a typed signature, e.g. `MONITORS: Sensor → Component` and
    `PRECEDES: ErrorCode → FailureMode`. Writes that violate it are rejected.
  - Every fact carries a `source` for provenance.
- **Domain facts** (`kg/domain.py`).
  - C-MAPSS sensor→module links follow from the measurement location in Saxena et al. (2008),
    Table 2. For example, T30 is the HPC outlet temperature, so it MONITORS the HPC.
  - The two fault modes come from the dataset readme.
  - Repair actions are deliberately generic MRO practice: borescope inspection, compressor wash,
    module overhaul, fan-blade inspection and repair.
  - Azure's only action in the data is component replacement.
- **Local mining** (`kg/builder.py`). Each factory mines its own records, using only the
  training period:
  - C-MAPSS: symptoms are sensors whose condition-normalised value correlates with RUL, with a
    direction and strength.
  - Azure:
    - error codes over-represented in the 24 h before a failure (support, confidence, lift);
    - telemetry shifts before failures;
    - repair share from the maintenance log;
    - per-machine failure history.
  - Example: the mined graph recovers error1→comp1 (lift ≈ 32), error5→comp4 (lift ≈ 78), and
    volt↑→comp1, rotate↓→comp2, pressure↑→comp3, vibration↑→comp4.
- **Retrieval** (`kg/retrieval.py`).
  - Seeds: the predicted failure mode(s) and the entities behind the top-attributed inputs.
  - Expansion is one hop along AFFECTS / MITIGATED_BY / HAS_SYMPTOM / PRECEDES / MONITORS.
  - Ordering is deterministic and actions are never cut, which gives stable IDs F1…Fn.

## 6. Explanations (brief step 6)

- **Evidence**: Integrated Gradients (32 steps) against an all-zeros baseline, which after
  local normalisation means "every input at this factory's normal level". Completeness is
  unit-tested: the attributions sum to f(x) − f(baseline).
- **Three conditions** on the same predictions:
  - LLM + KG facts, which must cite facts and copy actions verbatim;
  - LLM with evidence only (it may use general knowledge);
  - a template with no LLM.
- **Automatic checks** (`explain/evaluate.py`). The reference for every condition is the same:
  evidence + retrieved facts.
  - *Unsupported-entity rate*: components, sensors, error codes, failure modes, actions, and a
    list of plausible out-of-KG maintenance terms (bearing, lubrication, filter, …) that appear
    without support.
  - *Citation validity*: cited IDs that exist.
  - *Faithfulness*: the RUL number, or the component plus probability, is restated correctly.
  - *KG-correct actions*: recommended actions that match a MITIGATED_BY fact.
  - Paired Wilcoxon and exact McNemar tests between conditions.
- **Typical failure without the KG**: "Replace the Ps30 sensor". The LLM treats the *symptom*
  sensor as the faulty part. The lexicon check cannot see this, because Ps30 is a supported
  entity; the action check does.
- **Typical failure with the KG**: when the strongest evidence is T24 (LPC outlet temperature),
  the LLM sometimes recommends "Inspect the LPC". That follows the sensor's location instead of
  the failure mode's listed actions. Constrained decoding over the KG action list would remove
  it.
- **Honest reading of the result.** Even without the KG, the small LLM rarely invents
  components or sensors: the prompt hands it structured evidence, and temperature 0 keeps it
  close to that evidence. The KG's measurable effect is on the *actions*. Without facts the LLM
  improvises plausible but unsupported maintenance; with facts it copies the documented action.
- **Human evaluation**: `results/explanations/*_human_eval_sheet.csv` holds 20 blinded items
  rated 1–5 for correctness, usefulness and clarity, with a separate answer key. It was
  *prepared but not conducted*; say so if asked.

## 7. Threats to validity and limitations

1. **The factories are simulated.**
   - C-MAPSS is a simulator; its sub-datasets are partitions, not companies.
   - Azure is synthetic and highly separable: one telemetry channel per component jumps before
     failure, so PR-AUC near 1 is easy for a pooled model.
2. **Few clients and seeds**: 3 factories and 5 seeds (3 for the sweeps). Seed-level t-tests
   have low power, which is why p-values are Holm-corrected and effect sizes reported.
3. **Hyperparameters were not tuned** per method. Equal settings are fair but leave performance
   on the table; the LSTM is a solid literature-range baseline, not state of the art.
4. **The DP accounting has stated assumptions**:
   - full participation;
   - the threshold and validation-loss scalars are not accounted;
   - distributed noise assumes honest clients (colluding clients see less noise).
5. **SecAgg is simplified**: there is no key agreement and no dropout handling.
6. **The explanation metrics are lexical.** They catch invented entities and wrong actions, but
   not subtle misreadings (e.g. calling a −3.9σ deviation "slight"). The LLM is small
   (qwen2.5 3B). The human evaluation was not run.
7. **Determinism**:
   - Unit tests run on CPU and are bit-reproducible.
   - Experiments ran on the Apple GPU (MPS), except the Azure DP sweep, which ran on CPU. Each
     run record names its device.
   - MPS kernels are not bitwise deterministic, so a rerun can differ slightly. Every reported
     spread is across seeds.

## 8. Likely questions, short answers

- **FedAvg matches (even slightly beats) centralised training on FD004. How can it?**
  - The difference is not significant, so claim parity, not superiority.
  - The plausible mechanism is normalisation. In the federation every site z-scores with its
    *own* per-condition statistics, which is exactly what the new site does at onboarding.
  - The centralised model learns on pooled statistics, so a new site's inputs are distributed
    differently from its training inputs. Per-site normalisation acts as a cheap form of domain
    alignment.
  - Inside the federation centralised training is still at least as good, as expected.
- **Local-only looks good on its own test set: why federate?**
  - On a factory's *own* test engines, local-only is competitive: same distribution, plenty of
    data (C-MAPSS factories have 80–208 training engines).
  - The gain from federation shows on the **held-out factory**: RMSE drops by about 6.5 cycles,
    and Azure's held-out PR-AUC rises from about 0.80 to 0.99 with FedProx.
  - The in-federation cost concentrates at FD003, the only site with the fan fault mode. One
    federated model is pulled towards the HPC-only majority. Local fine-tuning (FedAvg + FT)
    removes most of that cost, the classic argument for personalised FL.
- **Why does FedAvg fail on Azure while FedProx works?** Label skew plus Adam (§3). The tell-tale
  sign is in the logs: FedAvg's federated validation loss is lowest after round 1 and rises every
  round after. Model selection picks round 1, an almost untrained model.
- **How do you know the factories are non-IID?** Measured, not assumed:
  - different operating-condition counts and fault modes;
  - different sensor votes;
  - JS divergence of source mixtures (1.0 for the natural split);
  - Azure comp3 present at only one training site.
  - The Dirichlet sweep varies the heterogeneity on purpose.
- **Does heterogeneity hurt? Why does FedProx not help on C-MAPSS?**
  - Varying the source mix (Dirichlet α from 0.1 to 100) barely changes in-federation accuracy,
    and FedProx never beats FedAvg there.
  - C-MAPSS factories differ in their *inputs* (regimes, fault modes), which per-condition
    normalisation largely removes. They do not differ in their label sets, the drift FedProx
    targets.
  - Azure, with a missing failure class at two sites, is exactly that case, and there FedProx
    is decisive.
  - The held-out site *does* react: the purer each factory's data, the better the transfer
    (RESULTS §5).
- **How would you cut communication?**
  - More local epochs per round, measured: 5× less traffic for a modest held-out loss.
  - Update compression (quantisation, top-k sparsification). Not implemented; SecAgg needs
    integer encoding anyway, so quantisation fits naturally.
  - Partial participation: `client_fraction` exists in the config but was not studied.
- **What exactly is the held-out site allowed to use?** Its own unlabelled history (for
  normalisation), the global model and the global threshold. No labels, no training.
- **Why is ε so large?** Client-level DP with 3 clients needs enormous noise for small ε (§4).
  The table shows the whole curve, including σ = 3 (ε ≈ 10). The honest conclusion is to use
  record-level DP-SGD in cross-silo settings.
- **Does SecAgg slow things down?** The masking is O(m²·d) cheap integer arithmetic, which is
  negligible here. Communication is identical to plain FedAvg: 2 × m × d × 4 bytes per round.
- **How do you stop the LLM from inventing things?**
  - It sees only cited evidence and facts.
  - It is told to copy actions verbatim.
  - It runs at temperature 0.
  - The output is checked automatically. Unsupported entities, invalid citations and non-KG
    actions are measured, not trusted.
- **Why a small local LLM?** Explanations quote local statistics, so they stay on site. A 3B
  model runs on a laptop GPU and is reproducible (fixed seed, temperature 0). The backend is
  pluggable.
- **Why Integrated Gradients and not SHAP?** IG is exact for differentiable models, cheap (one
  batched forward/backward pass), and satisfies completeness, so the attributions add up to the
  prediction change. SHAP on 30×14 sequences would be expensive and approximate.
- **What would you do with more time?**
  - Record-level DP-SGD.
  - Real secure-aggregation key agreement with dropout handling.
  - A federated KG with DP counts.
  - A GNN over the KG as the predictor.
  - The human evaluation.
  - Per-method hyperparameter tuning.

## 9. What changed from the previous version of this repository

The previous version was a ~400-line NumPy scaffold. An audit found:
- a held-out RMSE of 90, worse than any constant predictor;
- cross-factory RMSEs in the millions, from the scaler bug in §3;
- FedAvg bit-identical to centralised training: full-batch GD with one local step makes them
  the same algorithm;
- no use of the official test sets;
- no Azure data, privacy, KG or LLM.

Everything was rewritten around the protocol above. The only things kept are local
normalisation and FD004 as the held-out site.
