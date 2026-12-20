# ade-detect

[![CI](https://github.com/yuchun90/Detecting-adverse-drug-effect-/actions/workflows/ci.yml/badge.svg)](https://github.com/yuchun90/Detecting-adverse-drug-effect-/actions/workflows/ci.yml)

Sentence-level detection of adverse drug events (ADEs) in biomedical abstracts, taken from a
benchmark to a containerized prediction service.

A fine-tuned **PubMedBERT** reaches **F1 0.881** on a held-out test set, against 0.668 for a
TF-IDF baseline and 0.789 for zero-shot **Gemini 3.6 Flash**. Its probabilities are calibrated,
and a three-way triage handles **96% of sentences automatically**, sending 3.7% to human review.
The model is served through a FastAPI app in a Docker image whose predictions match the training
run to the last decimal.

## Results

Test set: 4,195 sentences from 602 abstracts. Intervals are 95% bootstrap CIs that resample
whole abstracts (PMIDs), because sentences from the same abstract are correlated.

| Model | Threshold | Precision | Recall | F1 (95% CI) |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.531 (tuned on val) | 0.611 | 0.737 | 0.668 (0.637–0.695) |
| Gemini 3.6 Flash, zero-shot | 0.5 (0/1 answers) | 0.667 | 0.967 | 0.789 (0.763–0.813) |
| **PubMedBERT, fine-tuned** | 0.730 (tuned on val) | **0.850** | 0.914 | **0.881 (0.862–0.899)** |

**PubMedBERT does not win by being stricter.** Gemini has higher recall at its own operating
point. When PubMedBERT's threshold is moved (on validation data only) to match Gemini's recall,
the paired bootstrap shows:

| Metric (test) | PubMedBERT | Gemini | Difference (95% CI) |
|---|---|---|---|
| Recall | 0.950 | 0.967 | −0.018 (−0.036 to 0.000) |
| Precision | 0.809 | 0.667 | **+0.142 (+0.112 to +0.173)** |

At about the same recall, Gemini makes roughly 14 more false alarms per 100 positive calls.

## From scores to decisions

**Calibration.** PubMedBERT was overconfident. Temperature scaling fitted on validation
(T = 1.95) leaves every decision unchanged and lowers test log loss from 0.207 to 0.146
(ECE 0.043 → 0.034). The 0.5–0.9 range is still overestimated, which a one-parameter method
cannot fix.

**Triage.** Two bounds are chosen on validation from two requirements: at most 2% ADEs among
auto-rejected sentences, and at least 90% precision among auto-flagged ones.

| Zone (calibrated probability) | Share of test sentences | Actual ADE rate |
|---|---|---|
| `NOT_ADR` (< 0.474) | 77.3% | 1.9% |
| `REVIEW` (0.474–0.899) | 3.7% | 43.6% |
| `ADR` (≥ 0.899) | 19.0% | 91.1% |

Both requirements, set on validation, still hold on test. Note the trade-off: the auto-reject
zone is large, so its 1.9% amounts to about 7% of all test ADEs (62 of 856).

## How it fits together

```mermaid
flowchart LR
    raw[ADE-Corpus-V2<br/>raw files] --> prep[ade prepare<br/>dedup, PMID-grouped split]
    prep --> train[ade train<br/>TF-IDF / PubMedBERT / Gemini]
    train --> runs[(runs/<br/>immutable)]
    runs --> eval[ade compare · ade pair]
    runs --> cal[ade calibrate]
    cal --> bundle[ade bundle<br/>model + T + triage bounds]
    bundle --> pred[Predictor]
    pred --> cli[ade predict]
    pred --> api[FastAPI]
    api --> docker[Docker image]
```

## Quickstart

Requires Python 3.10+. Developed on WSL Ubuntu.

```bash
git clone https://github.com/yuchun90/Detecting-adverse-drug-effect-.git ade-detect
cd ade-detect
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,encoder,llm,serve]"
pytest
```

**Data.** Download the two raw files (they keep the PubMed IDs that the Hugging Face copy drops):

```bash
mkdir -p data/raw && cd data/raw
BASE=https://raw.githubusercontent.com/trunghlt/AdverseDrugReaction/master/ADE-Corpus-V2
curl -sSfLO $BASE/DRUG-AE.rel
curl -sSfLO $BASE/ADE-NEG.txt
cd ../..
ade prepare configs/base.yaml
```

**Train and evaluate.** Each run writes a new folder under `runs/`.

```bash
ade train configs/tfidf_lr.yaml
ade train configs/pubmedbert.yaml          # slow on CPU; a GPU is used if available
cp .env.example .env                        # add GEMINI_API_KEY; never commit .env
ade train configs/gemini.yaml               # calls a paid API (about US$5 for val + test)
ade compare runs/*
ade pair runs/<pubmedbert-run> runs/<gemini-run>
```

**Package and serve.**

```bash
ade calibrate runs/<pubmedbert-run>
ade bundle runs/<pubmedbert-run> --out bundles/pubmedbert_v1
ade predict bundles/pubmedbert_v1 "Severe rash developed after starting carbamazepine."
ade serve bundles/pubmedbert_v1             # http://127.0.0.1:8000/docs
```

**Docker.**

```bash
docker build -t ade-detect:v1 --label git_commit=$(git rev-parse HEAD) .
docker run --rm -d -p 8000:8000 --name ade ade-detect:v1
```

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check (also used by the Docker `HEALTHCHECK`) |
| `GET` | `/info` | Which bundle is serving: source run, git commit, temperature, bounds |
| `POST` | `/predict` | Classify 1–64 sentences (at most 2,000 characters each) |

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sentences": ["Severe rash developed after starting carbamazepine.",
                     "The patient was treated with carbamazepine for epilepsy."]}'
```

```json
{"model": "20261210-014549_pubmedbert",
 "predictions": [
   {"text": "Severe rash developed after starting carbamazepine.", "prob": 0.962310015391235, "decision": "ADR", "label": 1},
   {"text": "The patient was treated with carbamazepine for epilepsy.", "prob": 0.02378499927968171, "decision": "NOT_ADR", "label": 0}]}
```

`decision` is the triage output. `label` applies the single F1-tuned threshold and matches the
results table. Malformed requests are rejected with 422 before they reach the model.

## Design decisions

- **Deduplicate before splitting.** The positive file has one row per drug–effect pair. 37% of its
  6,821 rows repeat a sentence already listed, which would inflate prevalence and leak duplicates
  across splits. Data are rebuilt as 20,960 unique sentences (20.4% ADE).
- **Split by abstract, not by sentence.** `StratifiedGroupKFold` on PMID (72/8/20) keeps every
  abstract in one split; a leakage check fails the pipeline otherwise.
- **Every decision uses validation only.** Thresholds, the temperature, the recall-matched
  threshold and the triage bounds are all chosen on validation and applied unchanged to test.
- **Provenance everywhere.** `manifest.json`, each run and each bundle record raw-file SHA-256s,
  split fingerprints and the git commit (flagged `-dirty` if code was uncommitted).
- **Immutable artifacts.** Run folders and bundles are never overwritten; calibration and
  comparisons are written to `reports/`.
- **No training–serving skew.** Serving reads `max_length`, temperature and bounds from the
  bundle; re-scoring 64 validation sentences through the `Predictor` matches the saved training
  probabilities to within 2.2e-6, and the container matches local inference exactly.
- **LLM calls are cached and fail fast.** Responses are cached in SQLite, retryable errors use
  exponential backoff with jitter, and billing or auth errors stop the run immediately.
- **Lean, non-root container.** CPU-only torch, layers ordered from least to most frequently
  changed, the model copied with `--chown` to a non-root user, and a build-time `test -r` check.

## Project layout

```
configs/      YAML configs (validated with pydantic; support inheritance and --set overrides)
prompts/      zero-shot prompt for the LLM
src/ade/      data, prepare, train, metrics, compare, pair, calibration, bundle, predict, api, cli
src/ade/models/   tfidf.py, encoder.py, llm.py (one fit / predict_proba / save interface)
tests/        pytest suite on a synthetic corpus; tiny BERT for encoder and Predictor tests
Dockerfile, .dockerignore
```

## Limitations

- One corpus (ADE-Corpus-V2, case-report abstracts); performance on clinical notes or social
  media is untested.
- Sentence-level labels only; no extraction of which drug caused which effect.
- One training seed per model; the CIs reflect test-set sampling, not training variance.
- The triage rule controls the ADE rate inside the auto-reject zone, not the share of all ADEs
  that are auto-rejected (about 7% here).
- Served locally and in Docker; no cloud deployment or production monitoring yet.

## Data and acknowledgements

Data: ADE-Corpus-V2 (Gurulingappa et al., 2012, *Journal of Biomedical Informatics* 45(5):
885–892), raw files from
[trunghlt/AdverseDrugReaction](https://github.com/trunghlt/AdverseDrugReaction).

This repository re-engineers a group course project from *NLP in the Health Sciences* at Johns
Hopkins University, "Benchmarking Transformer Models and LLMs for Adverse Drug Event Detection",
into a reproducible pipeline and service.

