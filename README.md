# Beyond the Stage

**Applied Machine Learning & Predictive Audience Intelligence**

Master's thesis — Ștefania Iriza, Politehnica University Timișoara, June 2025.

This portfolio preserves the research methodology and includes a simplified reconstructed chronological 2022 baseline. It is not a reproduction of the original 2025 training code, which is unavailable.

## Research

The thesis combined historical results, audience sentiment (Reddit/PRAW and VADER), fan and specialist polls, odds, running order and contextual features. It used Gradient Boosting, GridSearchCV, MinMaxScaler, temperature-scaled softmax and a Streamlit interface.

| Evaluation | Spearman | Mean absolute rank error |
|---|---:|---:|
| 2025 thesis (author-reported, not independently reproduced) | 0.71 | 4.25 |
| Reconstructed 2022 baseline (local execution, 25 matched entries) | 0.249 | 7.32 |

These are different experiments and are not directly comparable. Neither establishes prospective predictive accuracy. Softmax scores are relative scores, not calibrated winning probabilities.

## Architecture

```mermaid
flowchart TD
 A[Local CSV data] --> B[Normalize countries and split by year]
 B --> C[Select running order and sentiment]
 C --> D[Imputation and Gradient Boosting]
 D --> E[Grouped cross-validation and prediction]
 E --> F[Rank evaluation and Streamlit dashboard]
```

See [research methodology](docs/README.md) for the original thesis workflow.

## Run locally

Python 3.10+ recommended.

```bash
python -m venv .venv
# Activate the virtual environment for your OS
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.model --data-dir data
streamlit run app.py
```

Copy original input CSVs into data/ as described in [data/README.md](data/README.md). They are intentionally not distributed because provenance and redistribution permissions have not been verified. Tests do not require these files. The Streamlit UI was not browser-tested.

## Engineering notes

- Training rows dated 2022 or later are excluded from the reconstructed 2022 experiment; the historical file unexpectedly includes 2022 rows.
- Imputation is fitted inside the cross-validation pipeline; folds are grouped by year, but are not forward-chaining folds.
- The reduced feature set avoids mixing incompatible odds and poll scales and removes outcome-derived country bias features.
- Historical sentiment values and collection timestamps have not been verified; retrospective results are exploratory only.
- The Reddit script uses environment variables and exports aggregate sentiment only. Its historical search window does not guarantee pre-contest comments. It was not run against Reddit.
- No raw Reddit comments or API secrets are distributed.

## Data attribution and limitations

The thesis cites [Spijkervet/eurovision-dataset](https://github.com/Spijkervet/eurovision-dataset), Eurovision, Eurovisionworld, WiwiBloggs, INFE, MyEurovisionScoreboard and Reddit. Verify each source's terms and the origin of derived feature values before redistribution. The model does not directly analyze music, vocal performance or staging. The original thesis discusses these limitations and manual feature collection.

## Roadmap (not implemented)

Reproduce the 2025 model from original source, audit data provenance and temporal cutoffs, add forward-chaining validation and odds-only baselines, then consider FastAPI, LLM tool calling, MCP and RAG.
