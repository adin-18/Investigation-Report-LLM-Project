# Agentic RAG for Automated Fraud Investigation

An end-to-end pipeline that takes transactions flagged by a fraud model and drafts a short, evidence-grounded investigation report for each one. A retrieval agent finds similar confirmed-fraud cases, an investigation agent writes the report, and a validator checks every claim against the transaction's real data before it is allowed into the report. Built for an MSc Artificial Intelligence dissertation at Brunel University London.

## Context

Fraud analysts receive long ranked lists of flagged transactions and must write up each case by hand. Language models can draft those write-ups, but they tend to invent intent and causes ("this suggests the account was taken over") that the data does not support. In an investigation setting that is worse than writing nothing.

This project asks one question: **does a multi-agent pipeline with retrieval and verification produce more faithful reports than a single prompt to the same model?**

It uses the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) dataset (590,537 transactions, about 3.5% fraud). Most features are anonymised and have no documented meaning, so a good report can only state recorded facts and must never guess what a code stands for.

## Action

1. **Classifier.** Cleaned and merged the raw data into 67 interpretable features (38 numeric, 29 categorical), then compared Logistic Regression, Random Forest and CatBoost with a shared 80/20 split and 5-fold stratified cross-validation. CatBoost was selected.
2. **Out-of-fold scoring.** Every transaction was scored by a model that never saw it during training, producing `flagged_transactions.csv`: 62,869 predicted-fraud transactions, ranked by probability and not truncated to any cutoff.
3. **Case memory.** Built 3,323 historical confirmed-fraud cases that are not in the flagged set (so nothing can retrieve itself), each with a readable narrative and a compact embedding text, stored in MySQL and indexed in ChromaDB with `all-MiniLM-L6-v2`.
4. **Agents** (all using Llama 3.1 8B through Ollama):
   - **Retrieval Agent:** finds the most similar historical cases for a flagged transaction.
   - **Investigation Agent, Pass 1:** summarises the recorded evidence as one factual bullet per category, with no interpretation.
   - **Validator Agent:** Stage 1 checks each claim deterministically against the evidence. Stage 2 uses the LLM to catch interpretation, speculation and causal language.
   - **Investigation Agent, Pass 2:** rewrites only the validated claims into a short narrative. The score, case count and verification note around the narrative are composed in code, not by the model.
   - **Baseline:** a single-prompt agent given the same evidence, used as the comparison point.
5. **Evaluation.** Compared the agentic pipeline against the baseline with RAGAS (faithfulness, answer relevancy, context precision), a paired Wilcoxon test with bootstrap confidence interval and Cohen's d, a FinCEN-informed completeness checklist, and a latency and token analysis.
6. **Web app.** A small Flask app for browsing investigation results stored in MySQL.

## Results

**Classifier comparison** (5-fold CV, seed 42):

| Model | Test AUC | CV AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.8496 | 0.8480 ± 0.0032 | 0.12 | 0.75 | 0.20 |
| Random Forest | 0.9209 | 0.9189 ± 0.0029 | 0.23 | 0.77 | 0.36 |
| **CatBoost (selected)** | **0.9500** | **0.9490 ± 0.0022** | **0.27** | **0.84** | **0.41** |

The out-of-fold AUC (0.9489) matches the CV mean, which confirms no leakage in the scoring. Blanket precision is low because only 3.5% of transactions are fraud, but the ranking is informative: CatBoost holds 95.1% precision in its top 1,000 predictions.

**Agentic pipeline vs single-prompt baseline** (20 flagged transactions):

| Metric | Agentic | Baseline |
|---|---|---|
| Faithfulness (RAGAS, mean) | **0.78** | 0.29 |
| Reports where agentic scored higher | 18 of 20 | 2 of 20 |
| Latency | 3.3 min | 1.1 min |
| Tokens | 1,188 | 664 |

The faithfulness difference is large and statistically clear: Cohen's d = 1.53, Wilcoxon p = 0.0002, and a 95% bootstrap confidence interval for the mean difference of [0.349, 0.619]. The cost is roughly three times the latency and 1.8 times the tokens. Full outputs are in `evaluation/results/`.

## What I learned

- **Verify in code, not by asking the model to check itself.** The strongest gain came from the validator's deterministic Stage 1, where every claim category has its own checker against the real evidence. The LLM is only used for the judgement a rule cannot make, such as spotting interpretation.
- **Retrieval quality depends on what you embed.** The first version of the case narratives opened with an identical sentence, so all embeddings looked alike (average pairwise cosine similarity 0.905 on a 30-case sample). Embedding a compact fact string instead, and keeping the readable narrative separate, made retrieval discriminative.
- **Score out-of-fold, and treat the ranking as the product.** Scoring every row with a model that never trained on it removes leakage, and keeping the full ranked file (with the cutoff applied later at retrieval time) means the alert volume can change without regenerating the evidence.
- **Small local models need tight prompts.** Fixed category names, a hard rule against interpreting anonymised codes, and a second pass that sees only verified facts were all needed to keep an 8B model from drifting into speculation.
- **Faithfulness has a price.** The verified pipeline is slower and uses more tokens than a single prompt. Whether that trade is worth it depends on how costly an invented claim is, which in fraud investigation is high.

## Limitations

- Evaluated on 20 transactions with one small local model. The effect is large, but this is a research prototype and not a production system.
- Evaluation uses automated metrics and a FinCEN-informed checklist, not human investigators.
- The dataset's features are anonymised, so reports describe recorded values and cannot explain them.

## Project structure

```
.
├── agents/                  Retrieval, Investigation, Validator and Baseline agents
├── evaluation/              RAGAS, Wilcoxon test, FinCEN checklist, latency and token analysis
│   └── results/             CSV outputs behind the results above
├── migrations/              SQL schema, applied in order by run_migrations.py
├── notebooks/               Data preparation, model training and historical case generation (.py)
├── static/, templates/      Flask web app assets
├── utils/                   Database connection and logging helpers
├── vector_store/            ChromaDB index builder and a manual retrieval check
├── data/                    raw/ and processed/ (empty in the repo, see "Data" below)
├── logs/                    Run logs (empty in the repo)
├── app.py                   Flask web app
├── run_pipeline.py          Runs the agentic and baseline pipelines and logs results
├── load_fraud_flags.py      Loads flagged_transactions.csv into MySQL
├── load_historical_cases.py Loads historical_cases.csv into MySQL
├── requirements.txt         Pinned dependencies
└── .env.example             Template for database settings
```

Data flow:

```
Kaggle CSVs -> 01 notebook -> clean_merged_features.csv -> 02 notebook -> flagged_transactions.csv -> MySQL
                                                       \-> historical_cases.py -> historical_cases.csv -> MySQL -> ChromaDB
MySQL + ChromaDB -> Retrieval -> Investigation (Pass 1) -> Validator -> Investigation (Pass 2) -> investigation_log -> Flask app
```

## Data

The dataset is not included because of its size and Kaggle's terms. Download `train_transaction.csv` and `train_identity.csv` from the [competition data page](https://www.kaggle.com/competitions/ieee-fraud-detection/data) and place them in `data/raw/`. Every other data file is generated by the scripts below.

## How to run

**Requirements:** Python 3.12, MySQL 8, [Ollama](https://ollama.com) and the Kaggle files above.

**1. Set up the environment**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux use `source venv/bin/activate` and `cp .env.example .env`. Then edit `.env` with your MySQL settings. Never commit `.env`.

**2. Build the data and models** (reads `data/raw/`, writes `data/processed/`)

```powershell
python notebooks/01_eda_and_ablation.py
python notebooks/02_final_models_lr_rf_catboost.py
python notebooks/historical_cases.py
```

Script 02 trains CatBoost twice over 5 folds, so a full run takes several hours.

**3. Create the database and load it**

```powershell
python migrations/run_migrations.py
python load_fraud_flags.py
python load_historical_cases.py
```

**4. Build the vector index** (first run downloads the embedding model)

```powershell
python vector_store/build_index.py
python vector_store/manual_retrieval_check.py
```

**5. Run the pipelines**

```powershell
ollama pull llama3.1:8b
python run_pipeline.py
```

See the docstring at the top of `run_pipeline.py` for its options.

**6. Browse results**

```powershell
python app.py
```

**7. Run the evaluation**

```powershell
python evaluation/ragas_evaluation.py
python evaluation/load_ragas_results_to_mysql.py
python evaluation/wilcoxon_faithfulness.py
python evaluation/fincen_checklist.py
python evaluation/latency_token.py
```

`latency_token.py` needs access to the gated Llama 3.1 tokenizer on Hugging Face.

**Expected checkpoints:** `flagged_transactions.csv` has 62,869 rows and 77 columns, the out-of-fold AUC is 0.9489, and `historical_cases.csv` has 3,323 rows.

## Reproducibility notes

- All random seeds are 42. Logistic Regression and CatBoost reproduce exactly. Random Forest can vary slightly with the scikit-learn version (a rerun gave test AUC 0.9212 against the reported 0.9209).
- LLM outputs do not reproduce word for word between runs, so report text and RAGAS scores will differ slightly.
- Migration 004 was removed during development, so the numbering skips it.
- `notebooks/01_eda_and_ablation.py` needs the raw Kaggle files in `data/raw/`.