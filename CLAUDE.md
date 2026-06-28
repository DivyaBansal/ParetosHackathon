# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

ML system that predicts **actual task completion time (hours)** for software tasks, trained on Slack-derived epic/subtask data. A task's complexity (1–10) is scored by the **Claude API**, then an XGBoost regressor predicts actual time from `[complexity, developer]`.

> **Heads up: the docs are stale.** `README.md`, `ARCHITECTURE.md`, and `QUICKSTART.md` describe an earlier CSV-based design that no longer matches the code. Trust the code over those docs. The key divergences are listed under "Reality vs. the docs" below.

## Setup & commands

Python **≥3.11**. A `.venv/` exists; dependencies are managed with **uv** (`uv.lock` + `pyproject.toml`) — `requirements.txt` is also kept in sync as a pip fallback.

```bash
uv sync                              # or: pip install -r requirements.txt
```

Any pipeline step that scores complexity calls the Claude API and requires an API key. It is read from `.env` (loaded via `python-dotenv`) or the environment:

```bash
ANTHROPIC_API_KEY=...                # in .env (gitignored) or exported
```

**Always run scripts from the repo root** — modules import `from src...` and `src/config.py` derives all paths from its own location.

```bash
# Train (canonical): flatten slack_features.json -> LLM complexity -> tune + fit XGBoost
python run_training.py                         # add --skip-tuning to skip hyperparameter search
python run_training.py --data <other>.json

# Evaluate a held-out Slack JSON: predict, compare to actual elapsed_time,
# write test_predictions.csv + test_predictions_comparison.png (per-task ± windows)
python predict.py --test-json slack_features_filtered.json
python predict.py --test-json slack_features_filtered.json --no-llm    # constant complexity, no API calls

# Single prediction (developer must be one seen in training)
python predict.py --complexity 6 --developer "Backend Developer 3" --estimated-time 10 --uncertainty

# Makefile shortcuts (note: train-sample/predict-sample use the legacy CSV path — see below)
make install | train-sample | predict-sample | clean
```

There is **no test suite** (ARCHITECTURE.md lists testing as "future"). Logs from past runs (`*.log`) and generated PNGs/CSVs are committed at the repo root.

## Architecture

The pipeline is **JSON → flatten → LLM complexity → XGBoost regression**, split across `src/` (the reusable library) and root-level entry-point scripts (orchestration + visualization).

**`src/preprocessing.py` — `DataPreprocessor`** (the heart of the data flow):
- `load_from_json()` flattens the **nested** Slack schema (epic → team subtask → developer subtask) into one row per leaf subtask. `task_description` = `"{title}: {description}"`; `developer` = `assignee`; `actual_time` = `elapsed_time` (the regression target).
- `predict_complexity_with_llm()` batches descriptions (default 20/call) to the Claude API for a 1–10 complexity score. Failed batches and unparseable lines silently default to **5**.
- Features = `task_complexity` (StandardScaler) + `developer` (OneHotEncoder, `handle_unknown='ignore'`). Encoders are fit on training data and saved/loaded as joblib; an unseen developer at predict time encodes to all-zeros.
- `prepare_data_from_json()` = training path (fits encoders); `prepare_test_data_from_json()` = eval path (loads & reuses fitted encoders — never refits).

**`src/time_estimator.py` — `TimeEstimator`**: thin `XGBRegressor` wrapper. `tune_hyperparameters()` (RandomizedSearchCV over `HYPERPARAMETER_SEARCH_SPACE`), `cross_validate()`, `evaluate()` (MAE/RMSE/R²/MAPE/median AE), `predict()` (clamped ≥0.1), `save()`/`load()`.
- **xgboost ≥2.0 gotcha:** `early_stopping_rounds` is a *constructor* arg (removed from `.fit()`) and requires an `eval_set`. `_create_model(early_stopping=...)` toggles it — leave it off for plain fit and cross-validation, which fit without an eval set.

**`src/config.py`**: single source of truth for paths, XGBoost params, the hyperparameter search space, and `ANTHROPIC_CONFIG` (model = `claude-sonnet-4-6`, batch size, temperature). `ensure_directories()` creates `data/{raw,processed,models}`.

**`src/complexity_classifier.py`**: fully commented out — the old TF-IDF + Random Forest classifier, **replaced by the LLM**. Do not revive it without reason; it is not wired into any pipeline.

### Model artifacts (`data/models/`)
`time_estimator.joblib`, `developer_encoder.joblib`, `scaler.joblib`. There is **no** `complexity_classifier.joblib` — complexity comes from the LLM at runtime, not a saved model.

### Entry-point scripts (several overlap — pick deliberately)
- **`run_training.py`** — canonical training driver: `prepare_data_from_json` (LLM complexity) + `train.train_time_estimator`.
- **`train.py`** — defines `train_time_estimator()` (imported by `run_training.py`). Its own `main()` is the **legacy CSV path** (`--data <csv>`), which `make train-sample`/`predict-sample` still use against `sample_data.csv`.
- **`train_from_slack.py`** / **`train_from_slack_simple.py`** — standalone full pipelines that also emit training plots (loss curves, scatter, residuals) to `data/processed/training_plots/`. `_simple` assigns a constant complexity of 5 to skip the LLM. Both hardcode `slack_features.json`.
- **`predict.py`** — single-task prediction **and** the `--test-json` batch evaluator. The batch path attaches a **per-developer ± uncertainty window** (z·σ of that developer's residuals, falling back to the global σ below `MIN_SAMPLES_FOR_DEV_UNCERTAINTY`) plus an empirical-coverage check — distinct from, and more meaningful than, the single-task `--uncertainty` flag, which uses `TimeEstimator.get_prediction_interval`'s crude fixed ±20% margin.
- **`plot_estimated_times.py`** — standalone EDA; histograms `estimated_time` across the JSON tree.

### Slack JSON schema (input)
`slack_features*.json` is a **list of epics**, each: `{title, description, revenue, subtasks: [team]}`, where each team subtask has `{id, title, description, team, dependencies, subtasks: [dev]}`, and each developer subtask (a leaf) has `{id, title, description, estimated_time, dependencies, assignee, elapsed_time}`. Only leaf subtasks become training rows.

## Reality vs. the docs (when in doubt, the code wins)
- **Data is Slack JSON, not CSV.** The current pipeline ingests `slack_features*.json`; the CSV flow in the README/QUICKSTART is legacy.
- **Complexity is LLM-scored**, not a Random Forest classifier (that class is commented out).
- **`estimated_time` is NOT a model feature.** The regressor uses only `[task_complexity, developer]`. `predict.py --estimated-time` is used solely for the "longer/shorter than estimated" comparison printout, never as model input — despite what README/ARCHITECTURE claim.
