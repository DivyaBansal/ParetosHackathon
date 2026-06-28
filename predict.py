"""
Prediction script for task time estimation

Makes predictions using trained models
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt

from src.preprocessing import DataPreprocessor
from src.time_estimator import TimeEstimator
from src.cost_estimator import estimate_cost, add_cost_columns
from src.similarity import TaskSimilarityMatcher, matches_to_dataframe
from src.embedding_similarity import EmbeddingTaskSimilarityMatcher, resolve_backend
from src.config import (
    TIME_ESTIMATOR_MODEL_PATH,
    DEVELOPER_ENCODER_PATH,
    SCALER_PATH,
    OPUS_PRICING
)

# Default confidence level for the ± uncertainty window.
DEFAULT_CONFIDENCE = 0.95
# Defaults for the similarity-matching feature (--match-json).
DEFAULT_TRAIN_JSON = "slack_features.json"
DEFAULT_TOP_K = 2
DEFAULT_SIMILARITY_THRESHOLD = 0.80
# A developer needs at least this many tasks before we trust their own residual
# spread for a per-developer window; smaller groups fall back to the global std.
MIN_SAMPLES_FOR_DEV_UNCERTAINTY = 5


def _z_score(confidence: float) -> float:
    """Two-sided normal z-score for the common confidence levels."""
    return {0.80: 1.282, 0.90: 1.645, 0.95: 1.960, 0.99: 2.576}.get(
        round(confidence, 2), 1.960
    )


def _add_uncertainty_windows(
    results: pd.DataFrame,
    confidence: float = DEFAULT_CONFIDENCE,
    min_dev_samples: int = MIN_SAMPLES_FOR_DEV_UNCERTAINTY,
) -> pd.DataFrame:
    """
    Attach a per-task ± uncertainty window (explainability score) to each row.

    The half-width is ``z * sigma_dev``, where ``sigma_dev`` is the standard
    deviation of the model's residuals (predicted - actual) for that developer.
    This is a data-driven, per-developer "how reliable is the model here" score:
    a wide window flags developers/tasks the model struggles to pin down, a
    tight one flags confident predictions. Developers with fewer than
    ``min_dev_samples`` tasks fall back to the global residual std, since a
    handful of points gives an unstable spread estimate.

    Adds columns: ``uncertainty`` (± half-width, hours), ``lower_bound``,
    ``upper_bound``, and ``within_interval`` (did the actual time land inside
    the window — used for the empirical coverage check).
    """
    z = _z_score(confidence)
    residuals = results['error']  # predicted - actual
    global_sigma = float(residuals.std(ddof=1)) if len(residuals) > 1 else 0.0

    def _dev_sigma(group: pd.Series) -> float:
        if group.count() >= min_dev_samples:
            s = group.std(ddof=1)
            if pd.notna(s) and s > 0:
                return float(s)
        return global_sigma

    sigma = results.groupby('developer')['error'].transform(_dev_sigma)
    sigma = sigma.fillna(global_sigma)

    half_width = z * sigma
    results['uncertainty'] = half_width
    results['lower_bound'] = np.maximum(results['predicted_time'] - half_width, 0.1)
    results['upper_bound'] = results['predicted_time'] + half_width
    results['within_interval'] = (
        (results['actual_time'] >= results['lower_bound'])
        & (results['actual_time'] <= results['upper_bound'])
    )
    results.attrs['confidence'] = confidence
    return results


def check_models_exist() -> bool:
    """Check if trained models exist"""
    required_files = [
        TIME_ESTIMATOR_MODEL_PATH,
        DEVELOPER_ENCODER_PATH,
        SCALER_PATH
    ]

    missing = [f for f in required_files if not f.exists()]

    if missing:
        print("Error: Required model files not found:")
        for f in missing:
            print(f"  - {f}")
        print("\nPlease train the models first using: python train.py --data <data_file>")
        return False

    return True


def predict_time(
    task_complexity: int,
    developer: str,
    estimated_time: float,
    show_uncertainty: bool = False
) -> dict:
    """
    Predict actual task completion time

    Args:
        task_complexity: Task complexity (1-10)
        developer: Developer name
        estimated_time: Previously estimated time in hours
        show_uncertainty: Whether to show prediction intervals

    Returns:
        Dictionary with prediction results
    """
    # Load preprocessor and models
    preprocessor = DataPreprocessor()
    preprocessor.load_encoders()

    estimator = TimeEstimator()
    estimator.load()

    # Preprocess input
    X = preprocessor.preprocess_single_input(
        task_complexity=task_complexity,
        developer=developer
        )

    # Make prediction
    if show_uncertainty:
        result = estimator.predict_with_uncertainty(X, confidence=0.95)
        return {
            'predicted_time': result['prediction'][0],
            'lower_bound': result['lower_bound'][0],
            'upper_bound': result['upper_bound'][0],
            'confidence': result['confidence']
        }
    else:
        predicted_time = estimator.predict(X)[0]
        return {
            'predicted_time': predicted_time
        }


def classify_complexity(task_description: str) -> dict:
    """
    Classify task complexity from description using LLM

    Args:
        task_description: Task description text

    Returns:
        Dictionary with complexity prediction
    """
    preprocessor = DataPreprocessor()

    try:
        # Use LLM to predict complexity
        complexities = preprocessor.predict_complexity_with_llm([task_description])
        complexity = complexities[0]

        return {
            'complexity': int(complexity),
            'confidence': 1.0  # LLM predictions don't provide probability scores
        }
    except Exception as e:
        return {
            'error': f'Failed to classify complexity: {str(e)}'
        }


def _visualize_predictions(
    results: pd.DataFrame,
    metrics: dict,
    plot_path: Path
) -> None:
    """
    Build a 4-panel comparison of predicted vs actual completion time.

    Panels: actual-vs-predicted scatter, residual distribution, per-task
    actual/predicted lines (evenly sampled), and mean time per developer.
    """
    actual = results['actual_time'].values
    pred = results['predicted_time'].values

    plt.style.use('seaborn-v0_8-darkgrid')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Predicted vs Actual Task Completion Time',
                 fontsize=16, fontweight='bold')

    # 1. Actual vs Predicted scatter with perfect-prediction line
    ax = axes[0, 0]
    ax.scatter(actual, pred, alpha=0.4, s=20, edgecolors='k', linewidth=0.3)
    lo = float(min(actual.min(), pred.min()))
    hi = float(max(actual.max(), pred.max()))
    ax.plot([lo, hi], [lo, hi], 'r--', lw=2, label='Perfect prediction')
    ax.set_xlabel('Actual time (hours)', fontsize=12)
    ax.set_ylabel('Predicted time (hours)', fontsize=12)
    ax.set_title('Actual vs Predicted', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    stats_txt = (
        f"MAE  = {metrics['mae']:.2f} h\n"
        f"RMSE = {metrics['rmse']:.2f} h\n"
        f"R²   = {metrics['r2']:.3f}\n"
        f"MAPE = {metrics['mape']:.1f}%\n"
        f"n    = {len(results)}"
    )
    ax.text(0.05, 0.95, stats_txt, transform=ax.transAxes, va='top', fontsize=10,
            family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # Per-task ± uncertainty window (may be absent in older result frames)
    has_uncertainty = 'uncertainty' in results.columns
    confidence = metrics.get('confidence', results.attrs.get('confidence', 0.95))

    # 2. Residual distribution, with the ± window overlaid
    ax = axes[0, 1]
    residuals = pred - actual
    ax.hist(residuals, bins=40, color='#4A154B', edgecolor='white')
    ax.axvline(0, color='r', linestyle='--', lw=2, label='Zero error')
    ax.axvline(float(residuals.mean()), color='#2EB67D', linestyle='--', lw=2,
               label=f'Mean = {residuals.mean():+.2f} h')
    if has_uncertainty:
        mean_half = float(results['uncertainty'].mean())
        ax.axvline(mean_half, color='#1264A3', linestyle=':', lw=2,
                   label=f'Mean ±window = {mean_half:.2f} h')
        ax.axvline(-mean_half, color='#1264A3', linestyle=':', lw=2)
        if 'coverage' in metrics:
            ax.text(0.05, 0.95,
                    f"Coverage = {metrics['coverage']*100:.1f}%\n"
                    f"(target {confidence*100:.0f}%)",
                    transform=ax.transAxes, va='top', fontsize=10,
                    family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax.set_xlabel('Residual (Predicted - Actual) hours', fontsize=12)
    ax.set_ylabel('Number of tasks', fontsize=12)
    ax.set_title('Residual distribution', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 3. Per-task actual vs predicted, evenly sampled across the actual range,
    #    with the predicted points carrying their ± uncertainty window
    ax = axes[1, 0]
    n = min(80, len(results))
    ordered = results.sort_values('actual_time').reset_index(drop=True)
    idx = np.linspace(0, len(ordered) - 1, n).astype(int)
    sample = ordered.iloc[idx].reset_index(drop=True)
    ax.plot(sample['actual_time'].values, 'o-', ms=4, label='Actual')
    if has_uncertainty:
        ax.errorbar(np.arange(n), sample['predicted_time'].values,
                    yerr=sample['uncertainty'].values, fmt='x-', ms=4,
                    elinewidth=0.8, capsize=2, color='#ECB22E',
                    ecolor='#ECB22E', alpha=0.9,
                    label=f'Predicted ±{int(confidence*100)}%')
    else:
        ax.plot(sample['predicted_time'].values, 'x-', ms=4, label='Predicted')
    ax.set_xlabel(f'Task (sample of {n}, sorted by actual)', fontsize=12)
    ax.set_ylabel('Time (hours)', fontsize=12)
    ax.set_title('Per-task actual vs predicted (± window)',
                 fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

    # 4. Mean actual vs predicted per developer, with the mean ± window as bars
    ax = axes[1, 1]
    agg = {'actual_time': 'mean', 'predicted_time': 'mean'}
    if has_uncertainty:
        agg['uncertainty'] = 'mean'
    by_dev = (results.groupby('developer').agg(agg)
              .sort_values('actual_time'))
    xpos = np.arange(len(by_dev))
    width = 0.4
    ax.bar(xpos - width / 2, by_dev['actual_time'], width,
           label='Actual', color='#2EB67D')
    yerr = by_dev['uncertainty'].values if has_uncertainty else None
    ax.bar(xpos + width / 2, by_dev['predicted_time'], width,
           label='Predicted', color='#ECB22E',
           yerr=yerr, capsize=3, ecolor='#4A154B')
    ax.set_xticks(xpos)
    ax.set_xticklabels(by_dev.index, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Mean time (hours)', fontsize=12)
    ax.set_title('Mean actual vs predicted by developer (± window)',
                 fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def evaluate_test_json(
    json_path: str,
    use_llm: bool = True,
    default_complexity: int = 5,
    output_dir: str = ".",
    confidence: float = DEFAULT_CONFIDENCE
) -> dict:
    """
    Preprocess a test JSON, predict times with the trained model, compare with
    the actual elapsed times, and write a CSV + comparison plot.

    Args:
        json_path: Path to the Slack features JSON (e.g. slack_features_filtered.json)
        use_llm: Score task complexity from the concatenated title+description
            via the Claude API (matches training). If False, use a constant.
        default_complexity: Complexity used when use_llm is False.
        output_dir: Directory for the results CSV and plot.
        confidence: Confidence level for the per-task ± uncertainty window.

    Returns:
        Dictionary with metrics, results DataFrame, and output file paths.
    """
    # Load fitted encoders and the trained model
    preprocessor = DataPreprocessor()
    preprocessor.load_encoders()

    estimator = TimeEstimator()
    estimator.load()

    # Preprocess test data: concat title+desc -> complexity, one-hot developer,
    # extract elapsed_time as the actual target
    X, y_actual, df = preprocessor.prepare_test_data_from_json(
        json_path,
        predict_complexity=use_llm,
        default_complexity=default_complexity
    )

    # Predict and score against the actual elapsed times
    y_pred = estimator.predict(X)
    metrics = estimator.evaluate(X, y_actual)

    # Assemble per-task comparison
    results = df[['task_id', 'developer', 'task_complexity']].copy()
    results['actual_time'] = y_actual
    results['predicted_time'] = y_pred
    results['error'] = results['predicted_time'] - results['actual_time']
    results['abs_error'] = results['error'].abs()

    # Per-data-point explainability: attach a ± uncertainty window to every task
    _add_uncertainty_windows(results, confidence=confidence)

    # Companion estimate: Opus token usage + USD cost to implement each task,
    # driven by the predicted developer-hours (parametric; see cost_estimator).
    add_cost_columns(results)

    # Empirical coverage: how often the actual time landed inside the window.
    # Close to `confidence` means the windows are well-calibrated.
    metrics['coverage'] = float(results['within_interval'].mean())
    metrics['mean_uncertainty'] = float(results['uncertainty'].mean())
    metrics['confidence'] = confidence

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / 'test_predictions.csv'
    plot_path = out_dir / 'test_predictions_comparison.png'

    # Friendly column order: prediction and its window first, then the Opus
    # cost estimate, diagnostics last
    col_order = [
        'task_id', 'developer', 'task_complexity', 'actual_time',
        'predicted_time', 'lower_bound', 'upper_bound', 'uncertainty',
        'est_input_tokens', 'est_output_tokens', 'est_cost_usd',
        'within_interval', 'error', 'abs_error'
    ]
    results = results[col_order]

    results.to_csv(csv_path, index=False)
    _visualize_predictions(results, metrics, plot_path)

    return {
        'metrics': metrics,
        'results': results,
        'csv_path': csv_path,
        'plot_path': plot_path
    }


def find_similar_tasks(
    test_json: str,
    train_json: str = DEFAULT_TRAIN_JSON,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    output_dir: str = ".",
    method: str = "tfidf",
    embed_backend: str = "auto",
    embed_model: str = None,
) -> dict:
    """
    For each task in ``test_json``, find the top-``top_k`` most similar tasks in
    ``train_json`` by cosine similarity on the ``"title: description"`` text,
    keeping only matches at or above ``threshold`` (e.g. 0.80 = "above 80%").
    Writes the matches to a CSV and returns them.

    Args:
        test_json: Path to the test Slack-features JSON to look up.
        train_json: Path to the training Slack-features JSON used as the corpus.
        top_k: Max matches to return per test task.
        threshold: Minimum cosine similarity (fraction in [0, 1]) to qualify.
        output_dir: Directory for the matches CSV.
        method: ``"tfidf"`` (bag-of-words, no extra deps) or ``"embedding"``
            (dense sentence embeddings — captures paraphrase, so it reaches the
            80% threshold that TF-IDF usually cannot on reworded tasks).
        embed_backend: For ``method="embedding"``: ``"auto"``/``"local"``/
            ``"openai"``/``"voyage"``.
        embed_model: Optional explicit embedding model name (backend default
            used when None).

    Returns:
        Dict with ``results`` (per-test-task list), ``matches_df`` (flat
        DataFrame), ``csv_path``, ``method``, and summary counts.
    """
    # Flatten both JSONs the same way training does: task_description holds
    # "title: description". No model/encoders needed — this is pure text matching.
    preprocessor = DataPreprocessor()
    print(f"Loading training corpus: {train_json}")
    train_df = preprocessor.load_from_json(train_json)
    print(f"\nLoading test tasks: {test_json}")
    test_df = preprocessor.load_from_json(test_json)

    if method == "embedding":
        matcher = EmbeddingTaskSimilarityMatcher(
            top_k=top_k,
            threshold=threshold,
            backend=embed_backend,
            model=embed_model,
        )
        method_label = f"embedding ({matcher.backend}: {matcher.model})"
    else:
        matcher = TaskSimilarityMatcher(top_k=top_k, threshold=threshold)
        method_label = "TF-IDF"

    results = matcher.fit(train_df).match(test_df)

    matches_df = matches_to_dataframe(results)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "similarity_matches.csv"
    matches_df.to_csv(csv_path, index=False)

    n_with_match = sum(1 for r in results if r["matches"])
    return {
        "results": results,
        "matches_df": matches_df,
        "csv_path": csv_path,
        "n_test": len(results),
        "n_with_match": n_with_match,
        "threshold": threshold,
        "top_k": top_k,
        "method": method_label,
    }


def _truncate(text: object, width: int = 70) -> str:
    """Single-line, length-capped rendering of a description for the report."""
    s = " ".join(str(text or "").split())
    return s if len(s) <= width else s[: width - 1] + "…"


def _build_matcher(args):
    """
    Construct the similarity matcher selected by the CLI flags and a short label
    describing it. Shared by --match-json and --test-json --with-similar so both
    honor --embedding / --embed-backend / --top-k / --similarity-threshold.
    """
    if args.embedding:
        matcher = EmbeddingTaskSimilarityMatcher(
            top_k=args.top_k,
            threshold=args.similarity_threshold,
            backend=args.embed_backend,
            model=args.embed_model,
        )
        return matcher, f"embedding ({matcher.backend}: {matcher.model})"
    matcher = TaskSimilarityMatcher(
        top_k=args.top_k, threshold=args.similarity_threshold
    )
    return matcher, "TF-IDF"


def _print_task_block(row: dict, matches: list, conf_pct: int) -> None:
    """
    Print one test task: its predicted time + uncertainty window, then its
    similar previous tasks — or "no similar task found" when none cleared the
    threshold.
    """
    print(f"\n[{row['test_task_id']}] {_truncate(row['test_description'])}")
    print(f"  Predicted: {row['predicted_time']:.2f}h   "
          f"{conf_pct}% window {row['lower_bound']:.2f}–{row['upper_bound']:.2f}h "
          f"(±{row['uncertainty']:.2f}h)   actual: {row['actual_time']:.2f}h")
    if matches:
        print("  Similar previous tasks:")
        for m in matches:
            print(f"    #{m['rank']}  {m['similarity']*100:5.1f}%  "
                  f"[{m['task_id']}] {_truncate(m['task_description'], 60)}")
            print(f"            ↳ dev: {m['developer']}, actual: {m['actual_time']}h")
    else:
        print("  Similar previous tasks: no similar task found")


def augment_predictions_with_similar(results: pd.DataFrame, args) -> dict:
    """
    For each predicted test task, attach the top similar TRAINING tasks (same
    cosine-similarity matcher as --match-json), write a combined CSV, and print
    a per-task report of "predicted time + uncertainty window + similar tasks".

    Tasks whose best similarity is below ``--similarity-threshold`` are shown
    with "no similar task found".

    Args:
        results: The per-task prediction DataFrame from ``evaluate_test_json``
            (has task_id, predicted_time, lower/upper_bound, uncertainty, ...).
        args: Parsed CLI args (uses train_json, test_json, top_k,
            similarity_threshold, embedding flags, output, confidence, limit).

    Returns:
        Dict with the combined DataFrame, csv_path, and match counts.
    """
    # Reload the flattened frames (fast, no model/LLM) to get task_description
    # for the test tasks and the full training corpus to match against.
    preprocessor = DataPreprocessor()
    print(f"\nLoading training corpus for similarity: {args.train_json}")
    train_df = preprocessor.load_from_json(args.train_json)
    print(f"Loading test tasks for similarity:      {args.test_json}")
    test_df = preprocessor.load_from_json(args.test_json)

    matcher, method_label = _build_matcher(args)
    sim_results = matcher.fit(train_df).match(test_df)

    # Index matches/descriptions by task_id so we can line them up with the
    # prediction rows (which were filtered to actual_time > 0).
    sim_by_id = {str(r["task_id"]): r["matches"] for r in sim_results}
    desc_by_id = {str(r["task_id"]): r["task_description"] for r in sim_results}

    # Build one combined row per predicted task (prediction + window + matches).
    entries = []  # (row_dict, matches) — row_dict feeds both the CSV and printing
    for _, r in results.iterrows():
        tid = str(r["task_id"])
        matches = sim_by_id.get(tid, [])
        row = {
            "test_task_id": tid,
            "test_description": desc_by_id.get(tid, ""),
            "developer": r["developer"],
            "task_complexity": r["task_complexity"],
            "actual_time": round(float(r["actual_time"]), 3),
            "predicted_time": round(float(r["predicted_time"]), 3),
            "lower_bound": round(float(r["lower_bound"]), 3),
            "upper_bound": round(float(r["upper_bound"]), 3),
            "uncertainty": round(float(r["uncertainty"]), 3),
            "similar_found": bool(matches),
            "best_similarity": round(float(matches[0]["similarity"]), 4) if matches else "",
            "n_similar": len(matches),
        }
        for k in range(args.top_k):
            m = matches[k] if k < len(matches) else None
            row[f"similar{k+1}_task_id"] = m["task_id"] if m else ""
            row[f"similar{k+1}_similarity"] = round(float(m["similarity"]), 4) if m else ""
            row[f"similar{k+1}_developer"] = m["developer"] if m else ""
            row[f"similar{k+1}_actual_time"] = m["actual_time"] if m else ""
            row[f"similar{k+1}_description"] = m["task_description"] if m else ""
        entries.append((row, matches))

    combined = pd.DataFrame([row for row, _ in entries])
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "test_predictions_with_similar.csv"
    combined.to_csv(csv_path, index=False)

    # --- per-task report ---------------------------------------------------
    conf_pct = int(args.confidence * 100)
    thr_pct = args.similarity_threshold * 100
    n_total = len(entries)
    n_matched = int(combined["similar_found"].sum()) if n_total else 0

    print("\n" + "=" * 60)
    print("PER-TASK PREDICTION + SIMILAR PREVIOUS TASKS")
    print(f"(similarity: {method_label}, threshold {thr_pct:.0f}%)")
    print("=" * 60)

    # Matched tasks first (most similar at the top), then a few no-match cases so
    # both branches are visible without flooding the terminal. Full data is in
    # the CSV. --limit 0 prints every task.
    matched = sorted(
        (e for e in entries if e[1]),
        key=lambda e: -float(e[0]["best_similarity"]),
    )
    unmatched = [e for e in entries if not e[1]]
    limit = args.limit if (args.limit and args.limit > 0) else n_total

    for row, matches in matched[:limit]:
        _print_task_block(row, matches, conf_pct)

    if len(matched) > limit:
        print(f"\n  … and {len(matched) - limit} more matched task(s) (see CSV)")

    if unmatched:
        n_show = len(unmatched) if (args.limit == 0) else min(5, len(unmatched))
        print(f"\n  — tasks with no similar previous task "
              f"(showing {n_show} of {len(unmatched)}) —")
        for row, matches in unmatched[:n_show]:
            _print_task_block(row, matches, conf_pct)

    print("\n" + "=" * 60)
    print("SIMILAR-TASK SUMMARY")
    print("=" * 60)
    print(f"  Method:                 {method_label}")
    print(f"  Threshold:              {thr_pct:.0f}%")
    print(f"  Test tasks:             {n_total}")
    print(f"  With ≥1 similar task:   {n_matched}")
    print(f"  No similar task found:  {n_total - n_matched}")
    print(f"\n  Combined CSV: {csv_path}")
    print("=" * 60)

    return {"combined": combined, "csv_path": csv_path,
            "n_matched": n_matched, "n_total": n_total}


def run_similarity_matching(args) -> None:
    """Drive the --match-json similarity-lookup path and print a report."""
    if not Path(args.match_json).exists():
        print(f"Error: test JSON not found: {args.match_json}")
        sys.exit(1)
    if not Path(args.train_json).exists():
        print(f"Error: training JSON not found: {args.train_json}")
        sys.exit(1)

    method = "embedding" if args.embedding else "tfidf"

    print("=" * 60)
    print("SIMILAR-TASK MATCHING (cosine similarity)")
    print("=" * 60)
    print(f"\nTest tasks:      {args.match_json}")
    print(f"Training corpus: {args.train_json}")
    if method == "embedding":
        print(f"Method:          embedding ({resolve_backend(args.embed_backend)})")
    else:
        print(f"Method:          TF-IDF")
    print(f"Threshold:       {args.similarity_threshold*100:.0f}%  (top {args.top_k} per task)")

    output = find_similar_tasks(
        test_json=args.match_json,
        train_json=args.train_json,
        top_k=args.top_k,
        threshold=args.similarity_threshold,
        output_dir=args.output,
        method=method,
        embed_backend=args.embed_backend,
        embed_model=args.embed_model,
    )

    results = output["results"]

    print("\n" + "=" * 60)
    print("MATCHES")
    print("=" * 60)
    shown = 0
    for entry in results:
        if not entry["matches"]:
            continue
        shown += 1
        print(f"\n[{entry['task_id']}] {_truncate(entry['task_description'])}")
        for m in entry["matches"]:
            print(
                f"  #{m['rank']}  {m['similarity']*100:5.1f}%  "
                f"[{m['task_id']}] {_truncate(m['task_description'])}"
            )
            print(
                f"          ↳ developer: {m['developer']}, "
                f"actual_time: {m['actual_time']}h"
            )

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Method:                      {output['method']}")
    print(f"  Test tasks:                  {output['n_test']}")
    print(f"  Tasks with ≥1 match ≥{int(args.similarity_threshold*100)}%:  {output['n_with_match']}")
    print(f"  Tasks with no match:         {output['n_test'] - output['n_with_match']}")
    print(f"  Total matches written:       {len(output['matches_df'])}")
    print(f"\n  Matches CSV: {output['csv_path']}")
    print("=" * 60)


def run_test_evaluation(args) -> None:
    """Drive the --test-json batch evaluation path and print a report."""
    if not Path(args.test_json).exists():
        print(f"Error: test JSON not found: {args.test_json}")
        sys.exit(1)

    if not check_models_exist():
        sys.exit(1)

    print("=" * 60)
    print("TEST-SET EVALUATION")
    print("=" * 60)
    print(f"\nTest data: {args.test_json}")
    print(f"Complexity source: {'Claude LLM' if not args.no_llm else f'constant ({args.default_complexity})'}")

    output = evaluate_test_json(
        json_path=args.test_json,
        use_llm=not args.no_llm,
        default_complexity=args.default_complexity,
        output_dir=args.output,
        confidence=args.confidence
    )

    metrics = output['metrics']
    results = output['results']

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\n  Tasks evaluated: {len(results)}")
    print(f"  MAE:        {metrics['mae']:.3f} hours")
    print(f"  RMSE:       {metrics['rmse']:.3f} hours")
    print(f"  R²:         {metrics['r2']:.3f}")
    print(f"  MAPE:       {metrics['mape']:.2f}%")
    print(f"  Median AE:  {metrics['median_ae']:.3f} hours")

    mean_actual = results['actual_time'].mean()
    mean_pred = results['predicted_time'].mean()
    print(f"\n  Mean actual time:    {mean_actual:.2f} hours")
    print(f"  Mean predicted time: {mean_pred:.2f} hours")
    print(f"  Mean bias:           {(mean_pred - mean_actual):+.2f} hours")

    # Uncertainty / explainability summary
    conf_pct = metrics['confidence'] * 100
    print(f"\n  Uncertainty window ({conf_pct:.0f}% confidence):")
    print(f"  Mean ± window:       ±{metrics['mean_uncertainty']:.2f} hours")
    print(f"  Empirical coverage:   {metrics['coverage']*100:.1f}% "
          f"(target {conf_pct:.0f}%) — actuals landing inside the window")

    print(f"\n  Per-developer reliability (sorted by tightest window):")
    print(f"    {'developer':<22}{'n':>5}  {'pred':>8}  {'±window':>9}  "
          f"{'coverage':>9}  {'MAE':>7}")
    dev_summary = (
        results.groupby('developer')
        .agg(n=('task_id', 'size'),
             mean_pred=('predicted_time', 'mean'),
             mean_uncertainty=('uncertainty', 'mean'),
             coverage=('within_interval', 'mean'),
             mae=('abs_error', 'mean'))
        .sort_values('mean_uncertainty')
    )
    for dev, row in dev_summary.iterrows():
        print(f"    {str(dev):<22}{int(row['n']):>5}  "
              f"{row['mean_pred']:>7.2f}h  ±{row['mean_uncertainty']:>7.2f}h  "
              f"{row['coverage']*100:>8.1f}%  {row['mae']:>6.2f}h")

    # Estimated Opus implementation cost (parametric companion to the time est.)
    total_cost = float(results['est_cost_usd'].sum())
    print(f"\n  Estimated Opus implementation cost ({OPUS_PRICING['model']}, parametric):")
    print(f"  Total est. cost:     ${total_cost:.2f} across {len(results)} tasks")
    print(f"  Mean est. cost/task: ${results['est_cost_usd'].mean():.2f}")
    print(f"  Est. tokens:         {results['est_input_tokens'].sum()/1e6:.1f}M in / "
          f"{results['est_output_tokens'].sum()/1e6:.1f}M out")

    print(f"\n  Results CSV: {output['csv_path']}")
    print(f"  Comparison plot: {output['plot_path']}")
    print("\n" + "=" * 60)

    # Optionally append the per-task "similar previous tasks" section.
    if getattr(args, 'with_similar', False):
        augment_predictions_with_similar(results, args)


def main():
    parser = argparse.ArgumentParser(
        description='Predict task completion time',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Predict time with known complexity
  python predict.py --complexity 5 --developer "john" --estimated-time 8.0

  # Predict time with uncertainty interval
  python predict.py --complexity 7 --developer "sarah" --estimated-time 12.0 --uncertainty

  # Classify complexity from description and predict time
  python predict.py --task "Implement user authentication" --developer "john" --estimated-time 8.0

  # Evaluate the model on a test JSON and visualize predicted vs actual time.
  # Every task gets a per-data-point ± uncertainty window (explainability).
  python predict.py --test-json slack_features_filtered.json
  python predict.py --test-json slack_features_filtered.json --no-llm
  python predict.py --test-json slack_features_filtered.json --confidence 0.90

  # For each task in a test JSON, find the top-2 most similar training tasks
  # (by TF-IDF cosine similarity on "title: description") above 80%.
  python predict.py --match-json slack_features_filtered.json
  python predict.py --match-json slack_features_filtered.json --train-json slack_features.json
  python predict.py --match-json slack_features_filtered.json --top-k 3 --similarity-threshold 0.7

  # Same, but with dense embeddings (captures paraphrase -> clears 80% where
  # TF-IDF cannot). Local model, no API key needed:
  python predict.py --match-json slack_features_filtered.json --embedding
  python predict.py --match-json slack_features_filtered.json --embedding --embed-backend local

  # Predict times + uncertainty windows AND show the most similar previous
  # training tasks per test task (embeddings, threshold 0.6; below that prints
  # "no similar task found"):
  python predict.py --test-json slack_features_filtered.json --with-similar \\
      --embedding --similarity-threshold 0.6
        """
    )

    # Input options
    input_group = parser.add_argument_group('input options')
    input_group.add_argument(
        '--complexity',
        type=int,
        choices=range(1, 11),
        help='Task complexity (1-10). Required if --task not provided.'
    )
    input_group.add_argument(
        '--task',
        type=str,
        help='Task description (will be classified for complexity)'
    )
    input_group.add_argument(
        '--developer',
        type=str,
        help='Developer name (required for single-task prediction)'
    )
    input_group.add_argument(
        '--estimated-time',
        type=float,
        help='Previously estimated time in hours (required for single-task prediction)'
    )

    # Batch test-evaluation options
    test_group = parser.add_argument_group('test evaluation options')
    test_group.add_argument(
        '--test-json',
        type=str,
        help='Path to a Slack features JSON; preprocess it, predict times, '
             'compare with actual elapsed_time, and save a comparison plot'
    )
    test_group.add_argument(
        '--no-llm',
        action='store_true',
        help='Skip the LLM complexity step in test mode and use a constant '
             '(--default-complexity) instead. Faster, but less faithful to training.'
    )
    test_group.add_argument(
        '--default-complexity',
        type=int,
        default=5,
        choices=range(1, 11),
        help='Constant complexity used with --no-llm (default: 5)'
    )
    test_group.add_argument(
        '--output',
        type=str,
        default='.',
        help='Directory for the test results CSV and plot (default: current dir)'
    )
    test_group.add_argument(
        '--confidence',
        type=float,
        default=DEFAULT_CONFIDENCE,
        choices=[0.80, 0.90, 0.95, 0.99],
        help='Confidence level for the per-task ± uncertainty window '
             '(default: 0.95)'
    )
    test_group.add_argument(
        '--with-similar',
        action='store_true',
        help='After predicting, also show the most similar previous training '
             'tasks for each test task (uses the similar-task matching options '
             'below). Tasks below --similarity-threshold show "no similar task '
             'found".'
    )
    test_group.add_argument(
        '--limit',
        type=int,
        default=20,
        help='With --with-similar: max matched task blocks to print (0 = all). '
             'A few no-match examples are always shown; the full table is '
             'written to CSV (default: 20)'
    )

    # Similar-task matching options (TF-IDF cosine similarity)
    match_group = parser.add_argument_group('similar-task matching options')
    match_group.add_argument(
        '--match-json',
        type=str,
        help='Path to a test Slack-features JSON; for each task, find the most '
             'similar tasks in the training corpus (--train-json) by TF-IDF '
             'cosine similarity on the "title: description" text'
    )
    match_group.add_argument(
        '--train-json',
        type=str,
        default=DEFAULT_TRAIN_JSON,
        help=f'Training corpus JSON to match against (default: {DEFAULT_TRAIN_JSON})'
    )
    match_group.add_argument(
        '--top-k',
        type=int,
        default=DEFAULT_TOP_K,
        help=f'Max similar tasks to return per test task (default: {DEFAULT_TOP_K})'
    )
    match_group.add_argument(
        '--similarity-threshold',
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help='Minimum cosine similarity to count as a match, as a fraction in '
             f'[0, 1] (default: {DEFAULT_SIMILARITY_THRESHOLD} = 80%%)'
    )
    match_group.add_argument(
        '--embedding',
        action='store_true',
        help='Use dense sentence embeddings instead of TF-IDF. Captures '
             'paraphrase, so reworded-but-equivalent tasks clear the 80%% '
             'threshold that TF-IDF usually cannot.'
    )
    match_group.add_argument(
        '--embed-backend',
        type=str,
        default='auto',
        choices=['auto', 'local', 'openai', 'voyage'],
        help='Embedding backend for --embedding: auto (use an API key if set, '
             'else local), local (sentence-transformers, no key), openai, or '
             'voyage (default: auto)'
    )
    match_group.add_argument(
        '--embed-model',
        type=str,
        default=None,
        help='Override the embedding model name (default depends on backend, '
             'e.g. all-MiniLM-L6-v2 for local)'
    )

    # Output options
    output_group = parser.add_argument_group('output options')
    output_group.add_argument(
        '--uncertainty',
        action='store_true',
        help='Show prediction uncertainty interval (95%% confidence)'
    )

    args = parser.parse_args()

    # Similar-task matching mode (pure text matching, no trained model needed)
    if args.match_json:
        if not 0.0 <= args.similarity_threshold <= 1.0:
            parser.error("--similarity-threshold must be a fraction in [0, 1] (e.g. 0.80)")
        if args.top_k < 1:
            parser.error("--top-k must be >= 1")
        run_similarity_matching(args)
        return

    # Batch test-evaluation mode takes precedence over single-task prediction
    if args.test_json:
        if args.with_similar:
            if not 0.0 <= args.similarity_threshold <= 1.0:
                parser.error("--similarity-threshold must be a fraction in [0, 1] (e.g. 0.60)")
            if args.top_k < 1:
                parser.error("--top-k must be >= 1")
            if not Path(args.train_json).exists():
                parser.error(f"--train-json not found: {args.train_json}")
        run_test_evaluation(args)
        return

    # Validate single-task inputs
    if args.developer is None:
        parser.error("--developer is required (or use --test-json for batch evaluation)")

    if args.estimated_time is None:
        parser.error("--estimated-time is required (or use --test-json for batch evaluation)")

    if args.complexity is None and args.task is None:
        parser.error("Either --complexity or --task must be provided")

    if args.estimated_time <= 0:
        parser.error("--estimated-time must be positive")

    # Check if models exist
    if not check_models_exist():
        sys.exit(1)

    print("=" * 60)
    print("TASK TIME PREDICTION")
    print("=" * 60)

    # Get task complexity
    if args.task:
        print(f"\nTask Description: {args.task}")
        print("Classifying complexity...")
        complexity_result = classify_complexity(args.task)

        if 'error' in complexity_result:
            if args.complexity is None:
                print(f"Error: {complexity_result['error']}")
                sys.exit(1)
            else:
                task_complexity = args.complexity
                print(f"Using provided complexity: {task_complexity}")
        else:
            task_complexity = complexity_result['complexity']
            print(f"Predicted Complexity: {task_complexity}/10 (confidence: {complexity_result['confidence']:.2%})")
    else:
        task_complexity = args.complexity
        print(f"\nTask Complexity: {task_complexity}/10")

    # Input summary
    print(f"Developer: {args.developer}")
    print(f"Estimated Time: {args.estimated_time:.2f} hours")

    # Predict time
    print("\nPredicting actual completion time...")
    result = predict_time(
        task_complexity=task_complexity,
        developer=args.developer,
        estimated_time=args.estimated_time,
        show_uncertainty=args.uncertainty
    )

    # Display results
    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)

    predicted_time = result['predicted_time']
    print(f"\nPredicted Actual Time: {predicted_time:.2f} hours")

    if args.uncertainty and 'lower_bound' in result:
        print(f"95% Confidence Interval: [{result['lower_bound']:.2f}, {result['upper_bound']:.2f}] hours")

    # Calculate difference from estimate
    difference = predicted_time - args.estimated_time
    percent_diff = (difference / args.estimated_time) * 100

    print(f"\nDifference from Estimate: {difference:+.2f} hours ({percent_diff:+.1f}%)")

    if difference > 0:
        print(f"⚠️  Task likely to take LONGER than estimated")
    elif difference < 0:
        print(f"✓ Task likely to take LESS time than estimated")
    else:
        print(f"✓ Prediction matches estimate")

    # Estimated Opus implementation cost (token + dollar), driven by predicted time
    cost = estimate_cost(predicted_time)
    print("\n" + "=" * 60)
    print("ESTIMATED OPUS IMPLEMENTATION COST")
    print("=" * 60)
    print(f"\nModel:              {cost['model']} (parametric estimate)")
    print(f"Est. input tokens:  {cost['total_input_tokens']:,.0f} "
          f"(~{cost['cache_read_tokens']:,.0f} cached)")
    print(f"Est. output tokens: {cost['output_tokens']:,.0f}")
    print(f"Est. cost:          ${cost['usd']:.2f}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
