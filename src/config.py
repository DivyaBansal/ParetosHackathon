"""
Configuration settings for the task time estimator
"""
import os
from pathlib import Path
from typing import Dict, Any

# Project root directory
ROOT_DIR = Path(__file__).parent.parent

# Data directories
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"

# Model file paths
COMPLEXITY_MODEL_PATH = MODELS_DIR / "complexity_classifier.joblib"
TIME_ESTIMATOR_MODEL_PATH = MODELS_DIR / "time_estimator.joblib"
DEVELOPER_ENCODER_PATH = MODELS_DIR / "developer_encoder.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"

# Training configuration
TRAIN_CONFIG: Dict[str, Any] = {
    "test_size": 0.2,
    "random_state": 42,
    "cv_folds": 5,
}

# Complexity classifier config
COMPLEXITY_CONFIG: Dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42,
}

# Time estimator config (with regularization)
TIME_ESTIMATOR_CONFIG: Dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "random_state": 42,
    "subsample": 0.8,
    "colsample_bytree": 0.8,  # Feature sampling per tree (prevents overfitting)
    "reg_alpha": 0.1,  # L1 regularization
    "reg_lambda": 1.0,  # L2 regularization
    "min_child_weight": 3,  # Minimum sum of instance weight needed in a child
    "gamma": 0.1,  # Minimum loss reduction required to make a split
    "early_stopping_rounds": 20,  # Stop if no improvement for 20 rounds
}

# Hyperparameter tuning configuration
HYPERPARAMETER_TUNING_CONFIG: Dict[str, Any] = {
    "enabled": True,  # Set to False to skip tuning and use default params
    "method": "random",  # 'random' or 'grid'
    "cv_folds": 3,  # Number of cross-validation folds
    "n_iter": 50,  # Number of random combinations to try (for random search)
    "scoring": "neg_mean_absolute_error",  # Metric to optimize
    "verbose": 1,
    "n_jobs": -1,  # Use all CPU cores
}

# Hyperparameter search space for tuning
HYPERPARAMETER_SEARCH_SPACE: Dict[str, Any] = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [3, 4, 5, 6, 7, 8],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.01, 0.1, 0.5, 1.0],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0],
    "min_child_weight": [1, 3, 5, 7],
    "gamma": [0, 0.1, 0.2, 0.5],
}

# Feature configuration
FEATURES = {
    "numerical": ["task_complexity"],
    "categorical": ["developer"],
    "target": "actual_time",
}

# Complexity classifier features
COMPLEXITY_FEATURES = {
    "text": "task_description",
    "target": "task_complexity",
}

# Anthropic API configuration
ANTHROPIC_CONFIG: Dict[str, Any] = {
    "model": "claude-sonnet-4-6",  # Claude Sonnet 4.6 (current; replaces retired claude-3-5-sonnet-20240620)
    "max_tokens": 1000,
    "batch_size": 20,  # Number of tasks to process per API call
    "temperature": 0.3,  # Lower temperature for more consistent predictions
    "max_concurrent_requests": 5,  # Maximum number of concurrent API requests
}

# Environment variable for API key
# Set via: export ANTHROPIC_API_KEY="your-api-key"
ANTHROPIC_API_KEY_ENV = "ANTHROPIC_API_KEY"

# --- Opus implementation-cost model -----------------------------------------
# Estimates the token usage and USD cost for Claude Opus to *implement* a task,
# as a companion to the developer-time estimate. Two layers (see
# src/cost_estimator.py): a deterministic PRICING layer and an estimated
# TOKEN-VOLUME layer.
#
# NOTE: This is the cost of Opus DOING the work, distinct from ANTHROPIC_CONFIG
# above, which is the (Sonnet) model used only to score task complexity.

# Pricing layer — exact. Claude Opus 4.8 rates (USD per 1M tokens) plus the
# prompt-caching multipliers (cache writes 1.25x input, cache reads ~0.1x).
OPUS_PRICING: Dict[str, Any] = {
    "model": "claude-opus-4-8",
    "input_per_mtok": 5.00,           # USD / 1M input tokens
    "output_per_mtok": 25.00,         # USD / 1M output tokens
    "cache_write_multiplier": 1.25,   # 5-min TTL cache writes
    "cache_read_multiplier": 0.10,    # cache reads ~0.1x input
}

# Token-volume layer — ESTIMATED. Maps predicted developer-hours to expected
# token usage for an agentic coding run. These are PRIORS, not measurements:
# calibrate them on real Opus runs by capturing `response.usage`
# (see src/cost_estimator.py: calibrate_from_usage). cache_hit_fraction
# dominates cost variance, so measure that first.
TOKEN_VOLUME_MODEL: Dict[str, Any] = {
    "output_tokens_per_hour": 12_000,  # generated tokens (code + reasoning) per hour of equiv. work
    "input_output_ratio": 8.0,         # naive input:output in an agentic loop (pre-cache)
    "cache_hit_fraction": 0.70,        # share of input tokens served from cache (re-read context)
    "cache_write_fraction": 0.20,      # share of uncached input written to cache (one-time premium)
}


def ensure_directories() -> None:
    """Create necessary directories if they don't exist"""
    for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
