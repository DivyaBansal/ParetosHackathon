"""
Training script for task time estimation models

Trains both:
1. Complexity classifier (optional, if task_description column exists)
2. Time estimator (main model)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np

from src.config import (
    ensure_directories,
    RAW_DATA_DIR,
    HYPERPARAMETER_TUNING_CONFIG
)
from src.preprocessing import DataPreprocessor
# from src.complexity_classifier import ComplexityClassifier
from src.time_estimator import TimeEstimator


# def train_complexity_classifier(df: pd.DataFrame) -> ComplexityClassifier:
#     """
#     Train the task complexity classifier

#     Args:
#         df: DataFrame with 'task_description' and 'task_complexity' columns

#     Returns:
#         Trained ComplexityClassifier
#     """
#     print("\n" + "=" * 60)
#     print("TRAINING COMPLEXITY CLASSIFIER")
#     print("=" * 60)

#     # Check if required columns exist
#     if 'task_description' not in df.columns:
#         print("Warning: 'task_description' column not found. Skipping complexity classifier training.")
#         return None

#     # Remove rows with missing descriptions or complexity
#     df_clean = df.dropna(subset=['task_description', 'task_complexity'])

#     print(f"Training samples: {len(df_clean)}")
#     print(f"Complexity distribution:\n{df_clean['task_complexity'].value_counts().sort_index()}")

#     # Split data for evaluation
#     from sklearn.model_selection import train_test_split
#     train_df, test_df = train_test_split(df_clean, test_size=0.2, random_state=42)

#     # Train model
#     classifier = ComplexityClassifier()
#     classifier.fit(
#         train_df['task_description'],
#         train_df['task_complexity']
#     )

#     # Evaluate
#     metrics = classifier.evaluate(
#         test_df['task_description'],
#         test_df['task_complexity']
#     )

#     print(f"\nComplexity Classifier Performance:")
#     print(f"  Accuracy: {metrics['accuracy']:.3f}")
#     print(f"  Mean Absolute Error: {metrics['mean_absolute_error']:.3f}")

#     # Show feature importance
#     print("\nTop 10 Important Features (words/phrases):")
#     importance_df = classifier.get_feature_importance(top_n=10)
#     for idx, row in tqdm(importance_df.iterrows(), total=len(importance_df), desc="Displaying features"):
#         print(f"  {row['feature']}: {row['importance']:.4f}")

#     # Save model
#     classifier.save()

#     return classifier


def train_time_estimator(
    df: pd.DataFrame,
    preprocessor: DataPreprocessor,
    tune_hyperparameters: bool = True
) -> tuple[TimeEstimator, float]:
    """
    Train the time estimation model

    Args:
        df: DataFrame with required columns
        preprocessor: Fitted DataPreprocessor instance
        tune_hyperparameters: Whether to perform hyperparameter tuning

    Returns:
        Tuple of (trained TimeEstimator, confidence score in [0.0, 1.0])
    """
    print("\n" + "=" * 60)
    print("TRAINING TIME ESTIMATOR")
    print("=" * 60)

    # Prepare data
    X_train, X_test, y_train, y_test = preprocessor.prepare_training_data(df)

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Number of features: {X_train.shape[1]}")

    # Print target statistics
    print(f"\nTarget (actual_time) statistics:")
    print(f"  Mean: {y_train.mean():.2f} hours")
    print(f"  Median: {np.median(y_train):.2f} hours")
    print(f"  Std: {y_train.std():.2f} hours")
    print(f"  Min: {y_train.min():.2f} hours")
    print(f"  Max: {y_train.max():.2f} hours")

    # Initialize estimator
    estimator = TimeEstimator()

    # Hyperparameter tuning (if enabled)
    if tune_hyperparameters and HYPERPARAMETER_TUNING_CONFIG['enabled']:
        print("\n" + "=" * 60)
        print("HYPERPARAMETER TUNING")
        print("=" * 60)

        tuning_results = estimator.tune_hyperparameters(
            X_train,
            y_train,
            method=HYPERPARAMETER_TUNING_CONFIG['method'],
            n_iter=HYPERPARAMETER_TUNING_CONFIG['n_iter'],
            cv_folds=HYPERPARAMETER_TUNING_CONFIG['cv_folds'],
            verbose=HYPERPARAMETER_TUNING_CONFIG['verbose']
        )

        print("\n" + "=" * 60)
        print("FINAL TRAINING WITH BEST PARAMETERS")
        print("=" * 60)

        # Train with best parameters on full training set with early stopping
        estimator.fit(X_train, y_train, X_test, y_test)
    else:
        print("\nSkipping hyperparameter tuning (using default parameters from config)")
        # Train model with default parameters
        estimator.fit(X_train, y_train, X_test, y_test)

    # Cross-validation for robustness check
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION")
    print("=" * 60)

    # Combine train and test for CV
    X_full = np.vstack([X_train, X_test])
    y_full = np.concatenate([y_train, y_test])
    cv_results = estimator.cross_validate(X_full, y_full, cv_folds=5)

    # Evaluate
    train_metrics = estimator.evaluate(X_train, y_train)
    test_metrics = estimator.evaluate(X_test, y_test)

    print("\n" + "=" * 60)
    print("FINAL MODEL PERFORMANCE")
    print("=" * 60)

    print(f"\n  Training Set:")
    print(f"    MAE: {train_metrics['mae']:.3f} hours")
    print(f"    RMSE: {train_metrics['rmse']:.3f} hours")
    print(f"    R²: {train_metrics['r2']:.3f}")
    print(f"    MAPE: {train_metrics['mape']:.2f}%")

    print(f"\n  Test Set:")
    print(f"    MAE: {test_metrics['mae']:.3f} hours")
    print(f"    RMSE: {test_metrics['rmse']:.3f} hours")
    print(f"    R²: {test_metrics['r2']:.3f}")
    print(f"    MAPE: {test_metrics['mape']:.2f}%")

    # Check for overfitting
    mae_diff = train_metrics['mae'] - test_metrics['mae']
    r2_diff = train_metrics['r2'] - test_metrics['r2']

    print(f"\n  Overfitting Check:")
    print(f"    MAE difference (train - test): {mae_diff:.3f} hours")
    print(f"    R² difference (train - test): {r2_diff:.3f}")

    if mae_diff < -0.5:
        print("    ⚠️  WARNING: Model may be underfitting (train MAE > test MAE)")
    elif mae_diff > 0.5:
        print("    ⚠️  WARNING: Model may be overfitting (train MAE << test MAE)")
    else:
        print("    ✓ Model generalization looks good!")

    # Confidence score: cross-validated R² (variance in held-out actual times
    # the model explains), reported as a percentage.
    confidence = estimator.get_confidence_score(cv_results)
    print("\n" + "=" * 60)
    print("MODEL CONFIDENCE")
    print("=" * 60)
    print(f"  Confidence score: {confidence * 100:.1f}%  (cross-validated R²)")

    # Save model
    estimator.save()
    preprocessor.save_encoders()

    return estimator, confidence


def main():
    parser = argparse.ArgumentParser(
        description='Train task time estimation models'
    )
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to training data CSV file'
    )
    parser.add_argument(
        '--skip-complexity',
        action='store_true',
        help='Skip training complexity classifier'
    )
    parser.add_argument(
        '--skip-tuning',
        action='store_true',
        help='Skip hyperparameter tuning (use default parameters from config)'
    )

    args = parser.parse_args()

    # Ensure directories exist
    ensure_directories()

    # Load data
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)
    print(f"Data file: {args.data}")

    if not Path(args.data).exists():
        print(f"Error: Data file not found: {args.data}")
        sys.exit(1)

    df = pd.read_csv(args.data)
    print(f"Loaded {len(df)} samples")
    print(f"Columns: {list(df.columns)}")

    # # Train complexity classifier (if not skipped and column exists)
    # if not args.skip_complexity:
    #     try:
    #         train_complexity_classifier(df)
    #     except Exception as e:
    #         print(f"Warning: Could not train complexity classifier: {e}")

    # Train time estimator
    preprocessor = DataPreprocessor()
    estimator, confidence = train_time_estimator(
        df,
        preprocessor,
        tune_hyperparameters=not args.skip_tuning
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nModel confidence score: {confidence * 100:.1f}%")
    print("\nModels saved to:", Path("data/models").resolve())
    print("\nTo make predictions, run:")
    print("  python predict.py --complexity 5 --developer 'john'")


if __name__ == "__main__":
    main()
