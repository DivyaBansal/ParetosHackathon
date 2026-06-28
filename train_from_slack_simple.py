"""
Simplified training pipeline: Load from slack_features.json, assign default complexity, train, and visualize

This script:
1. Loads data from slack_features.json
2. Assigns default complexity (5) to all tasks (skipping expensive LLM calls)
3. Trains XGBoost time estimator with hyperparameter tuning
4. Generates comprehensive visualizations and metrics
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Tuple

from src.config import ensure_directories, MODELS_DIR
from src.preprocessing import DataPreprocessor
from src.time_estimator import TimeEstimator


def create_visualizations(
    estimator: TimeEstimator,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path
) -> None:
    """
    Generate and save training visualizations

    Args:
        estimator: Trained TimeEstimator model
        X_train: Training features
        X_test: Test features
        y_train: Training targets
        y_test: Test targets
        output_dir: Directory to save plots
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set style for better-looking plots
    plt.style.use('seaborn-v0_8-darkgrid')

    # 1. Loss Curves (Training History)
    print("\nGenerating loss curves plot...")
    fig, ax = plt.subplots(figsize=(10, 6))

    # Extract training history from XGBoost model
    if hasattr(estimator.model, 'evals_result_'):
        results = estimator.model.evals_result()
        epochs = len(results['validation_0']['rmse'])
        x_axis = range(0, epochs)

        # Plot training & validation loss
        ax.plot(x_axis, results['validation_0']['rmse'], label='Train RMSE', linewidth=2)
        ax.plot(x_axis, results['validation_1']['rmse'], label='Validation RMSE', linewidth=2)

        # Mark best iteration
        if hasattr(estimator.model, 'best_iteration'):
            ax.axvline(x=estimator.model.best_iteration, color='r',
                      linestyle='--', label=f'Best Iteration ({estimator.model.best_iteration})')

        ax.set_xlabel('Boosting Round', fontsize=12)
        ax.set_ylabel('RMSE (hours)', fontsize=12)
        ax.set_title('Training and Validation Loss Curves', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / 'loss_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {output_dir / 'loss_curves.png'}")
    else:
        print("  Warning: Training history not available (model may not have been trained with eval_set)")

    # 2. Predictions Scatter Plot (Actual vs Predicted)
    print("Generating predictions scatter plot...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Train set
    y_train_pred = estimator.predict(X_train)
    ax1.scatter(y_train, y_train_pred, alpha=0.5, s=20, edgecolors='k', linewidth=0.5)

    # Perfect prediction line
    max_val = max(y_train.max(), y_train_pred.max())
    min_val = min(y_train.min(), y_train_pred.min())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')

    ax1.set_xlabel('Actual Time (hours)', fontsize=12)
    ax1.set_ylabel('Predicted Time (hours)', fontsize=12)
    ax1.set_title('Training Set Predictions', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Test set
    y_test_pred = estimator.predict(X_test)
    ax2.scatter(y_test, y_test_pred, alpha=0.5, s=20, edgecolors='k', linewidth=0.5, color='orange')

    max_val = max(y_test.max(), y_test_pred.max())
    min_val = min(y_test.min(), y_test_pred.min())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')

    ax2.set_xlabel('Actual Time (hours)', fontsize=12)
    ax2.set_ylabel('Predicted Time (hours)', fontsize=12)
    ax2.set_title('Test Set Predictions', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'predictions_scatter.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir / 'predictions_scatter.png'}")

    # 3. Residual Plot
    print("Generating residual plot...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Train residuals
    train_residuals = y_train - y_train_pred
    ax1.scatter(y_train_pred, train_residuals, alpha=0.5, s=20, edgecolors='k', linewidth=0.5)
    ax1.axhline(y=0, color='r', linestyle='--', lw=2)
    ax1.set_xlabel('Predicted Time (hours)', fontsize=12)
    ax1.set_ylabel('Residual (Actual - Predicted)', fontsize=12)
    ax1.set_title('Training Set Residuals', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # Test residuals
    test_residuals = y_test - y_test_pred
    ax2.scatter(y_test_pred, test_residuals, alpha=0.5, s=20, edgecolors='k', linewidth=0.5, color='orange')
    ax2.axhline(y=0, color='r', linestyle='--', lw=2)
    ax2.set_xlabel('Predicted Time (hours)', fontsize=12)
    ax2.set_ylabel('Residual (Actual - Predicted)', fontsize=12)
    ax2.set_title('Test Set Residuals', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'residuals.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_dir / 'residuals.png'}")


def train_time_estimator_with_viz(
    df: pd.DataFrame,
    preprocessor: DataPreprocessor,
    tune_hyperparameters: bool = True
) -> Tuple[TimeEstimator, Dict[str, Any], Dict[str, Any]]:
    """
    Train time estimator and return model with metrics

    Args:
        df: Preprocessed DataFrame with task_complexity column
        preprocessor: DataPreprocessor instance
        tune_hyperparameters: Whether to perform hyperparameter tuning

    Returns:
        Tuple of (estimator, train_metrics, test_metrics)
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
    if tune_hyperparameters:
        print("\n" + "=" * 60)
        print("HYPERPARAMETER TUNING")
        print("=" * 60)

        from src.config import HYPERPARAMETER_TUNING_CONFIG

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
        print("    WARNING: Model may be underfitting (train MAE > test MAE)")
    elif mae_diff > 0.5:
        print("    WARNING: Model may be overfitting (train MAE << test MAE)")
    else:
        print("    Model generalization looks good!")

    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    plots_dir = Path("data/processed/training_plots")
    create_visualizations(estimator, X_train, X_test, y_train, y_test, plots_dir)

    # Save model
    estimator.save()
    preprocessor.save_encoders()

    return estimator, train_metrics, test_metrics


def main():
    """Main training pipeline"""
    print("=" * 60)
    print("SLACK TASK TIME ESTIMATION - TRAINING PIPELINE")
    print("=" * 60)

    # Ensure directories exist
    ensure_directories()

    # Path to JSON data
    json_file = "slack_features.json"

    if not Path(json_file).exists():
        print(f"Error: {json_file} not found!")
        sys.exit(1)

    print(f"\nJSON file: {json_file}")

    # Step 1: Load and preprocess data (without LLM complexity prediction)
    print("\n" + "=" * 60)
    print("STEP 1: LOADING AND PREPROCESSING DATA")
    print("=" * 60)

    preprocessor = DataPreprocessor()

    print("\nLoading from JSON and assigning default complexity...")

    # Load JSON without LLM prediction
    df = preprocessor.load_from_json(json_file)

    # Assign default complexity of 5 (moderate) to all tasks
    df['task_complexity'] = 5

    print(f"\nAssigned default complexity (5) to all tasks")
    print(f"Complexity distribution:\n{df['task_complexity'].value_counts().sort_index()}")

    print(f"\nDataFrame shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df[['task_id', 'developer', 'actual_time', 'task_complexity']].head())

    # Step 2: Train model
    print("\n" + "=" * 60)
    print("STEP 2: TRAINING TIME ESTIMATION MODEL")
    print("=" * 60)

    estimator, train_metrics, test_metrics = train_time_estimator_with_viz(
        df,
        preprocessor,
        tune_hyperparameters=True
    )

    # Final Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE - FINAL SUMMARY")
    print("=" * 60)

    print(f"\nDataset:")
    print(f"  Total tasks: {len(df)}")
    print(f"  Unique developers: {df['developer'].nunique()}")
    print(f"  Unique teams: {df['team'].nunique()}")

    print(f"\nFinal Loss Metrics:")
    print(f"  Training Set:")
    print(f"    MAE:  {train_metrics['mae']:.3f} hours")
    print(f"    RMSE: {train_metrics['rmse']:.3f} hours")
    print(f"    R²:   {train_metrics['r2']:.3f}")

    print(f"\n  Test Set:")
    print(f"    MAE:  {test_metrics['mae']:.3f} hours")
    print(f"    RMSE: {test_metrics['rmse']:.3f} hours")
    print(f"    R²:   {test_metrics['r2']:.3f}")

    print(f"\nModel artifacts saved to: {MODELS_DIR}")
    print(f"Training plots saved to: data/processed/training_plots/")

    print("\n" + "=" * 60)
    print("All done! You can now use the model for predictions.")
    print("Run: python predict.py --complexity 5 --developer 'Backend Developer 1'")
    print("=" * 60)


if __name__ == "__main__":
    main()
