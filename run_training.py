"""
Run the full pipeline on slack_features.json:

  1. preprocessing.prepare_data_from_json  -> flatten the Slack JSON and
     predict each task's complexity (1-10) via the Claude API
  2. train.train_time_estimator            -> train + tune the XGBoost time
     estimator and save the model + encoders

Usage:
  python run_training.py            # with hyperparameter tuning (default)
  python run_training.py --skip-tuning
"""
import argparse
import sys
from pathlib import Path

from src.config import ensure_directories
from src.preprocessing import DataPreprocessor
from train import train_time_estimator


def main():
    parser = argparse.ArgumentParser(description="Train time estimator from slack_features.json")
    parser.add_argument("--data", default="slack_features.json", help="Path to the Slack features JSON")
    parser.add_argument("--skip-tuning", action="store_true", help="Skip hyperparameter tuning")
    args = parser.parse_args()

    ensure_directories()

    json_file = args.data
    if not Path(json_file).exists():
        print(f"Error: {json_file} not found")
        sys.exit(1)

    print("=" * 60)
    print("STEP 1: PREPROCESS  (prepare_data_from_json)")
    print("=" * 60)
    preprocessor = DataPreprocessor()
    df = preprocessor.prepare_data_from_json(json_file)
    print(f"\nPrepared DataFrame: {df.shape[0]} rows, columns={list(df.columns)}")

    print("\n" + "=" * 60)
    print("STEP 2: TRAIN  (train_time_estimator)")
    print("=" * 60)
    _, confidence = train_time_estimator(df, preprocessor, tune_hyperparameters=not args.skip_tuning)

    print("\nDone. Model + encoders saved under data/models/.")
    print(f"Training confidence score: {confidence * 100:.1f}%  (cross-validated R²)")


if __name__ == "__main__":
    main()
