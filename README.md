# Task Time Estimator

An ML-based system for predicting actual task completion times based on task complexity, developer, and initial time estimates.

## Overview

This project provides two main capabilities:

1. **Task Complexity Classifier**: Classifies programming tasks into complexity levels (1-10) based on task descriptions
2. **Time Estimator**: Predicts actual task completion time using:
   - Task complexity (1-10)
   - Developer name (one-hot encoded)
   - Previously estimated time

## Project Structure

```
task-time-estimator/
├── src/
│   ├── __init__.py
│   ├── config.py                 # Configuration settings
│   ├── preprocessing.py          # Data preprocessing & feature engineering
│   ├── complexity_classifier.py  # Task complexity classifier (1-10)
│   └── time_estimator.py         # Time prediction model
├── data/
│   ├── raw/                      # Place your training data here
│   ├── processed/                # Processed data cache
│   └── models/                   # Saved model artifacts
├── train.py                      # Training script
├── predict.py                    # Prediction script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip

### Setup

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Format

Your training data should be a CSV file with the following columns:

### Required columns:
- `task_complexity`: Integer from 1-10 (task complexity level)
- `developer`: String (developer name)
- `estimated_time`: Float (estimated time in hours)
- `actual_time`: Float (actual time taken in hours - target variable)

### Optional columns:
- `task_description`: String (task description text, for complexity classification)

### Example data:

```csv
task_complexity,developer,estimated_time,actual_time,task_description
5,john,8.0,10.5,"Implement user authentication API"
3,sarah,4.0,3.5,"Fix bug in login form validation"
8,john,16.0,20.0,"Refactor database connection pooling"
2,mike,2.0,2.5,"Update documentation for API endpoints"
```

## Training

Place your training data CSV file in the `data/raw/` directory, then run:

```bash
python train.py --data data/raw/your_data.csv
```

### Training Options

```bash
# Skip complexity classifier training (if you don't have task_description column)
python train.py --data data/raw/your_data.csv --skip-complexity
```

### What happens during training:

1. **Data Preprocessing**:
   - Cleans and validates data
   - Removes outliers (using IQR method)
   - One-hot encodes developer names
   - Scales numerical features

2. **Model Training**:
   - Trains complexity classifier (if task_description available)
   - Trains XGBoost time estimator
   - Evaluates performance on test set
   - Saves models to `data/models/`

3. **Output**:
   - Model performance metrics (MAE, RMSE, R², MAPE)
   - Feature importance analysis
   - Saved model artifacts

## Prediction

### Basic Usage

Predict task completion time with known complexity:

```bash
python predict.py --complexity 5 --developer "john" --estimated-time 8.0
```

### Predict with Uncertainty

Get prediction intervals (95% confidence):

```bash
python predict.py --complexity 7 --developer "sarah" --estimated-time 12.0 --uncertainty
```

### Auto-classify Complexity

Classify complexity from task description and predict time:

```bash
python predict.py --task "Implement user authentication system" --developer "john" --estimated-time 8.0
```

### Prediction Options

```
--complexity COMPLEXITY   Task complexity (1-10)
--task TASK              Task description (auto-classifies complexity)
--developer DEVELOPER    Developer name (required)
--estimated-time TIME    Previously estimated time in hours (required)
--uncertainty            Show prediction uncertainty interval
```

## Model Details

### Time Estimator

- **Algorithm**: XGBoost Gradient Boosting Regressor
- **Features**:
  - Task complexity (scaled)
  - Estimated time (scaled)
  - Developer (one-hot encoded)
- **Target**: Actual completion time (hours)
- **Performance Metrics**: MAE, RMSE, R², MAPE

### Complexity Classifier

- **Algorithm**: Random Forest Classifier
- **Features**: TF-IDF vectors from task descriptions
- **Classes**: 1-10 (complexity levels)
- **Performance Metrics**: Accuracy, MAE

## Example Workflow

### 1. Prepare your data

Create a CSV file with your historical task data:

```csv
task_complexity,developer,estimated_time,actual_time
5,john,8.0,10.5
3,sarah,4.0,3.5
8,john,16.0,20.0
```

### 2. Train the model

```bash
python train.py --data data/raw/task_data.csv
```

Expected output:
```
============================================================
LOADING DATA
============================================================
Data file: data/raw/task_data.csv
Loaded 2000 samples
...
============================================================
TRAINING TIME ESTIMATOR
============================================================
Data cleaning: 2000 -> 1950 samples
Unique developers: 15
Training samples: 1560
Test samples: 390
...
Time Estimator Performance:
  Test Set:
    MAE: 2.15 hours
    RMSE: 3.42 hours
    R²: 0.78
    MAPE: 18.50%
============================================================
TRAINING COMPLETE
============================================================
```

### 3. Make predictions

```bash
python predict.py --complexity 6 --developer "john" --estimated-time 10.0 --uncertainty
```

Expected output:
```
============================================================
TASK TIME PREDICTION
============================================================

Task Complexity: 6/10
Developer: john
Estimated Time: 10.00 hours

Predicting actual completion time...

============================================================
PREDICTION RESULTS
============================================================

Predicted Actual Time: 12.45 hours
95% Confidence Interval: [9.96, 14.94] hours

Difference from Estimate: +2.45 hours (+24.5%)
⚠️  Task likely to take LONGER than estimated
```

## Model Performance Expectations

With ~2000 training samples, you can expect:

- **MAE**: 1.5-3 hours (depending on data quality)
- **RMSE**: 2-4 hours
- **R² Score**: 0.70-0.85
- **MAPE**: 15-25%

Performance improves with:
- More training data
- Consistent developer naming
- Accurate initial estimates
- Diverse complexity levels in training data

## Troubleshooting

### "Required model files not found"

Run training first:
```bash
python train.py --data data/raw/your_data.csv
```

### "Missing required columns"

Ensure your CSV has these columns:
- `task_complexity`
- `developer`
- `estimated_time`
- `actual_time`

### "Developer not seen during training"

The model handles unknown developers gracefully (they're treated as a new category). However, predictions may be less accurate. Consider retraining with more developer data.

### Low model performance

Try:
- Increase training data size
- Remove outliers manually
- Ensure consistent data quality
- Check for data entry errors

## Advanced Usage

### Python API

You can also use the models programmatically:

```python
from src.preprocessing import DataPreprocessor
from src.time_estimator import TimeEstimator

# Load models
preprocessor = DataPreprocessor()
preprocessor.load_encoders()

estimator = TimeEstimator()
estimator.load()

# Preprocess input
X = preprocessor.preprocess_single_input(
    task_complexity=5,
    developer="john",
    estimated_time=8.0
)

# Predict
predicted_time = estimator.predict(X)[0]
print(f"Predicted time: {predicted_time:.2f} hours")
```

### Feature Importance

After training, check which features are most important:

```python
from src.time_estimator import TimeEstimator
from src.preprocessing import DataPreprocessor

preprocessor = DataPreprocessor()
preprocessor.load_encoders()

estimator = TimeEstimator()
estimator.load()

# Get feature importance
feature_names = preprocessor.get_feature_names()
importance_df = estimator.get_feature_importance(feature_names, top_n=10)
print(importance_df)
```

## Configuration

Modify [src/config.py](src/config.py) to adjust:

- Model hyperparameters
- Train/test split ratio
- Cross-validation folds
- File paths

## Dependencies

- `scikit-learn` - ML algorithms and preprocessing
- `xgboost` - Gradient boosting implementation
- `pandas` - Data manipulation
- `numpy` - Numerical operations
- `joblib` - Model serialization
- `pydantic` - Data validation

## License

MIT License

## Support

For issues or questions, please check:
1. This README
2. Training data format
3. Model file existence in `data/models/`
