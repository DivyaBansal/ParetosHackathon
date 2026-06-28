# Architecture Documentation

## System Overview

The Task Time Estimator is a machine learning system that predicts actual task completion times based on historical data. It consists of two main models working together.

## Component Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   User Input                            │
│  (Task Description, Developer, Estimated Time)          │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│         Complexity Classifier (Optional)                 │
│  - TF-IDF Vectorization                                 │
│  - Random Forest Classifier                             │
│  - Output: Complexity (1-10)                            │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              Data Preprocessing                          │
│  - One-Hot Encode Developer                             │
│  - Scale Numerical Features                             │
│  - Combine Feature Vectors                              │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│              Time Estimator                              │
│  - XGBoost Gradient Boosting                            │
│  - Input: [complexity, estimated_time, developer_ohc]   │
│  - Output: Predicted Actual Time                        │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                 Prediction Output                        │
│  - Predicted Time                                       │
│  - Confidence Intervals (optional)                      │
│  - Comparison with Estimate                             │
└─────────────────────────────────────────────────────────┘
```

## Module Breakdown

### 1. src/config.py
**Purpose**: Central configuration management

**Key Components**:
- File paths for models and data
- Model hyperparameters
- Feature definitions
- Training configuration

**Usage**:
```python
from src.config import TIME_ESTIMATOR_CONFIG, MODELS_DIR
```

### 2. src/preprocessing.py
**Purpose**: Data cleaning and feature engineering

**Key Classes**:
- `DataPreprocessor`: Main preprocessing class

**Key Methods**:
- `load_data()`: Load CSV training data
- `clean_data()`: Remove outliers and invalid entries
- `fit_encoders()`: Fit one-hot encoder and scaler
- `transform_features()`: Transform data for model input
- `prepare_training_data()`: Complete train/test split pipeline

**Data Flow**:
```
Raw CSV → Clean Data → Encode Features → Scaled Features → Model Input
```

### 3. src/complexity_classifier.py
**Purpose**: Classify task complexity from descriptions

**Algorithm**: Random Forest Classifier with TF-IDF features

**Key Methods**:
- `fit()`: Train on task descriptions and complexity labels
- `predict()`: Predict complexity (1-10)
- `predict_proba()`: Get probability distribution
- `evaluate()`: Calculate accuracy and MAE

**Feature Engineering**:
- TF-IDF vectorization (max 500 features)
- Unigrams and bigrams
- English stop words removed

### 4. src/time_estimator.py
**Purpose**: Predict actual task completion time

**Algorithm**: XGBoost Gradient Boosting Regressor

**Input Features**:
1. Task complexity (scaled)
2. Estimated time (scaled)
3. Developer (one-hot encoded)

**Key Methods**:
- `fit()`: Train the regressor
- `predict()`: Predict actual time
- `evaluate()`: Calculate MAE, RMSE, R², MAPE
- `get_prediction_interval()`: Uncertainty estimation

**Model Configuration**:
- 200 estimators
- Max depth: 6
- Learning rate: 0.1
- Subsample: 0.8

## Training Pipeline

### train.py Flow

```
1. Load CSV data
   ↓
2. Train Complexity Classifier (if task_description exists)
   - Split train/test (80/20)
   - Train Random Forest
   - Evaluate and save
   ↓
3. Train Time Estimator
   - Clean data (remove outliers)
   - Fit encoders (one-hot, scaler)
   - Split train/test (80/20)
   - Train XGBoost
   - Evaluate on both sets
   - Save model + encoders
   ↓
4. Display metrics and feature importance
```

### Key Training Steps

**Data Cleaning**:
- Remove null values in critical columns
- Ensure complexity in [1, 10]
- Remove negative/zero times
- IQR-based outlier removal (3×IQR)
- Normalize developer names (lowercase, strip)

**Train/Test Split**:
- 80% training, 20% testing
- Random state: 42 (reproducible)
- Stratification: Not used (regression task)

**Model Training**:
- Fit on training set
- Optionally use validation for early stopping
- Save artifacts to `data/models/`

## Prediction Pipeline

### predict.py Flow

```
1. Load saved models and encoders
   ↓
2. Optional: Classify complexity from description
   ↓
3. Preprocess input
   - One-hot encode developer
   - Scale numerical features
   ↓
4. Make prediction
   - XGBoost inference
   - Optional: Calculate uncertainty
   ↓
5. Format and display results
```

## Data Format

### Training Data Schema

| Column | Type | Description | Required |
|--------|------|-------------|----------|
| task_complexity | int | Complexity level (1-10) | Yes |
| developer | string | Developer name | Yes |
| estimated_time | float | Estimated hours | Yes |
| actual_time | float | Actual hours (target) | Yes |
| task_description | string | Task description | No* |

*Required for complexity classifier training

### Feature Engineering

**Numerical Features** (scaled):
- task_complexity: [1, 10] → standardized
- estimated_time: hours → standardized

**Categorical Features** (one-hot encoded):
- developer: string → binary vectors
  - Example: 3 developers → 3 binary columns

**Final Feature Vector**:
```
[complexity_scaled, estimated_time_scaled, dev1, dev2, dev3, ...]
```

For 3 developers: 5 features total

## Model Performance

### Evaluation Metrics

**Regression Metrics**:
- **MAE** (Mean Absolute Error): Average absolute difference in hours
- **RMSE** (Root Mean Squared Error): Penalizes large errors
- **R²** (R-squared): Proportion of variance explained (0-1)
- **MAPE** (Mean Absolute Percentage Error): Percentage error
- **Median AE**: Robust to outliers

**Classification Metrics** (Complexity):
- **Accuracy**: Exact match rate
- **MAE**: Average level difference
- **Per-class precision/recall**: For each complexity level

### Expected Performance

With 2000 training samples:
- MAE: 1.5-3 hours
- RMSE: 2-4 hours
- R²: 0.70-0.85
- MAPE: 15-25%

## File Artifacts

### Saved Models (data/models/)

| File | Description |
|------|-------------|
| complexity_classifier.joblib | Complexity classifier + vectorizer |
| time_estimator.joblib | XGBoost time prediction model |
| developer_encoder.joblib | One-hot encoder for developers |
| scaler.joblib | StandardScaler for numerical features |

## Uncertainty Estimation

The system provides prediction intervals using a simplified approach:

1. Calculate point prediction
2. Estimate error margin (±20% × 1.96 for 95% CI)
3. Return [lower_bound, upper_bound]

**Note**: For production, consider:
- Quantile regression
- Bootstrapping
- Conformal prediction

## Scalability Considerations

### Current Design (MVP)
- In-memory data processing
- Single-threaded training
- Joblib serialization
- Local file storage

### For Production Scale (>10K samples)
- Consider: Dask for large datasets
- Distributed training (XGBoost distributed mode)
- Model registry (MLflow)
- API containerization (Docker)
- Database backend (PostgreSQL)

## Extension Points

### Easy Extensions

1. **Add More Features**:
   - Edit `src/preprocessing.py` to include new columns
   - Update `FEATURES` in `src/config.py`

2. **Change Model Algorithm**:
   - Edit `_create_model()` in `src/time_estimator.py`
   - Try: LightGBM, CatBoost, Neural Networks

3. **Improve Complexity Classifier**:
   - Use better text features (Word2Vec, BERT)
   - Try deep learning models

4. **Add Validation**:
   - K-fold cross-validation
   - Time-based splits (if temporal data)

### Advanced Extensions

1. **Real-time API**: Convert to FastAPI/Flask service
2. **Model Monitoring**: Track prediction drift over time
3. **Active Learning**: Request labels for uncertain predictions
4. **Multi-task Learning**: Predict both time and complexity together
5. **Personalization**: Per-developer calibration

## Code Quality

### Type Hints
All functions use Python type hints:
```python
def predict(self, X: np.ndarray) -> np.ndarray:
```

### Documentation
- Module docstrings
- Class docstrings
- Method docstrings with Args/Returns

### Error Handling
- Input validation
- Model existence checks
- Graceful degradation

## Testing Strategy (Future)

Recommended tests:

1. **Unit Tests**:
   - Data preprocessing functions
   - Feature encoding
   - Model save/load

2. **Integration Tests**:
   - Full training pipeline
   - End-to-end prediction

3. **Performance Tests**:
   - Prediction latency
   - Training time benchmarks

## Dependencies

### Core ML
- scikit-learn: Preprocessing, Random Forest
- xgboost: Gradient boosting
- numpy/pandas: Data manipulation

### Utilities
- joblib: Model persistence
- pydantic: Data validation

## Configuration Management

All settings in `src/config.py`:

```python
TIME_ESTIMATOR_CONFIG = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    ...
}
```

Modify these to tune model behavior without changing code.

## Deployment Considerations

### Model Versioning
- Save models with timestamps
- Track model performance over time
- A/B test new models

### Monitoring
- Log all predictions
- Track prediction distribution
- Alert on anomalies

### Updates
- Retrain monthly with new data
- Evaluate before deployment
- Gradual rollout

## Summary

This architecture provides:
- ✅ Clean separation of concerns
- ✅ Modular, testable components
- ✅ Easy to extend
- ✅ Production-ready patterns
- ✅ Comprehensive documentation

For a 2000-sample dataset, this design offers optimal balance between simplicity and capability.
