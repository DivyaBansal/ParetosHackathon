"""
Task time estimator - Predicts actual task completion time
"""
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Any
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, cross_validate as sk_cross_validate
from xgboost import XGBRegressor
import joblib

from src.config import (
    TIME_ESTIMATOR_CONFIG,
    TIME_ESTIMATOR_MODEL_PATH,
    HYPERPARAMETER_TUNING_CONFIG,
    HYPERPARAMETER_SEARCH_SPACE
)


class TimeEstimator:
    """
    Predicts actual task completion time based on:
    - Task complexity (1-10)
    - Developer (one-hot encoded)
    - Previously estimated time

    Uses XGBoost Gradient Boosting for regression
    """

    def __init__(self):
        self.model: Optional[XGBRegressor] = None

    def _create_model(self, early_stopping: bool = False) -> XGBRegressor:
        """Create and configure the XGBoost regressor with regularization

        Args:
            early_stopping: If True, set early_stopping_rounds on the estimator.
                In xgboost >= 2.0 this is a constructor argument (it was removed
                from .fit()), and it requires an eval_set at fit time — so leave
                it off for plain fit / cross-validation (which fit without one).
        """
        params = dict(
            n_estimators=TIME_ESTIMATOR_CONFIG['n_estimators'],
            max_depth=TIME_ESTIMATOR_CONFIG['max_depth'],
            learning_rate=TIME_ESTIMATOR_CONFIG['learning_rate'],
            subsample=TIME_ESTIMATOR_CONFIG['subsample'],
            colsample_bytree=TIME_ESTIMATOR_CONFIG['colsample_bytree'],
            reg_alpha=TIME_ESTIMATOR_CONFIG['reg_alpha'],  # L1 regularization
            reg_lambda=TIME_ESTIMATOR_CONFIG['reg_lambda'],  # L2 regularization
            min_child_weight=TIME_ESTIMATOR_CONFIG['min_child_weight'],
            gamma=TIME_ESTIMATOR_CONFIG['gamma'],
            random_state=TIME_ESTIMATOR_CONFIG['random_state'],
            objective='reg:squarederror',
            tree_method='hist',  # Faster training
            n_jobs=-1  # Use all CPU cores
        )
        if early_stopping:
            params['early_stopping_rounds'] = TIME_ESTIMATOR_CONFIG.get(
                'early_stopping_rounds', 20
            )
        return XGBRegressor(**params)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> 'TimeEstimator':
        """
        Train the time estimator model

        Args:
            X_train: Training features (scaled)
            y_train: Training target (actual_time)
            X_val: Optional validation features for early stopping
            y_val: Optional validation target

        Returns:
            self
        """
        # Set up early stopping if validation set provided. In xgboost >= 2.0
        # early_stopping_rounds is a constructor argument (removed from .fit()).
        if X_val is not None and y_val is not None:
            self.model = self._create_model(early_stopping=True)
            eval_set = [(X_train, y_train), (X_val, y_val)]
            self.model.fit(
                X_train,
                y_train,
                eval_set=eval_set,
                verbose=False
            )
        else:
            self.model = self._create_model(early_stopping=False)
            self.model.fit(X_train, y_train)

        return self

    def tune_hyperparameters(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        method: str = 'random',
        n_iter: int = 50,
        cv_folds: int = 3,
        verbose: int = 1
    ) -> Dict[str, Any]:
        """
        Tune hyperparameters using RandomizedSearchCV or GridSearchCV

        Args:
            X_train: Training features
            y_train: Training target
            method: 'random' for RandomizedSearchCV or 'grid' for GridSearchCV
            n_iter: Number of iterations for random search
            cv_folds: Number of cross-validation folds
            verbose: Verbosity level

        Returns:
            Dictionary with best parameters and best score
        """
        print(f"\nTuning hyperparameters using {method.upper()} search...")
        print(f"Cross-validation folds: {cv_folds}")
        print(f"Search space size: {np.prod([len(v) for v in HYPERPARAMETER_SEARCH_SPACE.values()]):,} combinations")

        # Create base model
        base_model = XGBRegressor(
            random_state=TIME_ESTIMATOR_CONFIG['random_state'],
            objective='reg:squarederror',
            tree_method='hist',
            n_jobs=-1
        )

        # Choose search method
        if method.lower() == 'random':
            print(f"Testing {n_iter} random combinations...")
            search = RandomizedSearchCV(
                estimator=base_model,
                param_distributions=HYPERPARAMETER_SEARCH_SPACE,
                n_iter=n_iter,
                cv=cv_folds,
                scoring=HYPERPARAMETER_TUNING_CONFIG['scoring'],
                verbose=verbose,
                n_jobs=HYPERPARAMETER_TUNING_CONFIG['n_jobs'],
                random_state=TIME_ESTIMATOR_CONFIG['random_state']
            )
        else:  # grid search
            print(f"Testing all combinations (this may take a while)...")
            search = GridSearchCV(
                estimator=base_model,
                param_grid=HYPERPARAMETER_SEARCH_SPACE,
                cv=cv_folds,
                scoring=HYPERPARAMETER_TUNING_CONFIG['scoring'],
                verbose=verbose,
                n_jobs=HYPERPARAMETER_TUNING_CONFIG['n_jobs']
            )

        # Perform search
        search.fit(X_train, y_train)

        # Set the best model
        self.model = search.best_estimator_

        results = {
            'best_params': search.best_params_,
            'best_score': -search.best_score_,  # Negate because we use neg_mean_absolute_error
            'cv_results': search.cv_results_
        }

        print(f"\nBest hyperparameters found:")
        for param, value in search.best_params_.items():
            print(f"  {param}: {value}")
        print(f"\nBest cross-validation MAE: {results['best_score']:.3f} hours")

        return results

    def cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 5
    ) -> Dict[str, Any]:
        """
        Perform cross-validation to assess model generalization

        Args:
            X: Feature array
            y: Target array
            cv_folds: Number of cross-validation folds

        Returns:
            Dictionary with cross-validation scores (MAE and R²). The mean R²
            is the basis for the model's confidence score.
        """
        print(f"\nPerforming {cv_folds}-fold cross-validation...")

        # Use a fresh estimator without early stopping: the CV refits on each
        # fold with no eval_set, which would error if early_stopping_rounds were
        # set on the constructor. One CV pass yields both MAE and R².
        cv_model = self._create_model(early_stopping=False)
        cv = sk_cross_validate(
            cv_model,
            X,
            y,
            cv=cv_folds,
            scoring=['neg_mean_absolute_error', 'r2'],
            n_jobs=-1
        )

        # Negate MAE (sklearn reports it as negative)
        scores = -cv['test_neg_mean_absolute_error']
        r2_scores = cv['test_r2']

        results = {
            'scores': scores,
            'mean': scores.mean(),
            'std': scores.std(),
            'min': scores.min(),
            'max': scores.max(),
            'r2_scores': r2_scores,
            'r2_mean': r2_scores.mean(),
            'r2_std': r2_scores.std()
        }

        print(f"Cross-validation MAE: {results['mean']:.3f} ± {results['std']:.3f} hours")
        print(f"  Min: {results['min']:.3f}, Max: {results['max']:.3f}")
        print(f"Cross-validation R²: {results['r2_mean']:.3f} ± {results['r2_std']:.3f}")

        return results

    def get_confidence_score(self, cv_results: Dict[str, Any]) -> float:
        """
        Derive a single confidence score (0.0-1.0) for the trained model from
        cross-validation results.

        The score is the mean cross-validated R² (how much of the variance in
        held-out actual times the model explains), clamped to [0, 1] so it reads
        as a percentage. Higher = more confident the model generalizes.

        Args:
            cv_results: The dict returned by cross_validate()

        Returns:
            Confidence score in [0.0, 1.0]
        """
        return float(np.clip(cv_results['r2_mean'], 0.0, 1.0))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict actual task completion time

        Args:
            X: Feature array (must be preprocessed)

        Returns:
            Predicted time in hours
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() or load() first.")

        predictions = self.model.predict(X)

        # Ensure non-negative predictions
        predictions = np.maximum(predictions, 0.1)

        return predictions

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> dict:
        """
        Evaluate model performance

        Args:
            X_test: Test features
            y_test: True actual times

        Returns:
            Dictionary with evaluation metrics
        """
        predictions = self.predict(X_test)

        metrics = {
            'mae': mean_absolute_error(y_test, predictions),
            'rmse': np.sqrt(mean_squared_error(y_test, predictions)),
            'r2': r2_score(y_test, predictions),
            'mape': self._mean_absolute_percentage_error(y_test, predictions),
            'median_ae': np.median(np.abs(y_test - predictions))
        }

        return metrics

    def _mean_absolute_percentage_error(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """Calculate Mean Absolute Percentage Error"""
        # Avoid division by zero
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    def get_prediction_interval(
        self,
        X: np.ndarray,
        confidence: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get prediction intervals (approximation using quantile regression)

        Args:
            X: Feature array
            confidence: Confidence level (default 0.95)

        Returns:
            Tuple of (lower_bound, upper_bound) arrays
        """
        predictions = self.predict(X)

        # Simple approximation: use standard deviation from training
        # In production, consider using quantile regression or bootstrapping
        std_factor = 1.96 if confidence == 0.95 else 2.576  # For 95% or 99%

        # Approximate standard error as percentage of prediction
        error_percentage = 0.2  # 20% error margin
        margin = predictions * error_percentage * std_factor

        lower = np.maximum(predictions - margin, 0.1)
        upper = predictions + margin

        return lower, upper

    def save(self, filepath: Optional[str] = None) -> None:
        """Save trained model to disk"""
        if self.model is None:
            raise ValueError("Model not trained yet")

        if filepath is None:
            filepath = TIME_ESTIMATOR_MODEL_PATH

        joblib.dump(self.model, filepath)
        print(f"Time estimator model saved to {filepath}")

    def load(self, filepath: Optional[str] = None) -> 'TimeEstimator':
        """Load trained model from disk"""
        if filepath is None:
            filepath = TIME_ESTIMATOR_MODEL_PATH

        self.model = joblib.load(filepath)
        print(f"Time estimator model loaded from {filepath}")
        return self

    def get_feature_importance(
        self,
        feature_names: list,
        top_n: int = 10
    ) -> pd.DataFrame:
        """
        Get feature importance scores

        Args:
            feature_names: List of feature names
            top_n: Number of top features to return

        Returns:
            DataFrame with features and their importance scores
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        # Get feature importances
        importances = self.model.feature_importances_

        # Create dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).head(top_n)

        return importance_df

    def predict_with_uncertainty(
        self,
        X: np.ndarray,
        confidence: float = 0.95
    ) -> dict:
        """
        Get prediction with uncertainty estimates

        Args:
            X: Feature array
            confidence: Confidence level

        Returns:
            Dictionary with prediction, lower/upper bounds, and confidence level
        """
        prediction = self.predict(X)
        lower, upper = self.get_prediction_interval(X, confidence)

        return {
            'prediction': prediction,
            'lower_bound': lower,
            'upper_bound': upper,
            'confidence': confidence
        }
