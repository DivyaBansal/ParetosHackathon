# """
# Task complexity classifier - Classifies programming tasks into complexity levels 1-10

# NOTE: This classifier has been replaced by LLM-based complexity prediction
# using Anthropic's Claude API (see DataPreprocessor.predict_complexity_with_llm).
# The code below is kept for reference but is not currently used.
# """
# import pandas as pd
# import numpy as np
# from typing import Optional, Union
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.metrics import classification_report, accuracy_score
# import joblib

# from src.config import COMPLEXITY_CONFIG, COMPLEXITY_MODEL_PATH


# # COMMENTED OUT: Replaced by LLM-based complexity prediction
# """
# class ComplexityClassifier:
#     """
#     Classifies programming tasks into complexity levels (1-10)

#     Uses TF-IDF features from task descriptions and a Random Forest classifier
#     """

#     def __init__(self):
#         self.model: Optional[RandomForestClassifier] = None
#         self.vectorizer: Optional[TfidfVectorizer] = None

#     def _create_model(self) -> RandomForestClassifier:
#         """Create and configure the classifier model"""
#         return RandomForestClassifier(
#             n_estimators=COMPLEXITY_CONFIG['n_estimators'],
#             max_depth=COMPLEXITY_CONFIG['max_depth'],
#             random_state=COMPLEXITY_CONFIG['random_state'],
#             class_weight='balanced',  # Handle imbalanced classes
#             n_jobs=-1  # Use all CPU cores
#         )

#     def fit(
#         self,
#         task_descriptions: pd.Series,
#         complexity_labels: pd.Series
#     ) -> 'ComplexityClassifier':
#         """
#         Train the complexity classifier

#         Args:
#             task_descriptions: Series of task description texts
#             complexity_labels: Series of complexity labels (1-10)

#         Returns:
#             self
#         """
#         # Create TF-IDF vectorizer
#         self.vectorizer = TfidfVectorizer(
#             max_features=500,
#             ngram_range=(1, 2),
#             stop_words='english',
#             min_df=2,
#             max_df=0.8
#         )

#         # Transform text to features
#         X = self.vectorizer.fit_transform(task_descriptions)

#         # Create and train model
#         self.model = self._create_model()
#         self.model.fit(X, complexity_labels)

#         return self

#     def predict(self, task_descriptions: Union[str, pd.Series, list]) -> np.ndarray:
#         """
#         Predict complexity for task description(s)

#         Args:
#             task_descriptions: Single description or list/Series of descriptions

#         Returns:
#             Array of predicted complexity levels (1-10)
#         """
#         if self.model is None or self.vectorizer is None:
#             raise ValueError("Model not trained. Call fit() or load() first.")

#         # Handle single string input
#         if isinstance(task_descriptions, str):
#             task_descriptions = [task_descriptions]

#         # Transform and predict
#         X = self.vectorizer.transform(task_descriptions)
#         predictions = self.model.predict(X)

#         return predictions

#     def predict_proba(self, task_descriptions: Union[str, pd.Series, list]) -> np.ndarray:
#         """
#         Predict probability distribution over complexity levels

#         Args:
#             task_descriptions: Single description or list/Series of descriptions

#         Returns:
#             Array of shape (n_samples, n_classes) with probability distributions
#         """
#         if self.model is None or self.vectorizer is None:
#             raise ValueError("Model not trained. Call fit() or load() first.")

#         # Handle single string input
#         if isinstance(task_descriptions, str):
#             task_descriptions = [task_descriptions]

#         # Transform and predict
#         X = self.vectorizer.transform(task_descriptions)
#         probabilities = self.model.predict_proba(X)

#         return probabilities

#     def evaluate(
#         self,
#         task_descriptions: pd.Series,
#         true_labels: pd.Series
#     ) -> dict:
#         """
#         Evaluate model performance

#         Args:
#             task_descriptions: Series of task descriptions
#             true_labels: True complexity labels

#         Returns:
#             Dictionary with evaluation metrics
#         """
#         predictions = self.predict(task_descriptions)

#         accuracy = accuracy_score(true_labels, predictions)
#         report = classification_report(
#             true_labels,
#             predictions,
#             output_dict=True,
#             zero_division=0
#         )

#         # Mean absolute error for ordinal nature of complexity
#         mae = np.mean(np.abs(predictions - true_labels))

#         return {
#             'accuracy': accuracy,
#             'mean_absolute_error': mae,
#             'classification_report': report
#         }

#     def save(self, filepath: Optional[str] = None) -> None:
#         """Save trained model and vectorizer to disk"""
#         if self.model is None or self.vectorizer is None:
#             raise ValueError("Model not trained yet")

#         if filepath is None:
#             filepath = COMPLEXITY_MODEL_PATH

#         # Save both model and vectorizer together
#         joblib.dump({
#             'model': self.model,
#             'vectorizer': self.vectorizer
#         }, filepath)

#         print(f"Complexity classifier saved to {filepath}")

#     def load(self, filepath: Optional[str] = None) -> 'ComplexityClassifier':
#         """Load trained model and vectorizer from disk"""
#         if filepath is None:
#             filepath = COMPLEXITY_MODEL_PATH

#         artifacts = joblib.load(filepath)
#         self.model = artifacts['model']
#         self.vectorizer = artifacts['vectorizer']

#         print(f"Complexity classifier loaded from {filepath}")
#         return self

#     def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
#         """
#         Get top N most important features (words/bigrams)

#         Args:
#             top_n: Number of top features to return

#         Returns:
#             DataFrame with features and their importance scores
#         """
#         if self.model is None or self.vectorizer is None:
#             raise ValueError("Model not trained yet")

#         # Get feature names and importances
#         feature_names = self.vectorizer.get_feature_names_out()
#         importances = self.model.feature_importances_

#         # Create dataframe and sort
#         importance_df = pd.DataFrame({
#             'feature': feature_names,
#             'importance': importances
#         }).sort_values('importance', ascending=False).head(top_n)

#         return importance_df
# """
