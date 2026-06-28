"""
Data preprocessing and feature engineering for task time estimation
"""
import pandas as pd
import numpy as np
import json
import os
from typing import Tuple, Optional, List, Union, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
from anthropic import Anthropic
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

from src.config import (
    TRAIN_CONFIG,
    FEATURES,
    DEVELOPER_ENCODER_PATH,
    SCALER_PATH,
    ANTHROPIC_CONFIG,
    ANTHROPIC_API_KEY_ENV
)


class DataPreprocessor:
    """Handles data loading, cleaning, and preprocessing"""

    def __init__(self):
        self.developer_encoder: Optional[OneHotEncoder] = None
        self.scaler: Optional[StandardScaler] = None
        self.developer_names: Optional[List[str]] = None

    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load training data from CSV file

        Expected columns:
        - task_description: str (for complexity classification)
        - task_complexity: int (1-10)
        - developer: str (developer name)
        - actual_time: float (hours, target variable)
        """
        df = pd.read_csv(filepath)

        # Validate required columns
        required_cols = ['task_complexity', 'developer', 'actual_time']
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate data"""
        df = df.copy()

        # Remove rows with missing values in critical columns
        df = df.dropna(subset=['developer', 'actual_time'])

        # Ensure task_complexity is in valid range (1-10)
        df = df[df['task_complexity'].between(1, 10)]

        # Remove negative or zero times
        df = df[df['actual_time'] > 0]

        # Remove outliers using IQR method for actual_time
        Q1 = df['actual_time'].quantile(0.25)
        Q3 = df['actual_time'].quantile(0.75)
        IQR = Q3 - Q1
        df = df[~((df['actual_time'] < (Q1 - 3 * IQR)) |
                  (df['actual_time'] > (Q3 + 3 * IQR)))]

        # Clean developer names (strip whitespace, lowercase)
        df['developer'] = df['developer'].str.strip().str.lower()

        return df.reset_index(drop=True)

    def fit_encoders(self, df: pd.DataFrame) -> None:
        """Fit encoders on training data"""
        # Fit one-hot encoder for developers
        self.developer_encoder = OneHotEncoder(
            sparse_output=False,
            handle_unknown='ignore'
        )
        self.developer_encoder.fit(df[['developer']])
        self.developer_names = df['developer'].unique().tolist()

        # Fit scaler on numerical features
        numerical_features = ['task_complexity']
        self.scaler = StandardScaler()
        self.scaler.fit(df[numerical_features])

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        """Transform features for model input"""
        if self.developer_encoder is None or self.scaler is None:
            raise ValueError("Encoders not fitted. Call fit_encoders first.")

        # One-hot encode developer
        developer_encoded = self.developer_encoder.transform(df[['developer']])

        # Scale numerical features
        numerical_features = ['task_complexity']
        numerical_scaled = self.scaler.transform(df[numerical_features])

        # Combine features - ensure both are numpy arrays
        X = np.hstack([np.asarray(numerical_scaled), np.asarray(developer_encoded)])

        return X

    def prepare_training_data(
        self,
        df: pd.DataFrame,
        test_size: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare training and testing data

        Returns:
            X_train, X_test, y_train, y_test
        """
        if test_size is None:
            test_size = TRAIN_CONFIG['test_size']

        # Clean data
        df_clean = self.clean_data(df)

        print(f"Data cleaning: {len(df)} -> {len(df_clean)} samples")
        print(f"Unique developers: {df_clean['developer'].nunique()}")

        # Fit encoders on full training data (before split)
        self.fit_encoders(df_clean)

        # Split data
        train_df, test_df = train_test_split(
            df_clean,
            test_size=test_size,
            random_state=TRAIN_CONFIG['random_state']
        )

        # Transform features
        X_train = self.transform_features(train_df)
        X_test = self.transform_features(test_df)

        # Extract target
        y_train = train_df['actual_time'].values
        y_test = test_df['actual_time'].values

        return X_train, X_test, y_train, y_test

    def save_encoders(self) -> None:
        """Save fitted encoders to disk"""
        if self.developer_encoder is None or self.scaler is None:
            raise ValueError("Encoders not fitted yet")

        joblib.dump(self.developer_encoder, DEVELOPER_ENCODER_PATH)
        joblib.dump(self.scaler, SCALER_PATH)
        print(f"Encoders saved to {DEVELOPER_ENCODER_PATH.parent}")

    def load_encoders(self) -> None:
        """Load fitted encoders from disk"""
        self.developer_encoder = joblib.load(DEVELOPER_ENCODER_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        print("Encoders loaded successfully")

    def preprocess_single_input(
        self,
        task_complexity: int,
        developer: str
    ) -> np.ndarray:
        """
        Preprocess a single input for prediction

        Args:
            task_complexity: Integer from 1-10
            developer: Developer name (string)

        Returns:
            Feature array ready for model prediction
        """
        if self.developer_encoder is None or self.scaler is None:
            raise ValueError("Encoders not loaded. Call load_encoders first.")

        # Create dataframe
        df = pd.DataFrame({
            'task_complexity': [task_complexity],
            'developer': [developer.strip().lower()]
        })

        # Transform
        X = self.transform_features(df)

        return X

    def get_feature_names(self) -> List[str]:
        """Get feature names after encoding"""
        if self.developer_encoder is None:
            raise ValueError("Encoders not fitted yet")

        numerical_features = ['task_complexity']
        developer_features = self.developer_encoder.get_feature_names_out(['developer']).tolist()

        return numerical_features + developer_features

    def load_from_json(self, data: Union[str, List[Dict[str, Any]]]) -> pd.DataFrame:
        """
        Load and flatten task data from JSON schema

        Args:
            data: Either a file path to JSON file or a list of epic dictionaries

        Returns:
            DataFrame with columns: task_id, task_description, developer,
                                   actual_time, dependencies
        """
        # Load JSON data if file path provided
        if isinstance(data, str):
            with open(data, 'r') as f:
                epics = json.load(f)
        else:
            epics = data

        # Flatten all subtasks into a single list
        flattened_tasks = []

        for epic in tqdm(epics, desc="Processing epics"):
            epic_title = epic.get('title', '')
            epic_description = epic.get('description', '')

            # Process team-level subtasks
            for team_task in epic.get('subtasks', []):
                team_id = team_task.get('id', '')
                team_title = team_task.get('title', '')
                team_description = team_task.get('description', '')
                team_name = team_task.get('team', '')

                # Process individual developer subtasks
                for subtask in team_task.get('subtasks', []):
                    task_id = subtask.get('id', '')
                    subtask_title = subtask.get('title', '')
                    subtask_description = subtask.get('description', '')

                    # Combine title and description into task_description
                    # Include context from epic and team level
                    task_description = f"{subtask_title}: {subtask_description}"

                    # Extract and map fields
                    task_record = {
                        'task_id': task_id,
                        'task_description': task_description,
                        'developer': subtask.get('assignee', 'unknown'),
                        'actual_time': subtask.get('elapsed_time', 0),
                        'dependencies': subtask.get('dependencies', []),
                        'team': team_name
                    }

                    flattened_tasks.append(task_record)

        # Convert to DataFrame
        df = pd.DataFrame(flattened_tasks)

        print(f"Loaded {len(df)} tasks from JSON")
        print(f"Unique developers: {df['developer'].nunique()}")
        print(f"Unique teams: {df['team'].nunique()}")

        return df

    def prepare_test_data_from_json(
        self,
        json_data: Union[str, List[Dict[str, Any]]],
        predict_complexity: bool = True,
        default_complexity: int = 5,
        batch_size: int = 20
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Preprocess held-out TEST data for evaluation against the trained model.

        Mirrors the training feature pipeline but transforms with the
        already-fitted encoder/scaler (loaded via ``load_encoders``) instead of
        refitting them, so the feature space matches the trained model exactly.

        Steps:
            1. Flatten the Slack JSON into one row per individual subtask, with
               ``task_description`` = "<title>: <description>" (the concatenation
               is done inside ``load_from_json``).
            2. One-hot encode ``developer`` (lowercased to match the encoder).
            3. Derive ``task_complexity`` from the concatenated text via the
               Claude LLM (``predict_complexity=True``, faithful to training) or
               assign a constant (``predict_complexity=False``, fast path).
            4. Extract ``elapsed_time`` as the ground-truth target.

        Args:
            json_data: Path to the test JSON file or a list of epic dicts.
            predict_complexity: If True, call the LLM to score complexity from
                the concatenated title+description; if False, use
                ``default_complexity`` for every task.
            default_complexity: Complexity used when ``predict_complexity`` is
                False.
            batch_size: Batch size for the LLM complexity calls.

        Returns:
            Tuple of (X, y, df):
                X  - feature matrix (n_samples, n_features) for the model
                y  - actual times (elapsed_time) in hours
                df - flattened per-subtask DataFrame (for reporting/plots)
        """
        if self.developer_encoder is None or self.scaler is None:
            raise ValueError(
                "Encoders not loaded. Call load_encoders() before preparing test data."
            )

        # 1. Flatten -> task_description holds "title: description"
        df = self.load_from_json(json_data)

        # Keep rows that have a usable target and developer
        df = df.dropna(subset=['developer', 'actual_time']).copy()
        df = df[df['actual_time'] > 0].reset_index(drop=True)

        # 2. Normalize developer names to match the fitted encoder categories
        df['developer'] = df['developer'].astype(str).str.strip().str.lower()

        # 3. task_complexity from the concatenated title+description text
        if predict_complexity:
            print(f"\nPredicting complexity for {len(df)} test tasks using Claude API...")
            df['task_complexity'] = self.predict_complexity_with_llm(
                df['task_description'].tolist(), batch_size=batch_size
            )
        else:
            print(f"\nAssigning default complexity ({default_complexity}) to all test tasks")
            df['task_complexity'] = default_complexity

        # Report developers the model never saw (encoded as all-zeros)
        known = set(self.developer_names or self.developer_encoder.categories_[0])
        unknown = sorted(set(df['developer']) - known)
        if unknown:
            print(
                f"Warning: {len(unknown)} developer(s) not seen in training "
                f"(one-hot encoded as zeros): {unknown}"
            )

        # Transform with the LOADED encoders (no refit) and pull out the target
        X = self.transform_features(df)
        y = df['actual_time'].values.astype(float)

        print(f"Test feature matrix: {X.shape}, target vector: {y.shape}")

        return X, y, df

    def predict_complexity_with_llm(
        self,
        task_descriptions: List[str],
        batch_size: int = 20
    ) -> List[int]:
        """
        Predict task complexity (1-10) using Anthropic's Claude API

        Args:
            task_descriptions: List of task description strings
            batch_size: Number of tasks to process per API call (default from config)

        Returns:
            List of complexity predictions (1-10) for each task
        """
        # Get API key from environment
        api_key = os.getenv(ANTHROPIC_API_KEY_ENV)
        if not api_key:
            raise ValueError(
                f"Anthropic API key not found. Set {ANTHROPIC_API_KEY_ENV} environment variable."
            )

        # Initialize Anthropic client
        client = Anthropic(api_key=api_key)

        # Get batch size from config if not specified
        if batch_size is None:
            batch_size = ANTHROPIC_CONFIG['batch_size']

        # Process tasks in batches
        all_predictions = []
        total_tasks = len(task_descriptions)
        total_batches = (total_tasks + batch_size - 1) // batch_size

        for i in tqdm(range(0, total_tasks, batch_size), total=total_batches, desc="Processing batches"):
            batch = task_descriptions[i:i+batch_size]

            # Create prompt for the batch
            prompt = self._create_complexity_prompt(batch)

            # Call Anthropic API
            try:
                message = client.messages.create(
                    model=ANTHROPIC_CONFIG['model'],
                    max_tokens=ANTHROPIC_CONFIG['max_tokens'],
                    temperature=ANTHROPIC_CONFIG['temperature'],
                    messages=[{
                        "role": "user",
                        "content": prompt
                    }]
                )

                # Parse response
                response_text = message.content[0].text
                batch_predictions = self._parse_complexity_response(response_text, len(batch))
                all_predictions.extend(batch_predictions)

            except Exception as e:
                tqdm.write(f"Error processing batch: {e}")
                # Use default complexity of 5 for failed batches
                all_predictions.extend([5] * len(batch))

        return all_predictions

    def _create_complexity_prompt(self, task_descriptions: List[str]) -> str:
        """
        Create a prompt for the LLM to predict task complexity

        Args:
            task_descriptions: List of task descriptions

        Returns:
            Formatted prompt string
        """
        prompt = """You are a technical expert evaluating software development task complexity.

For each task description below, predict the complexity on a scale of 1-10 based on:
- Amount of code that needs to be written
- Number of components/files that need to be modified
- Testing requirements
- Technical difficulty

Complexity scale:
1-2: Trivial (simple config change, minor text update)
3-4: Simple (small function, basic UI change)
5-6: Moderate (new feature with multiple functions, API integration)
7-8: Complex (multiple components, significant business logic)
9-10: Very complex (system redesign, complex algorithm, extensive testing)

IMPORTANT: Respond with ONLY the numbers (1-10), one per line, in the same order as the tasks.
Do not include any explanations or other text.

Tasks:
"""
        for idx, desc in enumerate(task_descriptions, 1):
            prompt += f"{idx}. {desc}\n"

        prompt += "\nComplexity predictions (one number per line):"

        return prompt

    def _parse_complexity_response(self, response: str, expected_count: int) -> List[int]:
        """
        Parse LLM response to extract complexity predictions

        Args:
            response: Raw response text from LLM
            expected_count: Expected number of predictions

        Returns:
            List of complexity values (1-10)
        """
        predictions = []
        lines = response.strip().split('\n')

        for line in lines:
            # Extract first number from each line
            line = line.strip()
            if line:
                # Try to extract a number
                try:
                    # Remove any non-digit characters except leading digits
                    num_str = ''.join(c for c in line if c.isdigit())
                    if num_str:
                        num = int(num_str[:2])  # Take first 1-2 digits
                        # Clamp to valid range
                        num = max(1, min(10, num))
                        predictions.append(num)
                except ValueError:
                    predictions.append(5)  # Default to 5 if parsing fails

        # Ensure we have the right number of predictions
        while len(predictions) < expected_count:
            predictions.append(5)  # Default complexity

        return predictions[:expected_count]

    def prepare_data_from_json(
        self,
        json_data: Union[str, List[Dict[str, Any]]],
        batch_size: int = 20
    ) -> pd.DataFrame:
        """
        Complete pipeline: Load JSON, predict complexity, prepare final DataFrame

        Args:
            json_data: Either file path to JSON or list of epic dictionaries
            batch_size: Batch size for LLM API calls

        Returns:
            DataFrame ready for model training with columns:
            task_id, task_description, developer, actual_time,
            dependencies, team, task_complexity
        """
        # Load and flatten JSON data
        df = self.load_from_json(json_data)

        # Get task descriptions
        task_descriptions = df['task_description'].tolist()

        # Predict complexity using LLM
        print(f"\nPredicting complexity for {len(task_descriptions)} tasks using Claude API...")
        complexities = self.predict_complexity_with_llm(task_descriptions, batch_size)

        # Add complexity to dataframe
        df['task_complexity'] = complexities

        print(f"\nComplexity prediction complete!")
        print(f"Complexity distribution:\n{df['task_complexity'].value_counts().sort_index()}")

        # Return final dataframe with all required columns
        return df
