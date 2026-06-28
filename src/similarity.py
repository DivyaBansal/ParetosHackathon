"""
Task similarity matching via TF-IDF cosine similarity.

For each task in a *test* JSON, find the most similar tasks in a *training*
JSON by comparing their ``"title: description"`` text. We vectorize every
task description with TF-IDF (term frequency * inverse document frequency) and
score pairs by cosine similarity — the cosine of the angle between two TF-IDF
vectors, which lands in ``[0, 1]`` (1.0 = identical wording, 0.0 = no shared
terms). The ``"title: description"`` text is exactly the ``task_description``
column produced by :meth:`DataPreprocessor.load_from_json`, so training and
test text are built the same way the model was trained.

Only matches whose similarity is at or above a threshold (default 0.80, i.e.
"above 80%") are returned, and at most ``top_k`` (default 2) per test task.
"""
from typing import List, Dict, Any, Optional, Union

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Columns carried through from the flattened training frame onto each match,
# so a caller can see who did the similar task and how long it actually took.
_MATCH_FIELDS = ["task_id", "task_description", "developer", "actual_time", "team"]


def build_match_results(
    sims: np.ndarray,
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    top_k: int,
    threshold: float,
) -> List[Dict[str, Any]]:
    """
    Turn a dense (n_test, n_train) cosine-similarity matrix into the per-test-task
    result list. Shared by the TF-IDF and embedding matchers so both emit the
    exact same shape (see :meth:`TaskSimilarityMatcher.match` for the schema).

    Self-matches (a test task whose ``task_id`` equals a training task's, e.g.
    when the two corpora overlap) are suppressed.
    """
    test_df = test_df.reset_index(drop=True)
    train_df = train_df.reset_index(drop=True)
    train_ids = (
        train_df["task_id"].astype(str).values
        if "task_id" in train_df.columns
        else None
    )
    has_test_id = "task_id" in test_df.columns

    results: List[Dict[str, Any]] = []
    for i in range(len(test_df)):
        test_row = test_df.iloc[i]
        row_sims = sims[i].copy()

        # Don't let a test task match itself when the corpora overlap.
        if train_ids is not None and has_test_id:
            row_sims[train_ids == str(test_row.get("task_id"))] = -1.0

        # Top-K by descending similarity; argpartition keeps this cheap even for
        # large corpora, then we sort just those K.
        k = min(top_k, row_sims.shape[0])
        top_idx = np.argpartition(-row_sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-row_sims[top_idx])]

        matches: List[Dict[str, Any]] = []
        for rank, idx in enumerate(top_idx, start=1):
            score = float(row_sims[idx])
            if score < threshold:
                break  # sorted descending — nothing after this qualifies
            train_row = train_df.iloc[idx]
            match = {"rank": rank, "similarity": score}
            for field in _MATCH_FIELDS:
                match[field] = train_row.get(field) if field in train_df.columns else None
            matches.append(match)

        results.append({
            "task_id": test_row.get("task_id"),
            "task_description": test_row.get("task_description"),
            "developer": test_row.get("developer"),
            "actual_time": test_row.get("actual_time"),
            "matches": matches,
        })

    return results


class TaskSimilarityMatcher:
    """
    Find the top-K most similar training tasks for each test task.

    Usage::

        matcher = TaskSimilarityMatcher(top_k=2, threshold=0.80).fit(train_df)
        results = matcher.match(test_df)

    where ``train_df`` / ``test_df`` are the flattened frames returned by
    :meth:`DataPreprocessor.load_from_json` (they must have a
    ``task_description`` column, and ideally ``task_id``).
    """

    def __init__(self, top_k: int = 2, threshold: float = 0.80):
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be a fraction in [0, 1] (e.g. 0.80)")
        self.top_k = top_k
        self.threshold = threshold
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.train_matrix = None  # sparse (n_train, vocab)
        self.train_df: Optional[pd.DataFrame] = None

    def fit(self, train_df: pd.DataFrame) -> "TaskSimilarityMatcher":
        """Fit the TF-IDF vocabulary on the training task descriptions."""
        if "task_description" not in train_df.columns:
            raise ValueError("train_df must have a 'task_description' column")

        texts = train_df["task_description"].fillna("").astype(str).tolist()

        # unigrams + bigrams capture short phrases ("schema design", "unit test");
        # English stop words and sublinear tf damp common boilerplate so shared
        # technical terms drive the score.
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        self.train_matrix = self.vectorizer.fit_transform(texts)
        self.train_df = train_df.reset_index(drop=True)
        return self

    def match(self, test_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Match every row of ``test_df`` against the fitted training corpus.

        Returns a list (one entry per test task) of dicts shaped like::

            {
                "task_id": <test task id>,
                "task_description": <test "title: description">,
                "developer": <test assignee>,
                "actual_time": <test elapsed time>,
                "matches": [
                    {"rank": 1, "similarity": 0.93, "task_id": ...,
                     "task_description": ..., "developer": ..., "actual_time": ...},
                    ...  # up to top_k, only those with similarity >= threshold
                ],
            }

        A test task with no training task above the threshold gets an empty
        ``matches`` list. A test task whose ``task_id`` is identical to a
        training task (e.g. the two JSONs overlap) does not match itself.
        """
        if self.vectorizer is None or self.train_matrix is None or self.train_df is None:
            raise ValueError("Matcher not fitted. Call fit(train_df) first.")
        if "task_description" not in test_df.columns:
            raise ValueError("test_df must have a 'task_description' column")

        test_texts = test_df["task_description"].fillna("").astype(str).tolist()

        # One sparse matmul gives every test-vs-train cosine at once: TF-IDF
        # rows are L2-normalized, so cosine == dot product. Shape (n_test, n_train).
        query_matrix = self.vectorizer.transform(test_texts)
        sims = cosine_similarity(query_matrix, self.train_matrix)

        return build_match_results(
            sims, test_df, self.train_df, self.top_k, self.threshold
        )


def matches_to_dataframe(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Flatten :meth:`TaskSimilarityMatcher.match` output to one row per match,
    suitable for writing to CSV. Test tasks with no qualifying match are
    omitted (use the raw results list if you need to see the misses too).
    """
    rows: List[Dict[str, Any]] = []
    for entry in results:
        for match in entry["matches"]:
            rows.append({
                "test_task_id": entry["task_id"],
                "test_description": entry["task_description"],
                "test_developer": entry["developer"],
                "test_actual_time": entry["actual_time"],
                "rank": match["rank"],
                "similarity": round(match["similarity"], 4),
                "match_task_id": match["task_id"],
                "match_description": match["task_description"],
                "match_developer": match["developer"],
                "match_actual_time": match["actual_time"],
                "match_team": match.get("team"),
            })
    return pd.DataFrame(rows)
