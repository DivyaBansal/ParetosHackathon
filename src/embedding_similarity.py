"""
Task similarity matching via dense sentence embeddings + cosine similarity.

Same contract and output shape as :class:`src.similarity.TaskSimilarityMatcher`
(the TF-IDF matcher), but instead of bag-of-words TF-IDF vectors it embeds each
``"title: description"`` with a sentence-embedding model. Because embeddings
capture *meaning* rather than exact word overlap, paraphrased tasks (e.g.
"Render inline translation below original" vs "Render inline translated message
below original") score high even when they share few literal tokens — which is
what lets matches clear the 80% threshold that TF-IDF could not reach.

Backends (auto-selected by available API keys, override with ``backend=``):
  - ``"local"``  : sentence-transformers, runs offline after the first model
                   download. No API key. Default model: ``all-MiniLM-L6-v2``.
  - ``"openai"`` : OpenAI embeddings API (needs ``OPENAI_API_KEY``). Default
                   model: ``text-embedding-3-small``.
  - ``"voyage"`` : Voyage AI embeddings (needs ``VOYAGE_API_KEY``) — Anthropic's
                   recommended embedding provider. Default model: ``voyage-3``.
"""
import os
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd

from src.similarity import build_match_results

# Default embedding model per backend.
_DEFAULT_MODELS = {
    "local": "all-MiniLM-L6-v2",
    "openai": "text-embedding-3-small",
    "voyage": "voyage-3",
}


def resolve_backend(backend: str = "auto") -> str:
    """
    Pick a concrete backend. ``"auto"`` prefers a hosted API if its key is set
    (better quality, no local install), else falls back to the local model,
    which always works once sentence-transformers is installed.
    """
    if backend != "auto":
        if backend not in _DEFAULT_MODELS:
            raise ValueError(
                f"Unknown backend {backend!r}; choose from {sorted(_DEFAULT_MODELS)} or 'auto'"
            )
        return backend
    if os.getenv("VOYAGE_API_KEY"):
        return "voyage"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "local"


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization so a dot product equals cosine similarity."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class EmbeddingTaskSimilarityMatcher:
    """
    Drop-in replacement for :class:`TaskSimilarityMatcher` that scores similarity
    with dense embeddings. ``fit(train_df)`` embeds the training corpus once;
    ``match(test_df)`` embeds the test tasks and returns the same per-task result
    structure (so :func:`src.similarity.matches_to_dataframe` and the report code
    work unchanged).
    """

    def __init__(
        self,
        top_k: int = 2,
        threshold: float = 0.80,
        backend: str = "auto",
        model: Optional[str] = None,
        batch_size: int = 64,
    ):
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be a fraction in [0, 1] (e.g. 0.80)")
        self.top_k = top_k
        self.threshold = threshold
        self.backend = resolve_backend(backend)
        self.model = model or _DEFAULT_MODELS[self.backend]
        self.batch_size = batch_size

        self._st_model = None  # lazily loaded sentence-transformers model
        self.train_embeddings: Optional[np.ndarray] = None
        self.train_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------ embed
    def _embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts with the selected backend, returning L2-normalized rows."""
        if self.backend == "local":
            return self._embed_local(texts)
        if self.backend == "openai":
            return self._embed_openai(texts)
        if self.backend == "voyage":
            return self._embed_voyage(texts)
        raise ValueError(f"Unsupported backend: {self.backend}")

    def _embed_local(self, texts: List[str]) -> np.ndarray:
        if self._st_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError(
                    "The 'local' embedding backend needs sentence-transformers. "
                    "Install it with:  uv pip install sentence-transformers   "
                    "(or pick a hosted backend via --embed-backend openai/voyage)."
                ) from e
            self._st_model = SentenceTransformer(self.model)
        emb = self._st_model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return np.asarray(emb, dtype=np.float32)

    def _embed_openai(self, texts: List[str]) -> np.ndarray:
        from openai import OpenAI

        client = OpenAI()  # reads OPENAI_API_KEY from the environment
        out: List[List[float]] = []
        # OpenAI accepts batched inputs; chunk to stay well under request limits.
        for start in range(0, len(texts), self.batch_size):
            chunk = [t if t.strip() else " " for t in texts[start:start + self.batch_size]]
            resp = client.embeddings.create(model=self.model, input=chunk)
            out.extend(item.embedding for item in resp.data)
        return _l2_normalize(np.asarray(out, dtype=np.float32))

    def _embed_voyage(self, texts: List[str]) -> np.ndarray:
        import voyageai

        client = voyageai.Client()  # reads VOYAGE_API_KEY from the environment
        out: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = [t if t.strip() else " " for t in texts[start:start + self.batch_size]]
            resp = client.embed(chunk, model=self.model, input_type="document")
            out.extend(resp.embeddings)
        return _l2_normalize(np.asarray(out, dtype=np.float32))

    # ------------------------------------------------------------------ fit/match
    def fit(self, train_df: pd.DataFrame) -> "EmbeddingTaskSimilarityMatcher":
        """Embed the training task descriptions once and cache them."""
        if "task_description" not in train_df.columns:
            raise ValueError("train_df must have a 'task_description' column")
        texts = train_df["task_description"].fillna("").astype(str).tolist()
        print(f"Embedding {len(texts)} training tasks "
              f"(backend={self.backend}, model={self.model})...")
        self.train_embeddings = self._embed(texts)
        self.train_df = train_df.reset_index(drop=True)
        return self

    def match(self, test_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Embed ``test_df`` and return, per test task, the top-``top_k`` training
        tasks with cosine similarity >= ``threshold``. Output shape matches
        :meth:`TaskSimilarityMatcher.match`.
        """
        if self.train_embeddings is None or self.train_df is None:
            raise ValueError("Matcher not fitted. Call fit(train_df) first.")
        if "task_description" not in test_df.columns:
            raise ValueError("test_df must have a 'task_description' column")

        texts = test_df["task_description"].fillna("").astype(str).tolist()
        print(f"Embedding {len(texts)} test tasks...")
        test_embeddings = self._embed(texts)

        # Both sides are L2-normalized, so the dot product IS cosine similarity.
        sims = test_embeddings @ self.train_embeddings.T  # (n_test, n_train)

        return build_match_results(
            sims, test_df, self.train_df, self.top_k, self.threshold
        )
