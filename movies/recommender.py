"""
Hybrid Recommender Engine.

Provides two implementations:
1. **HybridRecommender** — LightFM (WARP loss) combining collaborative and
   content-based filtering.  Requires `lightfm` to be installed.
2. **ContentBasedRecommender** — Cosine-similarity fallback using scikit-learn.
   Works on any Python version and needs only `scikit-learn` + `numpy`.

Use ``get_recommender()`` to automatically pick the best available engine.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

from movies.models import Genre, Movie, UserRating

logger = logging.getLogger(__name__)


# ======================================================================
# 1.  LightFM-based Hybrid Recommender
# ======================================================================

class HybridRecommender:
    """Train and predict with a LightFM hybrid model (WARP loss)."""

    def __init__(self, no_components: int = 30, epochs: int = 30, num_threads: int = 2):
        from lightfm import LightFM  # noqa: F811 – import deferred
        from lightfm.data import Dataset  # noqa: F811

        self.no_components = no_components
        self.epochs = epochs
        self.num_threads = num_threads

        self.model: LightFM | None = None
        self.dataset: Dataset | None = None

        self._user_id_map: dict = {}
        self._item_id_map: dict = {}
        self._reverse_item_map: dict = {}

    # ---------- training ----------

    def train(self) -> None:
        from lightfm import LightFM
        from lightfm.data import Dataset

        ratings = list(
            UserRating.objects.values_list("user_id", "movie__tmdb_id", "rating")
        )
        if not ratings:
            raise ValueError("No ratings found. Cannot train.")

        user_ids = {r[0] for r in ratings}
        item_ids = set(Movie.objects.values_list("tmdb_id", flat=True))
        genre_names = set(Genre.objects.values_list("name", flat=True))

        self.dataset = Dataset()
        self.dataset.fit(users=user_ids, items=item_ids, item_features=genre_names)

        interactions, weights = self.dataset.build_interactions(
            (uid, tmdb_id, float(rating)) for uid, tmdb_id, rating in ratings
        )

        item_feature_tuples = []
        for movie in Movie.objects.prefetch_related("genres").all():
            genres = list(movie.genres.values_list("name", flat=True))
            if genres:
                item_feature_tuples.append((movie.tmdb_id, genres))

        item_features = self.dataset.build_item_features(item_feature_tuples)

        self.model = LightFM(no_components=self.no_components, loss="warp")
        self.model.fit(
            interactions,
            item_features=item_features,
            sample_weight=weights,
            epochs=self.epochs,
            num_threads=self.num_threads,
            verbose=True,
        )

        user_map, _, item_map, _ = self.dataset.mapping()
        self._user_id_map = user_map
        self._item_id_map = item_map
        self._reverse_item_map = {v: k for k, v in item_map.items()}

        logger.info("LightFM model trained — %d users, %d items.", len(user_ids), len(item_ids))

    # ---------- prediction ----------

    def predict(self, user_id: int, k: int = 10) -> List[int]:
        if self.model is None or self.dataset is None:
            raise RuntimeError("Model not trained yet. Call train() first.")
        if user_id not in self._user_id_map:
            raise ValueError(f"User {user_id} not in training data.")

        internal_uid = self._user_id_map[user_id]
        n_items = len(self._item_id_map)

        item_feature_tuples = []
        for movie in Movie.objects.prefetch_related("genres").all():
            genres = list(movie.genres.values_list("name", flat=True))
            if genres:
                item_feature_tuples.append((movie.tmdb_id, genres))
        item_features = self.dataset.build_item_features(item_feature_tuples)

        scores = self.model.predict(
            user_ids=internal_uid,
            item_ids=np.arange(n_items),
            item_features=item_features,
        )
        top_indices = np.argsort(-scores)[:k]
        return [self._reverse_item_map[idx] for idx in top_indices]


# ======================================================================
# 2.  Content-Based Fallback (scikit-learn cosine similarity)
# ======================================================================

class ContentBasedRecommender:
    """
    Genre-based content recommender using cosine similarity.

    Works without LightFM — recommends movies whose genre profile is most
    similar to the movies the user rated highly.
    """

    def __init__(self):
        self._movie_ids: list = []
        self._genre_matrix: np.ndarray | None = None
        self._tmdb_to_idx: dict = {}

    # ---------- training ----------

    def train(self) -> None:
        from sklearn.preprocessing import MultiLabelBinarizer

        movies = list(Movie.objects.prefetch_related("genres").all())
        if not movies:
            raise ValueError("No movies in the database. Run ingest_tmdb first.")

        self._movie_ids = [m.tmdb_id for m in movies]
        self._tmdb_to_idx = {tid: i for i, tid in enumerate(self._movie_ids)}

        genre_lists = [
            list(m.genres.values_list("name", flat=True)) for m in movies
        ]

        mlb = MultiLabelBinarizer()
        self._genre_matrix = mlb.fit_transform(genre_lists).astype(float)

        logger.info(
            "ContentBased model ready — %d movies, %d genre features.",
            len(movies),
            len(mlb.classes_),
        )

    # ---------- prediction ----------

    def predict(self, user_id: int, k: int = 10) -> List[int]:
        from sklearn.metrics.pairwise import cosine_similarity

        if self._genre_matrix is None:
            raise RuntimeError("Model not trained yet. Call train() first.")

        ratings = list(
            UserRating.objects.filter(user_id=user_id)
            .values_list("movie__tmdb_id", "rating")
        )
        if not ratings:
            raise ValueError(f"User {user_id} has no ratings.")

        # Build a weighted user-profile vector from rated movies
        profile = np.zeros(self._genre_matrix.shape[1])
        rated_ids = set()
        for tmdb_id, rating in ratings:
            rated_ids.add(tmdb_id)
            idx = self._tmdb_to_idx.get(tmdb_id)
            if idx is not None:
                profile += self._genre_matrix[idx] * rating

        # Normalise
        norm = np.linalg.norm(profile)
        if norm > 0:
            profile /= norm

        # Cosine similarity between user profile and every movie
        scores = cosine_similarity(profile.reshape(1, -1), self._genre_matrix)[0]

        # Zero-out already-rated movies so they aren't re-recommended
        for tmdb_id in rated_ids:
            idx = self._tmdb_to_idx.get(tmdb_id)
            if idx is not None:
                scores[idx] = -1.0

        top_indices = np.argsort(-scores)[:k]
        return [self._movie_ids[i] for i in top_indices]


# ======================================================================
# 3.  Factory helper
# ======================================================================

def get_recommender():
    """Return the best available recommender engine."""
    try:
        import lightfm  # noqa: F401
        return HybridRecommender()
    except ImportError:
        logger.info("LightFM not available — falling back to ContentBasedRecommender.")
        return ContentBasedRecommender()
