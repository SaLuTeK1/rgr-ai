import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = "data"


def load_movielens_small():
    movies_path = os.path.join(DATA_DIR, "movies.csv")
    ratings_path = os.path.join(DATA_DIR, "ratings.csv")

    if not (os.path.exists(movies_path) and os.path.exists(ratings_path)):
        raise FileNotFoundError(
            "Не знайдено movies.csv або ratings.csv. "
            "Спочатку запусти download_movielens.py"
        )

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)
    return movies, ratings


def build_hybrid_recommender(movies: pd.DataFrame, ratings: pd.DataFrame):
    """
    Будує всі потрібні матриці і повертає:
    - функцію hybrid_recommendations(user_id, top_n=10, alpha=0.5)
    - а також допоміжні об'єкти, якщо треба дебажити
    """

    # Обмеження до перших 2000 фільмів, щоб не ловити MemoryError
    limited_movies = movies.head(2000).copy()
    limited_ratings = ratings[ratings["movieId"].isin(limited_movies["movieId"])].copy()

    # Створення контентного опису (жанри)
    limited_movies["features"] = limited_movies["genres"].fillna("unknown")

    # Векторизація жанрів (token_pattern налаштований під формат "Genre1|Genre2|...")
    tfidf = TfidfVectorizer(token_pattern=r"[^|]+")
    tfidf_matrix = tfidf.fit_transform(limited_movies["features"])

    # Обчислення контентної схожості між фільмами
    content_similarity = cosine_similarity(tfidf_matrix)

    # Мапінги для userId та movieId → індекси в матриці
    user_id_map = {id_: i for i, id_ in enumerate(limited_ratings["userId"].unique())}
    movie_id_map = {
        id_: i for i, id_ in enumerate(limited_movies["movieId"].unique())
    }
    inv_movie_id_map = {v: k for k, v in movie_id_map.items()}

    n_users = len(user_id_map)
    n_movies = len(movie_id_map)

    # Матриця рейтингів (користувач × фільм)
    rating_matrix = np.zeros((n_users, n_movies), dtype=np.float32)

    for row in limited_ratings.itertuples():
        uid = user_id_map[row.userId]
        mid = movie_id_map[row.movieId]
        rating_matrix[uid, mid] = row.rating

    # Обчислення схожості фільмів за collaborative filtering (item-based CF)
    cf_similarity = cosine_similarity(rating_matrix.T)

    def hybrid_recommendations(user_id: int, top_n: int = 10, alpha: float = 0.5):
        """
        Повертає DataFrame з колонками ['title', 'genres'] для заданого user_id.
        alpha:
          - 1.0  → тільки контентна схожість,
          - 0.0  → тільки CF,
          - 0.5  → рівні ваги.
        """
        if user_id not in user_id_map:
            # користувач відсутній у підмножині даних
            return pd.DataFrame({"title": [], "genres": []})

        uid = user_id_map[user_id]
        user_ratings = rating_matrix[uid]

        # Оцінки на основі контентної схожості
        content_scores = content_similarity.dot(user_ratings)

        # Оцінки на основі колаборативної схожості
        cf_scores = cf_similarity.dot(user_ratings)

        # Гібридне поєднання
        hybrid_scores = alpha * content_scores + (1.0 - alpha) * cf_scores

        # Відфільтровуємо вже оцінені фільми — їх не рекомендуємо
        hybrid_scores[user_ratings > 0] = -1.0

        # Топ-N фільмів
        top_indices = np.argsort(hybrid_scores)[::-1][:top_n]
        top_movie_ids = [inv_movie_id_map[i] for i in top_indices]

        # Вибираємо з limited_movies потрібні фільми
        result = limited_movies[limited_movies["movieId"].isin(top_movie_ids)][
            ["title", "genres"]
        ]
        return result.reset_index(drop=True)

    return hybrid_recommendations


if __name__ == "__main__":
    # 1. Завантажуємо дані
    movies_df, ratings_df = load_movielens_small()

    # 2. Будуємо гібридний рекомендатор
    hybrid_rec = build_hybrid_recommender(movies_df, ratings_df)

    # 3. Приклад виклику для користувачів 1, 5, 10
    for uid in [1, 5, 10]:
        print(f"\n=== Рекомендації для користувача {uid} ===")
        recs = hybrid_rec(uid, top_n=10, alpha=0.5)
        print(recs)
