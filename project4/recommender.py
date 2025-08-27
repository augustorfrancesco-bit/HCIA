import os
import numpy as np
import pandas as pd


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ml-latest-small")

class MFRecommender:
    """
    Simple ALS matrix factorization for explicit ratings.
    Trains U (users) and V (items). For cold-start new users, we only need V.
    """
    def __init__(self, k=20, reg=0.1, iters=10, seed=42):
        self.k = k
        self.reg = reg
        self.iters = iters
        self.rng = np.random.default_rng(seed)

        self.movies = None
        self.V = None              # item factors [n_items, k]
        self.movie_ids = None      # list of movieIds aligned with rows of V
        self.mid_to_idx = None     # movieId -> row index
        self.mean_rating = 0.0     # global mean (optional centering)

    def load_data(self, data_dir=DATA_DIR):
        ratings = pd.read_csv(os.path.join(data_dir, "ratings.csv"))
        movies = pd.read_csv(os.path.join(data_dir, "movies.csv"))
        ratings = ratings[["userId", "movieId", "rating"]]
        movies = movies[["movieId", "title", "genres"]]
        self.movies = movies
        return ratings, movies

    def fit(self, ratings_df):
        users = ratings_df["userId"].unique()
        items = ratings_df["movieId"].unique()
        uid_to_idx = {u: i for i, u in enumerate(users)}
        self.mid_to_idx = {m: i for i, m in enumerate(items)}
        self.movie_ids = items

        n_users = len(users)
        n_items = len(items)

        by_user = [[] for _ in range(n_users)]
        for _, row in ratings_df.iterrows():
            ui = uid_to_idx[row.userId]
            mi = self.mid_to_idx[row.movieId]
            by_user[ui].append((mi, float(row.rating)))

        U = self.rng.normal(scale=0.1, size=(n_users, self.k))
        V = self.rng.normal(scale=0.1, size=(n_items, self.k))

        regI = self.reg * np.eye(self.k)

        for _ in range(self.iters):

            VtV = V.T @ V + regI
            VtV_inv = np.linalg.inv(VtV)
            for u in range(n_users):
                if not by_user[u]:
                    continue
                idxs, r = zip(*by_user[u])
                V_u = V[list(idxs)]
                A = V_u.T @ V_u + regI
                b = V_u.T @ np.array(r)
                U[u] = np.linalg.solve(A, b)

            by_item = [[] for _ in range(n_items)]
            for u in range(n_users):
                for (mi, r) in by_user[u]:
                    by_item[mi].append((u, r))

            UtU = U.T @ U + regI
            for m in range(n_items):
                if not by_item[m]:
                    continue
                idxs, r = zip(*by_item[m])
                U_m = U[list(idxs)]
                A = U_m.T @ U_m + regI
                b = U_m.T @ np.array(r)
                V[m] = np.linalg.solve(A, b)

        self.V = V

    def embed_new_user(self, rated_pairs):
        """
        rated_pairs: list of tuples (movieId, rating)
        Returns Ui (k,) for the new user.
        """
        if not rated_pairs:
            return np.zeros(self.k)

        idxs = [self.mid_to_idx[m] for m, _ in rated_pairs if m in self.mid_to_idx]
        if not idxs:
            return np.zeros(self.k)

        V_k = self.V[idxs] 
        r_k = np.array([r for m, r in rated_pairs if m in self.mid_to_idx]) 
        A = V_k.T @ V_k + self.reg * np.eye(self.k)
        b = V_k.T @ r_k
        Ui = np.linalg.solve(A, b)
        return Ui

    def predict_scores(self, Ui):

        return self.V @ Ui
    def top_n(self, Ui, n=10, exclude=set()):
        scores = self.predict_scores(Ui)
   
        if exclude:
            mask = np.ones_like(scores, dtype=bool)
            idxs = [self.mid_to_idx[m] for m in exclude if m in self.mid_to_idx]
            mask[idxs] = False
            scores = np.where(mask, scores, -1e9)
        top = np.argsort(-scores)[:n]
        mids = self.movie_ids[top]
        titles = self.movies.set_index("movieId").loc[mids, "title"].tolist()
        return list(zip(mids, titles, scores[top].tolist()))

    def choose_next_movie(self, Ui, asked=set(), rated=set(), strategy="influence"):
        """
        heuristic:
        - 'uncertain': choose item with score near 3.0 (middle)
        - 'influence': choose item with highest gradient norm wrt Ui (||Vj||), excluding asked/rated
        """
        all_ids = set(self.movie_ids)
        candidates = list(all_ids - asked - rated)
        if not candidates:
            return None

        cand_idx = [self.mid_to_idx[m] for m in candidates]
        Vc = self.V[cand_idx] 

        if strategy == "uncertain":
            scores = Vc @ Ui

            diffs = np.abs(scores - 3.0)
            j = int(np.argmin(diffs))
        else: 
            norms = np.linalg.norm(Vc, axis=1)
            j = int(np.argmax(norms))

        chosen_mid = list(candidates)[j]
        return chosen_mid

    def embed_new_user_with_one_more(self, current_pairs, new_pair):
        pairs = list(current_pairs) + [new_pair]
        return self.embed_new_user(pairs)
