# project2/active_learning.py
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import random
from sklearn.metrics.pairwise import cosine_similarity

# ------------------------
# Helper: convert scores to indices
# ------------------------
def _select_top_indices(scores, unlabeled_idx, batch_size, reverse=False):
    """
    Sorts scores and returns the top 'batch_size' actual indices from unlabeled_idx.
    reverse=False means smaller scores are better (e.g., margin).
    reverse=True means larger scores are better (e.g., entropy).
    """
    order = np.argsort(scores)
    if reverse:
        order = order[::-1]
    selected_positions = order[:batch_size]
    return [int(unlabeled_idx[i]) for i in selected_positions]

# ------------------------
# Strategies
# ------------------------

def random_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size):
    """Random selection."""
    selected = random.sample(list(unlabeled_idx), batch_size)
    return [int(i) for i in selected]

def least_confidence_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size):
    """Select samples with lowest max predicted probability."""
    probs = model.predict_proba(X_unlabeled_vec)
    max_conf = np.max(probs, axis=1)
    return _select_top_indices(max_conf, unlabeled_idx, batch_size, reverse=False)

def margin_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size):
    """Select samples with smallest margin between top two predicted classes."""
    probs = model.predict_proba(X_unlabeled_vec)
    part = np.partition(-probs, 1, axis=1)  # negative for descending
    top1 = -part[:, 0]
    top2 = -part[:, 1]
    margins = top1 - top2
    return _select_top_indices(margins, unlabeled_idx, batch_size, reverse=False)

def entropy_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size):
    """Select samples with highest predictive entropy."""
    probs = model.predict_proba(X_unlabeled_vec)
    log_probs = np.log2(np.clip(probs, 1e-12, 1.0))
    entropy = -np.sum(probs * log_probs, axis=1)
    return _select_top_indices(entropy, unlabeled_idx, batch_size, reverse=True)

def cluster_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size):
    """Cluster unlabeled data and select closest to cluster centers."""
    kmeans = KMeans(n_clusters=batch_size, random_state=42, n_init=10)
    kmeans.fit(X_unlabeled_vec)
    centers = kmeans.cluster_centers_
    distances = pairwise_distances(X_unlabeled_vec, centers)
    closest = np.argmin(distances, axis=0)
    return [int(unlabeled_idx[i]) for i in closest]

def diversity_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size):
    """Maximize diversity using farthest-first traversal."""
    selected = []
    remaining = list(range(len(unlabeled_idx)))
    if not remaining:
        return []
    # Start with a random point
    selected.append(random.choice(remaining))
    while len(selected) < batch_size and remaining:
        dist_to_selected = np.min(
            pairwise_distances(X_unlabeled_vec[remaining], X_unlabeled_vec[selected]),
            axis=1
        )
        farthest_idx = np.argmax(dist_to_selected)
        selected.append(remaining[farthest_idx])
        remaining.pop(farthest_idx)
    return [int(unlabeled_idx[i]) for i in selected]

def density_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size, sample_size=1000):
    """
    Memory-efficient density sampling:
    - Approximate density by computing similarity to a small random subset.
    """
    n = X_unlabeled_vec.shape[0]

    # Pick a random subset to estimate density
    if n > sample_size:
        subset_indices = np.random.choice(n, size=sample_size, replace=False)
    else:
        subset_indices = np.arange(n)

    subset_vecs = X_unlabeled_vec[subset_indices]
    sims = cosine_similarity(X_unlabeled_vec, subset_vecs)
    density_scores = sims.mean(axis=1)

    # Pick top density scores
    top_indices = np.argsort(-density_scores)[:batch_size]
    return [unlabeled_idx[i] for i in top_indices]



def combined_sampling(model, X_unlabeled_vec, unlabeled_idx, batch_size, sample_size=1000):
    """
    Combine entropy-based uncertainty with memory-efficient density sampling.
    """
    # Uncertainty (entropy)
    probs = model.predict_proba(X_unlabeled_vec)
    entropy = -np.sum(probs * np.log(probs + 1e-10), axis=1)

    # Density
    n = X_unlabeled_vec.shape[0]
    if n > sample_size:
        subset_indices = np.random.choice(n, size=sample_size, replace=False)
    else:
        subset_indices = np.arange(n)

    subset_vecs = X_unlabeled_vec[subset_indices]
    sims = cosine_similarity(X_unlabeled_vec, subset_vecs)
    density_scores = sims.mean(axis=1)

    # Normalize
    entropy_norm = (entropy - entropy.min()) / (entropy.max() - entropy.min() + 1e-10)
    density_norm = (density_scores - density_scores.min()) / (density_scores.max() - density_scores.min() + 1e-10)

    # Weighted sum
    alpha = 0.5
    combined_score = alpha * entropy_norm + (1 - alpha) * density_norm

    # Pick top N
    top_indices = np.argsort(-combined_score)[:batch_size]
    return [unlabeled_idx[i] for i in top_indices]
