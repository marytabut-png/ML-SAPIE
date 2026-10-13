import logging
import numpy as np
import pandas as pd # used for dataframe conversion in error message
from itertools import combinations_with_replacement
from sklearn.metrics.pairwise import pairwise_distances

logger = logging.getLogger(__name__) # Add this line

logger = logging.getLogger(__name__)

def similarity_matrix_chunked(feature_vectors_scaled, chunk_size=2000, metric='cosine',
                                      dtype=np.float32, scale=None, return_sparse=False,
                                      similarity_threshold=None, top_k=None, verbose=False):
    """
    Compute a similarity matrix in chunks without requiring scipy.
    - feature_vectors_scaled: array-like (n_samples, n_features)
    - chunk_size: process this many rows at a time
    - metric: 'euclidean' or 'cosine' (cosine mapped to [0,1])
    - scale: None | 'standard' | 'minmax'   (applies per-column scaling)
    - return_sparse: if True, attempts to return a sparse scipy CSR (if scipy is installed),
                     otherwise returns a dict with rows/cols/data.
    - similarity_threshold: if set, only keep similarities >= threshold in sparse mode.
    - top_k: if set with return_sparse True, keep only top_k neighbors PER ROW (within each chunk)
    """
    
    X = np.asarray(feature_vectors_scaled)
    if X.ndim != 2:
        raise ValueError("feature_vectors_scaled must be a 2D array (n_samples, n_features)")

    # sanitize NaNs/Infs
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # optional scaling
    if scale is not None:
        if scale == 'standard':
            mu = X.mean(axis=0)
            sigma = X.std(axis=0)
            sigma[sigma == 0] = 1.0
            X = (X - mu) / sigma
        elif scale == 'minmax':
            mn = X.min(axis=0)
            mx = X.max(axis=0)
            rng = mx - mn
            rng[rng == 0] = 1.0
            X = (X - mn) / rng
        else:
            raise ValueError("Unknown scale value: " + str(scale))

    X = X.astype(dtype, copy=False)
    n = X.shape[0]

    if not return_sparse:
        # Use sklearn's pairwise_distances for efficiency
        if metric == 'cosine':
            # pairwise_distances calculates the distance, so 1 - similarity
            dist_matrix = pairwise_distances(X, metric=metric, n_jobs=-1)
            S = 1.0 - dist_matrix
        elif metric == 'euclidean':
            dist_matrix = pairwise_distances(X, metric=metric, n_jobs=-1)
            S = 1.0 / (1.0 + dist_matrix)
        else:
            raise ValueError("Unsupported metric: " + str(metric))
        S = (S + S.T) / 2.0 # Ensure symmetry
        np.fill_diagonal(S, 1.0)
        return S.astype(dtype, copy=False)

    # Keep the sparse implementation as it is more custom
    try:
        from scipy import sparse
        have_scipy = True
    except ImportError:
        have_scipy = False
    rows, cols, data = [], [], []

    for i in range(0, n, chunk_size):
        end_i = min(i + chunk_size, n)
        Xi = X[i:end_i]

        for j in range(i, n, chunk_size):
            end_j = min(j + chunk_size, n)
            Xj = X[j:end_j]

            if metric == 'cosine':
                S_chunk = 1.0 - pairwise_distances(Xi, Xj, metric='cosine', n_jobs=-1)
            elif metric == 'euclidean':
                D_chunk = pairwise_distances(Xi, Xj, metric='euclidean', n_jobs=-1)
                S_chunk = 1.0 / (1.0 + D_chunk)
            else:
                raise ValueError("Unsupported metric: " + str(metric))

            S_chunk = np.nan_to_num(S_chunk, nan=0.0, posinf=0.0, neginf=0.0)

            if top_k is not None:
                for r in range(S_chunk.shape[0]):
                    rowvals = S_chunk[r]
                    k = min(top_k, rowvals.size)
                    # We want the top k largest values, so we partition on the negative
                    idx = np.argpartition(-rowvals, k - 1)[:k]
                    for c in idx:
                        val = float(rowvals[c])
                        if (similarity_threshold is None) or (val >= similarity_threshold):
                            rows.append(i + r)
                            cols.append(j + c)
                            data.append(val)
            elif similarity_threshold is not None:
                rr, cc = np.nonzero(S_chunk >= similarity_threshold)
                for rr_, cc_ in zip(rr, cc):
                    rows.append(i + rr_)
                    cols.append(j + cc_)
                    data.append(float(S_chunk[rr_, cc_]))
            else:
                mi, mj = S_chunk.shape
                for rr_ in range(mi):
                    for cc_ in range(mj):
                        rows.append(i + rr_)
                        cols.append(j + cc_)
                        data.append(float(S_chunk[rr_, cc_]))
        if verbose:
            progress = (end_i / n) * 100.0
            logger.info(f"Similarity computation progress: {progress:.1f}%")

    if have_scipy:
        S = sparse.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
        S = S.maximum(S.T)
        return S
    else:
        return {"rows": rows, "cols": cols, "data": data, "shape": (n, n)}