"""
Quality criteria of a 2-D embedding Y of the data X.

  R_NX(K) and its AUC (Lee and Verleysen, 2009): same definition as eval_dr_quality in
      mstSNE.py, computed by row blocks so that no N x N matrix is stored.
  KNN recall at k (k = 10 in the paper): fraction of the k HD nearest neighbors kept in 2-D.
  KNC: fraction of the k nearest class centers kept in 2-D (DREAMS definition).
  CPD: Spearman correlation between HD and 2-D distances of 1,000 random points
      (DREAMS definition). Reported as the mean over 10 random draws; draw 0 is the
      DREAMS evaluation draw.
KNN, KNC and CPD follow functions/embedding_quality.py of the DREAMS experiments.
"""
import numpy as np
import scipy.stats
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors

KS = (1, 5, 10, 50, 200)


def _ranks(D):
    """Rank of each column within its row (0 = smallest), stable for ties."""
    perm = np.argsort(D, axis=1, kind='stable')
    r = np.empty(perm.shape, dtype=np.int64)
    r[np.arange(D.shape[0])[:, None], perm] = np.arange(D.shape[1])[None, :]
    return r


def _sqdist_block(A, sq, s0, e):
    d = sq[s0:e, None] + sq[None, :] - 2.0 * (A[s0:e] @ A.T)
    np.maximum(d, 0.0, out=d)
    d[np.arange(e - s0), np.arange(s0, e)] = -1.0      # the point itself gets rank 0
    return d


def rnx(X, Y, block=1024):
    """R_NX(K) for K = 1..N-2 and its AUC with weights 1/K (log scale)."""
    N = X.shape[0]
    sx, sy = np.sum(X * X, axis=1), np.sum(Y * Y, axis=1)
    hist = np.zeros(N + 1, dtype=np.int64)
    for s0 in range(0, N, block):
        e = min(N, s0 + block)
        rh = _ranks(_sqdist_block(X, sx, s0, e))
        rl = _ranks(_sqdist_block(Y, sy, s0, e))
        ok = (rh > 0) & (rl > 0)
        # pair (i, j) is in both K-neighborhoods for every K >= max(rank_HD, rank_LD)
        hist += np.bincount(np.maximum(rh, rl)[ok], minlength=N + 1)
    N1 = N - 1
    qnx = np.cumsum(hist)[1:N1 + 1] / (np.arange(1, N1 + 1) * float(N))
    K = np.arange(1, N1, dtype=np.float64)
    r = (N1 * qnx[:N1 - 1] - K) / (N1 - K)
    w = 1.0 / K
    return r, float(np.dot(r, w) / w.sum())


def knn_recall(X, Y, ks=KS):
    k_max = max(ks)
    i_hd = NearestNeighbors(n_neighbors=k_max).fit(X).kneighbors(return_distance=False)
    i_ld = NearestNeighbors(n_neighbors=k_max).fit(Y).kneighbors(return_distance=False)
    return {k: float(np.mean([len(set(a[:k]) & set(b[:k])) for a, b in zip(i_hd, i_ld)]) / k)
            for k in ks}


def knc(X, Y, labels, k=6):
    classes, inv = np.unique(labels, return_inverse=True)
    mu_hd = np.stack([X[inv == c].mean(axis=0) for c in range(classes.size)])
    mu_ld = np.stack([Y[inv == c].mean(axis=0) for c in range(classes.size)])
    k = min(k, classes.size - 1)
    j_hd = NearestNeighbors(n_neighbors=k).fit(mu_hd).kneighbors(return_distance=False)
    j_ld = NearestNeighbors(n_neighbors=k).fit(mu_ld).kneighbors(return_distance=False)
    return float(np.mean([len(set(a) & set(b)) for a, b in zip(j_hd, j_ld)]) / k)


def cpd(X, Y, n_draws=10, n_points=1000):
    rho = []
    for s in range(n_draws):
        sub = np.random.RandomState(s).choice(X.shape[0], min(n_points, X.shape[0]), replace=False)
        rho.append(scipy.stats.spearmanr(pdist(X[sub]), pdist(Y[sub])).correlation)
    return float(np.mean(rho)), float(np.std(rho)), float(rho[0])


def evaluate(X, Y, labels, knc_k=6):
    """All criteria in one dict, plus the R_NX curve sampled at ~300 log-spaced K."""
    r, auc = rnx(X, Y)
    out = {'auc_rnx': auc}
    for k, val in knn_recall(X, Y).items():
        out[f'knn_k{k}'] = val
    out['knn'] = out['knn_k10']
    out['knc'] = knc(X, Y, labels, knc_k)
    out['cpd'], out['cpd_sd'], out['cpd_draw0'] = cpd(X, Y)
    K = np.unique(np.round(np.logspace(0, np.log10(r.size), 300)).astype(int))
    out['rnx_K'] = K.tolist()
    out['rnx'] = r[K - 1].tolist()
    return out
