"""
Reference embedding (PCA), initializations, and the single-scale baselines t-SNE and
DREAMS, run with the openTSNE fork of the DREAMS authors
(https://github.com/berenslab/DREAMS, branch 'tp').

The DREAMS call is the one of the DREAMS experiments (run_dreams_pca.py):
    init = Y_pca / Y_pca[:, 0].std() * 1e-4
    TSNE(initialization=init, regularization=True, reg_lambda=lam, reg_embedding=init,
         reg_scaling='norm', reg_scaling_dims='one', random_state=seed)
openTSNE default settings otherwise (perplexity 30).
"""
import inspect
import time
import numpy as np
from sklearn.decomposition import PCA


def pca(X, seed=0):
    """First two principal components (centered)."""
    Y = PCA(n_components=2, random_state=seed).fit_transform(X)
    return Y - Y.mean(axis=0)


def laplacian_eigenmaps(X, n_neighbors=15, seed=0):
    """
    Laplacian Eigenmaps on the symmetrized binary kNN graph (only used for the extra
    Kanton runs mentioned in the conclusion). k is raised (x1.5) until the graph is connected.
    """
    import scipy.sparse.csgraph
    from sklearn.manifold import SpectralEmbedding
    from sklearn.neighbors import kneighbors_graph
    k = n_neighbors
    while True:
        G = kneighbors_graph(X, n_neighbors=k, mode='connectivity', include_self=False)
        G = G.maximum(G.T)
        if scipy.sparse.csgraph.connected_components(G, directed=False)[0] == 1:
            break
        k = min(int(np.ceil(1.5 * k)), X.shape[0] - 1)
    Y = SpectralEmbedding(n_components=2, affinity='precomputed', random_state=seed).fit_transform(G)
    Y = Y - Y.mean(axis=0)
    Yp = pca(X, seed)
    return Y * np.linalg.norm(Yp) / np.linalg.norm(Y), k     # same scale as the PCA embedding


def random_init(N, seed=0):
    """Gaussian initialization with unit variance, as init_lds(init='random') in mstSNE.py."""
    return np.random.RandomState(seed).randn(N, 2)


def _patch_opentsne():
    """
    The current head of the DREAMS fork passes the data as keyword 'X' to the optimizer,
    which gradient_descent.__call__ does not accept. This drops that keyword only.
    """
    import openTSNE.tsne as ot
    if 'X' in inspect.signature(ot.gradient_descent.__call__).parameters:
        return
    orig = ot.gradient_descent.__call__

    def call(self, *args, X=None, **kwargs):
        return orig(self, *args, **kwargs)
    ot.gradient_descent.__call__ = call


def tsne(X, init='pca', seed=0, n_jobs=-1):
    """
    t-SNE (openTSNE, perplexity 30) = DREAMS with lambda = 0, as the t-SNE baseline of the
    DREAMS paper (same code path as the DREAMS runs).
    init: 'pca' (PCA scaled to std 1e-4, as in DREAMS) or 'random' (Gaussian, std 1e-4).
    """
    from openTSNE import TSNE
    _patch_opentsne()
    Yp = pca(X, seed)
    Yp = Yp / Yp[:, 0].std() * 1e-4
    Y0 = Yp if init == 'pca' else np.random.RandomState(seed).randn(X.shape[0], 2) * 1e-4
    t0 = time.time()
    Y = np.asarray(TSNE(initialization=Y0, regularization=True, reg_lambda=0.0,
                        reg_embedding=Yp, reg_scaling='norm', reg_scaling_dims='one',
                        random_state=seed, n_jobs=n_jobs).fit(X))
    return Y, {'time_s': time.time() - t0}


def dreams(X, lam, Y_ref=None, seed=0, n_jobs=-1):
    """DREAMS: t-SNE regularized toward Y_ref (PCA by default), with the DREAMS settings."""
    from openTSNE import TSNE
    _patch_opentsne()
    if Y_ref is None:
        Y_ref = pca(X, seed)
    init = Y_ref / Y_ref[:, 0].std() * 1e-4
    t0 = time.time()
    Y = np.asarray(TSNE(initialization=init, regularization=True, reg_lambda=lam,
                        reg_embedding=init, reg_scaling='norm', reg_scaling_dims='one',
                        random_state=seed, n_jobs=n_jobs).fit(X))
    return Y, {'time_s': time.time() - t0}
