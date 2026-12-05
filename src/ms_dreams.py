"""
Multi-scale t-SNE (Ms t-SNE) and Multi-scale DREAMS (Ms-DREAMS), optimized with Adam
on the GPU (Apple MPS or NVIDIA CUDA through PyTorch), or on the CPU.

At every scale of the multi-scale optimization, Adam minimizes

    J(Y) = (1 - lam) * C_Ms(Y) + (lam / N) * || Y - alpha * Y_ref ||_F^2,
    alpha = ||Y||_F / ||Y_ref||_F   (recomputed at each iteration, constant in the gradient)

    C_Ms  : Ms t-SNE cost of de Bodt et al. (ESANN 2018; mstSNE.py, function mstsne_obj)
    Y_ref : reference embedding (PCA), also used as initialization
    lam=0 : plain Ms t-SNE, optimized with Adam as in Ven et al. (WSOM+ 2026)

The regularizer is the one of DREAMS (Kury, Kobak and Damrich, TMLR 2026).

Memory: only ONE N x N matrix (tau, float32) is kept on the device. The HD squared
distances and the LD similarities are recomputed block by block when needed, so the
full data sets fit in memory (Mammoth, N = 50,000: 10 GB).

Main functions
    hd_bandwidths(X, cache_dir)   bandwidths of the HD similarities at every scale
    ms_dreams(X, bw, Y_init, ...)  Ms t-SNE (lam = 0) or Ms-DREAMS (lam > 0)
"""
import os
import time
import numpy as np
import numba
import torch

import mstSNE as ms


def get_device(name=None):
    """'mps' (Apple GPU), 'cuda' (NVIDIA GPU) or 'cpu'; the best available by default."""
    if name is not None:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def _sync(dev):
    if dev.type == 'mps':
        torch.mps.synchronize()
    elif dev.type == 'cuda':
        torch.cuda.synchronize()


def _empty_cache(dev):
    if dev.type == 'mps':
        torch.mps.empty_cache()
    elif dev.type == 'cuda':
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------
# 1. HD similarities: bandwidths at every scale
# ---------------------------------------------------------------------------------------
# For a given perplexity, the HD similarities of point i are fully defined by one
# bandwidth v_i, found by the binary search of mstSNE.py (sne_bs). We only store these
# bandwidths (one vector of size N per scale) and rebuild the similarities when needed.

_sne_bs = ms.sne_bs


@numba.njit(parallel=True)
def _bandwidths_one_scale(X, log_perp, start):
    N, D = X.shape
    v = np.empty(N, dtype=np.float64)
    for i in numba.prange(N):
        d = np.empty(N, dtype=np.float64)          # squared distances from point i
        for j in range(N):
            s = 0.0
            for k in range(D):
                t = X[j, k] - X[i, k]
                s += t * t
            d[j] = s
        v[i] = _sne_bs(d, i, log_perp, start[i])
    return v


def hd_bandwidths(X, cache_dir=None, verbose=True):
    """
    Perplexities K_h = 2^h * K_* (K_* = 2, h = 0..L-1) and the bandwidths of every scale.
    With cache_dir, each scale is saved (K_h.npy, vi_00.npy, vi_01.npy, ...) and reused.
    Returns (K_h, [v_0, ..., v_{L-1}]).
    """
    N = X.shape[0]
    L, K_h = ms.ms_perplexities(N=N, K_star=2)
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(os.path.join(cache_dir, 'K_h.npy'), K_h)
    bws = []
    start = np.ones(N, dtype=np.float64)
    for h in range(L):
        path = None if cache_dir is None else os.path.join(cache_dir, f'vi_{h:02d}.npy')
        if path is not None and os.path.exists(path):
            start = np.load(path)
        else:
            t0 = time.time()
            log_perp = np.log(min(np.float64(K_h[h]), np.floor(0.99 * np.float64(N))))
            start = _bandwidths_one_scale(np.ascontiguousarray(X, dtype=np.float64), log_perp, start)
            if path is not None:
                np.save(path, start)
            if verbose:
                print(f'  bandwidths: scale {h + 1}/{L} (perplexity {K_h[h]:.0f}) | {time.time() - t0:.0f} s')
        bws.append(start)
    return K_h, bws


def _hd_sqdist_block(X, sq, s0, e):
    """Squared HD distances between points s0..e-1 and all points (float64), diagonal = inf."""
    d = sq[s0:e, None] + sq[None, :] - 2.0 * (X[s0:e] @ X.T)
    np.maximum(d, 0.0, out=d)
    d[np.arange(e - s0), np.arange(s0, e)] = np.inf
    return d


def _add_scale(tau, X, v, n, dev, block):
    """
    Add one scale to tau (n = number of scales including this one):
        tau <- (n-1)/n * tau + (S + S^T) / (2 N n),
    with S the SNE similarities of mstSNE.sne_sim:
        S_ij = exp((min_k d_ik - d_ij) / v_i) / r_i,  r_i = sum_j exp((min_k d_ik - d_ij) / v_i).
    tau is then the symmetrized multi-scale similarity matrix of Ms t-SNE.
    """
    N = X.shape[0]
    sq = np.sum(X * X, axis=1)
    vt = torch.tensor(v, dtype=torch.float32, device=dev)
    dmin = torch.empty(N, dtype=torch.float32, device=dev)
    r = torch.empty(N, dtype=torch.float32, device=dev)
    # pass 1: min distance and normalization of every row
    for s0 in range(0, N, block):
        e = min(N, s0 + block)
        d = torch.from_numpy(_hd_sqdist_block(X, sq, s0, e).astype(np.float32)).to(dev)
        dmin[s0:e] = d.min(dim=1).values
        r[s0:e] = torch.exp((dmin[s0:e, None] - d) / vt[s0:e, None]).sum(dim=1)
    # pass 2: rows of S and of S^T (d is symmetric, so S_ji uses the same block of d)
    c = 1.0 / (2.0 * N * n)
    for s0 in range(0, N, block):
        e = min(N, s0 + block)
        d = torch.from_numpy(_hd_sqdist_block(X, sq, s0, e).astype(np.float32)).to(dev)
        S = torch.exp((dmin[s0:e, None] - d) / vt[s0:e, None]) / r[s0:e, None]
        St = torch.exp((dmin[None, :] - d) / vt[None, :]) / r[None, :]
        tau[s0:e].mul_((n - 1.0) / n).add_(S + St, alpha=c)


# ---------------------------------------------------------------------------------------
# 2. Gradient of the Ms t-SNE cost (mstsne_grad in mstSNE.py), by row blocks
# ---------------------------------------------------------------------------------------
def _ms_grad(Y, tau, block):
    """
    dC_Ms/dY_i = 4 sum_j (tau_ij - w_ij / Z) w_ij (Y_i - Y_j),
    with w_ij = 1 / (1 + ||Y_i - Y_j||^2) and Z = sum_{k != l} w_kl.
    The w_ij are recomputed in the second pass instead of being stored (saves one N x N matrix).
    """
    N = Y.shape[0]
    Yf = Y.float()
    sq = (Yf * Yf).sum(dim=1)
    idx = torch.arange(block, device=Y.device)

    def w_block(s0, e):
        W = 1.0 / (1.0 + (sq[s0:e, None] + sq[None, :] - 2.0 * (Yf[s0:e] @ Yf.T)).clamp_(min=0.0))
        r = idx[:e - s0]
        W[r, r + s0] = 0.0
        return W

    Z = 0.0
    for s0 in range(0, N, block):
        Z += float(w_block(s0, min(N, s0 + block)).sum())
    g = torch.empty_like(Y)
    for s0 in range(0, N, block):
        e = min(N, s0 + block)
        W = w_block(s0, e)
        C = 4.0 * (tau[s0:e] - W / Z) * W
        g[s0:e] = Y[s0:e] * C.sum(dim=1).to(Y.dtype)[:, None] - (C @ Yf).to(Y.dtype)
    return g


# ---------------------------------------------------------------------------------------
# 3. Multi-scale optimization with Adam
# ---------------------------------------------------------------------------------------
def ms_dreams(X, bandwidths, Y_init, Y_ref=None, lam=0.0, lr=1.0, n_iter=200,
              beta1=0.9, beta2=0.999, eps=1e-8, gtol=1e-5, device=None, block=2048,
              checkpoint=None, verbose=True):
    """
    Ms t-SNE (lam = 0) or Ms-DREAMS (lam > 0, Y_ref given).

    Scales are added one at a time, from the largest perplexity to the smallest, and
    Adam (state reset at each scale) runs n_iter iterations per scale (WSOM+ setting:
    lr = 1.0, 200 iterations).

    checkpoint: optional .npz path. The embedding is saved after every scale, and a run
    that was interrupted continues from the last finished scale.

    Returns (Y, info): Y is N x 2 (numpy, float64).
    """
    dev = get_device(device)
    X = np.ascontiguousarray(X, dtype=np.float64)
    N = X.shape[0]
    L = len(bandwidths)
    ydt = torch.float32 if dev.type == 'mps' else torch.float64   # MPS has no float64

    Y0, n_done, t_prev, iters = Y_init - Y_init.mean(axis=0), 0, 0.0, []
    if checkpoint is not None and os.path.exists(checkpoint):
        c = np.load(checkpoint)
        Y0, n_done, t_prev = c['Y'], int(c['n_done']), float(c['time'])
        iters = [int(i) for i in c['iters']]
        if verbose:
            print(f'  resuming from checkpoint: {n_done}/{L} scales done')

    t0 = time.time()
    tau = torch.zeros((N, N), dtype=torch.float32, device=dev)
    for n in range(1, n_done + 1):                   # rebuild tau for the scales already done
        _add_scale(tau, X, bandwidths[L - n], n, dev, block)

    Y = torch.tensor(Y0, dtype=ydt, device=dev)
    if lam > 0:
        Yr = torch.tensor(Y_ref - Y_ref.mean(axis=0), dtype=ydt, device=dev)
        norm_Yr = float(Yr.norm())

    for n in range(n_done + 1, L + 1):              # largest perplexity first
        ts = time.time()
        _add_scale(tau, X, bandwidths[L - n], n, dev, block)
        m = torch.zeros_like(Y)
        v = torch.zeros_like(Y)
        it_done = n_iter
        for t in range(1, n_iter + 1):
            g = _ms_grad(Y, tau, block)
            if lam > 0:
                alpha = float(Y.norm()) / norm_Yr
                g = (1.0 - lam) * g + lam * (2.0 / N) * (Y - alpha * Yr)
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * g * g
            Y = Y - lr * (m / (1.0 - beta1 ** t)) / ((v / (1.0 - beta2 ** t)).sqrt() + eps)
            Y = Y - Y.mean(dim=0)
            if float(g.norm()) < gtol:
                it_done = t
                break
        _sync(dev)
        iters.append(it_done)
        if checkpoint is not None:
            np.savez(checkpoint + '.tmp.npz', Y=Y.cpu().double().numpy(), n_done=n,
                     time=t_prev + time.time() - t0, iters=np.array(iters))
            os.replace(checkpoint + '.tmp.npz', checkpoint)
        if verbose:
            print(f'  scale {n:>2}/{L} | {it_done} it. | {time.time() - ts:.0f} s')

    Y = Y.cpu().double().numpy()
    del tau
    _empty_cache(dev)
    info = {'time_s': t_prev + time.time() - t0, 'iters_per_scale': iters,
            'device': dev.type, 'dtype': str(ydt).replace('torch.', ''), 'lr': lr, 'n_iter': n_iter}
    return Y, info
