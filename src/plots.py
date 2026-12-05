"""Figures used in the notebooks: 2-D embeddings and R_NX curves."""
import numpy as np
import matplotlib.pyplot as plt


def label_colors(labels, cmap='nipy_spectral'):
    classes, inv = np.unique(labels, return_inverse=True)
    return plt.get_cmap(cmap)(inv / max(1, classes.size - 1))


def plot_embeddings(exp, names, titles=None, ncols=5, size=3.0, s=1.0, fname=None):
    """One panel per run, points colored by class."""
    titles = titles or names
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False)
    col = label_colors(exp.labels)
    for ax in axes.ravel():
        ax.axis('off')
    for ax, name, tit in zip(axes.ravel(), names, titles):
        Y = exp.embedding(name)
        r = exp.result(name)
        ax.scatter(Y[:, 0], Y[:, 1], c=col, s=s, lw=0, rasterized=True)
        ax.set_title(f"{tit}\nKNN {r['knn']:.2f} | CPD {r['cpd']:.2f}", fontsize=9)
        ax.set_aspect('equal')
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=300, bbox_inches='tight')
    return fig


def plot_rnx(exp, names, labels=None, fname=None):
    """R_NX(K) curves (log scale on K); the legend gives the AUC."""
    labels = labels or names
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, lab in zip(names, labels):
        r = exp.result(name)
        ax.plot(r['rnx_K'], r['rnx'], label=f"{lab} ({r['auc_rnx']:.3f})")
    ax.set_xscale('log')
    ax.set_xlabel('K')
    ax.set_ylabel(r'$R_{NX}(K)$')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=600, bbox_inches='tight')
    return fig
    