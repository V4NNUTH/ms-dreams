"""
Data sets used in the paper (full versions, no subsampling).

The preprocessed files come from the DREAMS experiments repository
(https://github.com/berenslab/dreams-experiments, folder data/), so that our
data are exactly those of Kury, Kobak and Damrich (DREAMS, TMLR 2026).
See notebooks/dataset_preparation.ipynb to download them into data/.
"""
import os
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

# Number of nearest classes used by the KNC metric, as in the DREAMS code
# (4 for Kanton, 6 for the other data sets).
KNC_K = {'genomes': 6, 'tasic': 6, 'kanton': 4, 'mammoth': 6}

FILES = {
    'genomes': ('Genomes/genome-pca50.npy', 'Genomes/population_labels.txt'),
    'tasic':   ('tasic/tasic-pca50.npy', 'tasic/tasic-ttypes.npy'),
    'kanton':  ('Kanton/human-409b2.data.npy', 'Kanton/human-409b2.labels.npy'),
    'mammoth': ('mammoth/mammoth_pca.npy', 'mammoth/mammoth_label.npy'),
}


def load(name, data_dir=DATA_DIR):
    """Return X (N x D, float64) and the labels y (N,) of a data set."""
    f_x, f_y = FILES[name]
    X = np.load(os.path.join(data_dir, f_x)).astype(np.float64)
    if f_y.endswith('.txt'):
        y = np.loadtxt(os.path.join(data_dir, f_y), dtype=str)
    else:
        y = np.load(os.path.join(data_dir, f_y), allow_pickle=True)
    return X, y
