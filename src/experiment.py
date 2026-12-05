"""
Small helper used by the notebooks: run a method once, evaluate it, save the result,
and skip it the next time the notebook is run.

For every run <name>, results/<dataset>/ contains
    <name>.json   parameters, run time and quality criteria (committed to git)
    <name>.npy    the 2-D embedding (not committed: too large, archived separately)
"""
import json
import os
import numpy as np
import pandas as pd

from metrics import evaluate


def _to_builtin(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class Experiment:
    def __init__(self, dataset, X, labels, results_dir, knc_k=6):
        self.dataset, self.X, self.labels, self.knc_k = dataset, X, labels, knc_k
        self.dir = results_dir
        os.makedirs(os.path.join(self.dir, 'checkpoints'), exist_ok=True)

    def path(self, name, ext):
        return os.path.join(self.dir, f'{name}.{ext}')

    def checkpoint(self, name):
        return os.path.join(self.dir, 'checkpoints', f'{name}.npz')

    def done(self, name):
        return os.path.exists(self.path(name, 'json'))

    def run(self, name, method, fn, **params):
        """
        fn() must return (Y, info). The run is skipped if <name>.json already exists.
        params (e.g. init, lam) are stored in the json file with the results.
        """
        if self.done(name):
            res = self.result(name)
            print(f'{name:<22} already done   ' + self._line(res))
            return res
        print(f'{name}: running ...')
        Y, info = fn()
        np.save(self.path(name, 'npy'), Y)
        res = {'dataset': self.dataset, 'name': name, 'method': method, 'N': int(self.X.shape[0]),
               **params, **info, **evaluate(self.X, Y, self.labels, self.knc_k)}
        with open(self.path(name, 'json'), 'w') as f:
            json.dump(res, f, indent=1, default=_to_builtin)
        if os.path.exists(self.checkpoint(name)):
            os.remove(self.checkpoint(name))
        print(f'{name:<22} finished       ' + self._line(res))
        return res

    @staticmethod
    def _line(r):
        return (f"KNN={r['knn']:.3f}  CPD={r['cpd']:.3f}  AUC={r['auc_rnx']:.3f}  "
                f"KNC={r['knc']:.3f}  time={r['time_s'] / 60:.1f} min")

    def result(self, name):
        with open(self.path(name, 'json')) as f:
            return json.load(f)

    def embedding(self, name):
        return np.load(self.path(name, 'npy'))

    def table(self, names=None):
        """Results of all runs (or of the given runs) as a DataFrame."""
        if names is None:
            names = sorted(f[:-5] for f in os.listdir(self.dir) if f.endswith('.json'))
        rows = [self.result(n) for n in names if self.done(n)]
        cols = ['name', 'method', 'init', 'lam', 'knn', 'cpd', 'auc_rnx', 'knc',
                'knn_k1', 'knn_k5', 'knn_k50', 'knn_k200', 'cpd_sd', 'time_s']
        df = pd.DataFrame(rows)
        return df[[c for c in cols if c in df.columns]].set_index('name')
