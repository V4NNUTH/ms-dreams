# Multi-scale DREAMS

Code and results of the paper

> **Multi-scale DREAMS: improving global structure preservation in multi-scale t-SNE**
> V. Ven et al. Submitted to ESANN 2027.

Multi-scale t-SNE (Ms t-SNE) preserves neighborhoods at all scales without a user-set
perplexity, but its multi-scale optimization adds the small scales last, which can distort
the global structure. **Ms-DREAMS** extends DREAMS (Kury, Kobak and Damrich, TMLR 2026) to
Ms t-SNE: at every stage of the multi-scale optimization, the embedding is regularized
toward its PCA initialization,

$$J^{(s)}(Y) = (1-\lambda)\, C_{\mathrm{Ms}}^{(s)}(Y) + \frac{\lambda}{N}\,\lVert Y - \alpha \tilde{Y} \rVert_F^2,
\qquad \alpha = \lVert Y\rVert_F / \lVert \tilde{Y}\rVert_F ,$$

where $\tilde{Y}$ is the PCA embedding. Since Ms t-SNE already computes PCA for its
initialization, the regularization comes at a negligible extra cost. Ms t-SNE and
Ms-DREAMS are optimized with Adam (learning rate 1.0, 200 iterations per scale).

## Results

Full data sets, one run per method, PCA initialization.
DREAMS uses λ = 0.15 and Ms-DREAMS λ = 0.001.

| Data set | Method | $R_{NX}$ AUC | KNN | CPD |
|---|---|---|---|---|
| 1000 Genomes (N = 3,450) | PCA | 0.262 | 0.059 | 0.799 |
| | t-SNE | 0.493 | 0.364 | 0.470 |
| | DREAMS | 0.514 | 0.358 | 0.772 |
| | Ms t-SNE | 0.540 | 0.339 | 0.719 |
| | **Ms-DREAMS** | 0.533 | 0.337 | 0.773 |
| Tasic (N = 23,822) | PCA | 0.206 | 0.020 | 0.912 |
| | t-SNE | 0.503 | 0.456 | 0.556 |
| | DREAMS | 0.493 | 0.371 | 0.894 |
| | Ms t-SNE | 0.558 | 0.434 | 0.648 |
| | **Ms-DREAMS** | 0.539 | 0.386 | 0.898 |
| Kanton (N = 20,272) | PCA | 0.244 | 0.022 | 0.894 |
| | t-SNE | 0.455 | 0.377 | 0.634 |
| | DREAMS | 0.462 | 0.343 | 0.864 |
| | Ms t-SNE | 0.509 | 0.353 | 0.816 |
| | **Ms-DREAMS** | 0.493 | 0.342 | 0.861 |
| Mammoth (N = 50,000) | PCA | 0.548 | 0.384 | 0.991 |
| | t-SNE | 0.653 | 0.757 | 0.755 |
| | DREAMS | 0.700 | 0.734 | 0.982 |
| | Ms t-SNE | 0.759 | 0.796 | 0.832 |
| | **Ms-DREAMS** | 0.772 | 0.774 | 0.973 |

- **$R_{NX}$ AUC:** area under the $R_{NX}(K)$ curve (neighborhoods at all scales, log weights).
- **KNN:** k-nearest-neighbor recall (k = 10, local structure).
- **CPD:** Spearman correlation of pairwise distances (global structure; 1,000 points, mean over 10 draws).

The KNC criterion and the other λ values are in `results/<dataset>/*.json`.

![Embeddings](results/paper/embeddings_all.png)

## Repository

```
src/
  mstSNE.py         Ms t-SNE and R_NX quality criteria by C. de Bodt (original file, unchanged)
  ms_dreams.py      Ms t-SNE / Ms-DREAMS optimized with Adam (Apple MPS, CUDA or CPU, via PyTorch)
  baselines.py      PCA, t-SNE and DREAMS (openTSNE fork of the DREAMS authors)
  metrics.py        R_NX AUC, KNN recall, KNC, CPD
  experiment.py     runs a method once, evaluates it and saves the result
  data.py           data loaders
  plots.py          embeddings and R_NX curves
notebooks/
  dataset_preparation.ipynb                                 downloads the data
  genomes.ipynb, tasic.ipynb, kanton.ipynb, mammoth.ipynb    one notebook per data set
  paper_figures.ipynb                                       table and figures of the paper
results/
  <dataset>/*.json  one file per run: parameters, run time, all criteria, R_NX curve
  <dataset>/figures/
  paper/            table and figures used in the paper
```

## Reproducing the results

```bash
git clone https://github.com/<your-username>/ms-dreams.git
cd ms-dreams
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

1. Run `notebooks/dataset_preparation.ipynb`. It copies the preprocessed data sets from the
   [DREAMS experiments repository](https://github.com/berenslab/dreams-experiments) into `data/`.
2. Run the notebook of each data set. Finished runs are skipped when a notebook is run again,
   and an interrupted Ms t-SNE run continues from its last finished scale.
3. Run `notebooks/paper_figures.ipynb`.

The 2-D embeddings (`.npy`) are not stored in this repository because of their size.

## Data

All data sets are used in full, preprocessed as in DREAMS:
1000 Genomes (The 1000 Genomes Project Consortium, 2015), Tasic et al. (2018),
Kanton et al. (2019) and Mammoth (Noichl, 2025).
