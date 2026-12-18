# koopman_lkif

Python implementation of a source-wise weak-action estimator for Liang--Kleeman information flow in nonlinear stochastic systems.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Basic use

```python
import numpy as np

from koopman_lkif import SourcewiseWeakLKIF

rng = np.random.default_rng(0)
data = rng.normal(size=(1000, 3))

estimator = SourcewiseWeakLKIF(
    data,
    dt=0.01,
    segments=((0,), (1,), (2,)),
    polynomial_degree=2,
)

flows, details = estimator.compute_all_pairwise()
# flows[target, source] is T_{source -> target}.
```

The package includes polynomial, PCA polynomial, Nyström RBF, and phase Fourier dictionaries. A custom dictionary must provide a constant-one feature in column 0.

## Walkthrough

`walkthrough.ipynb` contains examples based on an OU chain, Lorenz-63, and the daily VIX--S&P 500 experiment. The financial example uses `data/financial_data.npz` and the settings reported in the manuscript.

## Layout

```text
koopman_lkif/   Python package
scripts/        experiment scripts
tests/          tests
walkthrough.ipynb
```
