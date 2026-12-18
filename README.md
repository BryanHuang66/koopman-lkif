# koopman_lkif

`koopman_lkif` implements a source-wise weak-action estimator for Liang--Kleeman information flow in nonlinear stochastic systems.

The estimator works with scalar or grouped state subspaces. For each source subspace, it builds one weak-action regression and returns the flows to the other subspaces.

## Installation

The package requires NumPy. The test suite also uses `pytest` and SciPy. The walkthrough additionally uses Matplotlib and Jupyter.

```bash
python -m pip install numpy scipy matplotlib jupyter
python -m pip install pytest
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

flows, diagnostics = estimator.compute_all_pairwise()
# flows[target, source] is the estimated directed flow.
```

The built-in dictionaries are `PolynomialSegmentDictionary`, `PCAPolynomialSegmentDictionary`, `NystromRBFSegmentDictionary`, and `PhaseFourierSegmentDictionary`. Custom dictionaries must return a constant-one feature in column 0 because the estimator uses that feature for the flow readout.

## Repository layout

```text
koopman-lkif/
  koopman_lkif/   Python package
  tests/          unit and synthetic validation tests
  scripts/        experiment scripts
```

The accompanying manuscript describes the estimator and its weak-action formulation.

## Walkthrough data

`walkthrough.ipynb` includes the OU chain, Lorenz-63, and the paper's daily VIX--S&P 500 experiment. The financial example uses `data/financial_data.npz` and reproduces the paper settings of 120-trading-day windows, 20-day steps, 40 bootstrap resamples, and the degree-2 polynomial KNIF estimator.
