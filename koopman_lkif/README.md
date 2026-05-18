# koopman_lkif

Minimal nonlinear information-flow estimation package built around the
tensor-product weak-action estimator in
`chaos_koopman_lkif_paper/sections/method.tex`.

Current scope is intentionally narrow:

- no `omega_density.py` time-density extension,
- no EEG loading or state-construction code,
- no pairwise experiment-specific frozen-operator surface.

The active package only implements the estimator itself:

1. split the state into `N` subspaces,
2. fix one source subspace,
3. build one centered weak-action design matrix,
4. solve all `N-1` outgoing flows from that source in one multi-output regression.

## Public API

- `SourcewiseWeakLKIF`
- `PairwiseFlowResult`
- `SourcewiseFlowResult`
- `PolynomialSegmentDictionary`
- `PCAPolynomialSegmentDictionary`
- `NystromRBFSegmentDictionary`
- `PhaseFourierSegmentDictionary`

## Layout

```text
koopman_lkif/
  __init__.py
  dictionary.py
  estimator.py
  utils.py
tests/
  test_sourcewise_weak_lkif.py
  test_synthetic_null_edge_validation.py
```

## Archived legacy surface

The previous root-package experiment surface was archived under:

```text
archive/koopman_lkif_legacy_20260518/
```

That archive contains the old `omega_density.py`, `eeg_fbo.py`,
`tensor_lkif.py`, and the previous package entry files.
