"""The precision scikit-learn computes each step of a fitted model in.

Format 0.6.2 carries a step's precision in its constants: FLOAT32 constants
make it compute in float32, FLOAT64 ones in float64, and the data is widened
or narrowed to them. So the converter must know, step by step, which one
scikit-learn used. That depends on the data reaching the step, not on the
step alone: most transformers and linear models keep float32 data and compute
in it (casting their float64 parameters to float32 first, as StandardScaler
does), but widen integers and mixed float32/int64 columns to float64, and some
estimators (liblinear, libsvm, HistGradientBoosting) always work in float64.

Rather than tabulate those rules, which change between scikit-learn versions,
:func:`record` runs the fitted model on the sample the caller gave and reads
the dtype of what each step returns: that is the precision it computed in.
Without a sample, :func:`precision_of` falls back on the step's fitted arrays
(all float32: fitted on float32 data) and otherwise FLOAT64, the precision of
an input the converter declares FLOAT64 when it has no sample.

See docs/precision.md.
"""
from __future__ import annotations

import numpy as np

import omle

F32, F64 = omle.DataType.FLOAT32, omle.DataType.FLOAT64

# Methods whose result's dtype is the precision a step computed in, in order
# of preference: a transformer's output, then a predictor's scores.
_OUTPUT_METHODS = ("transform", "predict_proba", "decision_function", "predict")


def _dtype_of(out) -> "omle.DataType | None":
    dt = getattr(out, "dtype", None)
    if dt is None:
        return None
    if dt == np.float32:
        return F32
    if dt == np.float64:
        return F64
    return None


def _run(est, X):
    """(output for the next step, precision) of est on X."""
    out, precision = None, None
    for m in _OUTPUT_METHODS:
        fn = getattr(est, m, None)
        if fn is None:
            continue
        try:
            res = fn(X)
        except Exception:  # noqa: BLE001 - a method a fitted step cannot run
            continue
        if out is None and m == "transform":
            out = res
        precision = _dtype_of(res)
        if precision is not None:
            break
    # KNN: its scores are counts or averages of float64 targets, and the
    # training data it stores is compared exactly either way; keep FLOAT64.
    # Not KNNImputer: on float32 data it computes and returns float32, which
    # the operator's float32 rule follows.
    if getattr(est, "_fit_X", None) is not None and type(est).__name__ != "KNNImputer":
        precision = F64
    return out, precision


def record(est, X, table: dict) -> object:
    """Run fitted *est* on *X*, recording each step's precision in *table* by
    id(); return its output (what a following step would read)."""
    if est is None or isinstance(est, str):
        return X
    name = type(est).__name__
    if name == "Pipeline":
        Xt = X
        for _, step in est.steps:
            Xt = record(step, Xt, table)
        return Xt
    if name == "ColumnTransformer":
        from sklearn.utils import _safe_indexing
        for _, trans, cols in getattr(est, "transformers_", []):
            if isinstance(trans, str):
                continue
            try:
                record(trans, _safe_indexing(X, cols, axis=1), table)
            except Exception:  # noqa: BLE001
                pass
    elif name == "FeatureUnion":
        for _, trans in getattr(est, "transformer_list", []):
            if not isinstance(trans, str):
                record(trans, X, table)
    # Meta-estimators whose members read the same data.
    members = getattr(est, "estimators_", None)
    # GradientBoosting's is an array of the trees fitted to its residuals, not
    # members reading X: skip arrays.
    for child in members if isinstance(members, list) else []:
        if hasattr(child, "fit"):
            try:
                record(child, X, table)
            except Exception:  # noqa: BLE001
                pass
    try:
        out, precision = _run(est, X)
    except Exception:  # noqa: BLE001
        return X
    if precision is not None:
        table[id(est)] = precision
    return out if out is not None else X


def precision_of(est, table: dict) -> "omle.DataType":
    """The precision *est* computes in: what :func:`record` found, else its
    fitted arrays' (FLOAT32 when every one is float32), else FLOAT64."""
    if id(est) in table:
        return table[id(est)]
    dtypes = {v.dtype for k, v in getattr(est, "__dict__", {}).items()
              if k.endswith("_") and not k.startswith("_") and isinstance(v, np.ndarray)
              and v.dtype.kind == "f"}
    return F32 if dtypes == {np.dtype(np.float32)} else F64
