"""Format 0.6.2: a step's constants carry the precision scikit-learn computed
it in, and the converter writes no Cast for it (docs/precision.md)."""
import numpy as np
import pandas as pd
import pytest

import omle
from omle_convert import to_omle

pytest.importorskip("omle_runtime")
import omle_runtime as omr  # noqa: E402

F32, F64 = omle.DataType.FLOAT32, omle.DataType.FLOAT64


def _data():
    rng = np.random.default_rng(0)
    # Magnitudes where float32 rounding shows: a census weight of ~1e5 beside
    # small columns.
    X = np.abs(rng.standard_normal((400, 4)) * [1.0, 100.0, 1e5, 3.0] + [0, 50, 1.5e5, 10])
    y = (X[:, 0] + X[:, 1] / 100 - X[:, 2] / 2e5 > 1).astype(int)
    return X, y


def _constant_dtypes(m):
    out = set()

    def walk(nodes):
        for n in nodes:
            for a in n.attributes:
                if a.tensor is not None and a.tensor.type is not None:
                    out.add(a.tensor.type.dtype)
            if n.linear is not None:
                out.add(n.linear.coefficients.tensor.type.dtype)
            if n.composite is not None:
                walk(n.composite.nodes)
    walk(m.nodes)
    return out & {F32, F64}


def _run(m, X):
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".omle") as f:
        omle.save(m, f.name)
        return np.asarray(omr.load(f.name).create_session().predict_proba(X))


def _no_cast(m):
    def walk(nodes):
        return any(n.op == "Cast" or (n.composite is not None and walk(n.composite.nodes))
                   for n in nodes)
    return not walk(m.nodes)


def test_float32_pipeline_has_float32_constants_and_no_cast():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = _data()
    X32 = X.astype(np.float32)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X32, y)
    m = to_omle(pipe, X=X32)
    assert m.inputs[0].type.dtype == F32
    assert _constant_dtypes(m) == {F32}
    assert _no_cast(m)


def test_float64_pipeline_has_float64_constants():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = _data()
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
    assert _constant_dtypes(to_omle(pipe, X=X)) == {F64}


def test_mixed_float32_int64_columns_compute_in_float64():
    """float32 beside int64 columns: scikit-learn's result type is float64."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = _data()
    df = pd.DataFrame({"a": X[:, 0].astype(np.float32), "b": X[:, 2].astype(np.float32),
                       "c": np.rint(X[:, 1]).astype(np.int64)})
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(df, y)
    m = to_omle(pipe, X=df)
    assert _constant_dtypes(m) == {F64}
    assert _no_cast(m)
    np.testing.assert_allclose(_run(m, df), pipe.predict_proba(df), rtol=0, atol=1e-15)


def test_float32_scaler_before_a_forest_matches_scikit_learn_exactly():
    """The adult benchmark's shape: StandardScaler on float32 columns, then a
    random forest. Widened to float64, the scaled values moved across split
    thresholds; at float32, as scikit-learn computes them, they do not."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    X, y = _data()
    df = pd.DataFrame({f"x{i}": X[:, i].astype(np.float32) for i in range(4)})
    df["s"] = np.where(X[:, 0] > 1, "a", "b")
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), [f"x{i}" for i in range(4)]),
            ("cat", OneHotEncoder(sparse_output=False), ["s"]),
        ])),
        ("clf", RandomForestClassifier(30, max_depth=8, random_state=0)),
    ]).fit(df, y)
    m = to_omle(pipe, X=df)
    assert _no_cast(m)
    np.testing.assert_allclose(_run(m, df), pipe.predict_proba(df), rtol=0, atol=1e-15)


def test_without_a_sample_a_step_fitted_on_float32_is_float32():
    from sklearn.linear_model import LinearRegression
    X, y = _data()
    est = LinearRegression().fit(X.astype(np.float32), y.astype(np.float32))
    assert _constant_dtypes(to_omle(est)) == {F32}
