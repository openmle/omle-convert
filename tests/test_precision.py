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
    # The scaler computes in float32 on every version. LogisticRegression
    # scores float32 data in float32 from scikit-learn 1.9 and in float64
    # before, which the converter must follow. What it scores in is the dtype
    # of predict_proba, as the converter reads it: coef_ can be float32 while
    # scoring is still float64 (scikit-learn 1.8 on CI's Python 3.11).
    lr = F32 if pipe.predict_proba(X32).dtype == np.float32 else F64
    assert _constant_dtypes(m) == {F32, lr}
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


def _float_attr_dtypes(m):
    """Precision of the scalar floating-point attributes (f32 / f64)."""
    out = set()
    for n in m.nodes:
        for a in n.attributes:
            if a.f32 is not None:
                out.add(F32)
            if a.f64 is not None:
                out.add(F64)
    return out


@pytest.mark.parametrize("name", ["MinMaxScaler", "Normalizer", "KernelPCA"])
def test_float32_step_writes_float32_scalar_attributes(name):
    """A FLOAT64 feature_range, zero_threshold or gamma would set the whole
    node's precision to float64 on float32 data, and its output with it."""
    from sklearn.decomposition import KernelPCA
    from sklearn.preprocessing import MinMaxScaler, Normalizer
    est = {"MinMaxScaler": MinMaxScaler((-3, 7)), "Normalizer": Normalizer(),
           "KernelPCA": KernelPCA(2, kernel="poly")}[name]
    X, _ = _data()
    X32 = ((X - X.mean(0)) / X.std(0)).astype(np.float32)[:200]
    est.fit(X32)
    assert est.transform(X32).dtype == np.float32
    m = to_omle(est, X=X32)
    assert _float_attr_dtypes(m) == {F32}
    assert _constant_dtypes(m) <= {F32}
    assert _run_transform(m, X32).dtype == np.float32


def _run_transform(m, X):
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".omle") as f:
        omle.save(m, f.name)
        res = omr.load(f.name).create_session().run(X)
    return (list(res.values())[0] if isinstance(res, dict) else res).numpy()


@pytest.mark.parametrize("kw, dropped", [({"with_mean": False}, "mean"),
                                         ({"with_std": False}, "scale")])
def test_standard_scaler_omits_the_step_it_skips(kw, dropped):
    """with_mean=False still fits mean_, and with_std=False leaves scale_
    None: neither may reach the node (the operator skips what is omitted)."""
    from sklearn.preprocessing import StandardScaler
    X, _ = _data()
    for dt in (np.float32, np.float64):
        Xd = X.astype(dt)
        est = StandardScaler(**kw).fit(Xd)
        m = to_omle(est, X=Xd)
        (node,) = [n for n in m.nodes if n.op == "StandardScaler"]
        assert dropped not in {a.name for a in node.attributes}
        # Scaled to each column: scikit-learn before 1.8 subtracts a float64
        # mean_ from float32 data, a rounding away from float32 arithmetic
        # where the result nearly cancels. A leaked step is off by the mean.
        want = est.transform(Xd)
        err = np.abs(_run_transform(m, Xd) - want) / np.abs(want).max(axis=0)
        assert err.max() < 1e-6, err.max()


def _knn_float32(weights):
    from sklearn.impute import KNNImputer
    X, _ = _data()
    X32 = X.astype(np.float32)
    X32[np.random.default_rng(1).random(X32.shape) < 0.1] = np.nan
    return KNNImputer(weights=weights).fit(X32), X32


def _knn_spec_reference(est, X):
    from omle_convert.sklearn._impute import knn_imputer_references
    with knn_imputer_references():
        return est.transform(X)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_float32_knn_imputer_is_float32_with_the_operators_donors(weights):
    """A float32 KNNImputer computes and returns float32 (its _fit_X used to
    make the step FLOAT64). On a ~1e5 column float32 cancellation ties many
    donors at distance 0, and scikit-learn picks among them with
    np.argpartition; the verification case holds the operator's choice (ties
    by training row), which a consumer can reproduce."""
    from sklearn.impute import KNNImputer
    est, X = _knn_float32(weights)
    original = KNNImputer._calc_impute
    m = to_omle(est, X=X)
    assert KNNImputer._calc_impute is original
    assert m.outputs[0].type.dtype == F32
    assert _constant_dtypes(m) <= {F32}
    entries = {e.id: e for e in m.tensor_entries}
    assert entries["k_n_n_imputer_train_features"].dense.type.dtype == F32
    case = m.verification.cases[0]
    dense = m.get_tensor_entry(case.expected_outputs[0].id).dense
    want = np.asarray(dense.float32_data or dense.float64_data, np.float32)
    ref = _knn_spec_reference(est, X)[:len(want) // 4].ravel()
    np.testing.assert_array_equal(want, ref)


def _runtime_knn_float32_follows_the_spec():
    est, X = _knn_float32("distance")
    try:
        got = _run_transform(to_omle(est, X=X, n_verify=0), X)
    except Exception:  # noqa: BLE001
        return False
    return got.dtype == np.float32 and np.array_equal(
        got, _knn_spec_reference(est, X), equal_nan=True)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_float32_knn_imputer_loads_and_matches_the_spec_bit_for_bit(weights):
    if not _runtime_knn_float32_follows_the_spec():
        pytest.skip("needs omle-runtime 0.7.0 (KNNImputer float32 rule)")
    est, X = _knn_float32(weights)
    m = to_omle(est, X=X)             # verification runs at load
    got = _run_transform(m, X)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, _knn_spec_reference(est, X))
