"""feature-engine transformers, converted and compared with their own
transform: on numeric columns (with missing values, negatives, a fraction
column), and the encoders on categorical columns with categories the fit did
not see."""

import numpy as np
import pandas as pd
import pytest

fe = pytest.importorskip("feature_engine")

import feature_engine.creation as C  # noqa: E402
import feature_engine.discretisation as D  # noqa: E402
import feature_engine.encoding as E  # noqa: E402
import feature_engine.imputation as I  # noqa: E402
import feature_engine.outliers as O  # noqa: E402
import feature_engine.selection as S  # noqa: E402
import feature_engine.transformation as T  # noqa: E402

from omle_convert.sklearn import from_sklearn  # noqa: E402

rng = np.random.default_rng(0)
N = 240
NUM = pd.DataFrame({
    "a": rng.normal(5, 2, N), "b": rng.uniform(0.1, 9, N), "e": rng.uniform(0, 1, N),
    "n": rng.normal(0, 3, N), "k": rng.integers(0, 5, N).astype(float),
})
NUM_NA = NUM.copy()
NUM_NA.loc[::11, "a"] = np.nan
NUM_NA.loc[::13, "n"] = np.nan
TEST = pd.DataFrame({
    "a": rng.normal(5, 3, 60), "b": rng.uniform(0.05, 12, 60), "e": rng.uniform(0, 1, 60),
    "n": rng.normal(0, 4, 60), "k": rng.integers(0, 5, 60).astype(float),
})
TEST_NA = TEST.copy()
TEST_NA.loc[::7, "a"] = np.nan
TEST_NA.loc[::9, "n"] = np.nan
Y = (NUM.b + rng.normal(size=N) > 4.5).astype(int)

CATS = pd.DataFrame({"c": rng.choice(list("xyzw"), N, p=[.5, .3, .15, .05]),
                     "d": rng.choice(list("pq"), N)})
CATS_TEST = pd.DataFrame({"c": rng.choice(list("xyzwv"), 60), "d": rng.choice(list("pqr"), 60)})


def _run(t, test):
    import omle_runtime as omr

    from omle.proto.convert import ir_to_bytes
    ir = from_sklearn(t, X=test.iloc[:10])
    return np.asarray(omr.load_bytes(ir_to_bytes(ir)).predict(test), dtype=object)


def _same(got, want, tol=1e-12):
    want = np.asarray(want, dtype=object)
    assert got.size == want.size
    for g, w in zip(got.reshape(want.shape).ravel(), want.ravel(), strict=True):
        if isinstance(w, str):
            assert g == w
        elif w is None or (isinstance(w, float) and np.isnan(w)):
            assert g is None or np.isnan(float(g))
        else:
            assert float(g) == pytest.approx(float(w), rel=tol, abs=tol)


@pytest.mark.parametrize("make, fit, test", [
    (lambda: I.MeanMedianImputer(), NUM_NA, TEST_NA),
    (lambda: I.MeanMedianImputer(imputation_method="mean", variables=["a"]), NUM_NA, TEST_NA),
    (lambda: I.ArbitraryNumberImputer(arbitrary_number=-99), NUM_NA, TEST_NA),
    (lambda: I.EndTailImputer(imputation_method="gaussian", tail="right"), NUM_NA, TEST_NA),
    (lambda: I.EndTailImputer(imputation_method="iqr", tail="left", fold=2), NUM_NA, TEST_NA),
    (lambda: I.AddMissingIndicator(), NUM_NA, TEST_NA),
    (lambda: O.Winsorizer(capping_method="gaussian", tail="both", fold=1.5), NUM, TEST),
    (lambda: O.Winsorizer(capping_method="iqr", tail="right"), NUM, TEST),
    (lambda: O.Winsorizer(capping_method="quantiles", tail="both", fold=0.05), NUM, TEST),
    (lambda: O.ArbitraryOutlierCapper(max_capping_dict={"a": 7.0, "n": 2.0},
                                       min_capping_dict={"b": 1.0}), NUM, TEST),
    (lambda: T.LogTransformer(variables=["b"]), NUM, TEST),
    (lambda: T.LogTransformer(variables=["b", "e"], base="10"), NUM[NUM.e > 0], TEST[TEST.e > 0]),
    (lambda: T.LogCpTransformer(variables=["a", "n"], C="auto"), NUM, TEST[(TEST.a > -1) & (TEST.n > -10)]),
    (lambda: T.ReciprocalTransformer(variables=["b"]), NUM, TEST),
    (lambda: T.PowerTransformer(variables=["b", "e"], exp=0.5), NUM, TEST),
    (lambda: T.ArcsinTransformer(variables=["e"]), NUM, TEST),
    (lambda: T.BoxCoxTransformer(variables=["b"]), NUM, TEST),
    (lambda: T.YeoJohnsonTransformer(variables=["n", "b", "a"]), NUM, TEST),
    (lambda: D.EqualFrequencyDiscretiser(variables=["a", "b"], q=5), NUM, TEST),
    (lambda: D.EqualWidthDiscretiser(variables=["n"], bins=4), NUM, TEST),
    (lambda: D.ArbitraryDiscretiser(binning_dict={"b": [0, 2, 5, 10]}, errors="ignore"), NUM, TEST),
    (lambda: C.CyclicalFeatures(variables=["k"]), NUM, TEST),
    (lambda: C.CyclicalFeatures(variables=["k", "e"], drop_original=True), NUM, TEST),
    (lambda: S.DropFeatures(features_to_drop=["e"]), NUM, TEST),
    (lambda: S.DropConstantFeatures(tol=0.9), NUM.assign(z=1.0), TEST.assign(z=1.0)),
    (lambda: S.DropDuplicateFeatures(), NUM.assign(a2=NUM.a), TEST.assign(a2=TEST.a)),
    (lambda: S.DropCorrelatedFeatures(threshold=0.8), NUM.assign(a3=NUM.a * 2 + 0.01), TEST.assign(a3=TEST.a * 2)),
    (lambda: S.SmartCorrelatedSelection(threshold=0.8, selection_method="variance"),
     NUM.assign(a3=NUM.a * 2 + 0.01), TEST.assign(a3=TEST.a * 2)),
], ids=lambda v: type(v()).__name__ if callable(v) else "")
def test_numeric(make, fit, test):
    t = make().fit(fit, Y[fit.index] if len(fit) == N else None)
    _same(_run(t, test), t.transform(test))


@pytest.mark.parametrize("make, supervised", [
    (lambda: I.CategoricalImputer(variables=["c"]), False),
    (lambda: E.RareLabelEncoder(tol=0.1, n_categories=2), False),
    (lambda: E.RareLabelEncoder(tol=0.1, n_categories=2, replace_with="Other"), False),
    (lambda: E.OrdinalEncoder(encoding_method="arbitrary", unseen="encode"), False),
    (lambda: E.OrdinalEncoder(encoding_method="ordered", unseen="ignore"), True),
    (lambda: E.CountFrequencyEncoder(encoding_method="count", unseen="encode"), False),
    (lambda: E.CountFrequencyEncoder(encoding_method="frequency", unseen="ignore"), False),
    (lambda: E.MeanEncoder(unseen="encode"), True),
    (lambda: E.MeanEncoder(smoothing=2.0, unseen="ignore"), True),
    (lambda: E.WoEEncoder(unseen="ignore"), True),
    (lambda: E.OneHotEncoder(), False),
    (lambda: E.OneHotEncoder(top_categories=2), False),
    (lambda: E.OneHotEncoder(drop_last=True), False),
], ids=lambda v: type(v()).__name__ if callable(v) else "")
def test_categorical(make, supervised):
    import warnings
    t = make()
    fit = CATS
    if type(t).__name__ == "CategoricalImputer":
        fit = CATS.assign(c=CATS.c.where(np.arange(N) % 9 != 0))
    t.fit(fit, Y if supervised else None)
    test = CATS_TEST if not type(t).__name__.startswith(("CategoricalImputer",)) else \
        CATS_TEST.assign(c=CATS_TEST.c.where(np.arange(60) % 5 != 0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # feature-engine warns on unseen
        want = t.transform(test)
    _same(_run(t, test), want)


def test_unseen_raise_is_a_row_error():
    import omle_runtime as omr

    from omle.proto.convert import ir_to_bytes
    t = E.OrdinalEncoder(encoding_method="arbitrary", unseen="raise").fit(CATS)
    model = omr.load_bytes(ir_to_bytes(from_sklearn(t, X=CATS.iloc[:10])))
    with pytest.raises(ValueError):
        t.transform(CATS_TEST)
    _, errors = model.predict_rows(CATS_TEST)
    unseen = [i for i, (c, d) in enumerate(zip(CATS_TEST.c, CATS_TEST.d, strict=True)) if c == "v" or d == "r"]
    assert [e.row for e in errors] == unseen


def test_a_pipeline_with_strings_passing_through():
    import omle_runtime as omr
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    from omle.proto.convert import ir_to_bytes
    df = pd.concat([NUM_NA, CATS], axis=1)
    test = pd.concat([TEST_NA, CATS_TEST.replace({"v": "x", "r": "p"})], axis=1)
    p = make_pipeline(I.MeanMedianImputer(variables=["a", "n"]), O.Winsorizer(variables=["b"]),
                      E.RareLabelEncoder(variables=["c"], tol=0.1, n_categories=2),
                      E.OneHotEncoder(variables=["c", "d"]), T.YeoJohnsonTransformer(variables=["n"]),
                      LogisticRegression(max_iter=500)).fit(df, Y)
    rt = omr.load_bytes(ir_to_bytes(from_sklearn(p, X=df.iloc[:10])))
    np.testing.assert_allclose(np.asarray(rt.predict_proba(test)), p.predict_proba(test),
                               rtol=1e-9, atol=1e-12)


def test_a_transformer_that_drops_rows_is_refused():
    t = O.OutlierTrimmer(capping_method="gaussian").fit(NUM)
    with pytest.raises(NotImplementedError, match="drops rows"):
        from_sklearn(t, X=NUM.iloc[:10])
