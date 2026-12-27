"""Tests for category_encoders → OMLE converter."""

import numpy as np
import pandas as pd
import pytest

ce = pytest.importorskip("category_encoders", reason="category_encoders not installed")
sklearn = pytest.importorskip("sklearn", reason="scikit-learn not installed")

from conftest import schema_features
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

import omle
from omle.ir.enums import OutputRole, TargetKind
from omle_convert.sklearn import from_sklearn


def _assert_cat_io(m, *, target_name="y"):
    """Assert IO invariants for pipelines using cat_df (color/size STRING inputs, regression)."""
    input_names = {i.name for i in m.inputs}
    assert "color" in input_names
    assert "size" in input_names
    for inp in m.inputs:
        assert inp.type.dtype == omle.DataType.STRING
        assert inp.type.shape == [-1]
    assert len(m.outputs) == 1
    assert m.outputs[0].name == "y_pred"
    assert m.outputs[0].role == OutputRole.PREDICTION
    assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
    assert m.outputs[0].type.shape == [-1]
    assert m.targets[0].kind == TargetKind.REGRESSION
    assert m.targets[0].name == target_name
    feat_names = {f.name for f in schema_features(m)}
    assert "color" in feat_names
    assert "size" in feat_names
    for feat in schema_features(m):
        assert feat.type.dtype == omle.DataType.STRING
        assert feat.type.shape == [-1]


# ── Compat patch ──────────────────────────────────────────────────────────────
# category_encoders 2.6.x doesn't implement __sklearn_tags__ (sklearn 1.6+ API).
# Patch BaseEstimator._get_tags so calls from inside sklearn don't crash.
try:
    import sklearn.base as _sb
    _orig_get_tags = _sb.BaseEstimator._get_tags

    def _safe_get_tags(self):
        try:
            return _orig_get_tags(self)
        except AttributeError:
            return {}

    _sb.BaseEstimator._get_tags = _safe_get_tags
except Exception:
    pass


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def cat_df():
    """Small DataFrame with categorical string columns and a continuous target."""
    rng = np.random.default_rng(42)
    n = 120
    colors = ["red", "green", "blue", "yellow"]
    sizes = ["small", "medium", "large"]
    df = pd.DataFrame({
        "color": rng.choice(colors, n),
        "size":  rng.choice(sizes, n),
    })
    y = (
        (df["color"] == "red").astype(float) * 2.0
        + (df["size"] == "large").astype(float) * 1.5
        + rng.standard_normal(n) * 0.3
    )
    return df, y.values


# ── Converter tests ───────────────────────────────────────────────────────────

class TestTargetEncoderConverter:
    def test_converts_without_error(self, cat_df):
        from category_encoders import TargetEncoder
        X, y = cat_df
        enc = TargetEncoder(cols=["color", "size"]).fit(X, y)
        pipe = Pipeline([("enc", enc), ("reg", Ridge().fit(enc.transform(X), y))])
        m = from_sklearn(pipe, X=X)
        assert m is not None
        _assert_cat_io(m)

    def test_node_emitted(self, cat_df):
        from category_encoders import TargetEncoder
        X, y = cat_df
        enc = TargetEncoder(cols=["color", "size"]).fit(X, y)
        pipe = Pipeline([("enc", enc), ("reg", Ridge().fit(enc.transform(X), y))])
        model = from_sklearn(pipe, X=X)
        node_ops = [n.op for n in model.nodes]
        assert "TargetEncoder" in node_ops
        _assert_cat_io(model)


class TestCountEncoderConverter:
    def test_converts_without_error(self, cat_df):
        from category_encoders import CountEncoder
        X, y = cat_df
        enc = CountEncoder(cols=["color", "size"]).fit(X, y)
        pipe = Pipeline([("enc", enc), ("reg", Ridge().fit(enc.transform(X), y))])
        m = from_sklearn(pipe, X=X)
        assert m is not None
        _assert_cat_io(m)

    def test_node_emitted(self, cat_df):
        from category_encoders import CountEncoder
        X, y = cat_df
        enc = CountEncoder(cols=["color", "size"]).fit(X, y)
        pipe = Pipeline([("enc", enc), ("reg", Ridge().fit(enc.transform(X), y))])
        model = from_sklearn(pipe, X=X)
        node_ops = [n.op for n in model.nodes]
        assert "OrdinalEncoder" in node_ops
        _assert_cat_io(model)


class TestWOEEncoderConverter:
    def test_converts_without_error(self, cat_df):
        from category_encoders import WOEEncoder
        X, y = cat_df
        y_bin = (y > y.mean()).astype(int)
        enc = WOEEncoder(cols=["color", "size"]).fit(X, y_bin)
        pipe = Pipeline([("enc", enc), ("reg", Ridge().fit(enc.transform(X), y_bin))])
        m = from_sklearn(pipe, X=X)
        assert m is not None
        _assert_cat_io(m)


class TestMEstimateEncoderConverter:
    def test_converts_without_error(self, cat_df):
        from category_encoders import MEstimateEncoder
        X, y = cat_df
        enc = MEstimateEncoder(cols=["color", "size"]).fit(X, y)
        pipe = Pipeline([("enc", enc), ("reg", Ridge().fit(enc.transform(X), y))])
        m = from_sklearn(pipe, X=X)
        assert m is not None
        _assert_cat_io(m)


class TestJamesSteinEncoderConverter:
    def test_converts_without_error(self, cat_df):
        from category_encoders import JamesSteinEncoder
        X, y = cat_df
        enc = JamesSteinEncoder(cols=["color", "size"]).fit(X, y)
        pipe = Pipeline([("enc", enc), ("reg", Ridge().fit(enc.transform(X), y))])
        m = from_sklearn(pipe, X=X)
        assert m is not None
        _assert_cat_io(m)


class TestQuantileEncoderConverter:
    def test_converts_without_error(self, cat_df):
        from category_encoders import QuantileEncoder
        X, y = cat_df
        enc = QuantileEncoder(cols=["color", "size"]).fit(X, y)
        pipe = Pipeline([("enc", enc), ("reg", Ridge().fit(enc.transform(X), y))])
        m = from_sklearn(pipe, X=X)
        assert m is not None
        _assert_cat_io(m)


class TestCatBoostEncoderConverter:
    def test_converts_without_error(self, cat_df):
        from category_encoders import CatBoostEncoder
        X, y = cat_df
        enc = CatBoostEncoder(cols=["color", "size"]).fit(X, y)
        pipe = Pipeline([("enc", enc), ("reg", Ridge().fit(enc.transform(X), y))])
        m = from_sklearn(pipe, X=X)
        assert m is not None
        _assert_cat_io(m)


class TestLeaveOneOutEncoderConverter:
    def test_converts_without_error(self, cat_df):
        from category_encoders import LeaveOneOutEncoder
        X, y = cat_df
        enc = LeaveOneOutEncoder(cols=["color", "size"]).fit(X, y)
        pipe = Pipeline([("enc", enc), ("reg", Ridge().fit(enc.transform(X), y))])
        m = from_sklearn(pipe, X=X)
        assert m is not None
        _assert_cat_io(m)


# ── Runtime tests ─────────────────────────────────────────────────────────────

omr = pytest.importorskip("omle_runtime", reason="omle_runtime not installed")


def _load_runtime(ir_model):
    from omle.proto.convert import ir_to_proto
    data = ir_to_proto(ir_model).SerializeToString()
    return omr.load_bytes(data)


def _pipe_predict(enc_cls, enc_kwargs, cat_df, y_override=None):
    """Fit Pipeline(encoder → Ridge) and return (native_predict, runtime_predict, X)."""
    X, y = cat_df
    if y_override is not None:
        y = y_override
    enc = enc_cls(cols=["color", "size"], **enc_kwargs).fit(X, y)
    X_enc = enc.transform(X)
    reg = Ridge().fit(X_enc, y)
    pipe = Pipeline([("enc", enc), ("reg", reg)])
    native = pipe.predict(X)
    model = from_sklearn(pipe, X=X)
    rt = _load_runtime(model)
    rt_pred = rt.predict(X)
    return native, rt_pred


class TestTargetEncoderRuntime:
    def test_predict_matches_native(self, cat_df):
        from category_encoders import TargetEncoder
        native, rt_pred = _pipe_predict(TargetEncoder, {}, cat_df)
        np.testing.assert_allclose(rt_pred, native, rtol=1e-4, atol=1e-4)


class TestCountEncoderRuntime:
    def test_predict_matches_native(self, cat_df):
        from category_encoders import CountEncoder
        native, rt_pred = _pipe_predict(CountEncoder, {}, cat_df)
        np.testing.assert_allclose(rt_pred, native, rtol=1e-4, atol=1e-4)


class TestWOEEncoderRuntime:
    def test_predict_matches_native(self, cat_df):
        from category_encoders import WOEEncoder
        X, y = cat_df
        y_bin = (y > y.mean()).astype(int)
        native, rt_pred = _pipe_predict(WOEEncoder, {}, cat_df, y_override=y_bin)
        np.testing.assert_allclose(rt_pred, native, rtol=1e-4, atol=1e-4)


class TestMEstimateEncoderRuntime:
    def test_predict_matches_native(self, cat_df):
        from category_encoders import MEstimateEncoder
        native, rt_pred = _pipe_predict(MEstimateEncoder, {}, cat_df)
        np.testing.assert_allclose(rt_pred, native, rtol=1e-4, atol=1e-4)


class TestJamesSteinEncoderRuntime:
    def test_predict_matches_native(self, cat_df):
        from category_encoders import JamesSteinEncoder
        native, rt_pred = _pipe_predict(JamesSteinEncoder, {}, cat_df)
        np.testing.assert_allclose(rt_pred, native, rtol=1e-4, atol=1e-4)


class TestQuantileEncoderRuntime:
    def test_predict_matches_native(self, cat_df):
        from category_encoders import QuantileEncoder
        native, rt_pred = _pipe_predict(QuantileEncoder, {}, cat_df)
        np.testing.assert_allclose(rt_pred, native, rtol=1e-4, atol=1e-4)


class TestCatBoostEncoderRuntime:
    def test_predict_matches_native(self, cat_df):
        from category_encoders import CatBoostEncoder
        native, rt_pred = _pipe_predict(CatBoostEncoder, {}, cat_df)
        np.testing.assert_allclose(rt_pred, native, rtol=1e-3, atol=1e-3)


class TestLeaveOneOutEncoderRuntime:
    def test_predict_matches_native(self, cat_df):
        from category_encoders import LeaveOneOutEncoder
        native, rt_pred = _pipe_predict(LeaveOneOutEncoder, {}, cat_df)
        np.testing.assert_allclose(rt_pred, native, rtol=1e-4, atol=1e-4)


# ── Encoders that leave other columns alone ───────────────────────────────────
#
# category_encoders transforms only ``cols``, in place, and passes every other
# column through in its original position. The converter used to feed the
# encoder every column, so a frame with numeric columns beside the categorical
# ones came out with the lookup tables applied to the wrong columns (wrong
# predictions) or, with the categorical columns first, read past the end of a
# table in the runtime (segfault). Every frame above is categorical-only, which
# is why none of those tests caught it.

_ALL_ENCODERS = [
    "TargetEncoder", "MEstimateEncoder", "WOEEncoder", "JamesSteinEncoder",
    "QuantileEncoder", "SummaryEncoder", "CountEncoder", "CatBoostEncoder",
    "LeaveOneOutEncoder",
]


def _mixed_frame():
    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({
        "a": rng.normal(size=n),
        "low": rng.choice(["p", "q"], n),
        "b": rng.normal(size=n),
        "high": rng.choice([f"c{i}" for i in range(12)], n),
        "const": ["k"] * n,
    })
    y = (df.a + (df.low == "p") * 2 + df.high.isin(["c1", "c2"])
         + rng.normal(scale=0.1, size=n))
    return df, y.to_numpy()


_LAYOUTS = {
    # name: (columns of the frame, columns to encode, extra encoder kwargs)
    "numeric_first": (["a", "low", "high"], ["low", "high"], {}),
    "categorical_first": (["low", "high", "a"], ["low", "high"], {}),
    "interleaved": (["a", "low", "b", "high"], ["low", "high"], {}),
    "cols_reordered": (["low", "high"], ["high", "low"], {}),
    "drop_invariant": (["a", "low", "const", "high"], ["low", "const", "high"],
                       {"drop_invariant": True}),
}


@pytest.mark.parametrize("layout", list(_LAYOUTS))
@pytest.mark.parametrize("enc_name", _ALL_ENCODERS)
def test_encoder_beside_other_columns_matches(enc_name, layout):
    import category_encoders as ce
    from sklearn.ensemble import GradientBoostingRegressor

    frame_cols, cols, kwargs = _LAYOUTS[layout]
    df, y = _mixed_frame()
    X = df[frame_cols]
    if enc_name == "WOEEncoder":  # binary targets only
        y = (y > np.median(y)).astype(int)
    pipe = Pipeline([
        ("enc", getattr(ce, enc_name)(cols=cols, **kwargs)),
        ("reg", GradientBoostingRegressor(n_estimators=20, random_state=0)),
    ]).fit(X, y)
    m = from_sklearn(pipe, X=X)
    # Every node named uniquely: a TargetEncoder beside other columns ended
    # with two nodes called enc_target_encoder, which failed validation.
    assert omle.validate(m).is_valid, str(omle.validate(m))
    rt = _load_runtime(m)
    np.testing.assert_allclose(rt.predict(X), pipe.predict(X), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("enc_name", _ALL_ENCODERS)
def test_encoder_on_flat_tensor_matches(enc_name):
    """A uniform-dtype frame reaches the encoder as one flat "X" tensor."""
    import category_encoders as ce
    from sklearn.ensemble import GradientBoostingRegressor

    rng = np.random.default_rng(2)
    n = 200
    X = pd.DataFrame({"n1": rng.integers(0, 50, n), "code": rng.integers(0, 5, n),
                      "n2": rng.integers(0, 50, n)})
    y = X.n1 * 0.1 + (X.code == 2) * 3 + rng.normal(scale=0.1, size=n)
    if enc_name == "WOEEncoder":
        y = (y > y.median()).astype(int)
    pipe = Pipeline([
        ("enc", getattr(ce, enc_name)(cols=["code"])),
        ("reg", GradientBoostingRegressor(n_estimators=20, random_state=0)),
    ]).fit(X, y)
    m = from_sklearn(pipe, X=X)
    # Every node named uniquely: a TargetEncoder beside other columns ended
    # with two nodes called enc_target_encoder, which failed validation.
    assert omle.validate(m).is_valid, str(omle.validate(m))
    rt = _load_runtime(m)
    np.testing.assert_allclose(rt.predict(X), pipe.predict(X), rtol=1e-6, atol=1e-6)
