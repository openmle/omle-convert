"""statsmodels results → OMLE, run in omle-runtime against results.predict."""
import warnings

import numpy as np
import pandas as pd
import pytest

import omle
from omle_convert import from_statsmodels, to_omle
from omle_convert.statsmodels._expr import UnsupportedFormulaError

sm = pytest.importorskip("statsmodels.api")
smf = pytest.importorskip("statsmodels.formula.api")
from conftest import runtime_has_0_2_fixes  # noqa: E402
from statsmodels.genmod.families import links as L  # noqa: E402

# One formula with every kind of term: numeric, numpy function, I(), a
# categorical with and without C(), a numeric and a boolean categorical,
# a numeric-by-categorical and a categorical-by-categorical interaction.
FORMULA = "x*C(g) + np.log(z) + I(x**2) + C(k) + flag + C(g):h + np.exp(w/2)"
SIMPLE = "x + np.log(z) + C(g)"
# The stateful transforms, alone and in interactions.
STATEFUL = "x*C(g) + np.log(z) + bs(w, df=4) + center(z):h"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    n = 300
    df = pd.DataFrame({
        "x": rng.normal(size=n), "z": rng.uniform(0.5, 3, n), "w": rng.uniform(-1, 1, n),
        "g": rng.choice(["a", "b", "c"], n), "h": rng.choice(["u", "v"], n),
        "k": rng.choice([1, 2, 5], n), "flag": rng.choice([True, False], n),
        "e": rng.uniform(0.5, 2, n), "o": rng.uniform(-0.2, 0.2, n),
        "grp": rng.choice(list("pqrst"), n), "cls": rng.choice([3, 7, 9], n),
        "w6": rng.uniform(0, 6, n),
        "ord": pd.Categorical(rng.choice(["lo", "mid", "hi"], n), categories=["lo", "mid", "hi"],
                              ordered=True),
        "t": rng.exponential(1.0, n), "ev": (rng.uniform(size=n) < 0.8).astype(float)})
    eta = 0.3 + 0.4 * df.x - 0.2 * np.log(df.z) + (df.g == "b") * 0.3 + 0.1 * df.k
    df["y"] = eta + rng.normal(0, 0.3, n)
    df["cnt"] = rng.poisson(np.exp(eta) * df.e).astype(float)
    df["bin"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float)
    df["pos"] = np.exp(eta) * rng.gamma(5, 1 / 5, n)
    df["prop"] = np.clip(1 / (1 + np.exp(-eta)) + rng.normal(0, 0.05, n), 0.01, 0.99)
    df["zc"] = (df.cnt * (rng.uniform(size=n) > 0.3)).astype(float)       # extra zeros
    return df


@pytest.fixture(params=["patsy", "formulaic"])
def engine(request):
    """statsmodels' formula engine; formulaic needs statsmodels 0.15."""
    import statsmodels.formula as F
    if not hasattr(F, "options"):
        if request.param == "formulaic":
            pytest.skip("this statsmodels has no formulaic engine")
        yield request.param
        return
    pytest.importorskip(request.param)
    before = F.options.formula_engine
    F.options.formula_engine = request.param
    yield request.param
    F.options.formula_engine = before


def _runtime():
    return pytest.importorskip("omle_runtime")


def _predict(ir, df):
    """The converted model's prediction, its inputs taken from df by name."""
    m = _runtime().load_bytes(omle.to_proto_bytes(ir))   # also checks verification cases
    frame = pd.DataFrame({
        spec.name: (df[spec.name].astype(str) if spec.type.dtype == omle.DataType.STRING
                    else df[spec.name].astype(np.float64)) for spec in ir.inputs})
    return np.asarray(m.predict(frame)).ravel()


def _assert_matches(ir, df, expected):
    np.testing.assert_allclose(_predict(ir, df), np.asarray(expected), rtol=1e-12, atol=1e-15)


def _needs_runtime_fixes(needed: bool = True):
    """Skip on a released runtime without OMLE 0.2's PROBIT and Derive width
    fixes, with which these models predict wrongly."""
    if needed and not runtime_has_0_2_fixes():
        pytest.skip("the installed omle-runtime predates OMLE 0.2's fixes")


_GLMS = [
    ("gaussian", lambda: sm.families.Gaussian(), "y", FORMULA),
    ("poisson", lambda: sm.families.Poisson(), "cnt", FORMULA),
    ("gamma-inverse", lambda: sm.families.Gamma(), "pos", SIMPLE),
    ("gamma-log", lambda: sm.families.Gamma(L.Log()), "pos", FORMULA),
    ("binomial-logit", lambda: sm.families.Binomial(), "bin", FORMULA),
    ("binomial-probit", lambda: sm.families.Binomial(L.Probit()), "bin", FORMULA),
    ("binomial-cloglog", lambda: sm.families.Binomial(L.CLogLog()), "bin", FORMULA),
    ("binomial-loglog", lambda: sm.families.Binomial(L.LogLog(), check_link=False), "prop", SIMPLE),
    ("binomial-cauchy", lambda: sm.families.Binomial(L.Cauchy()), "prop", SIMPLE),
    ("binomial-logc", lambda: sm.families.Binomial(L.LogC(), check_link=False), "prop", SIMPLE),
    ("poisson-sqrt", lambda: sm.families.Poisson(L.Sqrt()), "pos", SIMPLE),
    ("inverse-gaussian-log", lambda: sm.families.InverseGaussian(L.Log()), "pos", SIMPLE),
    ("tweedie-power", lambda: sm.families.Tweedie(var_power=1.5, link=L.Power(0.3),
                                                  check_link=False), "pos", SIMPLE),
    ("nb-link", lambda: sm.families.NegativeBinomial(alpha=1.0, link=L.NegativeBinomial(1.0),
                                                     check_link=False), "cnt", SIMPLE),
]


@pytest.mark.parametrize("family,endog,formula", [g[1:] for g in _GLMS],
                         ids=[g[0] for g in _GLMS])
def test_glm(data, engine, family, endog, formula):
    fam = family()
    _needs_runtime_fixes(isinstance(fam.link, L.Probit))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = smf.glm(f"{endog} ~ {formula}", data, family=fam).fit()
    test = data.sample(120, random_state=3)
    _assert_matches(from_statsmodels(r, X=test), test, r.predict(test))


@pytest.mark.parametrize("name", ["ols", "wls", "gls", "logit", "probit", "poisson"])
def test_models(data, engine, name):
    _needs_runtime_fixes(name == "probit")
    endog = {"logit": "bin", "probit": "bin", "poisson": "cnt"}.get(name, "y")
    if name == "wls":
        r = smf.wls(f"{endog} ~ {FORMULA}", data, weights=data.z).fit()
    elif name in ("ols", "gls"):
        r = getattr(smf, name)(f"{endog} ~ {FORMULA}", data).fit()
    else:
        r = getattr(smf, name)(f"{endog} ~ {FORMULA}", data).fit(disp=0)
    test = data.sample(120, random_state=3)
    _assert_matches(from_statsmodels(r, X=test), test, r.predict(test))


@pytest.mark.parametrize("formula", [
    "y ~ C(g, Sum) + x", "y ~ C(g, Helmert) + C(h, Sum):x", "y ~ C(g, Diff)",
    "y ~ C(k, Poly) + x", "y ~ (x + w + C(g))**2", "y ~ x + C(g) - 1", "y ~ gc + x"])
def test_contrasts_and_terms(data, engine, formula):
    """Other contrasts, from the engine's fitted state, and a pandas
    categorical, whose category order is the levels' order. A column of
    thirds (Diff) computed from a string input alone needs the runtime to
    keep it in double."""
    _needs_runtime_fixes()
    df = data.assign(gc=pd.Categorical(data.g, categories=["c", "a", "b"]))
    r = smf.ols(formula, df).fit()
    test = df.sample(100, random_state=2)
    _assert_matches(from_statsmodels(r, X=test), test, r.predict(test))


def test_regularized_fit(data, engine):
    r = smf.ols(f"y ~ {SIMPLE}", data).fit_regularized(alpha=0.01, L1_wt=0.5)
    _assert_matches(from_statsmodels(r), data, r.predict(data))


def test_logit_offset(data, engine):
    r = smf.logit(f"bin ~ {SIMPLE}", data, offset=data.o).fit(disp=0)
    test = data.sample(50, random_state=6)
    _assert_matches(from_statsmodels(r), test.rename(columns={"o": "offset"}),
                    r.predict(test, offset=test.o))


def test_offset_and_exposure(data, engine):
    r = smf.glm(f"cnt ~ {FORMULA}", data, family=sm.families.Poisson(),
                exposure=data.e, offset=data.o).fit()
    ir = from_statsmodels(r)
    assert [i.name for i in ir.inputs][-2:] == ["offset", "exposure"]
    test = data.sample(120, random_state=3)
    _assert_matches(ir, test.rename(columns={"o": "offset", "e": "exposure"}),
                    r.predict(test, exposure=test.e, offset=test.o))
    # Without the inputs: statsmodels' own default for new data.
    ir = from_statsmodels(r, offset_inputs=False)
    assert "offset" not in {i.name for i in ir.inputs}
    _assert_matches(ir, test, r.predict(test))


def test_discrete_exposure(data, engine):
    r = smf.poisson(f"cnt ~ {SIMPLE}", data, exposure=data.e).fit(disp=0)
    test = data.sample(50, random_state=4)
    _assert_matches(from_statsmodels(r), test.rename(columns={"e": "exposure"}),
                    r.predict(test, exposure=test.e))


def test_no_intercept(data, engine):
    r = smf.ols("y ~ 0 + C(g) + x", data).fit()
    _assert_matches(from_statsmodels(r), data, r.predict(data))


def test_inputs_are_the_formula_columns(data, engine):
    r = smf.ols(f"y ~ {FORMULA}", data).fit()
    ir = from_statsmodels(r)
    dtypes = {i.name: i.type.dtype for i in ir.inputs}
    assert dtypes == {"x": omle.DataType.FLOAT64, "g": omle.DataType.STRING,
                      "z": omle.DataType.FLOAT64, "k": omle.DataType.FLOAT64,
                      "flag": omle.DataType.FLOAT64, "h": omle.DataType.STRING,
                      "w": omle.DataType.FLOAT64}
    # params are the Linear coefficients unchanged, the intercept apart.
    lin = next(n for n in ir.nodes if n.op == "Linear").linear
    np.testing.assert_array_equal(lin.coefficients.tensor.float64_data, r.params.values[1:])
    assert lin.intercept.tensor.float64_data == [r.params["Intercept"]]


def test_unknown_level_and_missing_value_are_null(data):
    r = smf.ols("y ~ x + C(g)", data).fit()
    test = pd.DataFrame({"x": [1.0, np.nan, 1.0], "g": ["zzz", "a", "b"]})
    got = _predict(from_statsmodels(r), test)
    assert np.isnan(got[0]) and np.isnan(got[1])
    assert got[2] == pytest.approx(r.predict(test.iloc[2:]).iloc[0], rel=1e-14)


def test_arrays(data):
    test = data.sample(60, random_state=5)
    cols = ["x", "z", "w"]
    # A DataFrame: one input per column, the constant as the intercept.
    r = sm.OLS(data.y, sm.add_constant(data[cols])).fit()
    ir = from_statsmodels(r, X=test[cols])
    assert [i.name for i in ir.inputs] == cols
    _assert_matches(ir, test, r.predict(sm.add_constant(test[cols], has_constant="add")))
    # A numpy array: one matrix input.
    r = sm.GLM(data.cnt.values, sm.add_constant(data[["x", "z"]].values),
               family=sm.families.Poisson()).fit()
    ir = from_statsmodels(r, X=test[["x", "z"]].values)
    assert [(i.name, list(i.type.shape)) for i in ir.inputs] == [("X", [-1, 2])]
    m = _runtime().load_bytes(omle.to_proto_bytes(ir))
    np.testing.assert_allclose(
        np.asarray(m.predict(test[["x", "z"]].values)).ravel(),
        r.predict(sm.add_constant(test[["x", "z"]].values, has_constant="add")), rtol=1e-12)
    # No constant, named by feature_names.
    r = sm.Logit(data.bin.values, data[["x", "z"]].values).fit(disp=0)
    _assert_matches(from_statsmodels(r, feature_names=["x", "z"]), test,
                    r.predict(test[["x", "z"]].values))


def test_to_omle_detects_results(data):
    r = smf.ols("y ~ x", data).fit()
    ir = to_omle(r)
    assert ir.metadata.source_frameworks[0].name == "statsmodels"


_TIER2 = {
    "rlm": lambda d: smf.rlm(f"y ~ {STATEFUL}", d).fit(),
    "quantreg": lambda d: smf.quantreg(f"y ~ {STATEFUL}", d).fit(q=0.3),
    "nb2": lambda d: smf.negativebinomial(f"cnt ~ {STATEFUL}", d).fit(disp=0, maxiter=200),
    "nb1": lambda d: smf.negativebinomial(f"cnt ~ {STATEFUL}", d, loglike_method="nb1")
    .fit(disp=0, maxiter=200),
    "geometric": lambda d: smf.negativebinomial(f"cnt ~ {STATEFUL}", d,
                                                loglike_method="geometric").fit(disp=0),
    "nb-p": lambda d: sm.NegativeBinomialP.from_formula(f"cnt ~ {STATEFUL}", d, p=1.5)
    .fit(disp=0, maxiter=300),
    "generalized-poisson": lambda d: sm.GeneralizedPoisson.from_formula(f"cnt ~ {STATEFUL}", d)
    .fit(disp=0, maxiter=300),
    "gee": lambda d: smf.gee(f"bin ~ {STATEFUL}", "grp", d,
                             family=sm.families.Binomial(L.CLogLog())).fit(),
    "mixedlm": lambda d: smf.mixedlm("y ~ x*C(g) + np.log(z) + bs(w, df=4)", d,
                                     groups="grp", re_formula="~x").fit(),
}


@pytest.mark.parametrize("name", list(_TIER2))
def test_more_models(data, engine, name):
    """The robust and quantile fits, the count models (whose dispersion
    parameter is not a coefficient), GEE and MixedLM's fixed effects."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _TIER2[name](data)
    test = data.sample(120, random_state=3)
    _assert_matches(from_statsmodels(r, X=test), test, r.predict(test))


def test_count_model_exposure(data, engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = smf.negativebinomial(f"cnt ~ {SIMPLE}", data, exposure=data.e).fit(disp=0)
    test = data.sample(50, random_state=4)
    _assert_matches(from_statsmodels(r), test.rename(columns={"e": "exposure"}),
                    r.predict(test, exposure=test.e))


def test_mnlogit(data, engine):
    """A softmax over the classes, the first the baseline; the classes are
    endog's sorted distinct values."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = smf.mnlogit(f"cls ~ {STATEFUL}", data).fit(disp=0, maxiter=200)
    test = data.sample(120, random_state=3)
    ir = from_statsmodels(r, X=test)
    assert [(o.name, o.role) for o in ir.outputs] == [
        ("prediction", omle.OutputRole.PREDICTION), ("probability", omle.OutputRole.PROBABILITY)]
    assert [c.int_value for c in ir.targets[0].class_labels] == [3, 7, 9]
    m = _runtime().load_bytes(omle.to_proto_bytes(ir))
    frame = pd.DataFrame({s.name: test[s.name].astype(str) if s.type.dtype == omle.DataType.STRING
                          else test[s.name].astype(np.float64) for s in ir.inputs})
    np.testing.assert_allclose(np.asarray(m.predict_proba(frame)), r.predict(test),
                               rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("formula", [
    "y ~ center(x) + standardize(z) + scale(w)",
    "y ~ center(np.log(z)) + standardize(x, ddof=1) + standardize(z, rescale=False)",
    "y ~ bs(x, df=5) + C(g)",
    "y ~ bs(x, degree=2, knots=[0.0], include_intercept=True) - 1",
    "y ~ bs(x, df=4):C(g) + center(x):h",
    "y ~ np.log(z) * bs(w, df=4)",
    "y ~ bs(np.log(z), df=6, degree=1)",
])
def test_stateful_transforms(data, engine, formula):
    """center, scale, standardize and bs, from the engine's fitted state.
    formulaic's scale has ddof=1 and no rescale argument, patsy's ddof=0."""
    if engine == "formulaic":
        formula = (formula.replace("standardize(x, ddof=1)", "scale(x, ddof=0)")
                   .replace("standardize(z, rescale=False)", "scale(z, scale=False)"))
    r = smf.ols(formula, data).fit()
    test = data.sample(150, random_state=2)
    _assert_matches(from_statsmodels(r, X=test), test, r.predict(test))


def test_spline_outside_its_range(data, engine):
    """patsy's bs raises outside its knots, and formulaic's by default:
    null. formulaic's other extrapolation modes are reproduced."""
    out = pd.DataFrame({"x": [data.x.min() - 1, data.x.max() + 1, 0.0]})
    r = smf.ols("y ~ bs(x, df=5)", data).fit()
    got = _predict(from_statsmodels(r), out)
    assert np.isnan(got[:2]).all() and got[2] == pytest.approx(r.predict(out.iloc[2:]).iloc[0],
                                                               rel=1e-13)
    if engine == "formulaic":
        for mode in ("clip", "extend", "zero", "na"):
            r = smf.ols(f"y ~ bs(x, df=5, extrapolation='{mode}')", data).fit()
            np.testing.assert_allclose(_predict(from_statsmodels(r), out), r.predict(out),
                                       rtol=1e-12)


def test_transform_inside_an_expression(data, engine):
    """A stateful transform within a larger expression: both engines keep
    its state (formulaic keyed by the call's own code)."""
    r = smf.ols("y ~ I(center(x) * 2) + np.exp(scale(z) / 4)", data).fit()
    _assert_matches(from_statsmodels(r), data, r.predict(data))


@pytest.mark.parametrize("formula,message", [
    ("y ~ te(cr(x, df=3), cr(w, df=3))", "not supported"),
    ("y ~ np.round(x)", "np.round"),
    ("y ~ C(x > 0)", "column name"),
    ("y ~ I(x * c)", "calling scope"),
])
def test_unsupported_formulas(data, formula, message):
    c = 2.0  # noqa: F841 — read by the formula from this scope
    with pytest.raises(UnsupportedFormulaError, match=message):
        from_statsmodels(smf.ols(formula, data).fit())


def test_unsupported_models(data):
    with pytest.raises(TypeError, match="fitted results"):
        from_statsmodels(smf.ols("y ~ x", data))
    from statsmodels.tsa.arima.model import ARIMA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = ARIMA(data.y.values, order=(1, 0, 0)).fit()
    with pytest.raises(NotImplementedError, match="ARIMA is not supported"):
        from_statsmodels(r)


# ── Tier 3 ──────────────────────────────────────────────────────────────────


def _fit(make):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make()


def _run(ir, df):
    """Every output of the converted model, by name."""
    rt = _runtime()
    from omle_runtime import _ext
    m = rt.load_bytes(omle.to_proto_bytes(ir))
    frame = pd.DataFrame({s.name: df[s.name].astype(str) if s.type.dtype == omle.DataType.STRING
                          else df[s.name].astype(np.float64) for s in ir.inputs})
    names = [o.name for o in ir.outputs]
    col_names, col_data = rt._prepare_col_data(frame)
    out = _ext.model_predict_columns(m._ptr, col_names, col_data, names)
    return {n: np.asarray(out[n]) for n in names}


@pytest.mark.parametrize("distr", ["logit", "probit"])
def test_ordered_model(data, engine, distr):
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    _needs_runtime_fixes(distr == "probit")
    r = _fit(lambda: OrderedModel.from_formula(
        "ord ~ 0 + x + np.log(z) + bs(w, df=3) + C(g):x", data, distr=distr)
        .fit(disp=0, method="bfgs", maxiter=500))
    test = data.sample(120, random_state=2)
    ir = from_statsmodels(r, X=test)
    assert [c.string_value for c in ir.targets[0].class_labels] == ["lo", "mid", "hi"]
    out = _run(ir, test)
    np.testing.assert_allclose(out["probability"], r.predict(test), rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(out["prediction"].ravel(), np.argmax(r.predict(test), axis=1))


@pytest.mark.parametrize("name", ["ZeroInflatedPoisson", "ZeroInflatedNegativeBinomialP",
                                  "ZeroInflatedGeneralizedPoisson"])
def test_zero_inflated(data, engine, name):
    """The inflation part's columns (here z and a constant) are inputs too."""
    from statsmodels.discrete import count_model
    cls = getattr(count_model, name)
    r = _fit(lambda: cls.from_formula(f"zc ~ {STATEFUL}", data,
                                      exog_infl=data[["z"]].assign(const=1.0))
             .fit(disp=0, maxiter=500))
    test = data.sample(120, random_state=2)
    _assert_matches(from_statsmodels(r, X=test), test,
                    r.predict(test, exog_infl=test[["z"]].assign(const=1.0)))


def test_zero_inflated_probit_with_exposure(data, engine):
    from statsmodels.discrete.count_model import ZeroInflatedPoisson
    _needs_runtime_fixes()
    r = _fit(lambda: ZeroInflatedPoisson.from_formula(f"zc ~ {SIMPLE}", data, inflation="probit",
                                                      exposure=data.e).fit(disp=0, maxiter=500))
    test = data.sample(60, random_state=2)
    _assert_matches(from_statsmodels(r), test.rename(columns={"e": "exposure"}),
                    r.predict(test, exposure=test.e))


@pytest.mark.parametrize("dist,zerodist", [("poisson", "poisson"), ("negbin", "negbin"),
                                           ("negbin", "poisson"), ("poisson", "negbin")])
def test_hurdle(data, engine, dist, zerodist):
    from statsmodels.discrete.truncated_model import HurdleCountModel
    r = _fit(lambda: HurdleCountModel.from_formula(f"zc ~ {SIMPLE}", data, dist=dist,
                                                   zerodist=zerodist).fit(disp=0, maxiter=500))
    test = data.sample(120, random_state=2)
    _assert_matches(from_statsmodels(r, X=test), test, r.predict(test))


def test_phreg(data, engine):
    """The log hazard ratio (results.predict's default) and its exp."""
    r = _fit(lambda: smf.phreg(f"t ~ {STATEFUL}", data, status=data.ev).fit())
    test = data.sample(120, random_state=2)
    out = _run(from_statsmodels(r, X=test), test)
    lhr = r.predict(exog=test).predicted_values
    np.testing.assert_allclose(out["prediction"].ravel(), lhr, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(out["hazard_ratio"].ravel(), np.exp(lhr), rtol=1e-12)


def test_mixedlm_random_effects(data, engine):
    """Each group's random effects added: the fitted values on the training
    data; a group the model never saw gets the fixed effects alone."""
    r = _fit(lambda: smf.mixedlm("y ~ x + C(g)", data, groups="grp", re_formula="~x").fit())
    ir = from_statsmodels(r, random_effects=True)
    assert {"grp", "x", "g"} <= {i.name for i in ir.inputs}
    _assert_matches(ir, data, r.fittedvalues)
    unseen = data.head(5).assign(grp="zzz")
    _assert_matches(ir, unseen, r.predict(unseen))
    vc = _fit(lambda: smf.mixedlm("y ~ x", data, groups="grp", vc_formula={"g": "0 + C(g)"}).fit())
    with pytest.raises(NotImplementedError, match="variance components"):
        from_statsmodels(vc, random_effects=True)


_INTERVALS = {
    "ols": lambda d: smf.ols(f"y ~ {STATEFUL}", d).fit(),
    "wls": lambda d: smf.wls(f"y ~ {STATEFUL}", d, weights=d.z).fit(),
    "ols-hc3": lambda d: smf.ols(f"y ~ {STATEFUL}", d).fit(cov_type="HC3"),
    "glm-poisson": lambda d: smf.glm(f"cnt ~ {STATEFUL}", d, family=sm.families.Poisson()).fit(),
    "glm-gamma-inverse": lambda d: smf.glm("pos ~ x + np.log(z)", d,
                                           family=sm.families.Gamma()).fit(),
    "glm-binomial-cloglog": lambda d: smf.glm(f"bin ~ {SIMPLE}", d,
                                              family=sm.families.Binomial(L.CLogLog())).fit(),
    "logit": lambda d: smf.logit(f"bin ~ {STATEFUL}", d).fit(disp=0),
    "probit": lambda d: smf.probit(f"bin ~ {SIMPLE}", d).fit(disp=0),
    "poisson": lambda d: smf.poisson(f"cnt ~ {STATEFUL}", d).fit(disp=0),
}


@pytest.mark.parametrize("name", list(_INTERVALS))
def test_intervals(data, engine, name):
    """get_prediction().summary_frame(alpha), column for column. For a
    decreasing link (Gamma's inverse) statsmodels' lower limit is the larger
    value, and so is the converted model's."""
    _needs_runtime_fixes(name == "probit")
    r = _fit(lambda: _INTERVALS[name](data))
    test = data.sample(120, random_state=2)
    ir = from_statsmodels(r, X=test, intervals=0.1)
    out = _run(ir, test)
    frame = r.get_prediction(test).summary_frame(alpha=0.1)
    names = [o.name for o in ir.outputs]
    assert len(names) == frame.shape[1]
    for n, c in zip(names, frame.columns, strict=True):
        np.testing.assert_allclose(out[n].ravel(), frame[c], rtol=1e-11, atol=1e-14, err_msg=c)


@pytest.mark.parametrize("formula", [
    "y ~ cr(x, df=5)", "y ~ cr(x, df=4, constraints='center') + C(g)", "y ~ cc(w, df=5)",
    "y ~ cc(w, df=4, constraints='center') + cr(x, df=3):C(g)", "y ~ cr(np.log(z), df=4)",
])
def test_cubic_regression_splines(data, engine, formula):
    """mgcv's cr and cc, linear beyond the end knots (cr) or wrapped around
    the period (cc), as both engines compute them."""
    r = smf.ols(formula, data).fit()
    test = data.sample(150, random_state=2)
    _assert_matches(from_statsmodels(r, X=test), test, r.predict(test))
    outside = pd.DataFrame({"x": [data.x.min() - 1, data.x.max() + 1.5], "w": [-3.0, 2.5],
                            "z": [1.0, 1.0], "g": ["a", "b"]})
    _assert_matches(from_statsmodels(r), outside, r.predict(outside))


@pytest.mark.parametrize("formula", [
    "y ~ cs(x, df=5)", "y ~ cr(x, df=5, extrapolation='clip')",
    "y ~ cr(x, df=5, extrapolation='zero')", "y ~ cr(x, df=5, extrapolation='na')",
    "y ~ poly(x, degree=3)", "y ~ poly(x, degree=6) + C(g)", "y ~ poly(x, degree=2, raw=True)",
    "y ~ poly(np.log(z), degree=3):C(g)",
])
def test_formulaic_splines_and_poly(data, formula):
    import statsmodels.formula as F
    if not hasattr(F, "options"):
        pytest.skip("this statsmodels has no formulaic engine")
    before = F.options.formula_engine
    F.options.formula_engine = "formulaic"
    try:
        r = smf.ols(formula, data).fit()
        test = data.sample(150, random_state=2)
        _assert_matches(from_statsmodels(r, X=test), test, r.predict(test))
        outside = pd.DataFrame({"x": [data.x.min() - 1, data.x.max() + 1.5], "z": [1.0, 1.0],
                                "g": ["a", "b"]})
        _assert_matches(from_statsmodels(r), outside, r.predict(outside))
    finally:
        F.options.formula_engine = before


@pytest.mark.parametrize("smoother", ["bsplines", "bsplines-centered", "cyclic"])
def test_glmgam(data, engine, smoother):
    """The linear formula part and each smoother's basis, its constraint
    transform folded into the coefficients. Outside a B-spline smoother's
    knots, where statsmodels raises, the prediction is null."""
    from statsmodels.gam.api import BSplines, CyclicCubicSplines, GLMGam
    smoothers = {
        "bsplines": lambda: BSplines(data[["w6", "w"]], df=[6, 5], degree=[3, 2]),
        "bsplines-centered": lambda: BSplines(data[["w6"]], df=[6], degree=[3],
                                              constraints="center"),
        "cyclic": lambda: CyclicCubicSplines(data[["w6"]], df=[6]),
    }
    bs = smoothers[smoother]()
    r = _fit(lambda: GLMGam.from_formula(f"cnt ~ {SIMPLE}", data=data, smoother=bs,
                                         alpha=[1.0] * len(bs.smoothers),
                                         family=sm.families.Poisson()).fit())
    test = data.sample(120, random_state=2)
    names = [str(s.variable_name) for s in bs.smoothers]
    ir = from_statsmodels(r, X=test)
    _assert_matches(ir, test, r.predict(test, exog_smooth=test[names]))
    if smoother != "cyclic":
        got = _predict(ir, test.head(1).assign(w6=-1.0))
        assert np.isnan(got).all()


def test_a_single_response_model_names_its_target(data):
    """The target is named after the model's endog: a binary target with
    classes 0 and 1 for Logit, a regression target for OLS and a GLM, the
    Series name for an array fit, and none for PHReg (its prediction is a
    hazard ratio, not the survival time)."""
    def target(r):
        return [(t.name, t.kind, [c.int_value for c in t.class_labels])
                for t in from_statsmodels(r).targets]

    assert target(smf.logit(f"bin ~ {SIMPLE}", data).fit(disp=0)) == [
        ("bin", omle.TargetKind.BINARY, [0, 1])]
    assert target(smf.ols(f"y ~ {SIMPLE}", data).fit()) == [
        ("y", omle.TargetKind.REGRESSION, [])]
    assert target(smf.glm(f"cnt ~ {SIMPLE}", data, family=sm.families.Poisson()).fit()) == [
        ("cnt", omle.TargetKind.REGRESSION, [])]
    assert target(sm.OLS(data.y.rename("price"), sm.add_constant(data[["x", "z"]])).fit()) == [
        ("price", omle.TargetKind.REGRESSION, [])]
    ph = smf.phreg("y ~ x", data.assign(y=data.y.abs() + 1)).fit()
    assert from_statsmodels(ph).targets == []
