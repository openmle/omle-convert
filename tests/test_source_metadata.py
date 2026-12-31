"""Node.metadata omle.source.*: which source step each node came from, and
task_type TRANSFORM for a Linear that is a transform (format 0.7)."""

import warnings

import numpy as np
import pytest

import omle
from omle.ir.enums import TaskType
from omle_convert.sklearn import from_sklearn

pd = pytest.importorskip("pandas")


def _walk(nodes):
    for n in nodes:
        yield n
        if n.composite is not None:
            yield from _walk(n.composite.nodes)


def _source(node):
    return (node.metadata.get("omle.source.class"), node.metadata.get("omle.source.step"))


@pytest.fixture()
def frame():
    X = pd.DataFrame(np.random.RandomState(0).randn(60, 4), columns=list("abcd"))
    return X, (X.a > 0).astype(int)


def test_each_node_names_its_step(frame):
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = frame
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), ["a", "b", "c"]),
        ("rest", "passthrough", ["d"])])
    model = Pipeline([("pre", pre), ("pca", PCA(2)), ("clf", LogisticRegression())]).fit(X, y)
    m = from_sklearn(model, X=X)
    by_op = {n.op: n for n in _walk(m.nodes)}
    assert _source(by_op["Imputer"]) == ("sklearn.impute.SimpleImputer", "pre__num__imp")
    assert _source(by_op["StandardScaler"]) == ("sklearn.preprocessing.StandardScaler", "pre__num__sc")
    assert _source(by_op["Composite"]) == ("sklearn.compose.ColumnTransformer", "pre")
    pca, clf = [n for n in m.nodes if n.op == "Linear"]
    assert _source(pca) == ("sklearn.decomposition.PCA", "pca")
    assert _source(clf) == ("sklearn.linear_model.LogisticRegression", "clf")
    assert all(n.metadata.get("omle.source.framework") == "sklearn"
               for n in _walk(m.nodes) if n.metadata)
    # The PCA is a transform, the classifier a model: their task types say so.
    assert pca.linear.task_type == TaskType.TRANSFORM
    assert pca.outputs[0].role == omle.OutputRole.TRANSFORMED_VALUE
    assert clf.linear.task_type == TaskType.BINARY
    result = omle.validate(m)
    assert result.is_valid and not result.warnings, str(result)


def test_a_lone_estimator_has_no_step(frame):
    from sklearn.linear_model import LinearRegression
    X, y = frame
    m = from_sklearn(LinearRegression().fit(X, y), X=X)
    node = next(n for n in m.nodes if n.op == "Linear")
    assert _source(node) == ("sklearn.linear_model.LinearRegression", None)


def test_a_search_names_the_estimator_it_predicts_with(frame):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    X, y = frame
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Pipeline([("search", GridSearchCV(Ridge(), {"alpha": [0.1, 1.0]}, cv=2))]).fit(X, y)
    m = from_sklearn(model, X=X)
    node = next(n for n in m.nodes if n.op == "Linear")
    assert _source(node) == ("sklearn.linear_model.Ridge", "search")


def test_another_frameworks_step_is_declared(frame):
    ce = pytest.importorskip("category_encoders")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    X, y = frame
    X = X.assign(c=np.where(X.c > 0, "u", "v"))
    model = Pipeline([("enc", ce.CountEncoder(cols=["c"])), ("clf", LogisticRegression())]).fit(X, y)
    m = from_sklearn(model, X=X)
    enc = [n for n in _walk(m.nodes) if n.metadata.get("omle.source.step") == "enc"]
    assert enc and enc[0].metadata["omle.source.framework"] == "category_encoders"
    assert "category_encoders" in {f.name for f in m.metadata.source_frameworks}
    assert not [w for w in omle.validate(m).warnings if "19.6" in str(w)]


def test_random_features_are_transforms(frame):
    from sklearn.kernel_approximation import RBFSampler
    X, _ = frame
    m = from_sklearn(RBFSampler(n_components=5, random_state=0).fit(X), X=X)
    linear = [n for n in _walk(m.nodes) if n.op == "Linear"]
    assert linear and all(n.linear.task_type == TaskType.TRANSFORM for n in linear)
    assert all(_source(n)[0] == "sklearn.kernel_approximation.RBFSampler" for n in linear)
    assert omle.validate(m).is_valid, str(omle.validate(m))


# ── the converters that convert one model ────────────────────────────────────

def _entries(node):
    return {k.rsplit(".", 1)[-1]: v for k, v in node.metadata.items() if k.startswith("omle.source.")}


def _all_stamped(m, framework, cls):
    result = omle.validate(m)
    assert result.is_valid and not result.warnings, str(result)
    assert framework in {f.name for f in m.metadata.source_frameworks}
    for n in _walk(m.nodes):
        assert _entries(n).get("framework") == framework and _entries(n).get("class") == cls, (n.name, n.metadata)


def test_xgboost(frame):
    xgb = pytest.importorskip("xgboost")
    from omle_convert.xgboost import from_xgboost
    X, y = frame
    cat = X.assign(c=pd.Categorical(np.where(X.c > 0, "u", "v")))
    est = xgb.XGBClassifier(n_estimators=3, enable_categorical=True, tree_method="hist").fit(cat, y)
    # The LabelEncoder of a categorical column is the booster's own encoding.
    _all_stamped(from_xgboost(est, X=cat), "xgboost", "xgboost.sklearn.XGBClassifier")


def test_xgboost_after_a_column_transformer(frame):
    xgb = pytest.importorskip("xgboost")
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder

    from omle_convert.xgboost import from_xgboost
    X, y = frame
    X = X.assign(c=np.where(X.c > 0, "u", "v"))
    ct = ColumnTransformer([("oe", OrdinalEncoder(), ["c"])], remainder="passthrough")
    m = from_xgboost(Pipeline([("prep", ct), ("xgb", xgb.XGBClassifier(n_estimators=3))]).fit(X, y), X=X)
    result = omle.validate(m)
    assert result.is_valid and not result.warnings, str(result)
    by_op = {n.op: _entries(n) for n in m.nodes}
    assert by_op["OrdinalEncoder"] == {"framework": "sklearn", "class": "sklearn.compose.ColumnTransformer",
                                       "step": "prep"}
    assert by_op["TreeEnsemble"] == {"framework": "xgboost", "class": "xgboost.sklearn.XGBClassifier",
                                     "step": "xgb"}


def test_lightgbm(frame):
    lgb = pytest.importorskip("lightgbm")
    from omle_convert.lightgbm import from_lightgbm
    X, y = frame
    cat = X.assign(c=pd.Categorical(np.where(X.c > 0, "u", "v")))
    est = lgb.LGBMClassifier(n_estimators=3, verbose=-1).fit(cat, y)
    _all_stamped(from_lightgbm(est, X=cat), "lightgbm", "lightgbm.sklearn.LGBMClassifier")


def test_catboost(frame):
    cb = pytest.importorskip("catboost")
    from omle_convert.catboost import from_catboost
    X, y = frame
    X = X.assign(c=np.where(X.c > 0, "u", "v"))
    est = cb.CatBoostClassifier(iterations=3, verbose=0, cat_features=["c"]).fit(X, y)
    # Its categorical encoders too: they are CatBoost's.
    _all_stamped(from_catboost(est, X=X), "catboost", "catboost.core.CatBoostClassifier")


def test_statsmodels(frame):
    smf = pytest.importorskip("statsmodels.formula.api")
    from omle_convert.statsmodels import from_statsmodels
    X, _ = frame
    results = smf.ols("a ~ b + np.log(np.abs(c) + 1)", data=X).fit()
    # The fitted model, not its results wrapper; the formula's terms too.
    _all_stamped(from_statsmodels(results, X=X), "statsmodels", "statsmodels.regression.linear_model.OLS")


def test_the_label_lookup_is_the_classifiers(frame):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    X, y = frame
    labels = np.where(y == 1, "yes", "no")
    m = from_sklearn(Pipeline([("rf", RandomForestClassifier(n_estimators=2, random_state=0))]).fit(X, labels),
                     X=X)
    lookup = next(n for n in m.nodes if n.op == "MapValues")
    assert _source(lookup) == ("sklearn.ensemble.RandomForestClassifier", "rf")
