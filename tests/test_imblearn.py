"""imbalanced-learn: a Pipeline's samplers act only when fitting, and its
ensembles predict as their scikit-learn bases; converted and compared with
imblearn's own predictions."""

import numpy as np
import pytest

imblearn = pytest.importorskip("imblearn")

from imblearn.ensemble import (  # noqa: E402
    BalancedBaggingClassifier,
    BalancedRandomForestClassifier,
    EasyEnsembleClassifier,
    RUSBoostClassifier,
)
from imblearn.over_sampling import (  # noqa: E402
    ADASYN,
    SMOTE,
    RandomOverSampler,
)
from imblearn.pipeline import make_pipeline  # noqa: E402
from imblearn.under_sampling import (  # noqa: E402
    NearMiss,
    RandomUnderSampler,
    TomekLinks,
)
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from omle_convert.sklearn import from_sklearn  # noqa: E402

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 4))
Y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=300) > 1.5).astype(int)     # imbalanced
Y3 = np.digitize(X[:, 0] + rng.normal(size=300) * 0.5, [0.8, 1.6])
XT = rng.normal(size=(60, 4))


def _matches(model, y=Y, rtol=1e-9):
    import omle_runtime as omr

    from omle.proto.convert import ir_to_bytes
    model.fit(X, y)
    ir = from_sklearn(model, X=X[:20])
    rt = omr.load_bytes(ir_to_bytes(ir))
    proba = np.asarray(rt.predict_proba(XT))
    np.testing.assert_allclose(proba, model.predict_proba(XT), rtol=rtol, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(rt.predict(XT)).ravel(), model.predict(XT))


@pytest.mark.parametrize("sampler", [
    lambda: SMOTE(random_state=0), lambda: ADASYN(random_state=0),
    lambda: RandomOverSampler(random_state=0), lambda: RandomUnderSampler(random_state=0),
    lambda: NearMiss(), lambda: TomekLinks(),
], ids=["SMOTE", "ADASYN", "RandomOverSampler", "RandomUnderSampler", "NearMiss", "TomekLinks"])
def test_a_pipelines_samplers_are_left_out(sampler):
    _matches(make_pipeline(StandardScaler(), sampler(), LogisticRegression()))


def test_several_samplers_and_a_column_transformer():
    ct = ColumnTransformer([("s", StandardScaler(), [0, 1]), ("p", "passthrough", [2, 3])])
    _matches(make_pipeline(ct, SMOTE(random_state=0), RandomUnderSampler(random_state=0),
                           DecisionTreeClassifier(max_depth=4, random_state=0)))


@pytest.mark.parametrize("model", [
    lambda: BalancedRandomForestClassifier(n_estimators=8, max_depth=5, random_state=0),
    lambda: BalancedBaggingClassifier(n_estimators=5, random_state=0),
    lambda: BalancedBaggingClassifier(LogisticRegression(), n_estimators=4, random_state=0),
    lambda: EasyEnsembleClassifier(n_estimators=3, random_state=0),
    lambda: RUSBoostClassifier(n_estimators=6, random_state=0),
], ids=["BalancedRandomForest", "BalancedBagging", "BalancedBagging logistic", "EasyEnsemble",
        "RUSBoost"])
@pytest.mark.parametrize("y", [Y, Y3], ids=["binary", "multiclass"])
def test_an_ensemble_is_its_scikit_learn_base(model, y):
    m = model()
    # AdaBoost's SAMME vote comes out in float32 (about 3e-8 from
    # scikit-learn's), as for scikit-learn's own AdaBoostClassifier: a
    # converter or runtime matter apart from imbalanced-learn.
    boosted = isinstance(m, (RUSBoostClassifier, EasyEnsembleClassifier))
    _matches(m, y, rtol=1e-6 if boosted else 1e-9)
