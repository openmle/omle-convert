"""scikit-learn classes converted, run in omle-runtime, against their own
predict / predict_proba / transform: the classes and fixes beyond the core
estimators (multi-target regression, KNN metrics, one-vs-one SVMs, spline
extrapolation, anomaly outputs, wrappers, and the classes lowered onto
existing operators)."""
import warnings

import numpy as np
import pytest

import omle
from omle_convert import from_sklearn
from omle_convert.sklearn._builder import sklearn_at_least

pytest.importorskip("sklearn")
rt = pytest.importorskip("omle_runtime")

from sklearn.pipeline import Pipeline  # noqa: E402

rng = np.random.default_rng(0)
N, D = 240, 5
X = rng.normal(size=(N, D))
XT = np.vstack([rng.normal(size=(50, D)), X[:3]])        # exact training rows included
XP, XTP = np.abs(X) + .1, np.abs(XT) + .1
Y3 = np.digitize(X[:, 0] + .5 * X[:, 1], [-0.5, 0.5])
Y2 = (X[:, 0] + X[:, 1] > 0).astype(int)
YR = X @ [1, -2, .5, 0, 1] + .1 * rng.normal(size=N)
YM = np.column_stack([YR, X[:, 2], X[:, 1] ** 2])
YPOS = np.exp(YR / 4)
YSEMI = Y3.copy()
YSEMI[::3] = -1
XM = X.copy()
XM[rng.random(XM.shape) < .2] = np.nan
XMT = XT.copy()
XMT[rng.random(XMT.shape) < .3] = np.nan
XE = XM.copy()
XE[:, 2] = np.nan                                     # a column with no value at fit time


def P(*steps):
    return Pipeline([(f"s{i}", s) for i, s in enumerate(steps)])


def _outputs(ir, x):
    from omle_runtime import _ext
    m = rt.load_bytes(omle.to_proto_bytes(ir))          # verification cases run here
    names = [o.name for o in ir.outputs]
    return {k: np.asarray(v) for k, v in
            _ext.model_predict(m._ptr, {ir.inputs[0].name: x}, names).items()}


def _check(est, x=XT, *, kind="predict", tol=1e-9):
    dense = x.toarray() if hasattr(x, "toarray") else x  # the model's input is dense
    ir = from_sklearn(est, X=dense[:20])
    out = _outputs(ir, dense)
    if kind == "transform":
        want = est.transform(x)
        want = want.toarray() if hasattr(want, "toarray") else want
        np.testing.assert_allclose(out["transformed"].reshape(want.shape), want, rtol=tol, atol=tol)
        return
    first = ir.outputs[0].name
    want = est.predict(x)
    classes = getattr(est, "classes_", None)
    if isinstance(classes, list):          # one array per target (a chain)
        classes = None
    # y_pred is predict's label; a model whose classes are 0..K-1 gives no
    # label lookup, and there the label is the class's position.
    labelled = any(o.name == "y_pred_index" for n in ir.nodes for o in n.outputs)
    if first == "y_pred" and classes is not None and np.ndim(classes) == 1 and not labelled:
        want = np.searchsorted(classes, want)
    np.testing.assert_allclose(out[first].reshape(np.shape(want)), want, rtol=tol, atol=tol)
    prob = next((k for k in ("y_prob", "probability") if k in out), None)
    if prob and hasattr(est, "predict_proba"):
        try:
            np.testing.assert_allclose(out[prob], est.predict_proba(x), rtol=tol, atol=tol)
        except (AttributeError, ValueError):     # no predict_proba (one-vs-one GPC)
            pass


@__import__("functools").cache
def _omle_serialises_sparse() -> bool:
    """omle 0.5.0's proto writer fails on any sparse tensor (it writes an
    attributes field the SparseTensor message does not have)."""
    import scipy.sparse as sp
    from sklearn.neighbors import KNeighborsRegressor
    try:
        omle.to_proto_bytes(from_sklearn(KNeighborsRegressor(1).fit(sp.csr_matrix(X[:3]), YR[:3])))
        return True
    except AttributeError:
        return False


@__import__("functools").cache
def _runtime_has_multiclass_target_encoder() -> bool:
    """omle-runtime 0.5.4 and earlier encode only one value per category."""
    from sklearn.preprocessing import TargetEncoder
    cat = np.floor(np.clip(X[:, :1], -1.5, 1.4)) + 2
    try:
        rt.load_bytes(omle.to_proto_bytes(from_sklearn(TargetEncoder(random_state=0).fit(cat, Y3))))
        return True
    except RuntimeError:
        return False


@__import__("functools").cache
def _runtime_keeps_isotonic_ends() -> bool:
    """omle-runtime 0.5.4 and earlier take NormContinuous's end breakpoints for
    outliers, so out_of_bounds='nan' returned missing at the ends of the range."""
    from sklearn.isotonic import IsotonicRegression
    est = IsotonicRegression(out_of_bounds="nan").fit([0.0, 1.0, 2.0], [0.0, 1.0, 3.0])
    ir = from_sklearn(est, X=np.array([[0.5]]), n_verify=0)
    return not np.isnan(_outputs(ir, np.array([[0.0]]))["y_pred"]).any()


def _skip_unless_supported(name: str) -> None:
    if "sparse" in name.lower() and "refused" not in name and not _omle_serialises_sparse():
        pytest.skip("the installed omle cannot serialise sparse tensors (fixed after 0.5.0)")
    if "TargetEncoder multiclass" in name and not _runtime_has_multiclass_target_encoder():
        pytest.skip("the installed omle-runtime has no multiclass TargetEncoder")


SKLEARN_1_10 = sklearn_at_least(1, 10)


def _fit(make):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make()


_VI = np.linalg.inv(np.cov(X.T) + .1 * np.eye(D))


def _scaled_metrics():
    return [("seuclidean", "seuclidean", {"V": X.var(0) * np.linspace(.5, 2, D)}),
            ("mahalanobis VI", "mahalanobis", {"VI": _VI}),
            ("mahalanobis V", "mahalanobis", {"V": np.linalg.inv(_VI)}),
            ("weighted minkowski", "minkowski", {"w": np.linspace(.5, 2, D)}),
            ("weighted minkowski p=3", "minkowski", {"w": np.linspace(.5, 2, D), "p": 3})]


def _gp_kernels():
    from sklearn.gaussian_process.kernels import (
        RBF,
        DotProduct,
        Matern,
        RationalQuadratic,
        WhiteKernel,
    )
    from sklearn.gaussian_process.kernels import ConstantKernel as C
    return [("Matern 0.5", Matern(nu=0.5)),
            ("Matern 1.5 ARD", C(2.0) * Matern([1.0] * D, nu=1.5)),
            ("Matern 2.5 + white", Matern(nu=2.5) + WhiteKernel(.1)),
            ("Matern inf", Matern(nu=np.inf)),
            ("RationalQuadratic", C(1.5) * RationalQuadratic(alpha=.7)),
            ("DotProduct", DotProduct(sigma_0=1.0) + WhiteKernel(.1)),
            ("RBF + Matern", C(1.0) * RBF() + C(.5) * Matern(nu=1.5)),
            ("RBF + DotProduct + constant", RBF() + DotProduct() + C(.3))]


def _gp_products():
    """Kernel products and powers well conditioned enough for 1e-8: a product
    of kernel matrices is exp(log k1 + log k2), whose ~1e-15 relative error
    an ill-conditioned fit's large alpha_ amplifies."""
    from sklearn.gaussian_process.kernels import (
        RBF,
        Matern,
        RationalQuadratic,
        WhiteKernel,
    )
    from sklearn.gaussian_process.kernels import ConstantKernel as C
    return [("RBF * Matern", RBF(1.0) * Matern(nu=1.5) + WhiteKernel(.1)),
            ("C * RBF * RationalQuadratic", C(2.0) * RBF([1.0] * D) * RationalQuadratic(alpha=.5)
             + WhiteKernel(.1)),
            ("RBF ** 2", RBF() ** 2 + WhiteKernel(.1)),
            ("Matern + RBF * RationalQuadratic", Matern(nu=.5) + RBF() * RationalQuadratic())]


def _cases():
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.cluster import (
        AffinityPropagation,
        Birch,
        BisectingKMeans,
        MeanShift,
    )
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.cross_decomposition import CCA, PLSCanonical, PLSRegression
    from sklearn.discriminant_analysis import (
        LinearDiscriminantAnalysis,
        QuadraticDiscriminantAnalysis,
    )
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        HistGradientBoostingClassifier,
        RandomForestRegressor,
        StackingRegressor,
        VotingClassifier,
        VotingRegressor,
    )
    from sklearn.feature_selection import RFE, RFECV
    from sklearn.gaussian_process import (
        GaussianProcessClassifier,
        GaussianProcessRegressor,
    )
    from sklearn.gaussian_process.kernels import (
        RBF,
        ExpSineSquared,
        Matern,
        WhiteKernel,
    )
    from sklearn.gaussian_process.kernels import ConstantKernel as C
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import (
        ARDRegression,
        ElasticNetCV,
        GammaRegressor,
        LarsCV,
        LassoCV,
        LassoLarsCV,
        LassoLarsIC,
        LinearRegression,
        LogisticRegression,
        MultiTaskElasticNet,
        MultiTaskLasso,
        MultiTaskLassoCV,
        OrthogonalMatchingPursuitCV,
        PoissonRegressor,
        RANSACRegressor,
        Ridge,
        RidgeCV,
        TweedieRegressor,
    )
    from sklearn.mixture import BayesianGaussianMixture
    from sklearn.model_selection import (
        FixedThresholdClassifier,
        GridSearchCV,
        RandomizedSearchCV,
        TunedThresholdClassifierCV,
    )
    from sklearn.multiclass import OneVsOneClassifier, OutputCodeClassifier
    from sklearn.multioutput import ClassifierChain
    from sklearn.neighbors import (
        KNeighborsClassifier,
        KNeighborsRegressor,
        NearestCentroid,
        RadiusNeighborsClassifier,
        RadiusNeighborsRegressor,
    )
    from sklearn.preprocessing import (
        MinMaxScaler,
        QuantileTransformer,
        StandardScaler,
    )
    from sklearn.semi_supervised import (
        LabelPropagation,
        LabelSpreading,
        SelfTrainingClassifier,
    )
    from sklearn.svm import SVC, LinearSVC, NuSVC
    from sklearn.tree import (
        DecisionTreeClassifier,
        DecisionTreeRegressor,
        ExtraTreeClassifier,
        ExtraTreeRegressor,
    )
    tree3 = lambda: DecisionTreeClassifier(max_depth=3, random_state=0)  # noqa: E731
    yield from [
        # multi-target regression and task detection
        ("ARDRegression", lambda: ARDRegression().fit(X, YR)),
        ("MultiTaskLasso", lambda: MultiTaskLasso(alpha=.1).fit(X, YM)),
        ("MultiTaskElasticNet", lambda: MultiTaskElasticNet(alpha=.1).fit(X, YM)),
        ("LinearRegression multi-target", lambda: LinearRegression().fit(X, YM)),
        ("DecisionTreeRegressor multi-target", lambda: DecisionTreeRegressor(max_depth=4).fit(X, YM)),
        ("RandomForestRegressor multi-target",
         lambda: RandomForestRegressor(5, max_depth=3, random_state=0).fit(X, YM)),
        ("KNeighborsRegressor multi-target", lambda: KNeighborsRegressor(4, weights="distance").fit(X, YM)),
        # KNN metrics, weights, radius
        ("KNN minkowski p=3", lambda: KNeighborsClassifier(5, p=3).fit(X, Y3)),
        ("KNN chebyshev", lambda: KNeighborsClassifier(5, metric="chebyshev").fit(X, Y3)),
        ("KNN manhattan distance", lambda: KNeighborsClassifier(5, metric="manhattan", weights="distance").fit(X, Y3)),
        ("KNN cosine", lambda: KNeighborsClassifier(5, metric="cosine").fit(X, Y3)),
        ("RadiusNeighborsRegressor", lambda: RadiusNeighborsRegressor(radius=1.2, weights="distance").fit(X, YM)),
        ("RadiusNeighborsClassifier outlier",
         lambda: RadiusNeighborsClassifier(radius=.8, outlier_label="most_frequent").fit(X, Y3)),
        # one-vs-one SVMs
        ("SVC 3 classes", lambda: SVC().fit(X, Y3)),
        ("SVC probability", lambda: SVC(probability=True, random_state=0).fit(X, Y3)),
        ("NuSVC 3 classes", lambda: NuSVC().fit(X, Y3)),
        # ensembles and chains
        ("VotingClassifier tie", lambda: VotingClassifier(
            [("a", LogisticRegression()), ("b", tree3())]).fit(X, Y3)),
        ("VotingClassifier drop+weights", lambda: VotingClassifier(
            [("a", LogisticRegression()), ("d", "drop"), ("b", tree3())], voting="soft",
            weights=[1, 5, 2]).fit(X, Y3)),
        ("VotingRegressor drop", lambda: VotingRegressor(
            [("a", LinearRegression()), ("d", "drop"), ("b", DecisionTreeRegressor(max_depth=3))],
            weights=[1, 5, 3]).fit(X, YR)),
        ("ClassifierChain multiclass", lambda: ClassifierChain(LogisticRegression()).fit(
            X, np.column_stack([Y3, Y2]))),
        # Each link's probability or decision value feeds the next one.
        ("ClassifierChain predict_proba", lambda: ClassifierChain(
            LogisticRegression(), chain_method="predict_proba").fit(
            X, np.column_stack([Y2, Y2[::-1], (X[:, 0] > 0).astype(int)]))),
        ("ClassifierChain decision_function", lambda: ClassifierChain(
            LogisticRegression(), chain_method="decision_function", order=[2, 0, 1]).fit(
            X, np.column_stack([Y2, Y2[::-1], (X[:, 0] > 0).astype(int)]))),
        ("ClassifierChain LinearSVC decision_function", lambda: ClassifierChain(
            LinearSVC(), chain_method="decision_function").fit(
            X, np.column_stack([Y2, (X[:, 1] > 0).astype(int)]))),
        # linear models and GLMs
        ("RidgeCV", lambda: RidgeCV().fit(X, YR)), ("LassoCV", lambda: LassoCV().fit(X, YR)),
        ("ElasticNetCV", lambda: ElasticNetCV().fit(X, YR)), ("LarsCV", lambda: LarsCV().fit(X, YR)),
        ("LassoLarsCV", lambda: LassoLarsCV().fit(X, YR)),
        ("LassoLarsIC", lambda: LassoLarsIC().fit(X, YR)),
        ("OrthogonalMatchingPursuitCV", lambda: OrthogonalMatchingPursuitCV().fit(X, YR)),
        ("MultiTaskLassoCV", lambda: MultiTaskLassoCV().fit(X, YM[:, :2])),
        ("PoissonRegressor", lambda: PoissonRegressor().fit(X, YPOS)),
        ("GammaRegressor", lambda: GammaRegressor().fit(X, YPOS)),
        ("TweedieRegressor identity", lambda: TweedieRegressor().fit(X, YR)),
        ("TweedieRegressor log", lambda: TweedieRegressor(power=1.5).fit(X, YPOS)),
        ("LinearDiscriminantAnalysis", lambda: LinearDiscriminantAnalysis().fit(X, Y3)),
        ("LDA in a pipeline", lambda: P(LinearDiscriminantAnalysis(), LogisticRegression()).fit(X, Y3)),
        ("PLSRegression", lambda: PLSRegression(2).fit(X, YM)),
        ("PLSCanonical", lambda: PLSCanonical(2).fit(X, YM[:, :2])),
        ("CCA", lambda: CCA(2).fit(X, YM[:, :2])),
        # wrappers
        ("GridSearchCV pipeline", lambda: GridSearchCV(
            P(StandardScaler(), LogisticRegression()), {"s1__C": [.1, 1]}).fit(X, Y3)),
        ("Pipeline(RandomizedSearchCV)", lambda: P(StandardScaler(), RandomizedSearchCV(
            Ridge(), {"alpha": [.1, 1, 10]}, n_iter=2, random_state=0)).fit(X, YR)),
        ("RANSACRegressor", lambda: RANSACRegressor(random_state=0).fit(X, YR)),
        ("SelfTrainingClassifier", lambda: SelfTrainingClassifier(LogisticRegression()).fit(X, YSEMI)),
        ("RFE", lambda: RFE(LogisticRegression(), n_features_to_select=3).fit(X, Y3)),
        ("RFECV", lambda: RFECV(Ridge()).fit(X, YR)),
        ("TransformedTargetRegressor log", lambda: TransformedTargetRegressor(
            Ridge(), func=np.log, inverse_func=np.exp).fit(X, YPOS)),
        ("TransformedTargetRegressor scaler", lambda: TransformedTargetRegressor(
            Ridge(), transformer=MinMaxScaler()).fit(X, YR)),
        ("FixedThresholdClassifier", lambda: FixedThresholdClassifier(
            LogisticRegression(), threshold=.3).fit(X, Y2)),
        ("TunedThresholdClassifierCV", lambda: TunedThresholdClassifierCV(
            LogisticRegression()).fit(X, Y2)),
        ("StackingRegressor (RidgeCV final)", lambda: StackingRegressor(
            [("a", Ridge()), ("b", LassoCV())]).fit(X, YR)),
        # constants and single trees
        ("DummyClassifier prior", lambda: DummyClassifier(strategy="prior").fit(X, Y3)),
        ("DummyClassifier constant", lambda: DummyClassifier(strategy="constant", constant=1).fit(X, Y3)),
        ("DummyRegressor median", lambda: DummyRegressor(strategy="median").fit(X, YR)),
        ("ExtraTreeClassifier", lambda: ExtraTreeClassifier(random_state=0).fit(X, Y3)),
        ("ExtraTreeRegressor", lambda: ExtraTreeRegressor(max_depth=6, random_state=0).fit(X, YR)),
        # clustering
        ("MeanShift", lambda: MeanShift(bandwidth=1.5).fit(X)),
        ("AffinityPropagation", lambda: AffinityPropagation(random_state=0).fit(X)),
        ("Birch", lambda: Birch(n_clusters=3).fit(X)),
        ("BisectingKMeans", lambda: BisectingKMeans(n_clusters=5, random_state=0).fit(X)),
        ("BayesianGaussianMixture", lambda: BayesianGaussianMixture(
            n_components=3, random_state=0).fit(X)),
        # discriminants, kernels, calibration, codes
        ("QuadraticDiscriminantAnalysis", lambda: QuadraticDiscriminantAnalysis(reg_param=.1).fit(X, Y3)),
        ("NearestCentroid", lambda: NearestCentroid().fit(X, Y3)),
        ("NearestCentroid priors", lambda: NearestCentroid(priors="empirical").fit(X, Y3)),
        ("NearestCentroid manhattan", lambda: NearestCentroid(metric="manhattan").fit(X, Y3)),
        ("NearestCentroid manhattan priors", lambda: NearestCentroid(
            metric="manhattan", priors=[0.2, 0.3, 0.5]).fit(X, Y3)),
        ("KernelRidge rbf", lambda: KernelRidge(kernel="rbf", alpha=.1).fit(X, YR)),
        ("KernelRidge poly", lambda: KernelRidge(kernel="poly", degree=2).fit(X, YR)),
        ("GaussianProcessRegressor", lambda: GaussianProcessRegressor(
            RBF([1.0] * D), normalize_y=True).fit(X, YR)),
        ("GaussianProcessRegressor noise", lambda: GaussianProcessRegressor(
            C(1.0) * RBF(1.0) + WhiteKernel(), random_state=0).fit(X, YR)),
        ("LabelPropagation", lambda: LabelPropagation(gamma=1).fit(X, YSEMI)),
        ("LabelSpreading", lambda: LabelSpreading(gamma=1).fit(X, YSEMI)),
        ("CalibratedClassifierCV sigmoid", lambda: CalibratedClassifierCV(
            LogisticRegression(), cv=3).fit(X, Y3)),
        ("CalibratedClassifierCV isotonic", lambda: CalibratedClassifierCV(
            LogisticRegression(), method="isotonic", cv=3).fit(X, Y2)),
        ("CalibratedClassifierCV LinearSVC", lambda: CalibratedClassifierCV(
            LinearSVC(), cv=3).fit(X, Y3)),
        ("CalibratedClassifierCV SVC", lambda: CalibratedClassifierCV(SVC(), cv=3).fit(X, Y2)),
        ("CalibratedClassifierCV tree", lambda: CalibratedClassifierCV(tree3(), cv=3).fit(X, Y3)),
        # Temperature scaling (scikit-learn 1.8): softmax(beta * logits), the
        # logits from the probabilities or the decision values.
        *([("CalibratedClassifierCV temperature", lambda: CalibratedClassifierCV(
            LogisticRegression(), method="temperature", cv=3).fit(X, Y3)),
           ("CalibratedClassifierCV temperature binary", lambda: CalibratedClassifierCV(
               LogisticRegression(), method="temperature", cv=3).fit(X, Y2)),
           ("CalibratedClassifierCV temperature LinearSVC", lambda: CalibratedClassifierCV(
               LinearSVC(), method="temperature", cv=3).fit(X, Y3)),
           ("CalibratedClassifierCV temperature LinearSVC binary", lambda: CalibratedClassifierCV(
               LinearSVC(), method="temperature", cv=3).fit(X, Y2)),
           ("CalibratedClassifierCV temperature tree", lambda: CalibratedClassifierCV(
               tree3(), method="temperature", cv=3).fit(X, Y3))]
          if sklearn_at_least(1, 8) else []),
        # From scikit-learn 1.10 calibration reads predict_proba, which the
        # converted SVC has; before, its decision_function, which it lacks.
        *([("CalibratedClassifierCV SVC with probabilities", lambda: CalibratedClassifierCV(
            SVC(probability=True, random_state=0), cv=2).fit(X, Y3))]
          if SKLEARN_1_10 else []),
        ("OneVsOneClassifier", lambda: OneVsOneClassifier(LogisticRegression()).fit(X, Y3)),
        ("OneVsOneClassifier SVC", lambda: OneVsOneClassifier(SVC()).fit(X, Y3)),
        ("OutputCodeClassifier", lambda: OutputCodeClassifier(
            LogisticRegression(), random_state=0).fit(X, Y3)),
        # Gaussian process classification: binary, one-vs-rest, one-vs-one
        ("GaussianProcessClassifier", lambda: GaussianProcessClassifier(random_state=0).fit(X, Y2)),
        ("GaussianProcessClassifier ARD", lambda: GaussianProcessClassifier(
            C(1.0) * RBF([1.0] * D), random_state=0).fit(X, Y2)),
        ("GaussianProcessClassifier one-vs-rest",
         lambda: GaussianProcessClassifier(random_state=0).fit(X, Y3)),
        ("GaussianProcessClassifier one-vs-one", lambda: GaussianProcessClassifier(
            multi_class="one_vs_one", random_state=0).fit(X, Y3)),
        # Gaussian process kernels beyond RBF, alone and in sums
        *[(f"GaussianProcessRegressor {name}", lambda k=k: GaussianProcessRegressor(
            k, normalize_y=True, random_state=0).fit(X, YR)) for name, k in _gp_kernels()],
        *[(f"GaussianProcessClassifier {name}", lambda k=k: GaussianProcessClassifier(
            k, random_state=0).fit(X, Y2)) for name, k in _gp_kernels()],
        ("GaussianProcessClassifier Matern one-vs-rest", lambda: GaussianProcessClassifier(
            Matern(nu=1.5), random_state=0).fit(X, Y3)),
        # KNN metrics that are a linear map of the features
        *[(f"KNeighborsClassifier {name}", lambda m=m, mp=mp: KNeighborsClassifier(
            5, metric=m, metric_params=mp).fit(X, Y3)) for name, m, mp in _scaled_metrics()],
        *[(f"KNeighborsRegressor {name}", lambda m=m, mp=mp: KNeighborsRegressor(
            4, weights="distance", metric=m, metric_params=mp).fit(X, YR))
          for name, m, mp in _scaled_metrics()],
        ("RadiusNeighborsRegressor mahalanobis", lambda: RadiusNeighborsRegressor(
            radius=4.0, metric="mahalanobis", metric_params={"VI": _VI}).fit(X, YR)),
        # gradient boosting starting from something other than a constant
        ("GradientBoostingClassifier exponential", lambda: GradientBoostingClassifier(
            loss="exponential", n_estimators=10, random_state=0).fit(X, Y2)),
        ("GradientBoostingClassifier exponential zero", lambda: GradientBoostingClassifier(
            loss="exponential", init="zero", n_estimators=10, random_state=0).fit(X, Y2)),
        ("GradientBoostingClassifier most_frequent init", lambda: GradientBoostingClassifier(
            init=DummyClassifier(strategy="most_frequent"), n_estimators=10,
            random_state=0).fit(X, Y3)),
        ("GradientBoostingRegressor tree init", lambda: GradientBoostingRegressor(
            init=DecisionTreeRegressor(max_depth=3, random_state=0), n_estimators=10,
            random_state=0).fit(X, YR)),
        # kernels, targets and decision functions
        ("GaussianProcessRegressor several targets", lambda: GaussianProcessRegressor(
            RBF(), normalize_y=True).fit(X, YM)),
        ("GaussianProcessRegressor Matern several targets", lambda: GaussianProcessRegressor(
            Matern(nu=1.5) + WhiteKernel(.1), normalize_y=True).fit(X, YM)),
        *[(f"KernelRidge {k}", lambda k=k: KernelRidge(kernel=k, alpha=.5).fit(X, YR))
          for k in ("laplacian", "cosine")],
        ("KernelRidge laplacian several targets", lambda: KernelRidge(
            kernel="laplacian", gamma=.3).fit(X, YM)),
        ("CalibratedClassifierCV gradient boosting", lambda: CalibratedClassifierCV(
            GradientBoostingClassifier(n_estimators=5, random_state=0), cv=3).fit(X, Y2)),
        ("CalibratedClassifierCV gradient boosting multiclass", lambda: CalibratedClassifierCV(
            GradientBoostingClassifier(n_estimators=5, random_state=0), cv=3).fit(X, Y3)),
        ("CalibratedClassifierCV gradient boosting exponential", lambda: CalibratedClassifierCV(
            GradientBoostingClassifier(loss="exponential", n_estimators=5, random_state=0),
            cv=3).fit(X, Y2)),
        ("CalibratedClassifierCV hist gradient boosting", lambda: CalibratedClassifierCV(
            HistGradientBoostingClassifier(max_iter=5, random_state=0), cv=3,
            method="isotonic").fit(X, Y3)),
        ("TransformedTargetRegressor several targets", lambda: TransformedTargetRegressor(
            Ridge(), transformer=StandardScaler()).fit(X, YM)),
        ("TransformedTargetRegressor several targets func", lambda: TransformedTargetRegressor(
            Ridge(), func=np.log1p, inverse_func=np.expm1).fit(X, np.abs(YM))),
        *[(f"BayesianGaussianMixture {ct}", lambda ct=ct: BayesianGaussianMixture(
            n_components=3, covariance_type=ct, random_state=0).fit(X))
          for ct in ("tied", "diag", "spherical")],
        # products and powers of GP kernels
        *[(f"GaussianProcessRegressor {name}", lambda k=k: GaussianProcessRegressor(
            k, normalize_y=True, random_state=0).fit(X, YR)) for name, k in _gp_products()],
        *[(f"GaussianProcessClassifier {name}", lambda k=k: GaussianProcessClassifier(
            k, random_state=0).fit(X, Y2)) for name, k in _gp_products()],
        ("LabelSpreading knn", lambda: LabelSpreading(kernel="knn", n_neighbors=5).fit(X, YSEMI)),
        ("LabelPropagation knn", lambda: LabelPropagation(
            kernel="knn", n_neighbors=4, max_iter=2000).fit(X, YSEMI)),
        *[(f"TransformedTargetRegressor quantile {dist}", lambda dist=dist:
           TransformedTargetRegressor(Ridge(), transformer=QuantileTransformer(
               n_quantiles=50, output_distribution=dist)).fit(X, YR))
          for dist in ("uniform", "normal")],
        ("TransformedTargetRegressor quantile several targets", lambda: TransformedTargetRegressor(
            Ridge(), transformer=QuantileTransformer(n_quantiles=30)).fit(X, YM)),
        # several outputs
        ("DummyRegressor several targets", lambda: DummyRegressor().fit(X, YM)),
        ("DummyClassifier several outputs", lambda: DummyClassifier().fit(
            X, np.column_stack([Y2, Y3]))),
    ]


_CASES = list(_cases())


@pytest.mark.parametrize("make", [c[1] for c in _CASES], ids=[c[0] for c in _CASES])
def test_estimator(make):
    est = _fit(make)
    _check(est, tol=1e-8)


def _numpy_functions():
    """(name, func, kw_args, X fitted on, X scored) for FunctionTransformer:
    inputs inside each function's domain, ties for the roundings."""
    unit = np.clip(X / 4, -.99, .99)
    ties = np.round(X * 2) / 2                       # x.5 values: round half to even
    funcs = [(f.__name__, f, None, X, XT) for f in (
        np.expm1, np.sin, np.cos, np.tan, np.arctan, np.sinh, np.cosh, np.tanh, np.positive,
        np.cbrt, np.exp2, np.trunc, np.fix, np.fabs, np.square, np.sign)]
    funcs += [(f.__name__, f, None, ties, ties) for f in (np.rint, np.round, np.around)]
    funcs += [(f.__name__, f, None, unit, np.clip(XT / 4, -.99, .99)) for f in (np.arcsin, np.arccos)]
    funcs += [("arcsinh", np.arcsinh, None, X, XT * 50), ("arccosh", np.arccosh, None, XP + 1, XTP + 1),
              ("arctanh", np.arctanh, None, unit, np.clip(XT / 4, -.99, .99))]
    funcs += [("reciprocal", np.reciprocal, None, XP, XTP), ("log1p", np.log1p, None, XP, XTP)]
    funcs += [("clip", np.clip, {"a_min": -.5, "a_max": 1.0}, X, XT),
              ("clip lower only", np.clip, {"a_min": 0, "a_max": None}, X, XT),
              ("clip upper only", np.clip, {"a_min": None, "a_max": .5}, X, XT),
              ("round decimals 1", np.round, {"decimals": 1}, X * 7, XT * 7),
              ("round decimals -1", np.round, {"decimals": -1}, X * 70, XT * 70)]
    # NaN and infinities: the tests, and nan_to_num's replacements.
    special = XT.copy()
    special[0, 0], special[1, 1], special[2, 2] = np.nan, np.inf, -np.inf
    funcs += [(f.__name__, f, None, X, special) for f in (np.isnan, np.isinf, np.isfinite)]
    funcs += [("nan_to_num", np.nan_to_num, None, X, special),
              ("nan_to_num values", np.nan_to_num, {"nan": -1.0, "posinf": 9.0, "neginf": -9.0},
               X, special)]
    # scipy.special: the ends of logit, erfc's tails, and large
    # magnitudes for expit / log_expit.
    import scipy.special as sps
    p01 = np.clip(XT / 4 + .5, .001, .999)
    p01[0, 0], p01[1, 1] = 0.0, 1.0
    funcs += [("scipy expit", sps.expit, None, X, XT * 30), ("scipy logit", sps.logit, None, X, p01),
              ("scipy log_expit", sps.log_expit, None, X, XT * 30),
              ("scipy erf", sps.erf, None, X, XT), ("scipy erfc", sps.erfc, None, X, XT * 3),
              ("scipy ndtr", sps.ndtr, None, X, XT * 3), ("scipy ndtri", sps.ndtri, None, X, p01)]
    # A binary ufunc with a scalar, through functools.partial: f(c, x).
    from functools import partial
    funcs += [(f"partial {f.__name__} {c}", partial(f, c), None, X, XT) for f, c in (
        (np.maximum, 0.0), (np.minimum, 0.5), (np.subtract, 1.0), (np.multiply, 3.0),
        (np.add, -2.0), (np.divide, 1.0), (np.power, 2.0), (np.arctan2, 1.0), (np.arctan2, -0.5))]
    # Across a row's columns (axis=1).
    funcs += [(f"{f.__name__} axis 1", f, {"axis": 1, "keepdims": True}, X, XT)
              for f in (np.sum, np.mean, np.prod, np.max, np.min)]
    funcs += [("nansum axis 1", np.nansum, {"axis": 1, "keepdims": True}, X, special)]
    return funcs


def _transformers():
    import scipy.sparse as sp
    from sklearn.cluster import FeatureAgglomeration
    from sklearn.cross_decomposition import PLSSVD
    from sklearn.decomposition import (
        PCA,
        DictionaryLearning,
        IncrementalPCA,
        MiniBatchDictionaryLearning,
        MiniBatchSparsePCA,
        SparseCoder,
    )
    from sklearn.ensemble import ExtraTreesRegressor, RandomTreesEmbedding
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
    from sklearn.kernel_approximation import (
        AdditiveChi2Sampler,
        Nystroem,
        PolynomialCountSketch,
        RBFSampler,
        SkewedChi2Sampler,
    )
    from sklearn.manifold import Isomap, LocallyLinearEmbedding
    from sklearn.neighbors import (
        KNeighborsTransformer,
        NeighborhoodComponentsAnalysis,
        RadiusNeighborsTransformer,
    )
    from sklearn.neural_network import BernoulliRBM
    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import (
        FunctionTransformer,
        KBinsDiscretizer,
        OneHotEncoder,
        StandardScaler,
    )
    from sklearn.random_projection import (
        GaussianRandomProjection,
        SparseRandomProjection,
    )
    XS = sp.csr_matrix(np.where(np.abs(X) < .2, 0, X))    # sparse, no two rows alike
    XST = sp.csr_matrix(np.where(np.abs(XT) < .2, 0, XT))
    XI = np.floor(np.abs(X) * 2)                     # small integers, 0 the missing marker
    XIT = np.floor(np.abs(XT) * 2)
    XZ = np.where(np.abs(X) < .3, 0, X)              # 0 the missing marker, no ties
    XZT = np.where(np.abs(XT) < .3, 0, XT)
    from sklearn.feature_selection import (
        GenericUnivariateSelect,
        f_classif,
        f_regression,
    )
    scaled = XP / XP.max()
    yield from [
        ("StandardScaler alone", lambda: StandardScaler().fit(X), X, XT),
        ("Pipeline of transformers", lambda: P(StandardScaler(), PCA(2)).fit(X), X, XT),
        ("KBinsDiscretizer one-hot (sparse)", lambda: KBinsDiscretizer(4, encode="onehot").fit(X), X, XT),
        ("OneHotEncoder (sparse)", lambda: OneHotEncoder().fit(np.floor(X)), np.floor(X),
         np.clip(np.floor(XT), np.floor(X).min(0), np.floor(X).max(0))),
        ("FeatureUnion weights", lambda: FeatureUnion(
            [("s", StandardScaler()), ("d", "drop"), ("p", PCA(2))],
            transformer_weights={"s": 3.0, "p": .5}).fit(X), X, XT),
        ("GaussianRandomProjection", lambda: GaussianRandomProjection(3, random_state=0).fit(X), X, XT),
        ("SparseRandomProjection", lambda: SparseRandomProjection(3, random_state=0).fit(X), X, XT),
        ("IncrementalPCA whiten", lambda: IncrementalPCA(3, whiten=True).fit(X), X, XT),
        ("MiniBatchSparsePCA", lambda: MiniBatchSparsePCA(3, random_state=0).fit(X), X, XT),
        ("FeatureAgglomeration", lambda: FeatureAgglomeration(3).fit(X), X, XT),
        ("PLSSVD", lambda: PLSSVD(2).fit(X, YM[:, :2]), X, XT),
        ("RBFSampler", lambda: RBFSampler(n_components=20, random_state=0).fit(X), X, XT),
        ("Nystroem rbf", lambda: Nystroem(n_components=20, random_state=0).fit(X), X, XT),
        ("Nystroem poly", lambda: Nystroem("poly", n_components=20, random_state=0).fit(X), X, XT),
        ("SkewedChi2Sampler", lambda: SkewedChi2Sampler(n_components=10, random_state=0).fit(XP),
         XP, XTP),
        ("AdditiveChi2Sampler", lambda: AdditiveChi2Sampler().fit(XP), XP, XTP),
        ("BernoulliRBM", lambda: BernoulliRBM(n_components=4, random_state=0).fit(scaled), scaled,
         XTP / XP.max()),
        ("RandomTreesEmbedding", lambda: RandomTreesEmbedding(
            n_estimators=3, max_depth=3, random_state=0).fit(X), X, XT),
        ("Isomap", lambda: Isomap(n_neighbors=5, n_components=2).fit(X), X, XT),
        ("Isomap manhattan", lambda: Isomap(n_neighbors=6, n_components=3, p=1).fit(X), X, XT),
        ("Isomap chebyshev", lambda: Isomap(n_neighbors=5, metric="chebyshev").fit(X), X, XT),
        ("LocallyLinearEmbedding", lambda: LocallyLinearEmbedding(
            n_neighbors=6, n_components=2, random_state=0).fit(X), X, XT),
        ("LocallyLinearEmbedding modified", lambda: LocallyLinearEmbedding(
            n_neighbors=8, n_components=3, method="modified", random_state=0).fit(X), X, XT),
        ("KNeighborsTransformer distance", lambda: KNeighborsTransformer(n_neighbors=4).fit(X),
         X, XT),
        ("KNeighborsTransformer connectivity", lambda: KNeighborsTransformer(
            n_neighbors=4, mode="connectivity").fit(X), X, XT),
        ("RadiusNeighborsTransformer", lambda: RadiusNeighborsTransformer(radius=2.0).fit(X), X, XT),
        ("RadiusNeighborsTransformer manhattan", lambda: RadiusNeighborsTransformer(
            radius=3, mode="connectivity", metric="manhattan").fit(X), X, XT),
        ("PolynomialCountSketch", lambda: PolynomialCountSketch(
            n_components=20, random_state=0).fit(X), X, XT),
        ("PolynomialCountSketch degree 3", lambda: PolynomialCountSketch(
            degree=3, coef0=1.5, gamma=.7, n_components=15, random_state=0).fit(X), X, XT),
        ("DictionaryLearning threshold", lambda: DictionaryLearning(
            6, transform_algorithm="threshold", transform_alpha=.2, max_iter=30,
            random_state=0).fit(X), X, XT),
        ("MiniBatchDictionaryLearning split_sign", lambda: MiniBatchDictionaryLearning(
            6, transform_algorithm="threshold", split_sign=True, max_iter=10,
            random_state=0).fit(X), X, XT),
        ("SparseCoder positive", lambda: SparseCoder(
            rng.normal(size=(4, D)), transform_algorithm="threshold", transform_alpha=.1,
            positive_code=True), X, XT),
        ("IterativeImputer", lambda: IterativeImputer(random_state=0).fit(XM), XM, XMT),
        ("IterativeImputer indicator, bounds, random order", lambda: IterativeImputer(
            add_indicator=True, min_value=-1, max_value=1, imputation_order="random",
            random_state=0).fit(XM), XM, XMT),
        ("IterativeImputer trees", lambda: IterativeImputer(
            ExtraTreesRegressor(5, max_depth=3, random_state=0), max_iter=3,
            random_state=0).fit(XM), XM, XMT),
        ("IterativeImputer empty column", lambda: IterativeImputer(random_state=0).fit(XE), XE, XMT),
        ("NeighborhoodComponentsAnalysis", lambda: NeighborhoodComponentsAnalysis(2, random_state=0).fit(X, Y3), X, XT),
        ("NeighborhoodComponentsAnalysis full", lambda: NeighborhoodComponentsAnalysis(
            init="identity", max_iter=20, random_state=0).fit(X, Y2), X, XT),
        ("GenericUnivariateSelect k_best", lambda: GenericUnivariateSelect(f_classif, mode="k_best", param=2)
         .fit(X, Y3), X, XT),
        ("GenericUnivariateSelect percentile", lambda: GenericUnivariateSelect(f_regression, mode="percentile",
                                                          param=60).fit(X, YR), X, XT),
        ("GenericUnivariateSelect fpr", lambda: GenericUnivariateSelect(f_classif, mode="fpr", param=.05)
         .fit(X, Y2), X, XT),
        *[(f"FunctionTransformer {name}", lambda f=f, kw=kw, x=x: FunctionTransformer(
            f, kw_args=kw).fit(x), x, xt) for name, f, kw, x, xt in _numpy_functions()],
        ("Isomap radius", lambda: Isomap(n_neighbors=None, radius=3.0).fit(X), X, XT),
        ("Isomap radius manhattan", lambda: Isomap(n_neighbors=None, radius=5.0, p=1,
                                                   n_components=3).fit(X), X, XT),
        ("Isomap radius seuclidean", lambda: Isomap(
            n_neighbors=None, radius=3.0, metric="seuclidean",
            metric_params={"V": X.var(0)}).fit(X), X, XT),
        *[(f"KNeighborsTransformer {name}", lambda m=m, mp=mp: KNeighborsTransformer(
            n_neighbors=4, metric=m, metric_params=mp).fit(X), X, XT)
          for name, m, mp in _scaled_metrics()],
        *[(f"RadiusNeighborsTransformer {name}", lambda m=m, mp=mp: RadiusNeighborsTransformer(
            radius=2.5, metric=m, metric_params=mp).fit(X), X, XT)
          for name, m, mp in _scaled_metrics()],
        ("Isomap cosine", lambda: Isomap(n_neighbors=5, metric="cosine").fit(X), X, XT),
        ("Isomap radius cosine", lambda: Isomap(n_neighbors=None, radius=1.0,
                                                metric="cosine").fit(X), X, XT),
        ("KNeighborsTransformer cosine", lambda: KNeighborsTransformer(
            n_neighbors=4, metric="cosine").fit(X), X, XT),
        ("KNeighborsTransformer cosine connectivity", lambda: KNeighborsTransformer(
            n_neighbors=4, metric="cosine", mode="connectivity").fit(X), X, XT),
        ("RadiusNeighborsTransformer cosine", lambda: RadiusNeighborsTransformer(
            radius=.3, metric="cosine").fit(X), X, XT),
        *[(f"{type(t).__name__} missing_values=0", lambda t=t: t.fit(XI), XI, XIT) for t in (
            SimpleImputer(missing_values=0.0, add_indicator=True),
            SimpleImputer(missing_values=0, strategy="median"),
            IterativeImputer(missing_values=0.0, add_indicator=True, random_state=0))],
        # Not on XI: small integers tie on distance, and which tied rows count
        # as the nearest differs between platforms' sorts.
        ("KNNImputer missing_values=0", lambda: KNNImputer(
            missing_values=0.0, n_neighbors=3).fit(XZ), XZ, XZT),
        *[(f"{name} sparse", lambda make=make: make().fit(XS), XS, XST) for name, make in (
            ("Isomap", lambda: Isomap(n_neighbors=5)),
            ("Isomap radius", lambda: Isomap(n_neighbors=None, radius=3.0)),
            ("KNeighborsTransformer", lambda: KNeighborsTransformer(n_neighbors=4)),
            ("KNeighborsTransformer connectivity", lambda: KNeighborsTransformer(
                n_neighbors=4, mode="connectivity")),
            ("RadiusNeighborsTransformer", lambda: RadiusNeighborsTransformer(radius=2.0)))],
        ("Isomap mahalanobis", lambda: Isomap(n_neighbors=5, metric="mahalanobis",
                                              metric_params={"VI": _VI}).fit(X), X, XT),
        ("IterativeImputer keep_empty_features", lambda: IterativeImputer(
            keep_empty_features=True, random_state=0).fit(XE), XE, XMT),
    ]


_TRANSFORMERS = list(_transformers())


@pytest.mark.parametrize("make,x,xt", [c[1:] for c in _TRANSFORMERS],
                         ids=[c[0] for c in _TRANSFORMERS])
def test_transformer(make, x, xt):
    est = _fit(make)
    _check(est, xt, kind="transform", tol=1e-9)


@pytest.mark.parametrize("mode", ["constant", "linear", "continue", "periodic"])
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("bias", [True, False])
def test_spline_extrapolation(mode, degree, bias):
    """SplineTransformer outside its fitted range, as scikit-learn computes it."""
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import SplineTransformer
    if mode == "linear" and degree <= 1:
        pytest.skip("scikit-learn extrapolates the second feature inconsistently; refused")
    xs = rng.uniform(-1, 2, size=(150, 2))
    p = P(SplineTransformer(n_knots=5, degree=degree, extrapolation=mode, include_bias=bias),
          LinearRegression()).fit(xs, np.sin(xs[:, 0] * 2) + xs[:, 1])
    xt = rng.uniform(-3, 4, size=(60, 2))
    m = rt.load_bytes(omle.to_proto_bytes(from_sklearn(p)))
    np.testing.assert_allclose(np.asarray(m.predict(xt)).ravel(), p.predict(xt), rtol=1e-9,
                               atol=1e-9)


def test_spline_linear_low_degree_several_features_is_refused():
    from sklearn.preprocessing import SplineTransformer
    with pytest.raises(NotImplementedError, match="inconsistently"):
        from_sklearn(SplineTransformer(degree=1, extrapolation="linear").fit(X))


@pytest.mark.parametrize("name", ["IsolationForest", "OneClassSVM", "EllipticEnvelope",
                                  "SGDOneClassSVM", "LocalOutlierFactor"])
def test_anomaly_outputs(name):
    """score_samples, decision_function and predict (+1 inlier, -1 outlier)."""
    from sklearn.covariance import EllipticEnvelope
    from sklearn.ensemble import IsolationForest
    from sklearn.linear_model import SGDOneClassSVM
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.svm import OneClassSVM
    est = {"IsolationForest": lambda: IsolationForest(random_state=0),
           "OneClassSVM": lambda: OneClassSVM(nu=.1),
           "EllipticEnvelope": lambda: EllipticEnvelope(random_state=0),
           "SGDOneClassSVM": lambda: SGDOneClassSVM(random_state=0),
           "LocalOutlierFactor": lambda: LocalOutlierFactor(novelty=True)}[name]().fit(X)
    xt = np.vstack([XT, rng.normal(size=(10, D)) * 4])
    m = from_sklearn(est, X=xt[:20])
    # decision_value is TRANSFORMED_VALUE: two SCORE outputs broke rule 9.4.
    assert omle.validate(m).is_valid, str(omle.validate(m))
    out = _outputs(m, xt)
    np.testing.assert_allclose(out["anomaly_score"].ravel(), est.score_samples(xt), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(out["decision_value"].ravel(), est.decision_function(xt), rtol=1e-9,
                               atol=1e-12)
    np.testing.assert_array_equal(out["prediction"].ravel(), est.predict(xt))


@pytest.mark.parametrize("make,message", [
    (lambda: __import__("sklearn.neighbors", fromlist=["x"]).KNeighborsClassifier(
        metric="mahalanobis", algorithm="brute").fit(X, Y3), "query batch"),
    (lambda: __import__("sklearn.neighbors", fromlist=["x"]).KNeighborsClassifier(
        metric="seuclidean", algorithm="brute").fit(X, Y3), "query batch"),
    (lambda: __import__("sklearn.neighbors", fromlist=["x"]).KNeighborsClassifier(
        weights=lambda d: 1 / (d + 1)).fit(X, Y3), "weights"),
    (lambda: __import__("sklearn.decomposition", fromlist=["x"]).MiniBatchNMF(
        3, random_state=0).fit(XP), "MiniBatchNMF"),
    (lambda: __import__("sklearn.decomposition", fromlist=["x"]).DictionaryLearning(
        3, max_iter=5, random_state=0).fit(X), "omp"),
    (lambda: __import__("sklearn.gaussian_process", fromlist=["x"]).GaussianProcessClassifier(
        __import__("sklearn.gaussian_process.kernels", fromlist=["x"]).Matern(nu=0.7)).fit(X, Y2),
     "Bessel"),
    (lambda: __import__("sklearn.gaussian_process", fromlist=["x"]).GaussianProcessRegressor(
        __import__("sklearn.gaussian_process.kernels", fromlist=["x"]).DotProduct() ** 2).fit(
        X, YR), "power of a DotProduct"),
    (lambda: __import__("sklearn.gaussian_process", fromlist=["x"]).GaussianProcessRegressor(
        __import__("sklearn.gaussian_process.kernels", fromlist=["x"]).RBF()
        * __import__("sklearn.gaussian_process.kernels", fromlist=["x"]).DotProduct()).fit(
        X, YR), "can be negative"),
])
def test_refused(make, message):
    with pytest.raises(NotImplementedError, match=message):
        from_sklearn(_fit(make))


def test_selector_selecting_nothing_is_refused():
    from sklearn.feature_selection import SelectKBest
    est = _fit(lambda: SelectKBest(k=0).fit(X, YR))
    with pytest.raises(ValueError, match="selects no features"):
        from_sklearn(est)


# ── Branches: each way a converter can succeed, and each way it refuses ──────


def _branch_cases():
    import scipy.sparse as sp
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.cluster import Birch
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import (
        StackingClassifier,
        StackingRegressor,
        VotingClassifier,
    )
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
    from sklearn.model_selection import FixedThresholdClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import (
        FunctionTransformer,
        MaxAbsScaler,
        RobustScaler,
        StandardScaler,
    )
    from sklearn.svm import SVC, LinearSVC
    from sklearn.tree import DecisionTreeClassifier
    xs = sp.csr_matrix(np.where(np.abs(X) > .8, X, 0))
    yield from [
        ("TTR identity", lambda: TransformedTargetRegressor(Ridge()).fit(X, YR), X),
        ("TTR StandardScaler", lambda: TransformedTargetRegressor(Ridge(), transformer=StandardScaler()).fit(X, YR), X),
        ("TTR StandardScaler without std", lambda: TransformedTargetRegressor(
            Ridge(), transformer=StandardScaler(with_std=False)).fit(X, YR), X),
        ("TTR RobustScaler", lambda: TransformedTargetRegressor(Ridge(), transformer=RobustScaler()).fit(X, YR), X),
        ("TTR MaxAbsScaler", lambda: TransformedTargetRegressor(Ridge(), transformer=MaxAbsScaler()).fit(X, YR), X),
        ("TTR sqrt", lambda: TransformedTargetRegressor(Ridge(), func=np.sqrt, inverse_func=np.square).fit(X, YPOS), X),
        ("TTR log1p", lambda: TransformedTargetRegressor(Ridge(), transformer=FunctionTransformer(
            np.expm1, np.log1p, check_inverse=False)).fit(X, YPOS), X),
        # PowerTransformer, KBinsDiscretizer, and a Pipeline of transformers,
        # its steps inverted last first.
        ("TTR PowerTransformer", lambda: TransformedTargetRegressor(
            Ridge(), transformer=__import__("sklearn.preprocessing", fromlist=["x"])
            .PowerTransformer()).fit(X, YR), X),
        ("TTR PowerTransformer unstandardized", lambda: TransformedTargetRegressor(
            Ridge(), transformer=__import__("sklearn.preprocessing", fromlist=["x"])
            .PowerTransformer(standardize=False)).fit(X, YR), X),
        ("TTR PowerTransformer box-cox", lambda: TransformedTargetRegressor(
            Ridge(), transformer=__import__("sklearn.preprocessing", fromlist=["x"])
            .PowerTransformer(method="box-cox")).fit(X, YPOS + 0.1), X),
        ("TTR KBinsDiscretizer", lambda: TransformedTargetRegressor(
            Ridge(), transformer=__import__("sklearn.preprocessing", fromlist=["x"])
            .KBinsDiscretizer(n_bins=5, encode="ordinal", quantile_method="averaged_inverted_cdf"),
            check_inverse=False).fit(X, YR), X),
        ("TTR Pipeline", lambda: TransformedTargetRegressor(
            Ridge(), transformer=__import__("sklearn.pipeline", fromlist=["x"]).make_pipeline(
                StandardScaler(), __import__("sklearn.preprocessing", fromlist=["x"])
                .PowerTransformer())).fit(X, YR), X),
        ("TTR Pipeline with a function", lambda: TransformedTargetRegressor(
            Ridge(), transformer=__import__("sklearn.pipeline", fromlist=["x"]).make_pipeline(
                FunctionTransformer(np.log1p, np.expm1), MaxAbsScaler())).fit(X, YPOS), X),
        ("FixedThresholdClassifier auto", lambda: FixedThresholdClassifier(
            LogisticRegression()).fit(X, Y2), X),
        ("FixedThresholdClassifier pos_label 0", lambda: FixedThresholdClassifier(
            LogisticRegression(), threshold=.3, pos_label=0).fit(X, Y2), X),
        # On the decision value: scikit-learn's "auto" for an estimator without
        # predict_proba, negated when the positive class is the first.
        ("FixedThresholdClassifier decision_function", lambda: FixedThresholdClassifier(
            LinearSVC(), threshold=0.2).fit(X, Y2), X),
        ("FixedThresholdClassifier decision_function pos_label 0", lambda: FixedThresholdClassifier(
            LogisticRegression(), response_method="decision_function", threshold=-0.3,
            pos_label=0).fit(X, Y2), X),
        ("TunedThresholdClassifierCV decision_function", lambda: _sk(
            "model_selection", "TunedThresholdClassifierCV")(
            LogisticRegression(), response_method="decision_function", cv=3).fit(X, Y2), X),
        ("Birch without global clustering", lambda: Birch(n_clusters=None, threshold=1.5).fit(X), X),
        ("GPR white noise first", lambda: GaussianProcessRegressor(
            WhiteKernel() + RBF(), random_state=0).fit(X, YR), X),
        ("CalibratedClassifierCV SVC 3 classes", lambda: CalibratedClassifierCV(
            SVC(), cv=3).fit(X, Y3), X),
        ("SVC numeric gamma", lambda: SVC(gamma=.3).fit(X, Y3), X),
        ("SVC sparse", lambda: SVC().fit(xs, Y3), xs.toarray()),
        ("KNN sparse", lambda: KNeighborsClassifier(3).fit(xs, Y3), xs.toarray()),
        ("Stacking decision_function", lambda: StackingClassifier(
            [("svm", LinearSVC()), ("lr", LogisticRegression())]).fit(X, Y3), X),
        ("Stacking decision_function binary", lambda: StackingClassifier(
            [("svm", LinearSVC()), ("lr", LogisticRegression())]).fit(X, Y2), X),
        ("Stacking pipeline member", lambda: StackingClassifier(
            [("p", P(StandardScaler(), LogisticRegression())), ("lr", LogisticRegression())],
            passthrough=True).fit(X, Y2), X),
        ("Stacking regressor passthrough", lambda: StackingRegressor(
            [("a", Ridge()), ("b", P(StandardScaler(), LinearRegression()))],
            passthrough=True).fit(X, YR), X),
        ("Stacking with a dropped member", lambda: StackingClassifier(
            [("a", LogisticRegression()), ("d", "drop"), ("svm", LinearSVC())],
            stack_method="auto").fit(X, Y3), X),
        ("Stacking predict labels", lambda: StackingClassifier(
            [("a", LogisticRegression()), ("t", DecisionTreeClassifier(max_depth=3))],
            stack_method="predict").fit(X, Y3 * 2 + 1), X),
        ("Stacking pipeline member by decision_function", lambda: StackingClassifier(
            [("svm", P(StandardScaler(), LinearSVC())), ("lr", LogisticRegression())])
         .fit(X, Y3), X),
        ("Voting pipeline member", lambda: VotingClassifier(
            [("p", P(StandardScaler(), LogisticRegression())), ("lr", LogisticRegression())],
            voting="soft").fit(X, Y3), X),
    ]


_BRANCHES = list(_branch_cases())


@pytest.mark.parametrize("make,x", [c[1:] for c in _BRANCHES], ids=[c[0] for c in _BRANCHES])
def test_branch(make, x, request):
    _skip_unless_supported(request.node.callspec.id)
    est = _fit(make)
    _check(est, np.vstack([x[:40], x[-5:]]) if not hasattr(x, "toarray") else x, tol=1e-8)


def _transformer_branches():
    from sklearn.cluster import Birch, BisectingKMeans, KMeans, MiniBatchKMeans
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.manifold import Isomap
    from sklearn.neighbors import (
        KNeighborsTransformer,
        RadiusNeighborsTransformer,
    )
    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import (
        MinMaxScaler,
        PolynomialFeatures,
        StandardScaler,
        TargetEncoder,
    )
    x1 = X[:, :1]
    cat = np.floor(np.clip(X[:, :2], -1.5, 1.4)) + 2          # small integer categories
    yield from [
        ("ColumnTransformer with pipelines, passthrough, drop", lambda: ColumnTransformer([
            ("num", P(SimpleImputer(), StandardScaler()), [0, 1]),
            ("pca", P(SimpleImputer(strategy="median"), MinMaxScaler(), PCA(1)), [2, 3]),
            ("keep", "passthrough", [4])]).fit(XM), XM, XMT),
        ("ColumnTransformer remainder passthrough", lambda: ColumnTransformer(
            [("s", StandardScaler(), [0]), ("d", "drop", [1])],
            remainder="passthrough").fit(X), X, XT),
        ("FeatureUnion with a pipeline", lambda: FeatureUnion(
            [("p", P(StandardScaler(), PCA(2))), ("m", MinMaxScaler())]).fit(X), X, XT),
        ("FeatureUnion one branch", lambda: FeatureUnion(
            [("p", P(StandardScaler(), PCA(2))), ("d", "drop")]).fit(X), X, XT),
        ("Pipeline ending in a pipeline", lambda: P(StandardScaler(), P(MinMaxScaler(), PCA(2)))
         .fit(X), X, XT),
        ("PolynomialFeatures degree range", lambda: PolynomialFeatures((2, 3)).fit(X), X, XT),
        ("TargetEncoder continuous", lambda: TargetEncoder(random_state=0).fit(cat, YR), cat, cat),
        ("TargetEncoder multiclass", lambda: TargetEncoder(random_state=0).fit(cat, Y3), cat, cat),
        ("ColumnTransformer empty group, numpy columns", lambda: ColumnTransformer([
            ("none", StandardScaler(), []), ("s", StandardScaler(), np.array([0, 2])),
            ("m", MinMaxScaler(), [1])]).fit(X), X, XT),
        ("FeatureUnion with KMeans distances", lambda: FeatureUnion(
            [("s", StandardScaler()), ("k", P(StandardScaler(), KMeans(3, n_init=1, random_state=0)))])
         .fit(X), X, XT),
        ("MiniBatchKMeans transform", lambda: FeatureUnion([("m", MiniBatchKMeans(
            4, n_init=1, random_state=0))]).fit(X), X, XT),
        ("BisectingKMeans transform", lambda: FeatureUnion(
            [("b", BisectingKMeans(3, random_state=0))]).fit(X), X, XT),
        ("Birch transform", lambda: FeatureUnion([("b", Birch(n_clusters=3))]).fit(X), X, XT),
        ("KMeans one feature", lambda: FeatureUnion(
            [("k", KMeans(2, n_init=1, random_state=0))]).fit(x1), x1, XT[:, :1]),
        ("Isomap minkowski p=3", lambda: Isomap(n_neighbors=5, p=3).fit(X), X, XT),
        ("KNeighborsTransformer one feature, chebyshev", lambda: KNeighborsTransformer(
            n_neighbors=3, metric="chebyshev").fit(x1), x1, XT[:, :1]),
        ("RadiusNeighborsTransformer one feature", lambda: RadiusNeighborsTransformer(
            radius=.3).fit(x1), x1, XT[:, :1]),
        ("RadiusNeighborsTransformer minkowski p=3", lambda: RadiusNeighborsTransformer(
            radius=2, p=3).fit(X), X, XT),
        ("RadiusNeighborsTransformer chebyshev", lambda: RadiusNeighborsTransformer(
            radius=1.5, metric="chebyshev").fit(X), X, XT),
    ]


_TBRANCHES = list(_transformer_branches())


@pytest.mark.parametrize("make,x,xt", [c[1:] for c in _TBRANCHES], ids=[c[0] for c in _TBRANCHES])
def test_transformer_branch(make, x, xt, request):
    _skip_unless_supported(request.node.callspec.id)
    _check(_fit(make), xt, kind="transform", tol=1e-9)


def _sk(module, name):
    return getattr(__import__(f"sklearn.{module}", fromlist=[name]), name)


_REFUSED = [
    ("search without refit", lambda: _sk("model_selection", "GridSearchCV")(
        _sk("linear_model", "Ridge")(), {"alpha": [1, 2]}, refit=False).fit(X, YR), "refit"),
    ("TTR unknown inverse", lambda: _sk("compose", "TransformedTargetRegressor")(
        _sk("linear_model", "Ridge")(), func=np.cbrt, inverse_func=lambda v: v ** 3,
        check_inverse=False).fit(X, YR), "inverse_func"),
    ("KernelRidge chi2 kernel with a callable", lambda: _sk("kernel_ridge", "KernelRidge")(
        kernel=lambda a, b: float(a @ b)).fit(X[:20], YR[:20]), "kernel"),
    ("SimpleImputer string marker", lambda: _sk("impute", "SimpleImputer")(
        missing_values="?", strategy="most_frequent").fit(
        np.array([["a", "?"], ["b", "c"], ["a", "c"]], dtype=object)), "missing_values"),
    ("Isomap cosine with a zero training row", lambda: _sk("manifold", "Isomap")(
        n_neighbors=2, metric="cosine").fit(np.vstack([X[:10], np.zeros((1, D))])), "all-zero"),
    ("FunctionTransformer kw_args", lambda: _sk("preprocessing", "FunctionTransformer")(
        np.power, kw_args={"x2": 2}).fit(X), "power"),
    ("FunctionTransformer log with kw_args", lambda: _sk("preprocessing", "FunctionTransformer")(
        np.log, kw_args={"where": True}).fit(XP), "kw_args"),
    ("FunctionTransformer clip array bounds", lambda: _sk("preprocessing", "FunctionTransformer")(
        np.clip, kw_args={"a_min": np.zeros(D), "a_max": 1}).fit(X), "scalar bounds"),
    ("TTR inverse_func not numpy", lambda: _sk("compose", "TransformedTargetRegressor")(
        _sk("linear_model", "Ridge")(), func=np.log, inverse_func=lambda y: np.exp(y),
        check_inverse=False).fit(X, YPOS), "inverse_func"),
    ("ClassifierChain predict_proba chain", lambda: _sk("multioutput", "ClassifierChain")(
        _sk("linear_model", "LogisticRegression")(), chain_method="predict_proba").fit(
        X, np.column_stack([Y2, Y3])), "chain_method"),
    ("LocalOutlierFactor chebyshev", lambda: _sk("neighbors", "LocalOutlierFactor")(
        novelty=True, metric="chebyshev").fit(X), "chebyshev"),
    ("DummyClassifier random", lambda: _sk("dummy", "DummyClassifier")(
        strategy="stratified").fit(X, Y3), "random"),
    ("LabelSpreading callable kernel", lambda: _sk("semi_supervised", "LabelSpreading")(
        kernel=lambda a, b: a @ b.T).fit(X, YSEMI), "callable"),
    *([] if SKLEARN_1_10 else [
        ("calibrated SVC with probabilities", lambda: _sk("calibration", "CalibratedClassifierCV")(
            _sk("svm", "SVC")(probability=True, random_state=0), cv=2).fit(X, Y3),
         "probability")]),
    ("FeatureAgglomeration median", lambda: _sk("cluster", "FeatureAgglomeration")(
        2, pooling_func=np.median).fit(X), "pooling_func"),
    ("LDA lsqr transform", lambda: P(_sk("discriminant_analysis", "LinearDiscriminantAnalysis")(
        solver="lsqr"), _sk("linear_model", "LogisticRegression")()).fit(X, Y3), "lsqr"),
    ("PolynomialCountSketch too large", lambda: _sk("kernel_approximation", "PolynomialCountSketch")(
        degree=4, n_components=8, random_state=0).fit(rng.normal(size=(5, 60))), "tuples"),
    ("IterativeImputer sample_posterior", lambda: _sk("impute", "IterativeImputer")(
        sample_posterior=True, random_state=0).fit(XM), "sample_posterior"),
    ("KNeighborsTransformer mahalanobis, no VI", lambda: _sk("neighbors", "KNeighborsTransformer")(
        metric="mahalanobis", algorithm="brute").fit(X), "query batch"),
    ("KNeighborsTransformer sparse, too wide", lambda: _sk("neighbors", "KNeighborsTransformer")(
        ).fit(__import__("scipy.sparse", fromlist=["x"]).random(
            10, 2_000_000, density=1e-6, format="csr", random_state=0)), "stored dense"),
    ("KNN weights for chebyshev", lambda: _sk("neighbors", "KNeighborsRegressor")(
        metric="chebyshev", metric_params={"w": np.ones(D)}, algorithm="brute").fit(X, YR), "w"),
]


@pytest.mark.parametrize("make,message", [c[1:] for c in _REFUSED], ids=[c[0] for c in _REFUSED])
def test_branch_refused(make, message):
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    with pytest.raises(NotImplementedError, match=message):
        from_sklearn(_fit(make))


def test_more_neighbours_than_training_points():
    from sklearn.neighbors import KNeighborsTransformer
    with pytest.raises(ValueError, match="neighbours of"):
        from_sklearn(KNeighborsTransformer(n_neighbors=5).fit(X[:4]))


def test_pipeline_step_without_transform_is_refused():
    """In a FeatureUnion scikit-learn calls each step's transform: a step with
    no transform converter raises rather than converting its predict."""
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.pipeline import FeatureUnion

    class Halve(TransformerMixin, BaseEstimator):
        def fit(self, x, y=None):
            return self

        def transform(self, x):
            return x / 2

    fu = _fit(lambda: FeatureUnion([("n", P(Halve()))]).fit(X, Y3))
    with pytest.raises(NotImplementedError, match="Halve"):
        from_sklearn(fu)


def test_dataframe_with_strings_and_several_passthrough_columns():
    """Per-column inputs: a string column one-hot encoded, two numeric
    columns passed through, as the model's own inputs."""
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder
    df = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": np.where(X[:, 2] > 0, "hi", "lo")})
    est = P(ColumnTransformer([("cat", OneHotEncoder(), ["c"]), ("num", "passthrough", ["a", "b"])]),
            LogisticRegression()).fit(df, Y2)
    ir = from_sklearn(est, X=df.head(20))
    m = rt.load_bytes(omle.to_proto_bytes(ir))
    np.testing.assert_allclose(np.asarray(m.predict_proba(df)), est.predict_proba(df),
                               rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("out_of_bounds", ["nan", "clip", "raise"])
@pytest.mark.parametrize("increasing", [True, False, "auto"])
def test_isotonic_regression(out_of_bounds, increasing):
    """Fitted on X[:, 0]; scored on points inside the range, on the breakpoints
    themselves and beyond both ends, where out_of_bounds decides the answer."""
    if out_of_bounds != "clip" and not _runtime_keeps_isotonic_ends():
        pytest.skip("the installed omle-runtime returns missing at the end breakpoints")
    from sklearn.isotonic import IsotonicRegression
    y = (YR if increasing is not False else -YR)
    est = IsotonicRegression(out_of_bounds=out_of_bounds, increasing=increasing).fit(X[:, 0], y)
    lo, hi = X[:, 0].min(), X[:, 0].max()
    x = np.concatenate([XT[:, 0], est.X_thresholds_, [lo - 1, hi + 1, lo, hi]])[:, None]
    ir = from_sklearn(est, X=X[:20, :1])
    got = _outputs(ir, x)["y_pred"].reshape(-1)
    inside = (x[:, 0] >= lo) & (x[:, 0] <= hi)
    np.testing.assert_allclose(got[inside], est.predict(x[inside, 0]), rtol=1e-9, atol=1e-9)
    if out_of_bounds == "clip":
        np.testing.assert_allclose(got[~inside], est.predict(x[~inside, 0]), rtol=1e-9)
    else:                      # 'raise' cannot raise in a model: missing, as 'nan'
        assert np.isnan(got[~inside]).all()


@pytest.mark.parametrize("init", ["linear", "logistic", "logistic multiclass", "pipeline"])
def test_gradient_boosting_init_estimator(init):
    """An init estimator: its prediction (classifiers: the link of its
    probabilities) starts the boosted sum. scikit-learn fits and runs it on
    float32 X, so a linear init's own arithmetic rounds in float32."""
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        GradientBoostingRegressor,
    )
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.preprocessing import StandardScaler
    est = _fit({
        "linear": lambda: GradientBoostingRegressor(init=LinearRegression(), n_estimators=10,
                                                    random_state=0).fit(X, YR),
        "logistic": lambda: GradientBoostingClassifier(
            init=LogisticRegression(), loss="exponential", n_estimators=10,
            random_state=0).fit(X, Y2),
        "logistic multiclass": lambda: GradientBoostingClassifier(
            init=LogisticRegression(), n_estimators=10, random_state=0).fit(X, Y3),
        "pipeline": lambda: GradientBoostingClassifier(
            init=P(StandardScaler(), LogisticRegression()), n_estimators=10,
            random_state=0).fit(X, Y3),
    }[init])
    _check(est, tol=1e-6)


@pytest.mark.parametrize("make", [
    lambda: __import__("sklearn.multioutput", fromlist=["x"]).MultiOutputClassifier(
        __import__("sklearn.linear_model", fromlist=["x"]).LogisticRegression()),
    lambda: __import__("sklearn.multioutput", fromlist=["x"]).ClassifierChain(
        __import__("sklearn.linear_model", fromlist=["x"]).LogisticRegression()),
    lambda: __import__("sklearn.multioutput", fromlist=["x"]).ClassifierChain(
        __import__("sklearn.linear_model", fromlist=["x"]).LogisticRegression(), order=[2, 0, 1]),
    lambda: __import__("sklearn.dummy", fromlist=["x"]).DummyClassifier(
        strategy="constant", constant=[7, 4, 3]),
], ids=["MultiOutputClassifier", "ClassifierChain", "ClassifierChain order", "DummyClassifier"])
def test_several_outputs_with_labels_other_than_indices(make):
    """y_pred holds each output's class index; a chain feeds the next link
    the label itself, as scikit-learn does."""
    y = np.column_stack([Y2 * 5 + 2, Y2[::-1] * 3 + 1, Y3 * 2 - 1])
    est = _fit(lambda: make().fit(X, y))
    ir = from_sklearn(est, X=XT[:20])
    out = _outputs(ir, XT)
    classes = [np.unique(y[:, j]) for j in range(3)]
    want = np.column_stack([np.searchsorted(classes[j], est.predict(XT)[:, j]) for j in range(3)])
    np.testing.assert_array_equal(out["y_pred"].reshape(want.shape), want)


@pytest.mark.parametrize("name,metric,params", _scaled_metrics(), ids=[m[0] for m in _scaled_metrics()])
def test_local_outlier_factor_scaled_metric(name, metric, params):
    from sklearn.neighbors import LocalOutlierFactor
    est = _fit(lambda: LocalOutlierFactor(novelty=True, metric=metric,
                                          metric_params=params).fit(X))
    xt = np.vstack([XT, rng.normal(size=(10, D)) * 4])
    out = _outputs(from_sklearn(est, X=xt[:20]), xt)
    np.testing.assert_allclose(out["decision_value"].ravel(), est.decision_function(xt), rtol=1e-9,
                               atol=1e-12)


@pytest.mark.parametrize("kernel,gamma", [("chi2", 1.0), ("chi2", .3), ("additive_chi2", None)])
def test_kernel_ridge_chi2(kernel, gamma):
    """The chi2 kernels take non-negative features. (scikit-learn's own fit
    fails for KernelRidge(kernel='chi2') with gamma None.)"""
    from sklearn.kernel_ridge import KernelRidge
    xt = np.vstack([XTP, np.zeros((1, D))])          # a zero row: terms with x + y = 0
    est = _fit(lambda: KernelRidge(kernel=kernel, alpha=.5, gamma=gamma).fit(XP, YM))
    _check(est, xt, tol=1e-9)


def test_gaussian_process_exp_sine_squared():
    """A periodic kernel over one feature (over several its euclidean form
    is not positive definite)."""
    from sklearn.gaussian_process import (
        GaussianProcessClassifier,
        GaussianProcessRegressor,
    )
    from sklearn.gaussian_process.kernels import ConstantKernel as C
    from sklearn.gaussian_process.kernels import ExpSineSquared, WhiteKernel
    kernel = C(1.0) * ExpSineSquared(periodicity=3.0) + WhiteKernel(.1)
    _check(_fit(lambda: GaussianProcessRegressor(kernel, random_state=0).fit(X[:, :1], YR)),
           XT[:, :1], tol=1e-9)
    _check(_fit(lambda: GaussianProcessClassifier(kernel, random_state=0).fit(X[:, :1], Y2)),
           XT[:, :1], tol=1e-9)


@pytest.mark.parametrize("y", [Y2, Y3], ids=["binary", "3 classes"])
@pytest.mark.parametrize("name", ["RidgeClassifier", "RidgeClassifierCV", "Perceptron",
                                  "SGDClassifier", "PassiveAggressiveClassifier"])
def test_classifier_without_probabilities(name, y):
    """No predict_proba, so no probability output: the label and the decision
    function (decision_value, a SCORE), both checked by the embedded cases.
    A sigmoid or softmax of the decision values used to be declared as y_prob."""
    import sklearn.linear_model as lm
    if not hasattr(lm, name):  # PassiveAggressiveClassifier: removed in 1.10
        pytest.skip(f"this scikit-learn has no {name}")
    est = getattr(lm, name)(**({} if name.startswith("Ridge") else {"random_state": 0})).fit(X, y)
    assert not hasattr(est, "predict_proba")
    ir = from_sklearn(est, X=XT)
    assert [(o.name, o.role) for o in ir.outputs] == [
        ("y_pred", omle.OutputRole.PREDICTION), ("decision_value", omle.OutputRole.SCORE)]
    assert omle.validate(ir).is_valid, str(omle.validate(ir))
    case = ir.verification.cases[0]
    assert {r.id.split("_", 1)[1] for r in case.expected_outputs} == {"y_pred", "decision_value"}
    out = _outputs(ir, XT)                       # loading runs the embedded cases
    np.testing.assert_array_equal(out["y_pred"].ravel(), est.predict(XT))
    want = est.decision_function(XT)
    np.testing.assert_allclose(out["decision_value"].reshape(want.shape), want,
                               rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("y", [Y2, Y3], ids=["binary", "3 classes"])
@pytest.mark.parametrize("loss", ["log_loss", "modified_huber"])
def test_sgd_classifier_probabilities(loss, y):
    """predict_proba as scikit-learn computes it: modified_huber is (clip(d, -1,
    1) + 1) / 2 normalized (MODIFIED_HUBER), and log_loss over more than two
    classes a sigmoid per class normalized (SIGMOID_NORMALIZED). Both were a
    sigmoid or a softmax; the binary modified_huber failed its own embedded
    verification. The label is predict's (the largest decision value)."""
    from sklearn.linear_model import SGDClassifier
    est = SGDClassifier(loss=loss, random_state=0).fit(X, y)
    ir = from_sklearn(est, X=XT)
    pt = next(n.linear.post_transform for n in ir.nodes if n.op == "Linear")
    want_pt = ("MODIFIED_HUBER" if loss == "modified_huber" else
               "SIGMOID" if len(est.classes_) == 2 else "SIGMOID_NORMALIZED")
    assert pt.name == want_pt
    out = _outputs(ir, XT)                       # loading runs the embedded cases
    np.testing.assert_array_equal(out["y_pred"].ravel(), est.predict(XT))
    np.testing.assert_allclose(out["y_prob"], est.predict_proba(XT), rtol=1e-9, atol=1e-12)


def test_multioutput_classifier_keeps_each_outputs_labels_and_probabilities():
    """A target per output, its own classes (strings and numbers alike), and
    each output's probabilities when their class counts differ."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.multioutput import MultiOutputClassifier
    y = np.column_stack([np.where(X[:, 0] > 0, "yes", "no"),
                         np.digitize(X[:, 1], [-0.5, 0.5]) * 10])
    est = MultiOutputClassifier(LogisticRegression()).fit(X, y)
    ir = from_sklearn(est, X=XT[:20])
    assert omle.validate(ir).is_valid, str(omle.validate(ir))
    assert [[(s.string_value if s.string_value is not None else s.int_value)
             for s in t.class_labels] for t in ir.targets] == [["no", "yes"], ["0", "10", "20"]]
    out = _outputs(ir, XT)
    for j, (classes, proba) in enumerate(zip([e.classes_ for e in est.estimators_],
                                             est.predict_proba(XT), strict=True)):
        np.testing.assert_allclose(out[f"y_prob_{j}"], proba, rtol=1e-9, atol=1e-9)
        np.testing.assert_array_equal(classes[out["y_pred"][:, j].astype(int)],
                                      est.predict(XT)[:, j])


@pytest.mark.parametrize("wrap", ["pipeline", "calibrated"])
def test_catboost_with_cat_features_inside_sklearn(wrap):
    """Native cat_features: from_catboost's encoders, in a pipeline or under a
    meta-estimator. (scikit-learn cannot clone a CatBoost model with
    cat_features, so a meta-estimator holds a fitted one, FrozenEstimator.)"""
    pytest.importorskip("catboost")
    import pandas as pd
    from catboost import CatBoostClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import make_pipeline
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "c": rng.choice(["a", "b", "z"], 300),
                       "d": rng.choice(["p", "q"], 300)})
    y = ((df.x > 0) ^ (df.c == "b") ^ (df.d == "q")).astype(int)
    est = make_pipeline(CatBoostClassifier(iterations=15, depth=3, verbose=0,
                                           cat_features=["c", "d"], random_seed=1)).fit(df, y)
    if wrap == "calibrated":
        from sklearn.frozen import FrozenEstimator
        est = CalibratedClassifierCV(FrozenEstimator(est[-1])).fit(df, y)
    from omle_convert import to_omle
    ir = to_omle(est, X=df.head(40))        # checks the verification cases in omle-runtime
    assert omle.validate(ir).is_valid, str(omle.validate(ir))



@pytest.mark.parametrize("kernel", ["product", "power"])
def test_gaussian_process_white_noise_in_a_product_or_power(kernel):
    """White noise is 0 between a new row and the training rows, and so is a
    product or power of it."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import (
        RBF,
        ConstantKernel,
        WhiteKernel,
    )
    k = (RBF(1.0) + ConstantKernel(0.5) * WhiteKernel(0.3) if kernel == "product"
         else RBF(1.0) + WhiteKernel(0.3) ** 2)
    _check(_fit(lambda: GaussianProcessRegressor(k, random_state=0).fit(X, YR)), tol=1e-8)


@pytest.mark.parametrize("make", [
    lambda: __import__("sklearn.neighbors", fromlist=["x"]).KNeighborsClassifier(
        5, metric="haversine"),
    lambda: __import__("sklearn.neighbors", fromlist=["x"]).KNeighborsClassifier(
        4, metric="haversine", weights="distance"),
    lambda: __import__("sklearn.neighbors", fromlist=["x"]).KNeighborsRegressor(
        3, metric="haversine", weights="distance"),
    lambda: __import__("sklearn.neighbors", fromlist=["x"]).RadiusNeighborsRegressor(
        0.6, metric="haversine"),
])
def test_knn_haversine(make):
    """omle.ml 0.5's haversine: [latitude, longitude] in radians."""
    rng = np.random.default_rng(3)
    pts = np.column_stack([rng.uniform(-1.4, 1.4, 60), rng.uniform(-3.1, 3.1, 60)])
    est = make()
    y = ((pts[:, 0] > 0).astype(int) + (pts[:, 1] > 1) if "Classifier" in type(est).__name__
         else np.sin(pts[:, 0]) + pts[:, 1])
    est.fit(pts, y)
    q = np.column_stack([rng.uniform(-1.4, 1.4, 40), rng.uniform(-3.1, 3.1, 40)])
    _check(est, q)


@pytest.mark.parametrize("make", [
    lambda: __import__("sklearn.neighbors", fromlist=["x"]).KNeighborsTransformer(
        n_neighbors=4, metric="haversine"),
    lambda: __import__("sklearn.neighbors", fromlist=["x"]).KNeighborsTransformer(
        n_neighbors=3, metric="haversine", mode="connectivity"),
    lambda: __import__("sklearn.neighbors", fromlist=["x"]).RadiusNeighborsTransformer(
        radius=0.5, metric="haversine"),
    lambda: __import__("sklearn.neighbors", fromlist=["x"]).RadiusNeighborsTransformer(
        radius=0.7, metric="haversine", mode="connectivity"),
    lambda: __import__("sklearn.manifold", fromlist=["x"]).Isomap(
        n_neighbors=6, n_components=2, metric="haversine"),
], ids=["KNeighborsTransformer", "KNeighborsTransformer connectivity", "RadiusNeighborsTransformer",
        "RadiusNeighborsTransformer connectivity", "Isomap"])
def test_neighbor_graphs_haversine(make):
    """Haversine in the neighbour-graph estimators, [latitude, longitude] in radians."""
    rng = np.random.default_rng(3)
    pts = np.column_stack([rng.uniform(-1.3, 1.3, 50), rng.uniform(-3.0, 3.0, 50)])
    q = np.column_stack([rng.uniform(-1.3, 1.3, 20), rng.uniform(-3.0, 3.0, 20)])
    est = make().fit(pts)
    _check(est, q, kind="transform", tol=1e-12)
