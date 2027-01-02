"""Spark inference settings the converter used to ignore, giving a model that
converts but predicts differently from Spark (docs/spark.md, Known gaps).

Each case fits a pipeline, scores it with Spark and with omle-runtime, and
compares the two.
"""
import pytest

try:
    import pyspark.ml.classification as C
    import pyspark.ml.clustering as CL
    import pyspark.ml.feature as F
    import pyspark.ml.regression as R
    HAS_PYSPARK = True
except ImportError:
    HAS_PYSPARK = False

pytestmark = pytest.mark.skipif(not HAS_PYSPARK, reason="pyspark not installed")

import numpy as np

from omle_convert.spark import from_spark
from omle_convert.spark._reader import _to_matrix

FEATURES = ["a", "b", "c"]


def _frame(n_classes, n=300, nonnegative=False):
    import pandas as pd
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 3))
    if nonnegative:
        X = np.round(np.abs(X) * 3)
    score = X @ [1.0, -0.7, 0.4] + rng.normal(size=n) * 0.8
    if nonnegative:
        score = X @ [1.0, -0.7, 0.4] - 0.5 + rng.normal(size=n) * 0.8
    label = (score > 0) if n_classes == 2 else np.digitize(score, [-0.6, 0.6])
    df = pd.DataFrame(X, columns=FEATURES)
    df["label"] = label.astype(float)
    return df


def _fit(spark, tmp_path, df, est, features=FEATURES):
    from pyspark.ml import Pipeline
    pipe = Pipeline(stages=[F.VectorAssembler(inputCols=features, outputCol="features"),
                            est]).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    return pipe


def _runtime(path, **kw):
    """The converted model, which must be valid, loaded into omle-runtime."""
    import omle
    omr = pytest.importorskip("omle_runtime")
    from omle.proto.convert import ir_to_proto
    ir = from_spark(str(path), **kw)
    result = omle.validate(ir)
    assert result.is_valid, str(result)
    return omr.load_bytes(ir_to_proto(ir).SerializeToString())


def _matches(spark, tmp_path, df, est, proba=True):
    """Spark's predictions, and probabilities when it has them, against the
    converted model's, on the training rows (many sit near a threshold)."""
    pipe = _fit(spark, tmp_path, df, est)
    test = df[FEATURES]
    rows = pipe.transform(spark.createDataFrame(test)).collect()
    model = _runtime(tmp_path / "pipe")
    np.testing.assert_array_equal(np.asarray(model.predict(test)).ravel(),
                                  [r["prediction"] for r in rows])
    if proba:
        np.testing.assert_allclose(model.predict_proba(test),
                                   [r["probability"].toArray() for r in rows],
                                   rtol=1e-9, atol=1e-9)
    return rows


# ── Classification thresholds ─────────────────────────────────────────────────

def _thresholds_differ(rows, n_classes):
    """The thresholds must change some prediction, or the test proves nothing."""
    probs = np.array([r["probability"].toArray() for r in rows])
    assert (probs.argmax(axis=1) != [r["prediction"] for r in rows]).any()


@pytest.mark.parametrize("params", [
    {"threshold": 0.3}, {"threshold": 0.8}, {"thresholds": [0.7, 0.3]}],
    ids=["threshold-0.3", "threshold-0.8", "thresholds"])
def test_binary_logistic_regression_threshold(spark, tmp_path, params):
    rows = _matches(spark, tmp_path, _frame(2), C.LogisticRegression(maxIter=50, **params))
    _thresholds_differ(rows, 2)


def test_multiclass_logistic_regression_thresholds(spark, tmp_path):
    rows = _matches(spark, tmp_path, _frame(3),
                    C.LogisticRegression(maxIter=50, thresholds=[0.2, 0.5, 0.3]))
    _thresholds_differ(rows, 3)


@pytest.mark.parametrize("threshold", [0.5, -0.5])
def test_linear_svc_threshold(spark, tmp_path, threshold):
    df = _frame(2)
    pipe = _fit(spark, tmp_path, df, C.LinearSVC(maxIter=50, threshold=threshold))
    rows = pipe.transform(spark.createDataFrame(df[FEATURES])).collect()
    got = np.asarray(_runtime(tmp_path / "pipe").predict(df[FEATURES])).ravel()
    want = [r["prediction"] for r in rows]
    np.testing.assert_array_equal(got, want)
    margins = np.array([r["rawPrediction"][1] for r in rows])
    assert ((margins > 0) != np.asarray(want, bool)).any()


def _classifiers(n_classes):
    """name -> an unfitted classifier; PySpark's constructors do not all take
    thresholds, so it is set after."""
    hidden = [3, 5, n_classes]
    cases = {
        "DecisionTreeClassifier": lambda: C.DecisionTreeClassifier(maxDepth=4, seed=1),
        "RandomForestClassifier": lambda: C.RandomForestClassifier(numTrees=5, maxDepth=4, seed=1),
        "NaiveBayes": lambda: C.NaiveBayes(modelType="gaussian"),
        "MultilayerPerceptronClassifier": lambda: C.MultilayerPerceptronClassifier(
            layers=hidden, maxIter=100, seed=1),
    }
    if n_classes == 2:
        cases["GBTClassifier"] = lambda: C.GBTClassifier(maxIter=5, maxDepth=3, seed=1)
        cases["FMClassifier"] = lambda: C.FMClassifier(factorSize=2, maxIter=50, seed=1)
    return cases


@pytest.mark.parametrize("n_classes, thresholds", [(2, [0.75, 0.25]), (3, [0.1, 0.8, 0.1])],
                         ids=["binary", "3-class"])
@pytest.mark.parametrize("name", ["DecisionTreeClassifier", "RandomForestClassifier", "NaiveBayes",
                                  "MultilayerPerceptronClassifier", "GBTClassifier", "FMClassifier"])
def test_classifier_thresholds(spark, tmp_path, name, n_classes, thresholds):
    make = _classifiers(n_classes).get(name)
    if make is None:
        pytest.skip(f"{name} is binary only")
    rows = _matches(spark, tmp_path, _frame(n_classes), make().setThresholds(thresholds))
    _thresholds_differ(rows, n_classes)


def test_a_zero_threshold_is_refused(spark, tmp_path):
    """Spark reads a zero threshold as an infinite scaled probability, so that
    class always wins; the converter refuses it rather than guess."""
    _fit(spark, tmp_path, _frame(3), C.LogisticRegression(maxIter=10, thresholds=[0.5, 0.0, 0.5]))
    with pytest.raises(NotImplementedError, match="zero threshold"):
        from_spark(str(tmp_path / "pipe"))


# ── Other inference parameters ────────────────────────────────────────────────

def test_kmeans_cosine(spark, tmp_path):
    """Rows of very different lengths, which cosine distance ignores and
    euclidean does not."""
    df = _frame(2)
    df[FEATURES] = df[FEATURES].to_numpy() * np.random.default_rng(2).uniform(0.05, 20, (len(df), 1))
    pipe = _fit(spark, tmp_path, df.drop(columns="label"),
                CL.KMeans(k=4, seed=1, distanceMeasure="cosine"))
    want = [r["prediction"] for r in pipe.transform(spark.createDataFrame(df[FEATURES])).collect()]
    got = np.asarray(_runtime(tmp_path / "pipe").predict(df[FEATURES])).ravel()
    np.testing.assert_array_equal(got, want)


def test_complement_naive_bayes(spark, tmp_path):
    df = _frame(3, nonnegative=True)
    _matches(spark, tmp_path, df, C.NaiveBayes(modelType="complement"))


@pytest.mark.parametrize("feature_index", [0, 2])
def test_isotonic_regression_feature_index(spark, tmp_path, feature_index):
    df = _frame(2).assign(label=lambda d: np.tanh(d.c) + d.a * 0.1)
    pipe = _fit(spark, tmp_path, df, R.IsotonicRegression(featureIndex=feature_index))
    want = [r["prediction"] for r in pipe.transform(spark.createDataFrame(df[FEATURES])).collect()]
    got = np.asarray(_runtime(tmp_path / "pipe").predict(df[FEATURES])).ravel()
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_sparse_coefficient_matrix(spark, tmp_path):
    """A strong L1 penalty leaves mostly zeros, which Spark saves as a
    SparseMatrix."""
    import pandas as pd
    rng = np.random.default_rng(0)
    cols = [f"f{i}" for i in range(12)]
    X = rng.normal(size=(300, 12))
    df = pd.DataFrame(X, columns=cols)
    df["label"] = np.digitize(X[:, 0] - X[:, 1], [-0.5, 0.5]).astype(float)
    from pyspark.ml import Pipeline
    pipe = Pipeline(stages=[
        F.VectorAssembler(inputCols=cols, outputCol="features"),
        C.LogisticRegression(maxIter=100, regParam=0.2, elasticNetParam=1.0)]).fit(
            spark.createDataFrame(df))
    assert len(pipe.stages[-1].coefficientMatrix.values) < 12 * 3   # a SparseMatrix
    pipe.save(str(tmp_path / "pipe"))
    rows = pipe.transform(spark.createDataFrame(df[cols])).collect()
    model = _runtime(tmp_path / "pipe")
    np.testing.assert_array_equal(np.asarray(model.predict(df[cols])).ravel(),
                                  [r["prediction"] for r in rows])
    np.testing.assert_allclose(model.predict_proba(df[cols]),
                               [r["probability"].toArray() for r in rows], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("transposed", [False, True])
def test_sparse_matrix_struct(transposed):
    want = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]])
    if not transposed:   # compressed sparse column
        m = {"type": 0, "numRows": 2, "numCols": 3, "colPtrs": [0, 1, 1, 3],
             "rowIndices": [0, 0, 1], "values": [1.0, 2.0, 3.0], "isTransposed": False}
    else:                # compressed sparse row
        m = {"type": 0, "numRows": 2, "numCols": 3, "colPtrs": [0, 2, 3],
             "rowIndices": [0, 2, 2], "values": [1.0, 2.0, 3.0], "isTransposed": True}
    np.testing.assert_array_equal(_to_matrix(m), want)


@pytest.mark.parametrize("make", [
    lambda: C.LogisticRegression(maxIter=20),
    lambda: C.GBTClassifier(maxIter=5, maxDepth=3, seed=1),
    lambda: C.RandomForestClassifier(numTrees=5, maxDepth=4, seed=1),
    lambda: C.LinearSVC(maxIter=20),
], ids=["LogisticRegression", "GBTClassifier", "RandomForestClassifier", "LinearSVC"])
def test_one_vs_rest(spark, tmp_path, make):
    """Spark picks the class whose binary model has the largest rawPrediction(1)."""
    df = _frame(3)
    pipe = _fit(spark, tmp_path, df, C.OneVsRest(classifier=make()))
    want = [r["prediction"] for r in pipe.transform(spark.createDataFrame(df[FEATURES])).collect()]
    got = np.asarray(_runtime(tmp_path / "pipe").predict(df[FEATURES])).ravel()
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("make", [
    lambda: C.DecisionTreeClassifier(maxDepth=4, seed=1),
    lambda: C.NaiveBayes(modelType="gaussian"),
    lambda: C.MultilayerPerceptronClassifier(layers=[3, 4, 2], maxIter=50, seed=1),
    lambda: C.FMClassifier(factorSize=2, maxIter=30, seed=1),
], ids=["DecisionTreeClassifier", "NaiveBayes", "MultilayerPerceptronClassifier", "FMClassifier"])
def test_one_vs_rest_by_a_raw_score_it_cannot_give_is_refused(spark, tmp_path, make):
    """These rank the classes by a raw score whose order their probabilities do
    not keep; converting by probability used to predict other classes."""
    _fit(spark, tmp_path, _frame(3), C.OneVsRest(classifier=make()))
    with pytest.raises(NotImplementedError, match="rawPrediction"):
        from_spark(str(tmp_path / "pipe"))


# ── Stages after an estimator, and several estimators ─────────────────────────

def _outputs(spark, tmp_path, stages, df, columns, test=None, **kw):
    """Spark's and the converted model's values of *columns*, row by row."""
    from omle_runtime import _ext, _prepare_col_data
    from pyspark.ml import Pipeline
    pipe = Pipeline(stages=stages).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    test = df.drop(columns="label") if test is None else test
    rows = pipe.transform(spark.createDataFrame(test)).collect()
    rt = _runtime(tmp_path / "pipe", **kw)
    cn, cd = _prepare_col_data(test)
    got = _ext.model_predict_columns(rt._ptr, cn, cd, columns)
    for col in columns:
        want = [r[col].toArray() if hasattr(r[col], "toArray") else r[col] for r in rows]
        g = np.asarray(got[col])
        if g.dtype.kind in "OUS":
            assert list(g.ravel()) == want, col
        else:
            np.testing.assert_allclose(g.reshape(len(rows), -1),
                                       np.asarray(want, dtype=float).reshape(len(rows), -1),
                                       rtol=1e-9, atol=1e-9, err_msg=col)
    return rt


def _lr(**kw):
    return C.LogisticRegression(maxIter=20, **kw)


def _assembled():
    return F.VectorAssembler(inputCols=FEATURES, outputCol="features")


@pytest.mark.parametrize("stage, column", [
    (lambda: F.SQLTransformer(statement="SELECT *, prediction * 2 + a AS doubled FROM __THIS__"),
     "doubled"),
    (lambda: F.Binarizer(inputCol="prediction", outputCol="binarized", threshold=0.5), "binarized"),
    (lambda: F.Bucketizer(inputCol="prediction", outputCol="bucket",
                          splits=[-float("inf"), 0.5, float("inf")]), "bucket"),
    (lambda: F.VectorSlicer(inputCol="probability", outputCol="sliced", indices=[1]), "sliced"),
    (lambda: F.VectorAssembler(inputCols=["prediction", "a"], outputCol="joined"), "joined"),
    (lambda: F.ElementwiseProduct(inputCol="probability", outputCol="scaled",
                                  scalingVec=__import__("pyspark.ml.linalg", fromlist=["Vectors"])
                                  .Vectors.dense([2.0, 3.0])), "scaled"),
    (lambda: F.Normalizer(inputCol="probability", outputCol="normed", p=2.0), "normed"),
], ids=["SQLTransformer", "Binarizer", "Bucketizer", "VectorSlicer", "VectorAssembler",
        "ElementwiseProduct", "Normalizer"])
def test_stage_after_the_estimator(spark, tmp_path, stage, column):
    """These used to be skipped with a warning, their column missing."""
    _outputs(spark, tmp_path, [_assembled(), _lr(), stage()], _frame(2),
             ["prediction", "probability", column])


def test_a_fitted_scaler_after_the_estimator(spark, tmp_path):
    _outputs(spark, tmp_path, [_assembled(), _lr(),
                               F.StandardScaler(inputCol="probability", outputCol="std",
                                                withMean=True)],
             _frame(2), ["std"])


def test_chained_stages_after_the_estimator(spark, tmp_path):
    """Each reads the one before: the prediction, the original columns and an
    intermediate column of the preprocessing."""
    _outputs(spark, tmp_path, [
        _assembled(), _lr(),
        F.VectorSlicer(inputCol="probability", outputCol="p1", indices=[1]),
        F.VectorAssembler(inputCols=["p1", "features"], outputCol="p1_and_features"),
        F.SQLTransformer(statement="SELECT *, prediction + b AS pb FROM __THIS__"),
        F.SQLTransformer(statement="SELECT *, pb * 10 AS pb10 FROM __THIS__"),
    ], _frame(2), ["p1", "p1_and_features", "pb", "pb10"],
        outputs=["prediction", "p1", "p1_and_features", "pb", "pb10"])


def test_selected_output_columns(spark, tmp_path):
    """The outputs are exactly the columns asked for, in order: an estimator's,
    a later stage's, an intermediate vector and an original input column."""
    columns = ["doubled", "probability", "features", "a"]
    rt = _outputs(spark, tmp_path, [
        _assembled(), _lr(),
        F.SQLTransformer(statement="SELECT *, prediction * 2 AS doubled FROM __THIS__"),
    ], _frame(2), columns, outputs=columns)
    assert [o.name for o in rt.outputs] == columns


def test_an_unknown_output_column_is_an_error(spark, tmp_path):
    from pyspark.ml import Pipeline
    Pipeline(stages=[_assembled(), _lr()]).fit(
        spark.createDataFrame(_frame(2))).save(str(tmp_path / "pipe"))
    with pytest.raises(ValueError, match="not a column"):
        from_spark(str(tmp_path / "pipe"), outputs=["nope"])


def test_two_branches_read_one_prediction(spark, tmp_path):
    _outputs(spark, tmp_path, [
        _assembled(), _lr(),
        F.SQLTransformer(statement="SELECT *, prediction * 2 AS twice FROM __THIS__"),
        F.Binarizer(inputCol="prediction", outputCol="flag", threshold=0.5),
    ], _frame(2), ["twice", "flag"])


def test_index_to_string_reads_the_indexer_of_its_column(spark, tmp_path):
    """Without labels, the StringIndexer that made the column says what its
    indices stand for, as the column's metadata does in Spark."""
    df = _frame(2)
    df["colour"] = np.where(df.a > 0, "red", np.where(df.b > 0, "green", "blue"))
    rt = _outputs(spark, tmp_path, [
        F.StringIndexer(inputCol="colour", outputCol="colour_idx"),
        F.VectorAssembler(inputCols=["a", "b", "c", "colour_idx"], outputCol="features"),
        _lr(),
        F.IndexToString(inputCol="colour_idx", outputCol="colour_again"),
    ], df, ["prediction", "colour_again"])
    assert rt is not None


def test_an_estimator_reads_another_ones_probabilities(spark, tmp_path):
    """Stacked: a logistic regression's probabilities, with the features, feed
    a linear regression. The second estimator used to be dropped."""
    df = _frame(2).assign(label=lambda d: d.a * 2 - d.b)
    df["cls"] = (df.a > 0).astype(float)
    _outputs(spark, tmp_path, [
        _assembled(),
        _lr(labelCol="cls", predictionCol="lr_prediction", probabilityCol="lr_probability",
            rawPredictionCol="lr_raw"),
        F.VectorAssembler(inputCols=["lr_probability", "features"], outputCol="stacked"),
        R.LinearRegression(featuresCol="stacked", predictionCol="prediction"),
    ], df.drop(columns=[]), ["lr_prediction", "lr_probability", "prediction"],
        test=df.drop(columns=["label", "cls"]))


def test_parallel_estimators_on_their_own_features(spark, tmp_path):
    df = _frame(2)
    df["target"] = df.a + df.c
    _outputs(spark, tmp_path, [
        F.VectorAssembler(inputCols=["a", "b"], outputCol="ab"),
        F.VectorAssembler(inputCols=["b", "c"], outputCol="bc"),
        _lr(featuresCol="ab", predictionCol="p_ab", probabilityCol="prob_ab", rawPredictionCol="r_ab"),
        R.LinearRegression(featuresCol="bc", labelCol="target", predictionCol="p_bc"),
    ], df, ["p_ab", "prob_ab", "p_bc"], test=df[FEATURES])


def test_a_disabled_output_column_is_not_an_output(spark, tmp_path):
    """predictionCol="" : Spark gives no prediction column, nor does the model."""
    rt = _outputs(spark, tmp_path, [_assembled(), _lr(predictionCol="")], _frame(2),
                  ["probability"])
    assert "prediction" not in [o.name for o in rt.outputs]


def test_a_nested_pipeline(spark, tmp_path):
    from pyspark.ml import Pipeline
    inner = Pipeline(stages=[_assembled(), _lr()])
    _outputs(spark, tmp_path, [
        inner, F.SQLTransformer(statement="SELECT *, prediction * 3 AS thrice FROM __THIS__"),
    ], _frame(2), ["prediction", "thrice"])


# ── Other output columns ──────────────────────────────────────────────────────

_RAW = {
    "LogisticRegression": (lambda k: C.LogisticRegression(maxIter=20), (2, 3)),
    "LinearSVC": (lambda k: C.LinearSVC(maxIter=20), (2,)),
    "DecisionTreeClassifier": (lambda k: C.DecisionTreeClassifier(maxDepth=4, seed=1), (2, 3)),
    "RandomForestClassifier": (lambda k: C.RandomForestClassifier(numTrees=5, maxDepth=4, seed=1),
                               (2, 3)),
    "GBTClassifier": (lambda k: C.GBTClassifier(maxIter=5, maxDepth=3, seed=1), (2,)),
    "NaiveBayes-gaussian": (lambda k: C.NaiveBayes(modelType="gaussian"), (2, 3)),
    "NaiveBayes-multinomial": (lambda k: C.NaiveBayes(modelType="multinomial"), (2, 3)),
    "NaiveBayes-bernoulli": (lambda k: C.NaiveBayes(modelType="bernoulli"), (2,)),
    "NaiveBayes-complement": (lambda k: C.NaiveBayes(modelType="complement"), (3,)),
    "MultilayerPerceptronClassifier": (lambda k: C.MultilayerPerceptronClassifier(
        layers=[3, 5, k], maxIter=100, seed=1), (2, 3)),
    "FMClassifier": (lambda k: C.FMClassifier(factorSize=2, maxIter=50, seed=1), (2,)),
}


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("name", list(_RAW))
def test_raw_prediction_on_request(spark, tmp_path, name, n_classes):
    """Spark's rawPrediction column, in its form, when the caller names it."""
    make, supported = _RAW[name]
    if n_classes not in supported:
        pytest.skip(f"{name}: not with {n_classes} classes")
    df = _frame(n_classes, nonnegative=name.startswith("NaiveBayes-") and
                not name.endswith("gaussian"))
    if name == "NaiveBayes-bernoulli":
        df[FEATURES] = (df[FEATURES] > 1).astype(float)
    _outputs(spark, tmp_path, [_assembled(), make(n_classes)], df,
             ["prediction", "rawPrediction"], outputs=["prediction", "rawPrediction"])


def test_raw_prediction_is_not_an_output_by_default(spark, tmp_path):
    rt = _outputs(spark, tmp_path, [_assembled(), C.DecisionTreeClassifier(maxDepth=3)],
                  _frame(2), ["prediction"])
    assert "rawPrediction" not in [o.name for o in rt.outputs]


def test_aft_quantiles(spark, tmp_path):
    df = _frame(2).assign(label=lambda d: np.exp(0.3 * d.a + 1) *
                          np.random.default_rng(1).weibull(2, len(d)), censor=1.0)
    _outputs(spark, tmp_path, [_assembled(), R.AFTSurvivalRegression(
        censorCol="censor", quantileProbabilities=[0.1, 0.5, 0.9], quantilesCol="quantiles")],
        df, ["prediction", "quantiles"], test=df[FEATURES])


@pytest.mark.parametrize("offset", [False, True])
@pytest.mark.parametrize("family, link", [("poisson", "log"), ("gaussian", "identity"),
                                          ("gamma", "inverse")])
def test_glm_link_prediction(spark, tmp_path, family, link, offset):
    rng = np.random.default_rng(0)
    df = _frame(2)
    df["label"] = np.round(np.exp(0.3 * df.a - 0.2 * df.b + 0.5)) + 1.0
    cols = FEATURES
    if offset:
        df["off"] = rng.uniform(0, 0.5, len(df))
        cols = [*FEATURES, "off"]
    glm = R.GeneralizedLinearRegression(family=family, link=link, linkPredictionCol="eta",
                                        **({"offsetCol": "off"} if offset else {}))
    _outputs(spark, tmp_path, [_assembled(), glm], df, ["prediction", "eta"], test=df[cols])


def test_decision_tree_variance(spark, tmp_path):
    df = _frame(2).assign(label=lambda d: d.a * 2 + np.sin(d.b))
    _outputs(spark, tmp_path, [_assembled(), R.DecisionTreeRegressor(maxDepth=4,
                                                                     varianceCol="variance")],
             df, ["prediction", "variance"], test=df[FEATURES])


@pytest.mark.parametrize("make, n_classes", [
    (lambda: C.DecisionTreeClassifier(maxDepth=4, leafCol="leaf"), 2),
    (lambda: C.DecisionTreeClassifier(maxDepth=3, leafCol="leaf"), 3),
    (lambda: R.DecisionTreeRegressor(maxDepth=4, leafCol="leaf", varianceCol="variance"), 0),
    (lambda: C.RandomForestClassifier(numTrees=5, maxDepth=3, seed=1, leafCol="leaf"), 3),
    (lambda: R.RandomForestRegressor(numTrees=4, maxDepth=3, seed=1, leafCol="leaf"), 0),
    (lambda: C.GBTClassifier(maxIter=4, maxDepth=2, seed=1, leafCol="leaf"), 2),
    (lambda: R.GBTRegressor(maxIter=4, maxDepth=3, seed=1, leafCol="leaf"), 0),
])
def test_tree_leaf_column(spark, tmp_path, make, n_classes):
    """leafCol: the leaf's number in preorder among its tree's leaves (omle.ml
    0.5's leaf output); a double for one tree, a vector for an ensemble."""
    df = _frame(n_classes or 2)
    if not n_classes:
        df = df.assign(label=lambda d: d.a * 2 + np.sin(d.b))
    est = make()
    cols = ["prediction", "leaf"] + (["variance"] if "Regressor" in type(est).__name__ and
                                     est.hasParam("varianceCol") and est.isSet("varianceCol")
                                     else [])
    _outputs(spark, tmp_path, [_assembled(), est], df, cols, test=df[FEATURES])


# ── Spark SQL ─────────────────────────────────────────────────────────────────

def _sql_rows(spark, statement, rows, schema, tmp_path, live=False, **convert):
    """Spark's and the converted model's SELECT result, the inputs holding real
    nulls (NaN for the model, whose null in a float column it is)."""
    import pandas as pd
    from omle_runtime import _ext, _prepare_col_data
    from pyspark.ml import Pipeline

    import omle
    frame = spark.createDataFrame(rows, schema)
    pipe = Pipeline(stages=[F.SQLTransformer(statement=statement)]).fit(frame)
    result = pipe.transform(frame)
    if live:
        from omle_convert.spark import from_spark_live
        ir = from_spark_live(pipe, dataset=frame)
    else:
        pipe.save(str(tmp_path / "pipe"))
        ir = from_spark(str(tmp_path / "pipe"), **convert)
    assert omle.validate(ir).is_valid, str(omle.validate(ir))
    import omle_runtime as omr

    from omle.proto.convert import ir_to_proto
    rt = omr.load_bytes(ir_to_proto(ir).SerializeToString())
    df = pd.DataFrame(rows, columns=[f.split()[0] for f in schema.split(", ")])
    names = [c for c in result.columns if c not in df.columns]
    if len(rt.inputs) == 1 and rt.inputs[0].feature_names:     # one matrix input
        X = df[list(rt.inputs[0].feature_names)].to_numpy(dtype=float)
        got = _ext.model_predict(rt._ptr, {rt.inputs[0].name: X}, names)
    else:
        cn, cd = _prepare_col_data(df[[i.name for i in ir.inputs]])
        got = _ext.model_predict_columns(rt._ptr, cn, cd, names)
    return {c: ([r[c] for r in result.collect()], np.asarray(got[c]).ravel().tolist())
            for c in names}


_NULL_ROWS = [(1.0, 1.0, "x", "y"), (None, 2.0, None, "q"), (3.0, None, "z", None),
              (None, None, None, None), (2.0, 2.0, "", "")]
_NULL_SCHEMA = "a double, b double, s string, t string"


@pytest.mark.parametrize("expr", [
    "IF(a <=> b, 1.0, 0.0)", "NVL2(a, b, 7.0)", "NULLIF(a, 2.0)", "NVL(a, b)",
    "CONCAT_WS('-', s, t)", "CONCAT_WS('', s, t)",
    # omle.functions 0.3: case_when, between, nullif, greatest, least
    "CASE WHEN a > 1.5 THEN 1.0 WHEN b > 1.5 THEN 2.0 ELSE 3.0 END",
    "CASE WHEN a > 1.5 THEN a WHEN b IS NOT NULL THEN b END",
    "IF(a > b, a, b)", "NULLIF(a, b)",
    "CAST(a BETWEEN 1.0 AND 2.5 AS DOUBLE)", "CAST(a BETWEEN b AND 3.0 AS DOUBLE)",
    "CAST(a NOT BETWEEN 1.5 AND 2.5 AS DOUBLE)",
    "GREATEST(a, b)", "GREATEST(a, b, 1.5)", "LEAST(a, b)", "LEAST(a, b, 0.5)"])
def test_sql_null_handling(spark, tmp_path, expr):
    for col, (want, got) in _sql_rows(spark, f"SELECT {expr} AS o FROM __THIS__", _NULL_ROWS,
                                      _NULL_SCHEMA, tmp_path).items():
        if want and isinstance(next((w for w in want if w is not None), 0.0), str):
            assert got == want, col
        else:
            np.testing.assert_allclose(np.asarray(got, float),
                                       np.asarray([np.nan if w is None else w for w in want], float),
                                       err_msg=col)


_STR_ROWS = [("hello world", "l", 2), ("a,b,,c,", ",", -1), ("ÀbC déf", "é", 0),
             ("x1y22z", "1", 5), ("", "", 1), (None, "a", 1), ("a\rb\nc", "b", 3),
             ("john@x.com", "@", 1)]
_STR_SCHEMA = "s string, t string, n int"


@pytest.mark.parametrize("expr", [
    "REGEXP_REPLACE(s, 'l+', '_')", "REGEXP_REPLACE(s, '(\\\\w)(\\\\w*)', '$2$1')",
    "REGEXP_REPLACE(s, 'b*', '-')", "REGEXP_REPLACE(s, '.', '*')",
    "REGEXP_REPLACE(s, '(?i)[a-c]', '#')", "REGEXP_REPLACE(s, '\\\\s', '\\\\$')",
    "CAST(s RLIKE '^[a-z]+\\\\d' AS DOUBLE)", "CAST(s REGEXP 'o w' AS DOUBLE)",
    "REGEXP_EXTRACT(s, '(\\\\w+)@(\\\\w+)', 2)", "REGEXP_EXTRACT(s, '([a-z])(\\\\d+)')",
    "REGEXP_EXTRACT(s, '(q)?', 1)",
    "SPLIT(s, ',')[2]", "SPLIT(s, ',')[4]", "SPLIT(s, '\\\\d+')[1]", "SPLIT(s, ',')[9]",
    "ELEMENT_AT(SPLIT(s, ','), -1)", "ELEMENT_AT(SPLIT(s, ','), 2)",
    "SPLIT_PART(s, ',', 3)", "SPLIT_PART(s, ',', -2)", "SPLIT_PART(s, ' ', 2)",
    "CAST(s LIKE 'h%d' AS DOUBLE)", "CAST(s LIKE '_,%' AS DOUBLE)",
    "CAST(s NOT LIKE '%o%' AS DOUBLE)", "CAST(s ILIKE 'àB%' AS DOUBLE)",
    "CAST(s LIKE '%!_%' ESCAPE '!' AS DOUBLE)", "CAST(s LIKE '%w%' ESCAPE '!' AS DOUBLE)",
    "LTRIM(CONCAT('  ', s))", "RTRIM(CONCAT(s, '  '))",
    "LPAD(s, 8, 'ab')", "RPAD(s, 3, '.')", "LPAD(s, 4)",
    "CAST(INSTR(s, 'o') AS DOUBLE)", "CAST(LOCATE('o', s) AS DOUBLE)",
    "CAST(LOCATE('o', s, 6) AS DOUBLE)", "CAST(LOCATE(t, s, n) AS DOUBLE)",
    "CAST(STARTSWITH(s, t) AS DOUBLE)", "CAST(ENDSWITH(s, 'com') AS DOUBLE)",
    "CAST(CONTAINS(s, t) AS DOUBLE)",
    "TRANSLATE(s, 'lo,', 'L0')", "INITCAP(s)"])
def test_sql_string_and_regex_functions(spark, tmp_path, expr):
    """omle.functions 0.3 against Spark, row by row (a null row too). An index
    past the parts is null, as Spark has it with ANSI mode off (on, the
    default in Spark 4, it raises)."""
    ansi = spark.conf.get("spark.sql.ansi.enabled")
    spark.conf.set("spark.sql.ansi.enabled", "false")
    try:
        out = _sql_rows(spark, f"SELECT {expr} AS o FROM __THIS__", _STR_ROWS, _STR_SCHEMA,
                        tmp_path)
    finally:
        spark.conf.set("spark.sql.ansi.enabled", ansi)
    for col, (want, got) in out.items():
        if any(isinstance(v, str) for v in want + got):
            assert [g or "" for g in got] == [w or "" for w in want], col
        else:
            np.testing.assert_allclose(np.asarray(got, float),
                                       np.asarray([np.nan if w is None else w for w in want], float),
                                       err_msg=col)


@pytest.mark.parametrize("expr", ["REGEXP_REPLACE(s, '(?<=a)b', '')", "REGEXP_REPLACE(s, t, '')",
                                  "REGEXP_REPLACE(s, '(?<n>a)', '${n}')"])
def test_sql_regex_outside_the_dialect_is_refused(spark, tmp_path, expr):
    from pyspark.ml import Pipeline
    Pipeline(stages=[F.SQLTransformer(statement=f"SELECT *, {expr} AS o FROM __THIS__")]).fit(
        spark.createDataFrame(_STR_ROWS, _STR_SCHEMA)).save(str(tmp_path / "pipe"))
    with pytest.raises(NotImplementedError):
        from_spark(str(tmp_path / "pipe"))


# What Spark's CAST of a string makes of each (ANSI mode off; TRY_CAST the
# same with ANSI mode's stricter integers).
_CAST_STRINGS = ["12", " 12 ", "\t12\n", "\x0112\x1f", "\x7f12\x7f", "\u00a012", "1.5", "-1.9",
                 "1.", ".5", "-.5", "-0", "1e3", "1E+3", "+.5e-1", "1.5f", "1.5D", "e3", "1e",
                 "+", "--1", "1 2", "0x1F", "1,000", "", "abc", "Infinity", "INF", "-inf",
                 "infinity", "Infinityx", "1e400", "-1e-400", "127", "128", "-129", "32768",
                 "2147483647.9", "-2147483648.9", "2147483648", "true", "T", "yes", "Y", "0",
                 "no", "f", "FALSE", " true ", "\x7ftrue\x7f", "truex", "2", "１２", None]
_CAST_ROWS = [(v,) for v in _CAST_STRINGS]


@pytest.mark.parametrize("how", ["CAST", "TRY_CAST"])
@pytest.mark.parametrize("to", ["INT", "TINYINT", "SMALLINT", "BIGINT", "DOUBLE", "FLOAT",
                                "BOOLEAN"])
def test_sql_cast_of_a_string(spark, tmp_path, how, to):
    """Spark's parse, row by row: the trimming, the syntax of each type, its
    range, the infinities and the boolean words."""
    ansi = spark.conf.get("spark.sql.ansi.enabled")
    spark.conf.set("spark.sql.ansi.enabled", "false")
    try:
        out = _sql_rows(spark, f"SELECT {how}(s AS {to}) AS o FROM __THIS__", _CAST_ROWS,
                        "s string", tmp_path, column_types={"s": "string"})
    finally:
        spark.conf.set("spark.sql.ansi.enabled", ansi)
    want, got = out["o"]
    want = np.asarray([np.nan if w is None else float(w) for w in want])
    if to == "FLOAT":
        want = want.astype(np.float32).astype(float)
    np.testing.assert_array_equal(np.asarray(got, float), want,
                                  err_msg=str(list(zip(_CAST_STRINGS, want, got, strict=True))))


def test_sql_cast_reads_string_columns_from_the_live_schema(spark, tmp_path):
    rows = [(" 12 ", 1.9), ("x", -2.5), (None, 3.0)]
    out = _sql_rows(spark, "SELECT TRY_CAST(s AS INT) AS i, CAST(x AS INT) AS j FROM __THIS__",
                    rows, "s string, x double", tmp_path, live=True)
    for col, (want, got) in out.items():
        np.testing.assert_array_equal(np.asarray(got, float),
                                      [np.nan if w is None else w for w in want], err_msg=col)


def test_a_column_only_cast_is_a_number_unless_named(spark, tmp_path):
    from pyspark.ml import Pipeline

    import omle
    Pipeline(stages=[F.SQLTransformer(statement="SELECT *, CAST(s AS INT) AS i FROM __THIS__")]).fit(
        spark.createDataFrame([("1",)], "s string")).save(str(tmp_path / "pipe"))
    dtype = {i.name: i.type.dtype for i in from_spark(str(tmp_path / "pipe")).inputs}
    assert dtype["s"] == omle.DataType.FLOAT64
    dtype = {i.name: i.type.dtype for i in
             from_spark(str(tmp_path / "pipe"), column_types={"s": "string"}).inputs}
    assert dtype["s"] == omle.DataType.STRING


def test_sql_expression_without_an_alias_from_live_spark(spark, tmp_path):
    """Spark names it by rules of its own; the live converter asks Spark."""
    rows = [(1.0, 2.0), (3.0, -1.0)]
    out = _sql_rows(spark, "SELECT *, a + b, ABS(b), ROUND(a / b, 2), a > b FROM __THIS__",
                    rows, "a double, b double", tmp_path, live=True)
    assert set(out) == {"(a + b)", "abs(b)", "round((a / b), 2)", "(a > b)"}
    for col, (want, got) in out.items():
        np.testing.assert_allclose(np.asarray(got, float), np.asarray(want, float), err_msg=col)


def test_sql_expression_without_an_alias_from_a_saved_pipeline_is_refused(spark, tmp_path):
    from pyspark.ml import Pipeline
    Pipeline(stages=[F.SQLTransformer(statement="SELECT *, a + b FROM __THIS__")]).fit(
        spark.createDataFrame([(1.0, 2.0)], "a double, b double")).save(str(tmp_path / "pipe"))
    with pytest.raises(NotImplementedError, match="alias"):
        from_spark(str(tmp_path / "pipe"))


def test_a_sql_transformer_saved_alone(spark, tmp_path):
    rows = [(1.0, 2.0), (3.0, -1.0)]
    frame = spark.createDataFrame(rows, "a double, b double")
    F.SQLTransformer(statement="SELECT *, a * b AS ab FROM __THIS__").save(str(tmp_path / "sql"))
    ir = from_spark(str(tmp_path / "sql"))
    import omle
    assert omle.validate(ir).is_valid
    assert "ab" in [o.name for o in ir.outputs]
    del frame


# ── Boundaries, missing and unseen values ─────────────────────────────────────

@pytest.mark.parametrize("where", ["below", "equal", "above"])
def test_threshold_boundary(spark, tmp_path, where):
    """A threshold exactly at a row's probability, and one float below and
    above it: Spark predicts 1 where the margin > log(t / (1 - t))."""
    from pyspark.ml import Pipeline, PipelineModel
    df = _frame(2)
    pipe = Pipeline(stages=[_assembled(), _lr()]).fit(spark.createDataFrame(df))
    rows = pipe.transform(spark.createDataFrame(df[FEATURES])).collect()
    p = float(rows[7]["probability"][1])
    t = {"below": np.nextafter(p, -np.inf), "equal": p, "above": np.nextafter(p, np.inf)}[where]
    pipe.stages[-1].setThreshold(float(t))
    PipelineModel(stages=pipe.stages).save(str(tmp_path / "pipe"))
    want = [r["prediction"] for r in PipelineModel.load(str(tmp_path / "pipe")).transform(
        spark.createDataFrame(df[FEATURES])).collect()]
    # Spark compares the margin with log(t / (1 - t)), which at the exact
    # probability can land either side of it.
    if where != "equal":
        assert want[7] == (1.0 if where == "below" else 0.0)
    got = np.asarray(_runtime(tmp_path / "pipe").predict(df[FEATURES])).ravel()
    np.testing.assert_array_equal(got, want)


def test_missing_features_kept(spark, tmp_path):
    """VectorAssembler(handleInvalid="keep") passes NaN on: the margin and
    probabilities are NaN there, as in Spark."""
    df = _frame(2)
    test = df[FEATURES].copy()
    test.loc[[0, 3], "a"] = np.nan
    _outputs(spark, tmp_path, [F.VectorAssembler(inputCols=FEATURES, outputCol="features",
                                                 handleInvalid="keep"), _lr()],
             df, ["probability"], test=test)


def test_unseen_category_kept(spark, tmp_path):
    """StringIndexer(handleInvalid="keep") gives an unseen category the extra
    index, which the rest of the pipeline reads as Spark does."""
    df = _frame(2)
    df["colour"] = np.where(df.a > 0, "red", np.where(df.b > 0, "green", "blue"))
    test = df.drop(columns="label").copy()
    test.loc[[1, 4], "colour"] = "purple"
    _outputs(spark, tmp_path, [
        F.StringIndexer(inputCol="colour", outputCol="colour_idx", handleInvalid="keep"),
        F.OneHotEncoder(inputCol="colour_idx", outputCol="colour_vec", handleInvalid="keep"),
        F.VectorAssembler(inputCols=["a", "b", "c", "colour_vec"], outputCol="features"),
        _lr()], df, ["prediction", "probability"], test=test)


def test_a_parameter_the_model_cannot_keep_warns(spark, tmp_path):
    """handleInvalid="skip" drops rows in Spark, which a model cannot: a
    ConversionWarning, an error under strict=True."""
    from pyspark.ml import Pipeline

    from omle_convert import ConversionWarning, to_omle
    Pipeline(stages=[F.VectorAssembler(inputCols=FEATURES, outputCol="features",
                                       handleInvalid="skip"), _lr()]).fit(
        spark.createDataFrame(_frame(2))).save(str(tmp_path / "pipe"))
    with pytest.warns(ConversionWarning, match="handleInvalid='skip'"):
        to_omle(str(tmp_path / "pipe"))
    with pytest.raises(ConversionWarning, match="drops a row"):
        to_omle(str(tmp_path / "pipe"), strict=True)


def test_java_patterns_in_the_dialect():
    from omle_convert.spark._sql_transforms import (
        java_pattern,
        java_replacement,
    )
    assert java_pattern("a.b") == "a[^\\n\\r\u0085  ]b"
    assert java_pattern("[.]\\.") == "[.]\\."                      # . in a class is literal
    assert java_pattern("(?U)\\w+") == "(?u)\\w+"                  # Java's (?U): Unicode classes
    assert java_pattern("(?iu)x") == "(?i)x"                       # Java's (?u): Unicode folding
    assert java_pattern("[]a]") == "[\\]a]"
    assert java_pattern("a\\vb").startswith("a[\\n")
    with pytest.raises(NotImplementedError, match="dialect"):
        java_pattern("(a)\\1")
    assert java_replacement("\\$1 $1 \\\\") == "$$1 $1 \\"


# ── Dates and times (omle.functions 0.3) ─────────────────────────────────────

_DATE_ROWS = [
    ("2024-02-29", "2024-02-29 23:30:15.250", "2024-03-01 05:00:15", "29/02/2024", 5),
    ("2024-01-31", "2024-01-31 00:00:00", "2024-1-5", "01/01/2024", -13),
    ("1969-12-31", "1969-12-31 23:59:59.999", "2021-01-03T10:11:12Z", "31/12/1969", 1),
    ("2021-01-03", "2021-01-03 12:00:00", "garbage", "30/02/2024", 0),
    ("2000-12-31", "2000-12-31 18:45:30.5", "2024-02-30", "1/2/2000", 12),
    (None, None, None, None, None),
]
_DATE_SCHEMA = "d string, t string, s string, p string, n int"
_DATE_COLUMNS = ("CAST(d AS DATE) d", "CAST(t AS TIMESTAMP) t", "s", "p", "n")
_DATE_TYPES = {"d": "date", "t": "timestamp", "s": "string", "p": "string", "n": "int"}


def _date_rows(spark, expr, zone, tmp_path, kind, rows=None):
    """Spark's and the converted model's values of expr over _DATE_ROWS, with
    d a DATE, t a TIMESTAMP, s and p strings and n an integer, Spark's session
    in zone. A date result is compared as days since 1970-01-01, a timestamp
    as milliseconds, both read off Spark without Python's local time zone."""
    import omle_runtime as omr
    import pandas as pd
    from omle_runtime import _ext
    from pyspark.ml import Pipeline

    import omle
    from omle.proto.convert import ir_to_proto
    old = spark.conf.get("spark.sql.session.timeZone")
    ansi = spark.conf.get("spark.sql.ansi.enabled")
    spark.conf.set("spark.sql.session.timeZone", zone)
    spark.conf.set("spark.sql.ansi.enabled", "false")
    try:
        frame = spark.createDataFrame(rows or _DATE_ROWS, _DATE_SCHEMA).selectExpr(*_DATE_COLUMNS)
        pipe = Pipeline(stages=[F.SQLTransformer(
            statement=f"SELECT *, {expr} AS o FROM __THIS__")]).fit(frame)
        out = pipe.transform(frame)
        conv = {"D": "DATEDIFF(o, DATE'1970-01-01')", "T": "UNIX_MILLIS(o)"}.get(kind, "o")
        want = [r[0] for r in out.selectExpr(f"CAST({conv} AS DOUBLE)").collect()]
        inputs = frame.selectExpr("CAST(DATEDIFF(d, DATE'1970-01-01') AS DOUBLE) d",
                                  "CAST(UNIX_MILLIS(t) AS DOUBLE) t", "s", "p",
                                  "CAST(n AS DOUBLE) n").toPandas()
        pipe.save(str(tmp_path / "pipe"))
    finally:
        spark.conf.set("spark.sql.session.timeZone", old)
        spark.conf.set("spark.sql.ansi.enabled", ansi)
    ir = from_spark(str(tmp_path / "pipe"), time_zone=zone, column_types=_DATE_TYPES)
    assert omle.validate(ir).is_valid, str(omle.validate(ir))
    rt = omr.load_bytes(ir_to_proto(ir).SerializeToString())
    names = [i.name for i in ir.inputs]
    cols = []
    for c in names:
        if c in ("s", "p"):
            v = inputs[c].to_numpy(dtype=object)
            cols.append(np.array([None if pd.isna(x) else x for x in v], dtype=object))
        else:
            cols.append(inputs[c].to_numpy(dtype=float))
    got = _ext.model_predict_columns(rt._ptr, names, cols, ["o"])["o"]
    return [np.nan if w is None else w for w in want], np.asarray(got, float).ravel().tolist()


@pytest.mark.parametrize("zone", ["UTC", "+05:30"])
@pytest.mark.parametrize("expr, kind", [
    ("YEAR(d)", None), ("QUARTER(d)", None), ("MONTH(t)", None), ("DAY(t)", None),
    ("DAYOFMONTH(d)", None), ("DAYOFWEEK(d)", None), ("WEEKDAY(t)", None),
    ("DAYOFYEAR(d)", None), ("WEEKOFYEAR(d)", None), ("HOUR(t)", None), ("MINUTE(t)", None),
    ("SECOND(t)", None), ("HOUR(d)", None), ("YEAR(s)", None), ("HOUR(s)", None),
    ("DATE_ADD(d, n)", "D"), ("DATE_SUB(t, 3)", "D"), ("ADD_MONTHS(d, n)", "D"),
    ("ADD_MONTHS(s, 1)", "D"), ("DATEDIFF(d, t)", None), ("DATEDIFF(s, d)", None),
    ("MONTHS_BETWEEN(t, d)", None), ("MONTHS_BETWEEN(t, d, false)", None),
    ("MONTHS_BETWEEN(d, DATE'2020-02-29')", None), ("LAST_DAY(d)", "D"),
    ("TRUNC(d, 'MM')", "D"), ("TRUNC(t, 'WEEK')", "D"), ("TRUNC(d, 'YEAR')", "D"),
    ("TRUNC(d, 'QUARTER')", "D"), ("TRUNC(d, 'DAY')", "D"), ("DATE_TRUNC('MONTH', t)", "T"),
    ("DATE_TRUNC('HOUR', t)", "T"), ("DATE_TRUNC('WEEK', d)", "T"),
    ("MAKE_DATE(2024, 2, n + 24)", "D"), ("TO_DATE(t)", "D"), ("TO_DATE(p, 'dd/MM/yyyy')", "D"),
    ("TO_DATE(p, 'd/M/yyyy')", "D"), ("TO_TIMESTAMP(s)", "T"),
    ("TO_TIMESTAMP(p, 'dd/MM/yyyy')", "T"), ("CAST(d AS TIMESTAMP)", "T"),
    ("CAST(t AS DATE)", "D"), ("DATE(s)", "D"), ("UNIX_TIMESTAMP(t)", None),
    ("UNIX_TIMESTAMP(p, 'dd/MM/yyyy')", None), ("UNIX_SECONDS(t)", None),
    ("CAST(t AS DOUBLE)", None), ("CAST(t AS BIGINT)", None),
    ("TIMESTAMP_SECONDS(n * 86400)", "T"), ("CAST(d > '2000-06-01' AS DOUBLE)", None),
    ("CAST(t <= '2021-01-03 12:00:00' AS DOUBLE)", None), ("d + 1", "D"), ("d - n", "D"),
    ("DATE_PART('year', d)", None), ("DATEPART('month', t)", None), ("DATE_PART('dow', d)", None),
    ("DATE_PART('doy', d)", None), ("DATE_PART('hour', t)", None), ("DATE_PART('week', d)", None),
    ("UNIX_DATE(d)", None), ("UNIX_MILLIS(t)", None), ("UNIX_MICROS(t)", None),
    ("TIMESTAMP_MICROS(n * 86400000000 + 123456)", "T"),
    ("MAKE_TIMESTAMP(2024, 2, n + 1, 10, 30, 45.5)", "T"), ("MAKE_TIMESTAMP(2024, 2, 28, 23, 59, 60 + 0 * n)", "T"),
    ("MAKE_TIMESTAMP(2024, 2, 30 + 0 * n, 1, 0, 0)", "T"), ("MAKE_TIMESTAMP(2024, 1, 1, 24 + 0 * n, 0, 0)", "T"),
    ("MAKE_TIMESTAMP(2024, 1, 1, 10, 61 + 0 * n, 0)", "T"),
    ("NEXT_DAY(d, 'Mon')", "D"), ("NEXT_DAY(d, 'sunday')", "D"), ("NEXT_DAY(t, 'WE')", "D"),
    ("DATE_PART('second', t)", None),
])
def test_sql_date_functions(spark, tmp_path, expr, kind, zone):
    """The date functions against Spark, in UTC and at a fixed offset."""
    want, got = _date_rows(spark, expr, zone, tmp_path, kind)
    np.testing.assert_allclose(got, want, rtol=1e-12, err_msg=f"{expr} in {zone}")


def _save_sql(spark, tmp_path, statement):
    from pyspark.ml import Pipeline
    Pipeline(stages=[F.SQLTransformer(statement=statement)]).fit(
        spark.createDataFrame(_DATE_ROWS, _DATE_SCHEMA).selectExpr(*_DATE_COLUMNS)) \
        .save(str(tmp_path / "pipe"))
    return str(tmp_path / "pipe")


def test_a_timestamp_function_needs_the_time_zone(spark, tmp_path):
    import omle
    path = _save_sql(spark, tmp_path, "SELECT *, HOUR(t) AS h, YEAR(d) AS y FROM __THIS__")
    with pytest.raises(NotImplementedError, match="time_zone"):
        from_spark(path, column_types=_DATE_TYPES)
    with pytest.raises(NotImplementedError, match="column_types"):
        from_spark(path, time_zone="UTC")
    with pytest.raises(ValueError, match="daylight saving"):
        from_spark(path, time_zone="America/Los_Angeles")
    ir = from_spark(path, time_zone="UTC", column_types=_DATE_TYPES)
    dtypes = {i.name: i.type.dtype for i in ir.inputs}
    assert dtypes == {"d": omle.DataType.DATE, "t": omle.DataType.TIMESTAMP}


def test_a_date_only_statement_needs_no_time_zone(spark, tmp_path):
    import omle
    path = _save_sql(spark, tmp_path, "SELECT *, YEAR(d) AS y, DATE_ADD(d, 1) AS e FROM __THIS__")
    ir = from_spark(path, column_types=_DATE_TYPES)
    assert {o.name: o.type.dtype for n in ir.nodes for o in n.outputs}["e"] == omle.DataType.DATE


def test_the_live_converter_reads_the_session_time_zone(spark, tmp_path):
    from pyspark.ml import Pipeline

    from omle_convert.spark import from_spark_live
    old = spark.conf.get("spark.sql.session.timeZone")
    try:
        spark.conf.set("spark.sql.session.timeZone", "America/Los_Angeles")
        frame = spark.createDataFrame(_DATE_ROWS, _DATE_SCHEMA).selectExpr(*_DATE_COLUMNS)
        pipe = Pipeline(stages=[F.SQLTransformer(
            statement="SELECT *, HOUR(t) AS h FROM __THIS__")]).fit(frame)
        with pytest.raises(NotImplementedError, match="America/Los_Angeles"):
            from_spark_live(pipe, dataset=frame, n_verify=0, n_warmup=0, n_sample=0)
        assert from_spark_live(pipe, dataset=frame, time_zone="UTC", n_verify=0, n_warmup=0,
                               n_sample=0) is not None
        spark.conf.set("spark.sql.session.timeZone", "Etc/UTC")
        # Its verification cases, read off Spark, check it as omle-runtime loads it.
        import omle_runtime as omr

        from omle.proto.convert import ir_to_proto
        ir = from_spark_live(pipe, dataset=frame)
        assert ir.verification is not None and ir.verification.cases
        omr.load_bytes(ir_to_proto(ir).SerializeToString())
    finally:
        spark.conf.set("spark.sql.session.timeZone", old)


@pytest.mark.parametrize("session, expect", [
    ("UTC", "UTC"), ("Etc/UTC", "UTC"), ("GMT+08:00", "+08:00"), ("+05:30", "+05:30"),
    ("-8", "-08:00"), ("America/Los_Angeles", None), ("+19:00", None)])
def test_spark_session_zones(session, expect):
    from omle_convert.spark._sql_dates import spec_zone
    assert spec_zone(session) == expect


@pytest.mark.parametrize("expr", ["CURRENT_DATE()", "DATE_FORMAT(t, 'MMM yyyy')",
                                  "TO_DATE(p, 'MMM d yyyy')", "DATE_TRUNC('MILLISECOND', t)",
                                  "d - d", "CAST(d AS INT)"])
def test_date_functions_outside_the_spec_are_refused(spark, tmp_path, expr):
    path = _save_sql(spark, tmp_path, f"SELECT *, {expr} AS o FROM __THIS__")
    with pytest.raises(NotImplementedError):
        from_spark(path, time_zone="UTC", column_types=_DATE_TYPES)



# Strings in the ISO forms and the fractions as Spark reads them: an hour
# alone, a bare '.', an offset after the seconds with a space or a tab before
# it, text after a date; p a fraction shorter than its pattern's.
_PARSE_ROWS = [
    ("2024-01-05", "2024-01-05 00:00:00", s, p, 0) for s, p in [
        ("2024-01-05 10", "10:00:00.1"), ("2024-01-05T1", "10:00:00.12"),
        ("2024-01-05 10:00:00.", "10:00:00.123"), ("2024-01-05 10:00:00 +05:30", "10:00:00."),
        ("2024-01-05 10:00:00\t+05:30", "10:00:00"), ("2024-01-05 10:00:00 UTC", "x"),
        ("2024-01-05 10:00:00.5 +05:30", "10:00:00.5"), ("2024-01-05 10:00:00.Z", "10:00:00.01"),
        ("2024-01-05 10:00:00 +5", "1:2:3.4"), ("2024-01-05 10:00Z", "10:00:00.1234"),
        ("2024-01-05 10:00 +05:30", "10:00:00.999"), ("2024-01-05 garbage", "23:59:59.9"),
        ("2024-01-05T", "00:00:00.0"), (" 2024-01-05 x ", "10:00:00.1"),
        ("2024-01-05x", "10:00:00.1"), ("2024-01 x", "10:00:00.1"), ("2024-01-05\tx", "10:00:00.1"),
    ]]


@pytest.mark.parametrize("zone", ["UTC", "+05:30"])
@pytest.mark.parametrize("expr, kind", [
    ("TO_TIMESTAMP(s)", "T"), ("CAST(s AS DATE)", "D"), ("TO_DATE(s)", "D"),
    ("TO_TIMESTAMP(p, 'H:m:s.SSS')", "T"), ("TO_TIMESTAMP(p, 'HH:mm:ss.SS')", "T"),
])
def test_sql_date_parsing_forms(spark, tmp_path, expr, kind, zone):
    want, got = _date_rows(spark, expr, zone, tmp_path, kind, rows=_PARSE_ROWS)
    np.testing.assert_allclose(got, want, rtol=1e-12, err_msg=f"{expr} in {zone}")


# ── Row errors: handle_unknown / handleInvalid "error" ───────────────────────

@pytest.mark.parametrize("make", ["OneHotEncoder", "OrdinalEncoder"])
@pytest.mark.parametrize("handle, raises", [("error", True), ("ignore", False),
                                            ("use_encoded_value", False)])
def test_sklearn_encoders_raise_where_scikit_learn_does(make, handle, raises):
    import omle_runtime as omr
    import pandas as pd
    import sklearn.preprocessing as P

    from omle.proto.convert import ir_to_proto
    from omle_convert import from_sklearn
    if make == "OneHotEncoder" and handle == "use_encoded_value":
        pytest.skip("OneHotEncoder has no use_encoded_value")
    if make == "OrdinalEncoder" and handle == "ignore":
        pytest.skip("OrdinalEncoder has no ignore")
    kw = {"unknown_value": -1} if handle == "use_encoded_value" else {}
    if make == "OneHotEncoder":
        kw["sparse_output"] = False
    X = pd.DataFrame({"s": ["a", "b", "a"], "t": ["x", "y", "y"]})
    enc = getattr(P, make)(handle_unknown=handle, **kw).fit(X)
    rt = omr.load_bytes(ir_to_proto(from_sklearn(enc, X=X)).SerializeToString())
    seen = pd.DataFrame({"s": ["b", "a"], "t": ["x", "y"]})
    np.testing.assert_allclose(np.asarray(rt.predict(seen), float), enc.transform(seen))
    unseen = pd.DataFrame({"s": ["a", "zzz"], "t": ["x", "y"]})
    if raises:
        with pytest.raises(ValueError):
            enc.transform(unseen)
        with pytest.raises(omr.RowError, match=r"row 1: .*'zzz' is not a known category"):
            rt.predict(unseen)
        _, errors = rt.predict_rows(unseen)
        assert {e.row for e in errors} == {1}
    else:
        np.testing.assert_allclose(np.asarray(rt.predict(unseen), float), enc.transform(unseen))


def _spark_raises(df_fn):
    try:
        df_fn().collect()
    except Exception:  # noqa: BLE001 - Spark's job failure, whatever its class
        return True
    return False


@pytest.mark.parametrize("case", ["vector_indexer", "target_encoder", "index_to_string",
                                  "min_hash_lsh"])
def test_spark_stages_raise_where_spark_does(spark, tmp_path, case):
    """An input Spark refuses (handleInvalid="error", its default, or an
    unseen index, or an empty vector) is a row error in the converted model;
    the other rows convert as before."""
    import omle_runtime as omr
    import pandas as pd
    from pyspark.ml.linalg import Vectors

    from omle.proto.convert import ir_to_proto
    if case == "vector_indexer":
        train = spark.createDataFrame([(Vectors.dense([0.0, 1.5]),), (Vectors.dense([1.0, 2.5]),)], ["v"])
        stage = F.VectorIndexer(inputCol="v", outputCol="o", maxCategories=3).fit(train)
        good, bad = [[1.0, 1.5]], [[2.0, 1.5], [float("nan"), 1.5]]
        frame = lambda rows: spark.createDataFrame([(Vectors.dense(r),) for r in rows], ["v"])  # noqa: E731
    elif case == "min_hash_lsh":
        # In a pipeline whose VectorAssembler declares the vector's width.
        from pyspark.ml import Pipeline
        train = spark.createDataFrame([(1.0, 0.0, 1.0)], "a double, b double, c double")
        stage = Pipeline(stages=[F.VectorAssembler(inputCols=["a", "b", "c"], outputCol="v"),
                                 F.MinHashLSH(inputCol="v", outputCol="o", numHashTables=2,
                                              seed=3)]).fit(train)
        good, bad = [[1.0, 0.0, 1.0]], [[0.0, 0.0, 0.0]]
        frame = lambda rows: spark.createDataFrame(rows, "a double, b double, c double")  # noqa: E731
    elif case == "target_encoder":
        train = spark.createDataFrame([(0.0, 1.0), (1.0, 0.0), (0.0, 1.0)], "c double, y double")
        stage = F.TargetEncoder(inputCols=["c"], outputCols=["o"], labelCol="y",
                                targetType="binary").fit(train)
        good, bad = [[1.0]], [[7.0], [None]]
        frame = lambda rows: spark.createDataFrame([(r[0], 0.0) for r in rows], "c double, y double")  # noqa: E731
    else:
        stage = F.IndexToString(inputCol="i", outputCol="o", labels=["a", "b"])
        good, bad = [[1.0]], [[5.0]]
        frame = lambda rows: spark.createDataFrame([(r[0],) for r in rows], "i double")  # noqa: E731
    for rows in bad:
        assert _spark_raises(lambda rows=rows: stage.transform(frame([rows])).select("o"))
    stage.save(str(tmp_path / "s"))
    ir = from_spark(str(tmp_path / "s"))
    rt = omr.load_bytes(ir_to_proto(ir).SerializeToString())
    name = ir.inputs[0].name

    def run(rows):
        if case == "vector_indexer":
            return rt.predict(np.asarray(rows, dtype=float))
        if case == "min_hash_lsh":
            return rt.predict(pd.DataFrame(rows, columns=[i.name for i in ir.inputs]))
        return rt.predict(pd.DataFrame({name: [r[0] for r in rows]}))
    run(good)                                           # no error
    for rows in bad:
        with pytest.raises(omr.RowError):
            run([rows])


# ── Spark's ANSI mode: raising where it raises ───────────────────────────────

@pytest.mark.parametrize("expr, good, bad", [
    ("CAST(s AS INT)", ["12", " 7 "], ["1.5", "abc"]),
    ("CAST(s AS DOUBLE)", ["1.5", "1e3"], ["abc"]),
    ("CAST(s AS BOOLEAN)", ["true", "no"], ["maybe"]),
    ("CAST(s AS DATE)", ["2024-01-05"], ["2024-13-05"]),
    ("TO_DATE(s, 'dd/MM/yyyy')", ["05/01/2024"], ["2024-01-05"]),
    ("CAST(n / d AS DOUBLE)", None, None),
    ("CAST(n % d AS DOUBLE)", None, None),
])
def test_ansi_mode_raises_where_spark_does(spark, tmp_path, expr, good, bad):
    """ansi=True: a malformed value, or a zero divisor, is a row error, as
    Spark with ANSI mode on raises; the other rows give Spark's values, and a
    TRY_CAST or a null input is never an error."""
    import omle_runtime as omr
    import pandas as pd
    from pyspark.ml import Pipeline

    from omle.proto.convert import ir_to_proto
    if good is None:                                    # the division cases
        rows_good, rows_bad = [("x", 7.0, 2.0), ("x", None, 0.0)], [("x", 7.0, 0.0)]
    else:
        rows_good = [(v, 1.0, 1.0) for v in good] + [(None, 1.0, 1.0)]
        rows_bad = [(v, 1.0, 1.0) for v in bad]
    schema = "s string, n double, d double"
    stmt = f"SELECT *, {expr} AS o FROM __THIS__"
    old = spark.conf.get("spark.sql.ansi.enabled")
    spark.conf.set("spark.sql.ansi.enabled", "true")
    try:
        frame = spark.createDataFrame(rows_good, schema)
        pipe = Pipeline(stages=[F.SQLTransformer(statement=stmt)]).fit(frame)
        conv = "DATEDIFF(o, DATE'1970-01-01')" if "DATE" in expr else "o"
        want = [r[0] for r in pipe.transform(frame).selectExpr(f"CAST({conv} AS DOUBLE)").collect()]
        for row in rows_bad:
            assert _spark_raises(lambda row=row: pipe.transform(
                spark.createDataFrame([row], schema)).select("o"))
        pipe.save(str(tmp_path / "pipe"))
    finally:
        spark.conf.set("spark.sql.ansi.enabled", old)
    # n and d of different types: inputs of their own (columns of one numeric
    # type would be one matrix input), as predict_rows takes them.
    ir = from_spark(str(tmp_path / "pipe"), ansi=True,
                    column_types={"s": "string", "n": "double", "d": "float"})
    rt = omr.load_bytes(ir_to_proto(ir).SerializeToString())
    names = [i.name for i in ir.inputs]

    def frame_of(rows):
        df = pd.DataFrame(rows, columns=["s", "n", "d"])
        return df[names]
    out, errors = rt.predict_rows(frame_of(rows_good), outputs=["o"])
    assert errors == []
    np.testing.assert_allclose(out["o"].ravel().astype(float),
                               [np.nan if w is None else w for w in want])
    for row in rows_bad:
        with pytest.raises(omr.RowError, match="ANSI mode raises"):
            rt.predict(frame_of([row]))


def test_ansi_mode_off_gives_null_and_the_live_converter_reads_the_session(spark, tmp_path):
    import omle_runtime as omr
    import pandas as pd
    from pyspark.ml import Pipeline

    from omle.proto.convert import ir_to_proto
    from omle_convert.spark import from_spark_live
    frame = spark.createDataFrame([("12",)], "s string")
    pipe = Pipeline(stages=[F.SQLTransformer(
        statement="SELECT *, CAST(s AS INT) AS o FROM __THIS__")]).fit(frame)
    bad = pd.DataFrame({"s": ["abc"]})
    off = from_spark_live(pipe, dataset=frame, ansi=False, n_verify=0, n_warmup=0, n_sample=0)
    rt = omr.load_bytes(ir_to_proto(off).SerializeToString())
    assert np.isnan(np.asarray(rt.predict(bad), float)).all()
    old = spark.conf.get("spark.sql.ansi.enabled")
    spark.conf.set("spark.sql.ansi.enabled", "true")
    try:
        on = from_spark_live(pipe, dataset=frame, n_verify=0, n_warmup=0, n_sample=0)
    finally:
        spark.conf.set("spark.sql.ansi.enabled", old)
    with pytest.raises(omr.RowError):
        omr.load_bytes(ir_to_proto(on).SerializeToString()).predict(bad)


# ── Writing dates, timestamps and numbers as strings ─────────────────────────

def _string_rows(spark, expr, zone, tmp_path, rows, schema, columns, types):
    """Spark's and the converted model's string values of expr, Spark's
    session in zone; the model's inputs as Spark computes them (dates as days,
    timestamps as milliseconds)."""
    import omle_runtime as omr
    import pandas as pd
    from omle_runtime import _ext
    from pyspark.ml import Pipeline

    import omle
    from omle.proto.convert import ir_to_proto
    old = spark.conf.get("spark.sql.session.timeZone")
    ansi = spark.conf.get("spark.sql.ansi.enabled")
    spark.conf.set("spark.sql.session.timeZone", zone)
    spark.conf.set("spark.sql.ansi.enabled", "false")
    try:
        frame = spark.createDataFrame(rows, schema).selectExpr(*columns)
        pipe = Pipeline(stages=[F.SQLTransformer(
            statement=f"SELECT *, {expr} AS o FROM __THIS__")]).fit(frame)
        want = [r[0] for r in pipe.transform(frame).select("o").collect()]
        conv = [f"CAST(DATEDIFF({c}, DATE'1970-01-01') AS DOUBLE) {c}" if t == "date" else
                f"CAST(UNIX_MILLIS({c}) AS DOUBLE) {c}" if t == "timestamp" else
                c if t == "string" else f"CAST({c} AS DOUBLE) {c}" for c, t in types.items()]
        inputs = frame.selectExpr(*conv).toPandas()
        pipe.save(str(tmp_path / "pipe"))
    finally:
        spark.conf.set("spark.sql.session.timeZone", old)
        spark.conf.set("spark.sql.ansi.enabled", ansi)
    ir = from_spark(str(tmp_path / "pipe"), time_zone=zone, column_types=types)
    assert omle.validate(ir).is_valid, str(omle.validate(ir))
    rt = omr.load_bytes(ir_to_proto(ir).SerializeToString())
    names = [i.name for i in ir.inputs]
    cols = [np.array([None if pd.isna(v) else v for v in inputs[c]], dtype=object)
            if types[c] == "string" else inputs[c].to_numpy(dtype=float) for c in names]
    got = list(np.asarray(_ext.model_predict_columns(rt._ptr, names, cols, ["o"])["o"]).ravel())
    return want, got


@pytest.mark.parametrize("zone", ["UTC", "+05:30"])
@pytest.mark.parametrize("expr", [
    "DATE_FORMAT(t, 'yyyy-MM-dd HH:mm:ss.SSS')", "DATE_FORMAT(t, \"yyyy-MM-dd'T'HH:mm:ssXXX\")",
    "DATE_FORMAT(d, 'dd/MM/yy')", "DATE_FORMAT(t, 'd/M/yyyy H:m:s.S')", "DATE_FORMAT(s, 'yyyyMMdd')",
    "FROM_UNIXTIME(n * 86400 + 3725)", "FROM_UNIXTIME(n * 1000000, 'yyyy-MM-dd HH:mm XX')",
    "CAST(d AS STRING)", "CAST(t AS STRING)",
])
def test_sql_date_formatting(spark, tmp_path, expr, zone):
    want, got = _string_rows(spark, expr, zone, tmp_path, _DATE_ROWS, _DATE_SCHEMA, _DATE_COLUMNS,
                             {"d": "date", "t": "timestamp", "s": "string", "p": "string",
                              "n": "int"})
    assert [g or None for g in got] == want, f"{expr} in {zone}"


# 2147483646, not the INT maximum: Spark's INT arithmetic wraps past it (ANSI off),
# the spec's does not (docs/spark.md, Known gaps: integer overflow).
_NUMBER_ROWS = [(1.0, 0.1, 12), (0.001, 1e7, -3), (1e-4, 3.4028235e38, 0), (1e7, 1.5, 2147483646),
                (123456789.0, 123456.79, 7), (0.1 + 0.2, -0.0, 1), (-0.0, 1e-5, -1),
                (5e-324, 0.3, 9), (1.7976931348623157e308, 2.5e-3, 10), (None, None, None)]


@pytest.mark.parametrize("expr", ["CAST(x AS STRING)", "CAST(f AS STRING)", "CAST(i AS STRING)",
                                  "CAST(x / 3 AS STRING)", "CAST(i + 1 AS STRING)",
                                  "CAST(f * 2 AS STRING)", "STRING(x)"])
def test_sql_number_to_string(spark, tmp_path, expr):
    """A DOUBLE or FLOAT as Java writes it (Spark on Java 17 may differ in
    the last digit for a value whose shortest form JDK 17 does not find; none
    of these), an integer plainly."""
    want, got = _string_rows(spark, expr, "UTC", tmp_path, _NUMBER_ROWS,
                             "x double, f float, i int", ("x", "f", "i"),
                             {"x": "double", "f": "float", "i": "int"})
    assert [g or None for g in got] == want, expr


def test_a_number_of_unknown_type_is_refused_as_a_string(spark, tmp_path):
    from pyspark.ml import Pipeline
    Pipeline(stages=[F.SQLTransformer(statement="SELECT *, CAST(x AS STRING) AS o FROM __THIS__")]) \
        .fit(spark.createDataFrame([(1.0,)], "x double")).save(str(tmp_path / "pipe"))
    with pytest.raises(NotImplementedError, match="column_types"):
        from_spark(str(tmp_path / "pipe"))


# ── Tuned models and a FeatureHasher saved alone ─────────────────────────────

def _saved_matches(spark, tmp_path, model, df, columns):
    """A model saved alone converts and gives Spark's values of columns."""
    from omle_runtime import _ext, _prepare_col_data
    model.save(str(tmp_path / "m"))
    test = df.drop(columns="label")
    rows = model.transform(spark.createDataFrame(test)).collect()
    rt = _runtime(tmp_path / "m")
    cn, cd = _prepare_col_data(test)
    got = _ext.model_predict_columns(rt._ptr, cn, cd, columns)
    for col in columns:
        want = [r[col].toArray() if hasattr(r[col], "toArray") else r[col] for r in rows]
        np.testing.assert_allclose(np.asarray(got[col]).reshape(len(rows), -1),
                                   np.asarray(want, dtype=float).reshape(len(rows), -1),
                                   rtol=1e-9, atol=1e-9, err_msg=col)


@pytest.mark.parametrize("search", ["CrossValidator", "TrainValidationSplit"])
@pytest.mark.parametrize("nested", [False, True], ids=["alone", "a pipeline stage"])
def test_a_tuned_pipeline_is_its_best_model(spark, tmp_path, search, nested):
    """A CrossValidatorModel / TrainValidationSplitModel whose best model is a
    PipelineModel (tuning a whole pipeline), saved alone or as a stage."""
    from pyspark.ml import Pipeline
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    from pyspark.ml.tuning import (
        CrossValidator,
        ParamGridBuilder,
        TrainValidationSplit,
    )
    df = _frame(2)
    lr = C.LogisticRegression()
    grid = ParamGridBuilder().addGrid(lr.regParam, [0.0, 0.5]).build()
    kw = dict(estimator=Pipeline(stages=[_assembled(), lr]), estimatorParamMaps=grid,
              evaluator=BinaryClassificationEvaluator(), seed=1)
    tuner = (CrossValidator(numFolds=2, **kw) if search == "CrossValidator"
             else TrainValidationSplit(**kw))
    model = (Pipeline(stages=[tuner]) if nested else tuner).fit(spark.createDataFrame(df))
    _saved_matches(spark, tmp_path, model, df, ["prediction", "probability"])


def test_a_feature_hasher_saved_alone(spark, tmp_path):
    df = _frame(2).assign(c=lambda d: np.where(d.a > 0, "x", "y"))
    model = F.FeatureHasher(inputCols=["a", "b", "c"], outputCol="h", numFeatures=16)
    _saved_matches(spark, tmp_path, model, df.drop(columns="label").assign(label=0.0), ["h"])



# ── Literals, casts and comparisons of string literals, and more functions ───

_MORE_ROWS = [(7.5, 2.0, "  Spark SQL  ", "ab"), (-7.0, 3.0, "xxhixx", "b"),
              (None, 0.0, None, None), (0.25, -2.0, "", "a"), (3.14159, 4.0, "a1b22c333", "abc"),
              (-2.5, -4.0, "x12y", None)]


@pytest.mark.parametrize("expr", [
    # ceil / floor at a scale (they ignored it)
    "CEIL(a, 2)", "FLOOR(a, 1)", "CEIL(a, -1)", "FLOOR(a, 0)",
    # a string literal cast, or compared with a number (it gave null)
    "CAST('10' AS INT) + a", "CAST(' 2.5 ' AS DOUBLE) * a", "TRY_CAST('x' AS INT) + a",
    "CONCAT(CAST('12' AS STRING), t)", "CAST(a < '1' AS DOUBLE)", "CAST(a = '7.5' AS DOUBLE)",
    "CAST('0.25' <= a AS DOUBLE)", "CAST(a <> '7.5' AS DOUBLE)",
    "CAST(1.1 < '1' AS DOUBLE) + a", "CAST(2.0 >= '2.1' OR a > 1.5 AS DOUBLE)",
    # TRUE, FALSE and NULL
    "IF(a > 0, TRUE, FALSE)", "CAST(NOT (a > 0) OR FALSE AS DOUBLE)",
    "CASE WHEN a > 0 THEN s ELSE NULL END", "COALESCE(s, NULL, t)", "IF(a > 0, a, NULL)",
    "NVL(NULL, b)", "CONCAT_WS('-', s, NULL, t)", "CASE WHEN a > 0 THEN NULL ELSE t END",
    # aliases
    "CAST(ISNULL(a) AS DOUBLE)", "CAST(ISNOTNULL(s) AS DOUBLE)", "ZEROIFNULL(a)", "NULLIFZERO(b)",
    "CAST(REGEXP(s, r'\\d+') AS DOUBLE)", "CAST(RLIKE(s, r'^[a-z]\\d') AS DOUBLE)",
    "REGEXP_REPLACE(s, r'(\\d+)', '#')", "CAST(EQUAL_NULL(a, b) AS DOUBLE)",
    "IFNULL(a, 9.0)",
    # arithmetic
    "CAST(a AS BIGINT) DIV CAST(b AS BIGINT)", "PMOD(a, b)", "TRY_ADD(a, b)",
    "TRY_SUBTRACT(a, b)", "TRY_MULTIPLY(a, b)", "TRY_DIVIDE(a, b)", "TRY_MOD(a, b)",
    # constants and angles
    "PI() * a", "E() + a", "DEGREES(a)", "RADIANS(a)", "COT(a)", "SEC(a)", "CSC(a)",
    "WIDTH_BUCKET(a, 0.0, 10.0, 5)", "WIDTH_BUCKET(a, 10.0, -10.0, 4)",
    # strings
    "LEFT(s, 3)", "RIGHT(s, 4)", "RIGHT(s, 0)", "REPEAT(t, 3)", "CONCAT(SPACE(2), t)",
    "BTRIM(s)", "BTRIM(s, 'x ')", "ELT(2, s, t, 'z')",
    "ELT(IF(b > 0 AND b < 4, CAST(b AS INT), 1), s, t, 'z')",
    "REGEXP_SUBSTR(s, '[0-9]+')",
    # omle.functions 0.3
    "ATAN2(a, b)", "ASINH(a)", "ASINH(a * -40.0)", "ACOSH(ABS(a) + 1.0)", "ACOSH(a)",
    "ATANH(a / 10.0)", "ATANH(a)", "CBRT(a)", "REVERSE(s)", "ASCII(s)", "CHR(CAST(b AS INT) + 65)",
    "CHR(CAST(a AS INT) + 321)", "SUBSTRING_INDEX(s, 'x', 2)", "SUBSTRING_INDEX(s, 'x', -1)",
    "SUBSTRING_INDEX(s, ' ', -2)", "LEVENSHTEIN(s, t)", "LEVENSHTEIN(s, t, 3)",
    "REGEXP_COUNT(s, '[0-9]+')", "REGEXP_COUNT(s, 'x*')", "REGEXP_INSTR(s, '[0-9]')",
    "OCTET_LENGTH(s)", "BIT_LENGTH(s)",
])
def test_sql_more_functions(spark, tmp_path, expr):
    """Functions the survey of Spark's own examples found refused or wrong,
    against Spark on rows with nulls, negatives and padded strings."""
    # The columns' types, as from_spark_live reads them: a column compared with
    # a string literal is otherwise taken for a string.
    rows = _sql_rows(spark, f"SELECT {expr} AS o FROM __THIS__", _MORE_ROWS, _NULL_SCHEMA,
                     tmp_path, column_types={"a": "double", "b": "double", "s": "string",
                                             "t": "string"})
    for col, (want, got) in rows.items():
        if any(isinstance(w, str) for w in want):
            assert got == want, (col, expr)
        else:
            np.testing.assert_allclose(
                np.asarray([np.nan if g is None else g for g in got], float),
                np.asarray([np.nan if w is None else w for w in want], float),
                rtol=1e-12, atol=1e-12, err_msg=expr)


def test_sql_nanvl_is_refused(spark, tmp_path):
    """NANVL gives y for a NaN x and null for a null one: one value in the format."""
    from pyspark.ml import Pipeline
    frame = spark.createDataFrame(_MORE_ROWS, _NULL_SCHEMA)
    Pipeline(stages=[F.SQLTransformer(statement="SELECT NANVL(a, b) AS o FROM __THIS__")]) \
        .fit(frame).save(str(tmp_path / "pipe"))
    with pytest.raises(NotImplementedError, match="NANVL"):
        from_spark(str(tmp_path / "pipe"))
