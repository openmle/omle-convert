"""Tests for omle_convert.spark (no-Spark reader).

Covers every supported Spark ML stage listed in the README.
The save step requires PySpark; the load step uses only pyarrow — no JVM needed.
"""
import pytest

try:
    import pyspark.ml.classification as C
    import pyspark.ml.clustering as CL
    import pyspark.ml.feature as F
    import pyspark.ml.regression as R
    from pyspark.ml.linalg import Vectors
    from pyspark.sql import SparkSession
    HAS_PYSPARK = True
except ImportError:
    HAS_PYSPARK = False

pytestmark = pytest.mark.skipif(not HAS_PYSPARK, reason="pyspark not installed")

import numpy as np

import omle
from omle.ir.enums import TaskType
from omle_convert.spark import from_spark

# ── Fixtures ───────────────────────────────────────────────────────────────────




# ── Feature transformers ───────────────────────────────────────────────────────

class TestFeatureTransformers:

    def test_standard_scaler(self, binary_df, tmp_path):
        model = F.StandardScaler(
            inputCol="features", outputCol="out", withMean=True, withStd=True,
        ).fit(binary_df)
        model.save(str(tmp_path / "std_scaler"))
        m = from_spark(str(tmp_path / "std_scaler"))
        assert any(n.op == "StandardScaler" for n in m.nodes)
        node = next(n for n in m.nodes if n.op == "StandardScaler")
        assert node.name == "standard_scaler_model"           # snake_case of Spark class
        # input: featuresCol name, dtype FLOAT64, shape [-1, n_features]
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype  == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape  == [-1, 3]
        # node output: outputCol name, dtype FLOAT64, same shape as input
        no = node.outputs[0]
        assert no.name == "out"
        assert no.type.dtype  == omle.DataType.FLOAT64
        assert no.type.shape  == [-1, 3]
        # model output: same as node output for transformer
        assert m.outputs[0].name == "out"
        assert m.outputs[0].type.dtype  == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape  == [-1, 3]

    def test_min_max_scaler(self, binary_df, tmp_path):
        model = F.MinMaxScaler(inputCol="features", outputCol="out").fit(binary_df)
        model.save(str(tmp_path / "mm_scaler"))
        m = from_spark(str(tmp_path / "mm_scaler"))
        assert any(n.op == "MinMaxScaler" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype  == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape  == [-1, 3]
        assert m.outputs[0].name == "out"
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1, 3]
        nd = next(n for n in m.nodes if n.op == "MinMaxScaler")
        assert nd.outputs[0].name == "out"
        assert nd.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert nd.outputs[0].type.shape == [-1, 3]

    def test_max_abs_scaler(self, binary_df, tmp_path):
        model = F.MaxAbsScaler(inputCol="features", outputCol="out").fit(binary_df)
        model.save(str(tmp_path / "ma_scaler"))
        m = from_spark(str(tmp_path / "ma_scaler"))
        assert any(n.op == "MaxAbsScaler" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype  == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape  == [-1, 3]
        assert m.outputs[0].name == "out"
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1, 3]
        nd = next(n for n in m.nodes if n.op == "MaxAbsScaler")
        assert nd.outputs[0].name == "out"
        assert nd.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert nd.outputs[0].type.shape == [-1, 3]

    def test_normalizer(self, binary_df, tmp_path):
        # Normalizer is a Transformer (no fit step), save it directly
        F.Normalizer(inputCol="features", outputCol="out", p=2.0).save(str(tmp_path / "norm"))
        m = from_spark(str(tmp_path / "norm"), n_features=3)
        assert any(n.op == "Normalizer" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype  == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape  == [-1, 3]
        assert m.outputs[0].name == "out"
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1]
        nd = next(n for n in m.nodes if n.op == "Normalizer")
        assert nd.outputs[0].name == "out"

    def test_binarizer(self, binary_df, tmp_path):
        F.Binarizer(inputCol="features", outputCol="out", threshold=3.0).save(str(tmp_path / "bin"))
        m = from_spark(str(tmp_path / "bin"), n_features=3)
        assert any(n.op == "Binarizer" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype  == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape  == [-1, 3]
        assert m.outputs[0].name == "out"
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1]
        nd = next(n for n in m.nodes if n.op == "Binarizer")
        assert nd.outputs[0].name == "out"

    def test_string_indexer_single(self, spark, tmp_path):
        df = spark.createDataFrame([("cat",), ("dog",), ("cat",), ("bird",), ("dog",), ("cat",)], ["animal"])
        model = F.StringIndexer(inputCol="animal", outputCol="animal_idx").fit(df)
        model.save(str(tmp_path / "si"))
        m = from_spark(str(tmp_path / "si"))
        assert any(n.op == "LabelEncoder" for n in m.nodes)
        assert m.inputs[0].name == "animal"
        assert m.inputs[0].type.dtype  == omle.DataType.STRING
        assert m.inputs[0].type.shape  == [-1]
        assert m.outputs[0].name == "animal_idx"
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1]
        enc_node = next(n for n in m.nodes if n.op == "LabelEncoder")
        assert enc_node.outputs[0].name == "animal_idx"
        assert enc_node.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert enc_node.outputs[0].type.shape == [-1]

    def test_string_indexer_multi_column(self, spark, tmp_path):
        df = spark.createDataFrame(
            [("cat", "red"), ("dog", "blue"), ("cat", "red"), ("bird", "green"), ("dog", "blue"), ("cat", "red")],
            ["animal", "color"],
        )
        model = F.StringIndexer(inputCols=["animal", "color"], outputCols=["a_idx", "c_idx"]).fit(df)
        model.save(str(tmp_path / "si_multi"))
        m = from_spark(str(tmp_path / "si_multi"))
        # one LabelEncoder node for both columns, one [n, 2] output named per column
        ops = [n.op for n in m.nodes]
        assert ops.count("LabelEncoder") == 1
        enc_node = next(n for n in m.nodes if n.op == "LabelEncoder")
        for inp in m.inputs:
            assert inp.type.dtype  == omle.DataType.STRING
            assert inp.type.shape  == [-1]
        input_names = {i.name for i in m.inputs}
        assert "animal" in input_names
        assert "color"  in input_names
        assert len(enc_node.outputs) == 1
        out = enc_node.outputs[0]
        assert out.field_names == ["a_idx", "c_idx"]
        assert out.type.dtype == omle.DataType.FLOAT64
        assert out.type.shape == [-1, 2]
        assert [(o.name, o.field_names, o.type.shape) for o in m.outputs] == [
            (out.name, ["a_idx", "c_idx"], [-1, 2])]

    def test_one_hot_encoder(self, spark, tmp_path):
        from pyspark.ml import Pipeline
        df = spark.createDataFrame([("cat",), ("dog",), ("cat",), ("bird",), ("dog",), ("cat",)], ["animal"])
        fitted = Pipeline(stages=[
            F.StringIndexer(inputCol="animal", outputCol="animal_idx"),
            F.OneHotEncoder(inputCol="animal_idx", outputCol="animal_ohe"),
        ]).fit(df)
        fitted.save(str(tmp_path / "ohe"))
        m = from_spark(str(tmp_path / "ohe"))
        assert any(n.op == "LabelEncoder"   for n in m.nodes)
        assert any(n.op == "OneHotEncoder"  for n in m.nodes)
        # pipeline: first stage inputCol → model input
        assert m.inputs[0].name == "animal"
        assert m.inputs[0].type.dtype == omle.DataType.STRING
        assert m.inputs[0].type.shape == [-1]
        # LabelEncoder intermediate output
        le_node  = next(n for n in m.nodes if n.op == "LabelEncoder")
        assert le_node.outputs[0].name == "animal_idx"
        assert le_node.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert le_node.outputs[0].type.shape == [-1]
        # OHE output: 3 categories → 2-wide vector (drop-last)
        ohe_node = next(n for n in m.nodes if n.op == "OneHotEncoder")
        assert ohe_node.outputs[0].name == "animal_ohe"
        assert ohe_node.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert ohe_node.outputs[0].type.shape == [-1, 2]
        assert m.outputs[0].name == "animal_ohe"
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1, 2]

    def test_bucketizer(self, binary_df, tmp_path):
        F.Bucketizer(
            inputCol="features", outputCol="out",
            splits=[-float("inf"), 2.0, 5.0, float("inf")],
        ).save(str(tmp_path / "bucket"))
        m = from_spark(str(tmp_path / "bucket"), n_features=3)
        assert any(n.op == "Bucketizer" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype  == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape  == [-1]
        assert m.outputs[0].name == "out"
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1]
        nd = next(n for n in m.nodes if n.op == "Bucketizer")
        assert nd.outputs[0].name == "out"

    def test_imputer(self, spark, tmp_path):
        from pyspark.sql.types import DoubleType, StructField, StructType
        schema = StructType([
            StructField("a", DoubleType(), True),
            StructField("b", DoubleType(), True),
        ])
        df = spark.createDataFrame([(1.0, 2.0), (None, 3.0), (3.0, None), (4.0, 5.0)], schema)
        model = F.Imputer(inputCols=["a", "b"], outputCols=["a_out", "b_out"]).fit(df)
        model.save(str(tmp_path / "imputer"))
        m = from_spark(str(tmp_path / "imputer"))
        assert any(n.op == "Imputer" for n in m.nodes)
        # inputCols → per-column InputSpecs (scalar FLOAT64)
        input_names  = {i.name for i in m.inputs}
        assert input_names == {"a", "b"}
        for inp in m.inputs:
            assert inp.type.dtype == omle.DataType.FLOAT64
            assert inp.type.shape == [-1]
        # one Imputer node, one [n, 2] output named per column
        nd = next(n for n in m.nodes if n.op == "Imputer")
        assert len(nd.outputs) == 1
        assert nd.outputs[0].field_names == ["a_out", "b_out"]
        assert nd.outputs[0].type.shape == [-1, 2]
        assert [(o.name, o.field_names) for o in m.outputs] == [
            (nd.outputs[0].name, ["a_out", "b_out"])]

    def test_pca(self, binary_df, tmp_path):
        model = F.PCA(k=2, inputCol="features", outputCol="pca_out").fit(binary_df)
        model.save(str(tmp_path / "pca"))
        m = from_spark(str(tmp_path / "pca"))
        # A Linear node, as scikit-learn's PCA converts: the registered form.
        # It was an omle.feature PCA operator, which no registry defines, so
        # every Spark PCA export failed validation.
        assert omle.validate(m).is_valid, str(omle.validate(m))
        node = next(n for n in m.nodes if n.op == "Linear")
        assert node.domain == "omle.ml"
        assert node.linear.task_type == TaskType.TRANSFORM
        assert node.metadata["omle.source.class"] == "org.apache.spark.ml.feature.PCAModel"
        tv = node.linear.coefficients
        coef = tv.tensor or next(e.dense for e in m.tensor_entries if e.id == tv.tensor_ref.id)
        assert coef.type.shape == [2, 3]  # k=2 components over the 3 features
        assert node.linear.intercept is None  # Spark's PCA does not centre
        # input: featuresCol, dtype FLOAT64
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        # node output: outputCol, FLOAT64, shape [-1, k], field_names = ["pca0","pca1"]
        no = node.outputs[0]
        assert no.name == "pca_out"
        assert no.type.dtype  == omle.DataType.FLOAT64
        assert no.type.shape  == [-1, 2]               # k=2 components
        assert no.field_names == ["pca0", "pca1"]
        # model output reflects same type
        assert m.outputs[0].name == "pca_out"
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1, 2]

    def test_vector_assembler_in_pipeline(self, spark, tmp_path):
        from pyspark.ml import Pipeline
        df = spark.createDataFrame([(1.0, 2.0, 0.0), (3.0, 4.0, 1.0), (5.0, 6.0, 0.0),
                                    (7.0, 8.0, 1.0), (2.0, 1.0, 0.0), (4.0, 3.0, 1.0)], ["a", "b", "label"])
        fitted = Pipeline(stages=[
            F.VectorAssembler(inputCols=["a", "b"], outputCol="features"),
            C.LogisticRegression(featuresCol="features", maxIter=5),
        ]).fit(df)
        fitted.save(str(tmp_path / "va"))
        m = from_spark(str(tmp_path / "va"), feature_names=["a", "b"])
        assert any(n.op == "Linear" for n in m.nodes)
        # scalar inputs: FLOAT64 [-1]
        assert m.inputs[0].name == "a" and m.inputs[1].name == "b"
        for inp in m.inputs:
            assert inp.type.dtype == omle.DataType.FLOAT64
            assert inp.type.shape == [-1]
        # Concat node assembles into [-1, 2]
        concat_node = next(n for n in m.nodes if n.op == "Concat")
        assert concat_node.outputs[0].name == "features"
        assert concat_node.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert concat_node.outputs[0].type.shape == [-1, 2]
        assert concat_node.outputs[0].field_names == ["a", "b"]
        # LR outputs
        output_names = {o.name for o in m.outputs}
        assert "prediction"  in output_names
        assert "probability" in output_names
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64
        assert pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64
        assert prob_out.type.shape == [-1, 2]

    def test_vector_slicer(self, binary_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.VectorSlicer(inputCol="features", outputCol="sliced", indices=[0, 2]),
            C.LogisticRegression(featuresCol="sliced", maxIter=5),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "vs"))
        m = from_spark(str(tmp_path / "vs"), n_features=3)
        ops = [n.op for n in m.nodes]
        assert "TakeSlots" in ops
        assert "Linear" in ops
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        # TakeSlots output: 2 selected indices
        ts_node = next(n for n in m.nodes if n.op == "TakeSlots")
        assert ts_node.outputs[0].name == "sliced"
        assert ts_node.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert ts_node.outputs[0].type.shape == [-1, 2]
        # LR final outputs
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64
        assert pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64
        assert prob_out.type.shape == [-1, 2]

    def test_chisq_selector(self, nonneg_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.ChiSqSelector(numTopFeatures=2, featuresCol="features",
                            labelCol="label", outputCol="selected"),
            C.LogisticRegression(featuresCol="selected", maxIter=5),
        ]).fit(nonneg_df)
        fitted.save(str(tmp_path / "chisq"))
        m = from_spark(str(tmp_path / "chisq"), n_features=3)
        assert any(n.op == "TakeSlots" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        # TakeSlots output: 2 top features
        ts_node = next(n for n in m.nodes if n.op == "TakeSlots")
        assert ts_node.outputs[0].name == "selected"
        assert ts_node.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert ts_node.outputs[0].type.shape == [-1, 2]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64  and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 2]

    def test_univariate_feature_selector(self, binary_df, tmp_path):
        if not hasattr(F, "UnivariateFeatureSelector"):
            pytest.skip("UnivariateFeatureSelector requires Spark 3.1+")
        from pyspark.ml import Pipeline
        sel = (F.UnivariateFeatureSelector(
                    featuresCol="features", labelCol="label", outputCol="selected",
                    selectionMode="numTopFeatures")
               .setFeatureType("continuous").setLabelType("categorical").setSelectionThreshold(2))
        fitted = Pipeline(stages=[sel, C.LogisticRegression(featuresCol="selected", maxIter=5)]).fit(binary_df)
        fitted.save(str(tmp_path / "uvfs"))
        m = from_spark(str(tmp_path / "uvfs"), n_features=3)
        assert any(n.op == "TakeSlots" for n in m.nodes)

    def test_variance_threshold_selector(self, binary_df, tmp_path):
        if not hasattr(F, "VarianceThresholdSelector"):
            pytest.skip("VarianceThresholdSelector requires Spark 3.1+")
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.VarianceThresholdSelector(featuresCol="features", outputCol="selected",
                                        varianceThreshold=0.0),
            C.LogisticRegression(featuresCol="selected", maxIter=5),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "vts"))
        m = from_spark(str(tmp_path / "vts"), n_features=3)
        assert any(n.op == "TakeSlots" for n in m.nodes)


# ── Estimators ─────────────────────────────────────────────────────────────────

class TestEstimators:

    def test_logistic_regression_binary(self, binary_df, tmp_path):
        model = C.LogisticRegression(maxIter=5).fit(binary_df)
        model.save(str(tmp_path / "lr_bin"))
        m = from_spark(str(tmp_path / "lr_bin"))
        assert any(n.op == "Linear" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype  == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape  == [-1, 3]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 2]
        nd = next(n for n in m.nodes if n.op == "Linear")
        nd_pred = next(o for o in nd.outputs if o.name == "prediction")
        nd_prob = next(o for o in nd.outputs if o.name == "probability")
        assert nd_pred.type.dtype == omle.DataType.INT64   and nd_pred.type.shape == [-1]
        assert nd_prob.type.dtype == omle.DataType.FLOAT64 and nd_prob.type.shape == [-1, 2]
        assert m.targets[0].name == "label"

    def test_logistic_regression_multiclass(self, multiclass_df, tmp_path):
        model = C.LogisticRegression(maxIter=5).fit(multiclass_df)
        model.save(str(tmp_path / "lr_multi"))
        m = from_spark(str(tmp_path / "lr_multi"))
        assert any(n.op == "Linear" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 2]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 3]

    def test_linear_regression(self, regression_df, tmp_path):
        model = R.LinearRegression(maxIter=5).fit(regression_df)
        model.save(str(tmp_path / "lr_reg"))
        m = from_spark(str(tmp_path / "lr_reg"))
        assert any(n.op == "Linear" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 2]
        assert {o.name for o in m.outputs} == {"prediction"}
        pred_out = m.outputs[0]
        assert pred_out.type.dtype == omle.DataType.FLOAT64
        assert pred_out.type.shape == [-1]
        nd = next(n for n in m.nodes if n.op == "Linear")
        assert nd.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert nd.outputs[0].type.shape == [-1]
        assert m.targets[0].name == "label"

    def test_linear_svc(self, binary_df, tmp_path):
        model = C.LinearSVC(maxIter=5).fit(binary_df)
        model.save(str(tmp_path / "lsvc"))
        m = from_spark(str(tmp_path / "lsvc"))
        assert any(n.op == "SVM" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        # A LinearSVC has no probabilities: the label and the margin d, a
        # SCORE in one column (Spark's rawPrediction is [-d, d]).
        assert [(o.name, o.role) for o in m.outputs] == [
            ("prediction", omle.OutputRole.PREDICTION), ("rawPrediction", omle.OutputRole.SCORE)]
        pred_out, score_out = m.outputs
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert score_out.type.dtype == omle.DataType.FLOAT64 and score_out.type.shape == [-1]
        nd = next(n for n in m.nodes if n.op == "SVM")
        assert [(o.name, o.role) for o in nd.outputs] == [(o.name, o.role) for o in m.outputs]

    def test_generalized_linear_regression_identity(self, regression_df, tmp_path):
        model = R.GeneralizedLinearRegression(family="gaussian", link="identity", maxIter=5).fit(regression_df)
        model.save(str(tmp_path / "glm_id"))
        m = from_spark(str(tmp_path / "glm_id"))
        assert any(n.op == "Linear" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 2]
        assert m.outputs[0].name == "prediction"
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1]
        nd = next(n for n in m.nodes if n.op == "Linear")
        assert nd.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert nd.outputs[0].type.shape == [-1]

    def test_generalized_linear_regression_log(self, regression_df, tmp_path):
        model = R.GeneralizedLinearRegression(family="poisson", link="log", maxIter=5).fit(regression_df)
        model.save(str(tmp_path / "glm_log"))
        m = from_spark(str(tmp_path / "glm_log"))
        node = next(n for n in m.nodes if n.op == "Linear")
        assert node.linear.post_transform.name == "EXP"
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 2]
        assert m.outputs[0].name == "prediction"
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1]
        assert node.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert node.outputs[0].type.shape == [-1]

    def test_dt_classifier_binary(self, binary_df, tmp_path):
        model = C.DecisionTreeClassifier(maxDepth=3).fit(binary_df)
        model.save(str(tmp_path / "dt_clf"))
        m = from_spark(str(tmp_path / "dt_clf"))
        assert any(n.op == "TreeEnsemble" for n in m.nodes)
        node = next(n for n in m.nodes if n.op == "TreeEnsemble")
        assert len(node.tree_ensemble.trees) == 1
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 2]
        nd_pred = next(o for o in node.outputs if o.name == "prediction")
        nd_prob = next(o for o in node.outputs if o.name == "probability")
        assert nd_pred.type.dtype == omle.DataType.INT64   and nd_pred.type.shape == [-1]
        assert nd_prob.type.dtype == omle.DataType.FLOAT64 and nd_prob.type.shape == [-1, 2]

    def test_dt_classifier_multiclass(self, multiclass_df, tmp_path):
        model = C.DecisionTreeClassifier(maxDepth=3).fit(multiclass_df)
        model.save(str(tmp_path / "dt_clf_mc"))
        m = from_spark(str(tmp_path / "dt_clf_mc"))
        assert any(n.op == "TreeEnsemble" for n in m.nodes)
        node = next(n for n in m.nodes if n.op == "TreeEnsemble")
        # One tree whose leaves hold the class distribution (vector leaves).
        assert len(node.tree_ensemble.trees) == 1
        assert node.tree_ensemble.trees[0].leaf_width == 3
        assert not node.tree_ensemble.tree_group
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 2]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 3]

    def test_dt_regressor(self, regression_df, tmp_path):
        model = R.DecisionTreeRegressor(maxDepth=3).fit(regression_df)
        model.save(str(tmp_path / "dt_reg"))
        m = from_spark(str(tmp_path / "dt_reg"))
        assert any(n.op == "TreeEnsemble" for n in m.nodes)
        node = next(n for n in m.nodes if n.op == "TreeEnsemble")
        assert node.tree_ensemble.trees[0].num_nodes > 0
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 2]
        assert {o.name for o in m.outputs} == {"prediction"}
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1]
        assert node.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert node.outputs[0].type.shape == [-1]

    def test_rf_classifier_binary(self, binary_df, tmp_path):
        model = C.RandomForestClassifier(numTrees=3, maxDepth=2, seed=42).fit(binary_df)
        model.save(str(tmp_path / "rf_clf"))
        m = from_spark(str(tmp_path / "rf_clf"))
        node = next(n for n in m.nodes if n.op == "TreeEnsemble")
        assert len(node.tree_ensemble.trees) == 3
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 2]
        nd_pred = next(o for o in node.outputs if o.name == "prediction")
        nd_prob = next(o for o in node.outputs if o.name == "probability")
        assert nd_pred.type.dtype == omle.DataType.INT64   and nd_pred.type.shape == [-1]
        assert nd_prob.type.dtype == omle.DataType.FLOAT64 and nd_prob.type.shape == [-1, 2]

    def test_rf_classifier_multiclass(self, multiclass_df, tmp_path):
        model = C.RandomForestClassifier(numTrees=3, maxDepth=2, seed=42).fit(multiclass_df)
        model.save(str(tmp_path / "rf_clf_mc"))
        m = from_spark(str(tmp_path / "rf_clf_mc"))
        node = next(n for n in m.nodes if n.op == "TreeEnsemble")
        # One tree per forest tree, vector leaves (it was 3 trees × 3 classes).
        assert len(node.tree_ensemble.trees) == 3
        assert all(t.leaf_width == 3 for t in node.tree_ensemble.trees)
        assert node.tree_ensemble.aggregation == omle.TreeAggregation.AVERAGE
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 2]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 3]

    def test_rf_regressor(self, regression_df, tmp_path):
        model = R.RandomForestRegressor(numTrees=3, maxDepth=2, seed=42).fit(regression_df)
        model.save(str(tmp_path / "rf_reg"))
        m = from_spark(str(tmp_path / "rf_reg"))
        node = next(n for n in m.nodes if n.op == "TreeEnsemble")
        assert len(node.tree_ensemble.trees) == 3
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 2]
        assert {o.name for o in m.outputs} == {"prediction"}
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1]
        assert node.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert node.outputs[0].type.shape == [-1]

    def test_gbt_classifier(self, binary_df, tmp_path):
        model = C.GBTClassifier(maxIter=3, maxDepth=2, seed=42).fit(binary_df)
        model.save(str(tmp_path / "gbt_clf"))
        m = from_spark(str(tmp_path / "gbt_clf"))
        node = next(n for n in m.nodes if n.op == "TreeEnsemble")
        assert node.tree_ensemble.post_transform.name == "SIGMOID"
        assert node.tree_ensemble.aggregation.name == "SUM"
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 2]
        nd_pred = next(o for o in node.outputs if o.name == "prediction")
        nd_prob = next(o for o in node.outputs if o.name == "probability")
        assert nd_pred.type.dtype == omle.DataType.INT64   and nd_pred.type.shape == [-1]
        assert nd_prob.type.dtype == omle.DataType.FLOAT64 and nd_prob.type.shape == [-1, 2]

    def test_gbt_regressor(self, regression_df, tmp_path):
        model = R.GBTRegressor(maxIter=3, maxDepth=2, seed=42).fit(regression_df)
        model.save(str(tmp_path / "gbt_reg"))
        m = from_spark(str(tmp_path / "gbt_reg"))
        node = next(n for n in m.nodes if n.op == "TreeEnsemble")
        assert node.tree_ensemble.aggregation.name == "SUM"
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 2]
        assert {o.name for o in m.outputs} == {"prediction"}
        assert m.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.outputs[0].type.shape == [-1]
        assert node.outputs[0].type.dtype == omle.DataType.FLOAT64
        assert node.outputs[0].type.shape == [-1]

    def test_naive_bayes_multinomial(self, nonneg_df, tmp_path):
        model = C.NaiveBayes(modelType="multinomial").fit(nonneg_df)
        model.save(str(tmp_path / "nb_multi"))
        m = from_spark(str(tmp_path / "nb_multi"))
        assert any(n.op == "NaiveBayes" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 2]

    def test_naive_bayes_bernoulli(self, binary_feat_df, tmp_path):
        model = C.NaiveBayes(modelType="bernoulli").fit(binary_feat_df)
        model.save(str(tmp_path / "nb_bern"))
        m = from_spark(str(tmp_path / "nb_bern"))
        assert any(n.op == "NaiveBayes" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 2]

    def test_naive_bayes_gaussian(self, binary_df, tmp_path):
        model = C.NaiveBayes(modelType="gaussian").fit(binary_df)
        model.save(str(tmp_path / "nb_gauss"))
        m = from_spark(str(tmp_path / "nb_gauss"))
        assert any(n.op == "NaiveBayes" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 2]

    def test_mlp_classifier(self, binary_df, tmp_path):
        model = C.MultilayerPerceptronClassifier(layers=[3, 4, 2], maxIter=10, seed=42).fit(binary_df)
        model.save(str(tmp_path / "mlp"))
        m = from_spark(str(tmp_path / "mlp"))
        assert any(n.op == "NeuralNetwork" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        pred_out = next(o for o in m.outputs if o.name == "prediction")
        prob_out = next(o for o in m.outputs if o.name == "probability")
        assert pred_out.type.dtype == omle.DataType.INT64   and pred_out.type.shape == [-1]
        assert prob_out.type.dtype == omle.DataType.FLOAT64 and prob_out.type.shape == [-1, 2]
        nd = next(n for n in m.nodes if n.op == "NeuralNetwork")
        nd_pred = next(o for o in nd.outputs if o.name == "prediction")
        nd_prob = next(o for o in nd.outputs if o.name == "probability")
        assert nd_pred.type.dtype == omle.DataType.INT64   and nd_pred.type.shape == [-1]
        assert nd_prob.type.dtype == omle.DataType.FLOAT64 and nd_prob.type.shape == [-1, 2]

    def test_kmeans(self, binary_df, tmp_path):
        model = CL.KMeans(k=2, seed=42).fit(binary_df)
        model.save(str(tmp_path / "kmeans"))
        m = from_spark(str(tmp_path / "kmeans"))
        assert any(n.op == "Clustering" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        assert {o.name for o in m.outputs} == {"prediction"}
        assert m.outputs[0].type.dtype == omle.DataType.INT32
        assert m.outputs[0].type.shape == [-1]
        nd = next(n for n in m.nodes if n.op == "Clustering")
        assert nd.outputs[0].type.dtype == omle.DataType.INT32
        assert nd.outputs[0].type.shape == [-1]
        assert m.targets == []                     # unsupervised

    def test_gaussian_mixture(self, binary_df, tmp_path):
        model = CL.GaussianMixture(k=2, seed=42).fit(binary_df)
        model.save(str(tmp_path / "gmm"))
        m = from_spark(str(tmp_path / "gmm"))
        assert any(n.op == "Clustering" for n in m.nodes)
        assert m.inputs[0].name == "features"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, 3]
        assert {o.name for o in m.outputs} == {"prediction", "probability"}   # the scores output
        assert m.outputs[0].type.dtype == omle.DataType.INT32
        assert m.outputs[0].type.shape == [-1]
        nd = next(n for n in m.nodes if n.op == "Clustering")
        assert nd.outputs[0].type.dtype == omle.DataType.INT32
        assert nd.outputs[0].type.shape == [-1]
        assert m.targets == []

    def test_cross_validator(self, binary_df, tmp_path):
        from pyspark.ml.evaluation import BinaryClassificationEvaluator
        from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
        lr   = C.LogisticRegression(maxIter=5)
        grid = ParamGridBuilder().addGrid(lr.maxIter, [5]).build()
        model = CrossValidator(
            estimator=lr, estimatorParamMaps=grid,
            evaluator=BinaryClassificationEvaluator(), numFolds=2, seed=42,
        ).fit(binary_df)
        model.save(str(tmp_path / "cv"))
        m = from_spark(str(tmp_path / "cv"))
        assert any(n.op == "Linear" for n in m.nodes)

    def test_train_validation_split(self, binary_df, tmp_path):
        from pyspark.ml.evaluation import BinaryClassificationEvaluator
        from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
        lr   = C.LogisticRegression(maxIter=5)
        grid = ParamGridBuilder().addGrid(lr.maxIter, [5]).build()
        model = TrainValidationSplit(
            estimator=lr, estimatorParamMaps=grid,
            evaluator=BinaryClassificationEvaluator(), trainRatio=0.8, seed=42,
        ).fit(binary_df)
        model.save(str(tmp_path / "tvs"))
        m = from_spark(str(tmp_path / "tvs"))
        assert any(n.op == "Linear" for n in m.nodes)


# ── Text transformers ──────────────────────────────────────────────────────────

class TestTextTransformers:

    def test_tokenizer(self, text_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.Tokenizer(inputCol="text", outputCol="tokens"),
        ]).fit(text_df)
        fitted.save(str(tmp_path / "tok"))
        m = from_spark(str(tmp_path / "tok"))
        assert any(n.op == "Tokenizer" for n in m.nodes)

    def test_regex_tokenizer(self, text_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.RegexTokenizer(inputCol="text", outputCol="tokens", pattern=r"\s+"),
        ]).fit(text_df)
        fitted.save(str(tmp_path / "re_tok"))
        m = from_spark(str(tmp_path / "re_tok"))
        assert any(n.op == "RegexTokenizer" for n in m.nodes)

    def test_stop_words_remover(self, text_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.Tokenizer(inputCol="text", outputCol="tokens"),
            F.StopWordsRemover(inputCol="tokens", outputCol="filtered"),
        ]).fit(text_df)
        fitted.save(str(tmp_path / "swr"))
        m = from_spark(str(tmp_path / "swr"))
        assert any(n.op == "StopWordsRemover" for n in m.nodes)

    def test_ngram(self, text_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.Tokenizer(inputCol="text", outputCol="tokens"),
            F.NGram(n=2, inputCol="tokens", outputCol="ngrams"),
        ]).fit(text_df)
        fitted.save(str(tmp_path / "ngram"))
        m = from_spark(str(tmp_path / "ngram"))
        node = next(n for n in m.nodes if n.op == "NGram")
        n_min = next(a.i for a in node.attributes if a.name == "n_min")
        n_max = next(a.i for a in node.attributes if a.name == "n_max")
        assert n_min == 2 and n_max == 2

    def test_count_vectorizer(self, text_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.Tokenizer(inputCol="text", outputCol="tokens"),
            F.CountVectorizer(inputCol="tokens", outputCol="vec"),
        ]).fit(text_df)
        fitted.save(str(tmp_path / "cv"))
        m = from_spark(str(tmp_path / "cv"))
        assert any(n.op == "CountVectorizer" for n in m.nodes)

    def test_hashing_tf(self, text_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.Tokenizer(inputCol="text", outputCol="tokens"),
            F.HashingTF(inputCol="tokens", outputCol="tf_vec", numFeatures=100),
        ]).fit(text_df)
        fitted.save(str(tmp_path / "htf"))
        m = from_spark(str(tmp_path / "htf"))
        assert any(n.op == "HashingVectorizer" for n in m.nodes)

    def test_idf(self, text_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.Tokenizer(inputCol="text", outputCol="tokens"),
            F.HashingTF(inputCol="tokens", outputCol="tf_vec", numFeatures=100),
            F.IDF(inputCol="tf_vec", outputCol="tfidf_vec"),
        ]).fit(text_df)
        fitted.save(str(tmp_path / "idf"))
        m = from_spark(str(tmp_path / "idf"))
        assert any(n.op == "TfIdfTransformer" for n in m.nodes)

    def test_word2vec(self, text_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.Tokenizer(inputCol="text", outputCol="tokens"),
            F.Word2Vec(inputCol="tokens", outputCol="w2v", vectorSize=4, minCount=1, seed=42),
        ]).fit(text_df)
        fitted.save(str(tmp_path / "w2v"))
        m = from_spark(str(tmp_path / "w2v"))
        assert any(n.op == "Word2Vec" for n in m.nodes)


# ── Integration / round-trip tests ────────────────────────────────────────────

class TestIntegration:

    def test_multi_stage_pipeline(self, binary_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.StandardScaler(inputCol="features", outputCol="scaled", withMean=True),
            C.LogisticRegression(featuresCol="scaled", maxIter=5),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "multi"))
        m = from_spark(str(tmp_path / "multi"))
        ops = [n.op for n in m.nodes]
        assert "StandardScaler" in ops
        assert "Linear" in ops

    def test_minmax_rf_pipeline(self, binary_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.MinMaxScaler(inputCol="features", outputCol="scaled"),
            C.RandomForestClassifier(featuresCol="scaled", numTrees=2, maxDepth=2, seed=1),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "mm_rf"))
        m = from_spark(str(tmp_path / "mm_rf"))
        ops = [n.op for n in m.nodes]
        assert "MinMaxScaler" in ops
        assert "TreeEnsemble" in ops

    def test_rf_pipeline_json_roundtrip(self, binary_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            C.RandomForestClassifier(numTrees=3, maxDepth=2, seed=42),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "rf"))
        model = from_spark(str(tmp_path / "rf"))

        json_path = str(tmp_path / "rf.json")
        omle.save_json(model, json_path)
        loaded = omle.load_json(json_path)

        assert any(n.op == "TreeEnsemble" for n in loaded.nodes)
        orig_trees  = next(n for n in model.nodes  if n.op == "TreeEnsemble").tree_ensemble.trees
        loaded_trees = next(n for n in loaded.nodes if n.op == "TreeEnsemble").tree_ensemble.trees
        assert len(orig_trees) == len(loaded_trees)

    def test_pca_lr_pipeline(self, binary_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.PCA(k=2, inputCol="features", outputCol="pca_out"),
            C.LogisticRegression(featuresCol="pca_out", maxIter=5),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "pca_lr"))
        m = from_spark(str(tmp_path / "pca_lr"))
        assert omle.validate(m).is_valid, str(omle.validate(m))
        assert [n.op for n in m.nodes] == ["Linear", "Linear"]  # the PCA, then the LR
        # A transform, not a model, told from the LR by its task type, and
        # each node names the stage it came from (omle.source.*).
        pca, lr = m.nodes
        assert pca.linear.task_type == TaskType.TRANSFORM
        assert lr.linear.task_type == TaskType.BINARY
        uids = [s.uid for s in fitted.stages]
        assert [dict(n.metadata) for n in m.nodes] == [
            {"omle.source.framework": "spark", "omle.source.class": cls, "omle.source.step": uid}
            for cls, uid in zip(["org.apache.spark.ml.feature.PCAModel",
                                 "org.apache.spark.ml.classification.LogisticRegressionModel"], uids,
                                 strict=True)]
        assert not omle.validate(m).warnings

    def test_mixed_type_indexer_assembler_lr(self, spark_mixed_df, tmp_path):
        """StringIndexer + VectorAssembler (float index + numerics) + LR on raw mixed-type data."""
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.StringIndexer(inputCol="color", outputCol="color_idx"),
            F.VectorAssembler(inputCols=["color_idx", "size", "weight"], outputCol="features"),
            C.LogisticRegression(featuresCol="features", maxIter=10),
        ]).fit(spark_mixed_df)
        fitted.save(str(tmp_path / "mixed_si_lr"))
        m = from_spark(str(tmp_path / "mixed_si_lr"))
        ops = [n.op for n in m.nodes]
        assert "LabelEncoder" in ops
        assert "Concat" in ops
        assert "Linear" in ops

    def test_mixed_type_ohe_assembler_rf(self, spark_mixed_df, tmp_path):
        """Full categorical pipeline: StringIndexer → OHE → VectorAssembler → RF."""
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.StringIndexer(inputCol="color", outputCol="color_idx"),
            F.OneHotEncoder(inputCols=["color_idx"], outputCols=["color_vec"]),
            F.VectorAssembler(inputCols=["color_vec", "size", "weight", "is_premium"],
                              outputCol="features"),
            C.RandomForestClassifier(featuresCol="features", numTrees=5, maxDepth=2, seed=42),
        ]).fit(spark_mixed_df)
        fitted.save(str(tmp_path / "mixed_ohe_rf"))
        m = from_spark(str(tmp_path / "mixed_ohe_rf"))
        ops = [n.op for n in m.nodes]
        assert "LabelEncoder" in ops
        assert "TreeEnsemble" in ops

    def test_mixed_type_ohe_assembler_gbt(self, spark_mixed_df, tmp_path):
        """StringIndexer → OHE → VectorAssembler → GBT pipeline on raw mixed-type data."""
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.StringIndexer(inputCol="color", outputCol="color_idx"),
            F.OneHotEncoder(inputCols=["color_idx"], outputCols=["color_vec"]),
            F.VectorAssembler(inputCols=["color_vec", "size", "weight"], outputCol="features"),
            C.GBTClassifier(featuresCol="features", maxIter=5, maxDepth=2, seed=42),
        ]).fit(spark_mixed_df)
        fitted.save(str(tmp_path / "mixed_ohe_gbt"))
        m = from_spark(str(tmp_path / "mixed_ohe_gbt"))
        ops = [n.op for n in m.nodes]
        assert "LabelEncoder" in ops
        assert "TreeEnsemble" in ops

    def test_mixed_numeric_assembler_lr_json_roundtrip(self, spark_mixed_df, tmp_path):
        """VectorAssembler from scalar numeric columns + LR: JSON round-trip."""
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.VectorAssembler(inputCols=["size", "weight", "is_premium"], outputCol="features"),
            C.LogisticRegression(featuresCol="features", maxIter=10),
        ]).fit(spark_mixed_df)
        fitted.save(str(tmp_path / "num_asm_lr"))
        m = from_spark(str(tmp_path / "num_asm_lr"), feature_names=["size", "weight", "is_premium"])
        input_names = {inp.name for inp in m.inputs}
        assert {"size", "weight", "is_premium"} <= input_names
        json_path = str(tmp_path / "num_asm_lr.json")
        omle.save_json(m, json_path)
        loaded = omle.load_json(json_path)
        assert any(n.op == "Linear" for n in loaded.nodes)

    def test_zip_archive_input(self, binary_df, tmp_path):
        import os
        import zipfile

        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            C.RandomForestClassifier(numTrees=2, maxDepth=2, seed=42),
        ]).fit(binary_df)
        model_dir = str(tmp_path / "rf_for_zip")
        fitted.save(model_dir)

        zip_path = str(tmp_path / "rf.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _dirs, files in os.walk(model_dir):
                for file in files:
                    abs_path = os.path.join(root, file)
                    zf.write(abs_path, os.path.relpath(abs_path, tmp_path))

        # omle-convert CLI uses _open_spark_input which extracts the zip
        from omle_convert.cli import _open_spark_input
        with _open_spark_input(zip_path) as extracted:
            m = from_spark(extracted)
        assert any(n.op == "TreeEnsemble" for n in m.nodes)


# ── Runtime numerical verification ────────────────────────────────────────────

class TestRuntimeVerification:
    """End-to-end numerical checks: omle-convert → omle_runtime vs Spark predictions."""

    @staticmethod
    def _load_runtime(ir):
        try:
            import omle_runtime as omr

            from omle.proto.convert import ir_to_proto
        except ImportError:
            pytest.skip("omle_runtime not available")
        return omr.load_bytes(ir_to_proto(ir).SerializeToString())

    @staticmethod
    def _to_numpy(df, col="features"):
        return np.array([row[col].toArray() for row in df.select(col).collect()], dtype=np.float64)

    @staticmethod
    def _spark_proba(preds_df):
        return np.array([row["probability"].toArray() for row in preds_df.select("probability").collect()])

    @staticmethod
    def _spark_pred(preds_df):
        return np.array([row["prediction"] for row in preds_df.select("prediction").collect()])

    def test_lr_binary(self, binary_df, tmp_path):
        model = C.LogisticRegression(maxIter=20).fit(binary_df)
        model.save(str(tmp_path / "lr_bin"))
        X = self._to_numpy(binary_df)
        spark_out = model.transform(binary_df)
        ir = from_spark(str(tmp_path / "lr_bin"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_lr_multiclass(self, multiclass_df, tmp_path):
        model = C.LogisticRegression(maxIter=20).fit(multiclass_df)
        model.save(str(tmp_path / "lr_mc"))
        X = self._to_numpy(multiclass_df)
        spark_out = model.transform(multiclass_df)
        ir = from_spark(str(tmp_path / "lr_mc"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_linear_regression(self, regression_df, tmp_path):
        model = R.LinearRegression(maxIter=20).fit(regression_df)
        model.save(str(tmp_path / "lin_reg"))
        X = self._to_numpy(regression_df)
        spark_pred = self._spark_pred(model.transform(regression_df))
        ir = from_spark(str(tmp_path / "lin_reg"))
        m = self._load_runtime(ir)
        np.testing.assert_allclose(m.predict(X).ravel(), spark_pred, rtol=1e-4, atol=1e-4)

    def test_dt_binary(self, binary_df, tmp_path):
        model = C.DecisionTreeClassifier(maxDepth=3, seed=42).fit(binary_df)
        model.save(str(tmp_path / "dt_bin"))
        X = self._to_numpy(binary_df)
        spark_out = model.transform(binary_df)
        ir = from_spark(str(tmp_path / "dt_bin"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_dt_multiclass(self, multiclass_df, tmp_path):
        model = C.DecisionTreeClassifier(maxDepth=3, seed=42).fit(multiclass_df)
        model.save(str(tmp_path / "dt_mc"))
        X = self._to_numpy(multiclass_df)
        spark_out = model.transform(multiclass_df)
        ir = from_spark(str(tmp_path / "dt_mc"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_dt_regressor(self, regression_df, tmp_path):
        model = R.DecisionTreeRegressor(maxDepth=3, seed=42).fit(regression_df)
        model.save(str(tmp_path / "dt_reg"))
        X = self._to_numpy(regression_df)
        spark_pred = self._spark_pred(model.transform(regression_df))
        ir = from_spark(str(tmp_path / "dt_reg"))
        m = self._load_runtime(ir)
        np.testing.assert_allclose(m.predict(X).ravel(), spark_pred, rtol=1e-4, atol=1e-4)

    def test_rf_binary(self, binary_df, tmp_path):
        model = C.RandomForestClassifier(numTrees=3, maxDepth=2, seed=42).fit(binary_df)
        model.save(str(tmp_path / "rf_bin"))
        X = self._to_numpy(binary_df)
        spark_out = model.transform(binary_df)
        ir = from_spark(str(tmp_path / "rf_bin"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_rf_multiclass(self, multiclass_df, tmp_path):
        model = C.RandomForestClassifier(numTrees=3, maxDepth=2, seed=42).fit(multiclass_df)
        model.save(str(tmp_path / "rf_mc"))
        X = self._to_numpy(multiclass_df)
        spark_out = model.transform(multiclass_df)
        ir = from_spark(str(tmp_path / "rf_mc"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_rf_regressor(self, regression_df, tmp_path):
        model = R.RandomForestRegressor(numTrees=3, maxDepth=2, seed=42).fit(regression_df)
        model.save(str(tmp_path / "rf_reg"))
        X = self._to_numpy(regression_df)
        spark_pred = self._spark_pred(model.transform(regression_df))
        ir = from_spark(str(tmp_path / "rf_reg"))
        m = self._load_runtime(ir)
        np.testing.assert_allclose(m.predict(X).ravel(), spark_pred, rtol=1e-4, atol=1e-4)

    def test_gbt_binary(self, binary_df, tmp_path):
        model = C.GBTClassifier(maxIter=5, maxDepth=2, seed=42).fit(binary_df)
        model.save(str(tmp_path / "gbt_bin"))
        X = self._to_numpy(binary_df)
        spark_out = model.transform(binary_df)
        ir = from_spark(str(tmp_path / "gbt_bin"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_gbt_regressor(self, regression_df, tmp_path):
        model = R.GBTRegressor(maxIter=5, maxDepth=2, seed=42).fit(regression_df)
        model.save(str(tmp_path / "gbt_reg"))
        X = self._to_numpy(regression_df)
        spark_pred = self._spark_pred(model.transform(regression_df))
        ir = from_spark(str(tmp_path / "gbt_reg"))
        m = self._load_runtime(ir)
        np.testing.assert_allclose(m.predict(X).ravel(), spark_pred, rtol=1e-4, atol=1e-4)

    def test_naive_bayes_multinomial(self, nonneg_df, tmp_path):
        model = C.NaiveBayes(modelType="multinomial").fit(nonneg_df)
        model.save(str(tmp_path / "nb_multi"))
        X = self._to_numpy(nonneg_df)
        spark_out = model.transform(nonneg_df)
        ir = from_spark(str(tmp_path / "nb_multi"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_naive_bayes_bernoulli(self, binary_feat_df, tmp_path):
        model = C.NaiveBayes(modelType="bernoulli").fit(binary_feat_df)
        model.save(str(tmp_path / "nb_bern"))
        X = self._to_numpy(binary_feat_df)
        spark_out = model.transform(binary_feat_df)
        ir = from_spark(str(tmp_path / "nb_bern"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_naive_bayes_gaussian(self, binary_df, tmp_path):
        model = C.NaiveBayes(modelType="gaussian").fit(binary_df)
        model.save(str(tmp_path / "nb_gauss"))
        X = self._to_numpy(binary_df)
        spark_out = model.transform(binary_df)
        ir = from_spark(str(tmp_path / "nb_gauss"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_linear_svc(self, binary_df, tmp_path):
        model = C.LinearSVC(maxIter=5).fit(binary_df)
        model.save(str(tmp_path / "lsvc"))
        X = self._to_numpy(binary_df)
        spark_pred = self._spark_pred(model.transform(binary_df))
        ir = from_spark(str(tmp_path / "lsvc"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), spark_pred)

    def test_mlp_binary(self, binary_df, tmp_path):
        model = C.MultilayerPerceptronClassifier(layers=[3, 4, 2], maxIter=10, seed=42).fit(binary_df)
        model.save(str(tmp_path / "mlp"))
        X = self._to_numpy(binary_df)
        spark_out = model.transform(binary_df)
        ir = from_spark(str(tmp_path / "mlp"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_pipeline_stdscaler_lr(self, binary_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.StandardScaler(inputCol="features", outputCol="scaled", withMean=True),
            C.LogisticRegression(featuresCol="scaled", maxIter=20),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "std_lr"))
        X = self._to_numpy(binary_df)
        spark_out = fitted.transform(binary_df)
        ir = from_spark(str(tmp_path / "std_lr"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_pipeline_minmax_rf(self, binary_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.MinMaxScaler(inputCol="features", outputCol="scaled"),
            C.RandomForestClassifier(featuresCol="scaled", numTrees=3, maxDepth=2, seed=42),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "mm_rf"))
        X = self._to_numpy(binary_df)
        spark_out = fitted.transform(binary_df)
        ir = from_spark(str(tmp_path / "mm_rf"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_pipeline_maxabs_lr(self, binary_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.MaxAbsScaler(inputCol="features", outputCol="scaled"),
            C.LogisticRegression(featuresCol="scaled", maxIter=20),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "ma_lr"))
        X = self._to_numpy(binary_df)
        spark_out = fitted.transform(binary_df)
        ir = from_spark(str(tmp_path / "ma_lr"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_pipeline_normalizer_lr(self, binary_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.Normalizer(inputCol="features", outputCol="normed", p=2.0),
            C.LogisticRegression(featuresCol="normed", maxIter=20),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "norm_lr"))
        X = self._to_numpy(binary_df)
        spark_out = fitted.transform(binary_df)
        ir = from_spark(str(tmp_path / "norm_lr"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_pipeline_pca_dt(self, binary_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.PCA(k=2, inputCol="features", outputCol="pca_out"),
            C.DecisionTreeClassifier(featuresCol="pca_out", maxDepth=3, seed=42),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "pca_dt"))
        X = self._to_numpy(binary_df)
        spark_out = fitted.transform(binary_df)
        ir = from_spark(str(tmp_path / "pca_dt"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_pipeline_vector_slicer_lr(self, binary_df, tmp_path):
        from pyspark.ml import Pipeline
        fitted = Pipeline(stages=[
            F.VectorSlicer(inputCol="features", outputCol="sliced", indices=[0, 2]),
            C.LogisticRegression(featuresCol="sliced", maxIter=20),
        ]).fit(binary_df)
        fitted.save(str(tmp_path / "vs_lr"))
        X = self._to_numpy(binary_df)
        spark_out = fitted.transform(binary_df)
        ir = from_spark(str(tmp_path / "vs_lr"), n_features=3)
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_pipeline_imputer_lr(self, spark, tmp_path):
        from pyspark.ml import Pipeline
        # Imputer requires scalar numeric columns (not Vector); use VectorAssembler after
        data = [
            (1.0, 2.0, 3.0, 0.0),
            (float("nan"), 5.0, 6.0, 1.0),
            (2.0, float("nan"), 4.0, 0.0),
            (5.0, 6.0, 7.0, 1.0),
            (3.0, 4.0, 5.0, 0.0),
            (6.0, 7.0, float("nan"), 1.0),
        ]
        imp_df = spark.createDataFrame(data, ["f0", "f1", "f2", "label"])
        fitted = Pipeline(stages=[
            F.Imputer(inputCols=["f0", "f1", "f2"], outputCols=["imp0", "imp1", "imp2"]),
            F.VectorAssembler(inputCols=["imp0", "imp1", "imp2"], outputCol="features"),
            C.LogisticRegression(featuresCol="features", maxIter=20),
        ]).fit(imp_df)
        fitted.save(str(tmp_path / "imp_lr"))
        X = np.array([r[:3] for r in imp_df.select("f0","f1","f2").collect()], dtype=np.float64)
        spark_out = fitted.transform(imp_df)
        ir = from_spark(str(tmp_path / "imp_lr"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_glm_identity_regression(self, regression_df, tmp_path):
        model = R.GeneralizedLinearRegression(family="gaussian", link="identity", maxIter=20).fit(regression_df)
        model.save(str(tmp_path / "glm_id"))
        X = self._to_numpy(regression_df)
        spark_pred = self._spark_pred(model.transform(regression_df))
        ir = from_spark(str(tmp_path / "glm_id"))
        m = self._load_runtime(ir)
        np.testing.assert_allclose(m.predict(X).ravel(), spark_pred, rtol=1e-4, atol=1e-4)

    def test_glm_log_regression(self, regression_df, tmp_path):
        model = R.GeneralizedLinearRegression(family="poisson", link="log", maxIter=20).fit(regression_df)
        model.save(str(tmp_path / "glm_log"))
        X = self._to_numpy(regression_df)
        spark_pred = self._spark_pred(model.transform(regression_df))
        ir = from_spark(str(tmp_path / "glm_log"))
        m = self._load_runtime(ir)
        np.testing.assert_allclose(m.predict(X).ravel(), spark_pred, rtol=1e-4, atol=1e-4)

    # A family supplies its link when `link` is unset, and Spark saves no
    # default for it; inverse, sqrt and tweedie power links have no
    # post_transform and run as a Derive after the Linear node.
    @pytest.mark.parametrize("params", [
        dict(family="poisson"), dict(family="gamma"), dict(family="binomial"),
        dict(family="binomial", link="probit"), dict(family="binomial", link="cloglog"),
        dict(family="poisson", link="sqrt"), dict(family="gamma", link="identity"),
        dict(family="tweedie", variancePower=1.5),
        dict(family="tweedie", variancePower=1.5, linkPower=0.0),
        dict(family="tweedie", variancePower=1.2, linkPower=0.5),
    ], ids=lambda p: "-".join(f"{v}" for v in p.values()))
    def test_glm_links(self, regression_df, tmp_path, params):
        from conftest import runtime_has_0_2_fixes
        from pyspark.sql import functions as SF
        if params.get("link") == "probit" and not runtime_has_0_2_fixes():
            pytest.skip("the installed omle-runtime predates OMLE 0.2's fixes")
        df = regression_df
        if params["family"] == "binomial":
            df = df.withColumn("label", (SF.col("label") > 1).cast("double"))
        model = R.GeneralizedLinearRegression(maxIter=50, **params).fit(df)
        model.save(str(tmp_path / "glm"))
        m = self._load_runtime(from_spark(str(tmp_path / "glm")))
        # atol: Spark's probit is (1 + erf(x/sqrt 2)) / 2, which has no
        # relative precision left below about 1e-8; OMLE's uses erfc.
        np.testing.assert_allclose(m.predict(self._to_numpy(df)).ravel(),
                                   self._spark_pred(model.transform(df)), rtol=1e-12, atol=1e-15)

    def test_glm_offset(self, spark, tmp_path):
        """offsetCol becomes a model input added to the linear predictor."""
        import pandas as pd
        from pyspark.ml import Pipeline

        from omle_convert.spark import from_spark_live
        rng = np.random.default_rng(3)
        x, off = rng.uniform(0, 1, (60, 2)), rng.uniform(0, 0.5, 60)
        y = rng.poisson(np.exp(0.2 + x @ [0.5, -0.3] + off)).astype(float)
        pdf = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "off": off, "label": y})
        df = spark.createDataFrame(pdf)
        fitted = Pipeline(stages=[
            F.VectorAssembler(inputCols=["a", "b"], outputCol="features"),
            R.GeneralizedLinearRegression(family="poisson", offsetCol="off", maxIter=50),
        ]).fit(df)
        ir = from_spark_live(fitted, dataset=df)    # its verification cases include off
        assert [i.name for i in ir.inputs] == ["a", "b", "off"]
        m = self._load_runtime(ir)
        np.testing.assert_allclose(m.predict(pdf[["a", "b", "off"]]).ravel(),
                                   self._spark_pred(fitted.transform(df)), rtol=1e-12)

    def test_glm_link_resolution(self):
        from omle_convert.spark._reader import _glm_link

        def link(**pm):
            return _glm_link({"paramMap": pm, "defaultParamMap": {"family": "gaussian",
                                                                 "variancePower": 0.0}})
        assert [link(), link(family="poisson"), link(family="binomial"), link(family="gamma"),
                link(family="gamma", link="log")] == [
            ("identity",), ("log",), ("logit",), ("inverse",), ("log",)]
        assert [link(family="tweedie"), link(family="tweedie", variancePower=1.5),
                link(family="tweedie", variancePower=1.5, linkPower=0.0)] == [
            ("identity",), ("power", -0.5), ("log",)]

    def test_kmeans_prediction(self, binary_df, tmp_path):
        model = CL.KMeans(k=2, seed=42).fit(binary_df)
        model.save(str(tmp_path / "km_rt"))
        X = self._to_numpy(binary_df)
        spark_pred = self._spark_pred(model.transform(binary_df))
        ir = from_spark(str(tmp_path / "km_rt"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel().astype(int), spark_pred.astype(int))

    def test_gaussian_mixture_prediction(self, binary_df, tmp_path, precision_runtime):
        model = CL.GaussianMixture(k=2, seed=42).fit(binary_df)
        model.save(str(tmp_path / "gmm_rt"))
        X = self._to_numpy(binary_df)
        spark_pred = self._spark_pred(model.transform(binary_df))
        ir = from_spark(str(tmp_path / "gmm_rt"))
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel().astype(int), spark_pred.astype(int))

    def test_pipeline_numeric_assembler_lr(self, spark_mixed_df, tmp_path):
        """VectorAssembler from scalar numeric columns + LR: prediction and probability match."""
        from pyspark.ml import Pipeline
        feature_cols = ["size", "weight", "is_premium"]
        fitted = Pipeline(stages=[
            F.VectorAssembler(inputCols=feature_cols, outputCol="features"),
            C.LogisticRegression(featuresCol="features", maxIter=20),
        ]).fit(spark_mixed_df)
        fitted.save(str(tmp_path / "num_asm_lr_rt"))
        X = np.array(
            [[r.size, r.weight, r.is_premium]
             for r in spark_mixed_df.select("size", "weight", "is_premium").collect()],
            dtype=np.float64,
        )
        spark_out = fitted.transform(spark_mixed_df)
        ir = from_spark(str(tmp_path / "num_asm_lr_rt"), feature_names=feature_cols)
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_pipeline_numeric_assembler_rf(self, spark_mixed_df, tmp_path):
        """VectorAssembler from scalar numeric columns + RF: prediction and probability match."""
        from pyspark.ml import Pipeline
        feature_cols = ["size", "weight", "is_premium"]
        fitted = Pipeline(stages=[
            F.VectorAssembler(inputCols=feature_cols, outputCol="features"),
            C.RandomForestClassifier(featuresCol="features", numTrees=10, maxDepth=3, seed=42),
        ]).fit(spark_mixed_df)
        fitted.save(str(tmp_path / "num_asm_rf_rt"))
        X = np.array(
            [[r.size, r.weight, r.is_premium]
             for r in spark_mixed_df.select("size", "weight", "is_premium").collect()],
            dtype=np.float64,
        )
        spark_out = fitted.transform(spark_mixed_df)
        ir = from_spark(str(tmp_path / "num_asm_rf_rt"), feature_names=feature_cols)
        m = self._load_runtime(ir)
        np.testing.assert_array_equal(m.predict(X).ravel(), self._spark_pred(spark_out))
        np.testing.assert_allclose(m.predict_proba(X), self._spark_proba(spark_out), rtol=1e-4, atol=1e-4)

    def test_pipeline_numeric_assembler_gbt_regression(self, spark_mixed_df, tmp_path):
        """VectorAssembler from scalar numeric columns + GBT regressor: runtime prediction match."""
        from pyspark.ml import Pipeline
        feature_cols = ["size", "weight", "is_premium"]
        fitted = Pipeline(stages=[
            F.VectorAssembler(inputCols=feature_cols, outputCol="features"),
            R.GBTRegressor(featuresCol="features", maxIter=5, maxDepth=2, seed=42),
        ]).fit(spark_mixed_df)
        fitted.save(str(tmp_path / "num_asm_gbt_reg_rt"))
        X = np.array(
            [[r.size, r.weight, r.is_premium]
             for r in spark_mixed_df.select("size", "weight", "is_premium").collect()],
            dtype=np.float64,
        )
        spark_pred = self._spark_pred(fitted.transform(spark_mixed_df))
        ir = from_spark(str(tmp_path / "num_asm_gbt_reg_rt"), feature_names=feature_cols)
        m = self._load_runtime(ir)
        np.testing.assert_allclose(m.predict(X).ravel(), spark_pred, rtol=1e-4, atol=1e-4)


# ── Parameters that change inference ───────────────────────────────────────────
#
# handleInvalid and missingValue used to be ignored: StringIndexer(keep) gave
# NaN for an unseen label instead of numLabels, OneHotEncoder(keep) dropped its
# extra column, and Imputer(missingValue=0) imputed NaN instead of the zeros.

def _omle_runtime(path):
    omr = pytest.importorskip("omle_runtime")
    from omle.proto.convert import ir_to_proto
    return omr.load_bytes(ir_to_proto(from_spark(str(path))).SerializeToString())


def _predict_columns(rt, columns: dict, outputs: list):
    """Run named per-column inputs and return the named outputs, column-stacked.

    A matrix input whose features name the columns gets them stacked, in its
    order, as omle-spark reads them from a DataFrame."""
    from omle_runtime import _ext
    if len(rt.inputs) == 1 and rt.inputs[0].feature_names and \
            set(rt.inputs[0].feature_names) <= set(columns):
        X = np.column_stack([np.asarray(columns[c], dtype=np.float64)
                             for c in rt.inputs[0].feature_names])
        res = _ext.model_predict(rt._ptr, {rt.inputs[0].name: X}, outputs)
    else:
        res = _ext.model_predict_columns(rt._ptr, list(columns),
                                         [np.asarray(v) for v in columns.values()], outputs)
    return np.column_stack([np.asarray(res[o]).reshape(len(next(iter(columns.values()))), -1)
                            for o in outputs])


class TestInferenceParameters:
    def test_string_indexer_keep(self, spark, tmp_path):
        train = spark.createDataFrame([("cat",), ("dog",), ("cat",), ("bird",)], ["animal"])
        model = F.StringIndexer(inputCol="animal", outputCol="idx",
                                handleInvalid="keep").fit(train)
        model.save(str(tmp_path / "si"))
        test = ["cat", "fish", "dog"]
        want = [r["idx"] for r in model.transform(
            spark.createDataFrame([(a,) for a in test], ["animal"])).collect()]
        got = _predict_columns(_omle_runtime(tmp_path / "si"),
                               {"animal": np.array(test, dtype=object)}, ["idx"]).ravel()
        np.testing.assert_array_equal(got, want)
        assert got[1] == 3.0   # numLabels

    def test_string_indexer_error_raises_for_unseen(self, spark, tmp_path):
        """Spark raises on an unseen label or a null; so does the model, a row
        error, and predict_rows gives the other rows."""
        import omle_runtime as omr
        train = spark.createDataFrame([("cat",), ("dog",)], ["animal"])
        model = F.StringIndexer(inputCol="animal", outputCol="idx").fit(train)
        model.save(str(tmp_path / "si"))
        dog = model.transform(spark.createDataFrame([("dog",)], ["animal"])).first()["idx"]
        rt = _omle_runtime(tmp_path / "si")
        with pytest.raises(omr.RowError, match=r"row 1: .*'fish' is not a known category"):
            _predict_columns(rt, {"animal": np.array(["dog", "fish"], dtype=object)}, ["idx"])
        with pytest.raises(omr.RowError, match=r"row 0: .*a missing value"):
            _predict_columns(rt, {"animal": np.array([None], dtype=object)}, ["idx"])
        import pandas as pd
        out, errors = rt.predict_rows(pd.DataFrame({"animal": ["dog", "fish", None]}))
        assert out["idx"].ravel()[0] == dog and [e.row for e in errors] == [1, 2]

    def test_string_indexer_keep_multi_column(self, spark, tmp_path):
        train = spark.createDataFrame(
            [("cat", "red"), ("dog", "blue"), ("cat", "red"), ("bird", "green")],
            ["animal", "color"])
        model = F.StringIndexer(inputCols=["animal", "color"], outputCols=["a", "c"],
                                handleInvalid="keep").fit(train)
        model.save(str(tmp_path / "si"))
        rows = [("cat", "pink"), ("fish", "blue")]
        want = [[r["a"], r["c"]] for r in model.transform(
            spark.createDataFrame(rows, ["animal", "color"])).collect()]
        m = from_spark(str(tmp_path / "si"))
        assert m.outputs[0].field_names == ["a", "c"]
        got = _predict_columns(_omle_runtime(tmp_path / "si"),
                               {"animal": np.array([r[0] for r in rows], dtype=object),
                                "color": np.array([r[1] for r in rows], dtype=object)},
                               [m.outputs[0].name])
        np.testing.assert_array_equal(got, want)

    @pytest.mark.parametrize("drop_last", [True, False])
    def test_one_hot_encoder_keep(self, spark, tmp_path, drop_last):
        train = spark.createDataFrame([(0.0,), (1.0,), (2.0,)], ["i"])
        model = F.OneHotEncoder(inputCol="i", outputCol="v", handleInvalid="keep",
                                dropLast=drop_last).fit(train)
        model.save(str(tmp_path / "ohe"))
        values = [0.0, 2.0, 3.0, 7.0, -1.0]   # 3, 7, -1 are invalid
        want = [r["v"].toArray().tolist() for r in model.transform(
            spark.createDataFrame([(v,) for v in values], ["i"])).collect()]
        got = _omle_runtime(tmp_path / "ohe").predict(np.array(values)[:, None])
        np.testing.assert_array_equal(got, want)

    def test_one_hot_encoder_keep_multi_column(self, spark, tmp_path):
        train = spark.createDataFrame([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)], ["i", "j"])
        model = F.OneHotEncoder(inputCols=["i", "j"], outputCols=["vi", "vj"],
                                handleInvalid="keep").fit(train)
        model.save(str(tmp_path / "ohe"))
        rows = [(2.0, 5.0), (9.0, 1.0)]
        want = [r["vi"].toArray().tolist() + r["vj"].toArray().tolist()
                for r in model.transform(spark.createDataFrame(rows, ["i", "j"])).collect()]
        m = from_spark(str(tmp_path / "ohe"))
        assert [n[:3] for n in m.outputs[0].field_names] == ["vi_"] * 3 + ["vj_"] * 2
        got = _predict_columns(_omle_runtime(tmp_path / "ohe"),
                               {"i": np.array([r[0] for r in rows]),
                                "j": np.array([r[1] for r in rows])}, [m.outputs[0].name])
        np.testing.assert_array_equal(got, want)

    @pytest.mark.parametrize("strategy", ["mean", "median"])
    def test_imputer_missing_value(self, spark, tmp_path, strategy):
        train = spark.createDataFrame([(1.0, 4.0), (0.0, 0.0), (3.0, 8.0), (0.0, 6.0)],
                                      ["x", "w"])
        model = F.Imputer(inputCols=["x", "w"], outputCols=["xi", "wi"],
                          missingValue=0.0, strategy=strategy).fit(train)
        model.save(str(tmp_path / "imp"))
        rows = [(0.0, 0.0), (2.0, float("nan"))]
        want = [[r["xi"], r["wi"]] for r in model.transform(
            spark.createDataFrame(rows, ["x", "w"])).collect()]
        got = _predict_columns(_omle_runtime(tmp_path / "imp"),
                               {"x": np.array([r[0] for r in rows]),
                                "w": np.array([r[1] for r in rows])}, ["xi", "wi"])
        # Zeros imputed, NaN left alone — as Spark does.
        np.testing.assert_array_equal(np.isnan(got), np.isnan(np.array(want, dtype=float)))
        np.testing.assert_allclose(np.nan_to_num(got), np.nan_to_num(np.array(want, dtype=float)))

    def test_pipeline_with_keep_and_missing_value(self, spark, tmp_path):
        """Multi-column stages inside a pipeline, which the pipeline loader
        resolves through its own code path, ending in a regression so that
        every feature moves the output."""
        import pandas as pd
        from pyspark.ml import Pipeline
        rng = np.random.default_rng(0)
        rows = [(str(rng.choice(["a", "b", "c"])), str(rng.choice(["p", "q"])),
                 float(rng.choice([0.0, 1.0, 2.0, 3.0])), float(rng.choice([0.0, 4.0, 5.0])),
                 float(rng.normal())) for _ in range(300)]
        df = spark.createDataFrame(rows, ["c1", "c2", "x", "w", "noise"])
        df = df.withColumn("label", df.x * 2.0 + df.w - df.noise)
        pipe = Pipeline(stages=[
            F.StringIndexer(inputCols=["c1", "c2"], outputCols=["i1", "i2"], handleInvalid="keep"),
            F.OneHotEncoder(inputCols=["i1", "i2"], outputCols=["v1", "v2"], handleInvalid="keep"),
            F.Imputer(inputCols=["x", "w"], outputCols=["xi", "wi"], missingValue=0.0),
            F.VectorAssembler(inputCols=["v1", "v2", "xi", "wi", "noise"], outputCol="features"),
            R.LinearRegression(maxIter=50),
        ]).fit(df)
        pipe.save(str(tmp_path / "pipe"))
        test = pd.DataFrame({"c1": ["a", "zzz", "c", "b"], "c2": ["p", "q", "new", "p"],
                             "x": [0.0, 2.0, 0.0, 3.0], "w": [4.0, 0.0, 0.0, 5.0],
                             "noise": [0.3, -0.2, 1.1, -1.0]})
        want = np.array([r["prediction"] for r in
                         pipe.transform(spark.createDataFrame(test)).select("prediction").collect()])
        got = _omle_runtime(tmp_path / "pipe").predict(test)
        np.testing.assert_allclose(np.asarray(got).ravel(), want, rtol=1e-6, atol=1e-6)


# ── Feature transformers added for omle-runtime operators ─────────────────────

def _pipeline_prediction_matches(spark, tmp_path, stages, frame, test, columns=None):
    """Fit a pipeline ending in LinearRegression and compare predictions."""
    from pyspark.ml import Pipeline
    pipe = Pipeline(stages=stages).fit(spark.createDataFrame(frame))
    pipe.save(str(tmp_path / "pipe"))
    test = test[columns] if columns else test
    want = np.array([r["prediction"] for r in
                     pipe.transform(spark.createDataFrame(test)).select("prediction").collect()])
    got = np.asarray(_omle_runtime(tmp_path / "pipe").predict(test)).ravel()
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def _numeric_frame():
    import pandas as pd
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200) * 3,
                       "c": np.round(rng.normal(size=200)), "k": 5.0})
    df["label"] = df.a * 2 + df.b - df.c
    test = df.drop(columns="label").head(20).copy()
    test.loc[0, "a"] = 100.0
    return df, test


def _runtime_returns_strings() -> bool:
    """Whether the installed omle-runtime maps to strings and returns them.

    MapValues with string values, and string outputs in the Python binding,
    arrived in omle-runtime 0.5.4. Probe rather than check a version, so a
    locally built runtime counts.
    """
    omr = pytest.importorskip("omle_runtime")
    import omle
    from omle.ir.enums import DataType
    from omle.ir.interface import InputSpec, OutputSpec
    from omle.ir.model import OMLEModel
    from omle.ir.node import Node, NodeInput, NodeOutput
    from omle.ir.tensor import Tensor as IRTensor
    from omle.ir.types import NameRef, TensorType
    from omle.proto.convert import ir_to_bytes
    node = Node(domain="omle.feature", op="MapValues", inputs=[NodeInput(name=NameRef("i"))],
                outputs=[NodeOutput(name="s")], attributes=[
                    omle.Attribute(name="keys", tensor=IRTensor(
                        type=TensorType(dtype=DataType.FLOAT64, shape=[1]), float64_data=[0.0])),
                    omle.Attribute(name="values", tensor=IRTensor(
                        type=TensorType(dtype=DataType.STRING, shape=[1]), string_data=["a"]))])
    model = OMLEModel(inputs=[InputSpec(name="i", type=TensorType(dtype=DataType.FLOAT64,
                                                                   shape=[-1]))],
                      outputs=[OutputSpec(name="s")], nodes=[node])
    try:
        from omle_runtime import _ext
        rt = omr.load_bytes(ir_to_bytes(model))
        out = _ext.model_predict(rt._ptr, {"i": np.array([[0.0]])}, ["s"])["s"]
        return out.dtype == object and out.ravel().tolist() == ["a"]
    except Exception:
        return False


class TestAddedTransformers:
    @pytest.mark.parametrize("centering,scaling", [(True, True), (False, True), (True, False)])
    def test_robust_scaler(self, spark, tmp_path, centering, scaling):
        df, test = _numeric_frame()   # "k" is constant: zero range scales to 0
        _pipeline_prediction_matches(spark, tmp_path, [
            F.VectorAssembler(inputCols=["a", "b", "c", "k"], outputCol="v"),
            F.RobustScaler(inputCol="v", outputCol="features", withCentering=centering,
                           withScaling=scaling),
            R.LinearRegression(),
        ], df, test)

    @pytest.mark.parametrize("degree", [2, 3])
    def test_polynomial_expansion(self, spark, tmp_path, degree):
        """Spark's term order differs from scikit-learn's; degree 3 over four
        features (136 exponents) takes the out-of-line tensor path."""
        df, test = _numeric_frame()
        _pipeline_prediction_matches(spark, tmp_path, [
            F.VectorAssembler(inputCols=["a", "b", "c", "k"], outputCol="v"),
            F.PolynomialExpansion(inputCol="v", outputCol="features", degree=degree),
            R.LinearRegression(regParam=0.01),
        ], df, test)

    def test_vector_size_hint_is_a_pass_through(self, spark, tmp_path):
        df, test = _numeric_frame()
        _pipeline_prediction_matches(spark, tmp_path, [
            F.VectorAssembler(inputCols=["a", "b", "c", "k"], outputCol="features"),
            F.VectorSizeHint(inputCol="features", size=4),
            R.LinearRegression(),
        ], df, test)

    @pytest.mark.parametrize("target_type,smoothing,cols", [
        ("continuous", 0.0, ["c1"]),
        ("continuous", 3.0, ["c1", "c2"]),
        ("binary", 1.0, ["c1", "c2"]),
    ])
    def test_target_encoder(self, spark, tmp_path, target_type, smoothing, cols):
        import pandas as pd
        if not hasattr(F, "TargetEncoder"):
            pytest.skip("TargetEncoder needs Spark 4.0")
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"c1": rng.choice([0.0, 1.0, 2.0, 3.0], 300),
                           "c2": rng.choice([0.0, 1.0], 300), "x": rng.normal(size=300)})
        y = df.c1 * 0.7 + df.c2 + df.x * 0.1 + rng.normal(scale=0.2, size=300)
        df["label"] = (y > 1.2).astype(float) if target_type == "binary" else y
        test = df.drop(columns="label").head(10).copy()
        test.loc[0, "c1"] = 9.0   # unseen: the global mean under keep
        test.loc[1, "c2"] = 7.0
        outs = [c + "_te" for c in cols]
        _pipeline_prediction_matches(spark, tmp_path, [
            F.TargetEncoder(inputCols=cols, outputCols=outs, labelCol="label",
                            targetType=target_type, smoothing=smoothing, handleInvalid="keep"),
            F.VectorAssembler(inputCols=[*outs, "x"], outputCol="features"),
            R.LinearRegression(),
        ], df, test, columns=[*cols, "x"])

    def test_index_to_string_after_classifier(self, spark, tmp_path):
        """Stages after the estimator used to be dropped silently."""
        if not _runtime_returns_strings():
            pytest.skip("installed omle-runtime predates string MapValues / string outputs")
        import pandas as pd
        from pyspark.ml import Pipeline
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"x": rng.normal(size=300), "w": rng.normal(size=300)})
        df["species"] = np.where(df.x > 0.5, "setosa",
                                 np.where(df.w > 0, "virginica", "versicolor"))
        sdf = spark.createDataFrame(df)
        si = F.StringIndexer(inputCol="species", outputCol="label").fit(sdf)
        pipe = Pipeline(stages=[
            si, F.VectorAssembler(inputCols=["x", "w"], outputCol="features"),
            C.LogisticRegression(maxIter=50),
            F.IndexToString(inputCol="prediction", outputCol="predictedSpecies",
                            labels=si.labels),
        ]).fit(sdf)
        pipe.save(str(tmp_path / "pipe"))
        test = df.head(15)
        rows = pipe.transform(spark.createDataFrame(test)).select(
            "prediction", "predictedSpecies").collect()
        ir = from_spark(str(tmp_path / "pipe"))
        names = [o.name for o in ir.outputs]
        assert "prediction" in names and "predictedSpecies" in names
        from omle_runtime import _ext, _prepare_col_data
        rt = _omle_runtime(tmp_path / "pipe")
        cn, cd = _prepare_col_data(test[["species", "x", "w"]])
        res = _ext.model_predict_columns(rt._ptr, cn, cd, ["prediction", "predictedSpecies"])
        assert list(np.asarray(res["predictedSpecies"]).ravel()) == [
            r["predictedSpecies"] for r in rows]
        np.testing.assert_array_equal(np.asarray(res["prediction"]).ravel(),
                                      [r["prediction"] for r in rows])

    def test_sql_transformer_after_estimator_converts(self, spark, tmp_path, binary_df):
        """It used to be skipped with a warning; its column is now an output."""
        from pyspark.ml import Pipeline
        pipe = Pipeline(stages=[
            C.LogisticRegression(maxIter=5),
            F.SQLTransformer(statement="SELECT *, prediction * 2 AS doubled FROM __THIS__"),
        ]).fit(binary_df)
        pipe.save(str(tmp_path / "pipe"))
        ir = from_spark(str(tmp_path / "pipe"))
        assert {"prediction", "doubled"} <= {o.name for o in ir.outputs}


# ── SQLTransformer functions ──────────────────────────────────────────────────
#
# Each expression runs in a one-stage pipeline and is compared with Spark row by row. String expressions used
# to evaluate to NaN in the runtime — even the documented LOWER / CONCAT — and
# integer casts did not truncate.

_SQL_EXPRESSIONS = [
    "SIN(a)", "COS(a)", "TAN(a)", "ASIN(a / 3)", "ACOS(a / 3)", "ATAN(a)",
    "SINH(a)", "COSH(a)", "TANH(a)", "EXPM1(a)", "LOG1P(b + 4)", "HYPOT(a, b)",
    "RINT(a)", "GREATEST(a, b, 1.0)", "LEAST(a, b)",
    # Ties (2.5, -2.5) go away from zero under ROUND and to even under BROUND.
    "ROUND(a)", "ROUND(a, 1)", "ROUND(b * 13.37, 2)", "ROUND(b * 37, -1)",
    "BROUND(a)", "BROUND(b * 13.37, 1)",
    "IF(b IN (1.0, 2.0, 7.0), 1.0, 0.0)", "IF(ISNAN(a), 1.0, 0.0)",
    "NEGATIVE(a)", "POSITIVE(a)", "DOUBLE(b) * 2", "INT(b) + 0", "CAST(a AS BIGINT)",
    "IF(BOOLEAN(a), 1.0, 0.0)",
    # Case mapping is ASCII-only in the runtime, so it reads the ASCII column t.
    "LOWER(t)", "UPPER(t)", "LCASE(t)", "UCASE(t)", "TRIM(s)", "CONCAT(s, '!')",
    "SUBSTRING(s, 1, 2)", "SUBSTRING(s, -2)", "REPLACE(s, 'x', 'y')",
    "LENGTH(s)", "CHAR_LENGTH(s)", "IF(s = 'spark', 1.0, 0.0)",
    # Spark's SUBSTRING is 1-based, 0 meaning 1, and counts a negative position
    # from the end; the spec's substring is 0-based.
    "SUBSTRING(s, 0, 2)", "SUBSTRING(s, 2)", "SUBSTRING(s, -3, 2)", "SUBSTRING(s, -10, 8)",
    "SUBSTR(s, 2, 2)", "SUBSTRING(s, CAST(b AS INT), 2)",
    # % and MOD keep the dividend's sign.
    "a % b", "MOD(a, b)",
    # A null condition takes the else branch (a CASE without ELSE is null
    # where no branch holds).
    "IF(CASE WHEN a > 1 THEN a END > 0, 1.0, 0.0)",
    "CASE WHEN (CASE WHEN a > 1 THEN a END) > 0 THEN 1.0 ELSE 2.0 END",
    "IF(a > 0 OR (CASE WHEN a > 1 THEN a END) > 0, 1.0, 0.0)",
    # LOG(base, x) is ln(x) / ln(base), also for 2 and 10, null for <= 0 and
    # +-inf for base 1; a constant expression as ROUND's scale.
    "LOG(3, b)", "LOG(2, a)", "LOG(10, b)", "LOG(b, 8.0)",
    "ROUND(b * 13.37, 1 + 1)", "BROUND(b * 13.37, 3 - 2)",
    "NVL(a, b)", "NVL2(a, b, 1.0)", "NULLIF(b, 1.0)", "IF(a <=> b, 1.0, 0.0)",
    "CONCAT_WS('-', s, t)", "CONCAT_WS(', ', s)",
]


@pytest.mark.parametrize("expr", _SQL_EXPRESSIONS)
def test_sql_transformer_function(spark, tmp_path, expr):
    if not _runtime_returns_strings():
        pytest.skip("needs omle-runtime 0.5.4 (string expressions, new functions)")
    import pandas as pd
    from omle_runtime import _ext, _prepare_col_data
    from pyspark.ml import Pipeline
    df = pd.DataFrame({"a": [0.3, -1.2, 2.5, 0.0, -2.5, 1e-9],
                       "b": [4.0, 0.5, -3.0, 1.0, 2.0, 7.0],
                       "s": ["Hello", "spark", "a x b", "", "XX", "ünï"],
                       "t": ["Hello", "spark", "a x b", "", "XX", "MiXeD"]})
    pipe = Pipeline(stages=[F.SQLTransformer(
        statement=f"SELECT {expr} AS o FROM __THIS__")]).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    want = [r["o"] for r in pipe.transform(spark.createDataFrame(df)).collect()]
    ir = from_spark(str(tmp_path / "pipe"))
    rt = _omle_runtime(tmp_path / "pipe")
    cn, cd = _prepare_col_data(df[[i.name for i in ir.inputs]])
    got = np.asarray(_ext.model_predict_columns(rt._ptr, cn, cd, ["o"])["o"]).ravel().tolist()
    if isinstance(want[0], str):
        assert got == want
    else:
        np.testing.assert_allclose(np.asarray(got, float), np.asarray(want, float),
                                   rtol=1e-6, atol=1e-9)


def test_sql_columns_feeding_a_model(spark, tmp_path):
    """Columns a SQLTransformer creates are not model inputs; the ones it reads
    are. The input scan used to take the assembler's "ab" and "ra" for raw
    inputs and never found "a", and ROUND(a, 1) lost its scale."""
    import pandas as pd
    from pyspark.ml import Pipeline
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60),
                       "s": rng.choice(["x", "y"], 60)})
    df["label"] = df.a * 2 + df.b
    pipe = Pipeline(stages=[
        F.SQLTransformer(statement="SELECT *, a * b AS ab, ROUND(a, 1) AS ra, "
                                   "IF(s = 'x', 1.0, 0.0) AS sx FROM __THIS__"),
        F.VectorAssembler(inputCols=["ab", "ra", "b", "sx"], outputCol="features"),
        R.LinearRegression()]).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    ir = from_spark(str(tmp_path / "pipe"))
    assert {i.name: i.type.dtype for i in ir.inputs} == {
        "a": omle.DataType.FLOAT64, "b": omle.DataType.FLOAT64, "s": omle.DataType.STRING}
    if not _runtime_returns_strings():
        pytest.skip("needs omle-runtime 0.5.4 (string expressions)")
    want = [r["prediction"] for r in pipe.transform(spark.createDataFrame(df)).collect()]
    got = np.asarray(_omle_runtime(tmp_path / "pipe").predict(df[["a", "b", "s"]])).ravel()
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


# ── DCT and Interaction ───────────────────────────────────────────────────────

def _interaction_frame():
    import pandas as pd
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n),
                       "cat": rng.choice(["p", "q", "r"], n), "cat2": rng.choice(["x", "y"], n)})
    df["label"] = df.a * 2 + df.b * df.c + (df.cat == "q") * df.a
    test = df.drop(columns="label").head(12).copy()
    test.loc[0, "cat"] = "zz"   # unseen: StringIndexer keep → "__unknown"
    return df, test


@pytest.mark.parametrize("inverse", [False, True])
def test_dct(spark, tmp_path, inverse):
    """Spark's orthonormal DCT-II, and its transpose when inverse."""
    df, test = _interaction_frame()
    _pipeline_prediction_matches(spark, tmp_path, [
        F.VectorAssembler(inputCols=["a", "b", "c"], outputCol="v"),
        F.DCT(inputCol="v", outputCol="features", inverse=inverse),
        R.LinearRegression(),
    ], df, test, columns=["a", "b", "c"])


@pytest.mark.parametrize("case", ["numeric", "nominal", "nominal_multi", "one_hot"])
def test_interaction(spark, tmp_path, case):
    """Products row-major, first input outermost; a StringIndexer output is
    one-hot encoded over all its categories first, as Spark's nominal metadata
    makes Spark do. Test frames keep a column order unlike the model's inputs."""
    if case == "numeric" and not _runtime_returns_strings():
        # Its test frame's columns are not in the model's input order; older
        # runtimes matched a numeric DataFrame's columns by position.
        pytest.skip("needs omle-runtime 0.5.4 (DataFrame columns matched by name)")
    df, test = _interaction_frame()
    si = F.StringIndexer(inputCol="cat", outputCol="ci", handleInvalid="keep")
    stages = {
        "numeric": [F.VectorAssembler(inputCols=["b", "c"], outputCol="v"),
                    F.Interaction(inputCols=["a", "v"], outputCol="ia"),
                    F.VectorAssembler(inputCols=["ia", "a"], outputCol="features")],
        "nominal": [si, F.Interaction(inputCols=["ci", "a"], outputCol="ia"),
                    F.VectorAssembler(inputCols=["ia", "a", "b"], outputCol="features")],
        "nominal_multi": [
            F.StringIndexer(inputCols=["cat", "cat2"], outputCols=["ci", "c2i"],
                            handleInvalid="keep"),
            F.Interaction(inputCols=["ci", "c2i", "a"], outputCol="ia"),
            F.VectorAssembler(inputCols=["ia", "b"], outputCol="features")],
        "one_hot": [si, F.OneHotEncoder(inputCol="ci", outputCol="cv"),
                    F.Interaction(inputCols=["cv", "a"], outputCol="ia"),
                    F.VectorAssembler(inputCols=["ia", "b"], outputCol="features")],
    }[case]
    cols = {"numeric": ["a", "b", "c"], "nominal": ["cat", "a", "b"],
            "nominal_multi": ["cat", "cat2", "a", "b"], "one_hot": ["cat", "a", "b"]}[case]
    _pipeline_prediction_matches(spark, tmp_path, [*stages, R.LinearRegression()],
                                 df, test, columns=cols)


# ── FeatureHasher ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("num_features", [64, 1 << 18])
def test_feature_hasher(spark, tmp_path, num_features):
    """MurmurHash3 buckets keyed by column name (numeric values) or
    "name=value" (strings, categoricalCols), collisions summed. A null is
    skipped, as in Spark; the runtime reads a missing value as that null."""
    if not _runtime_returns_strings():
        pytest.skip("needs omle-runtime 0.5.4 (FeatureHasher operator)")
    import pandas as pd
    from pyspark.ml import Pipeline
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"x": rng.normal(size=n), "animal": rng.choice(["dog", "cat", "eel", ""], n),
                       "code": rng.choice([1.0, 2.0, 3.5], n), "w": rng.normal(size=n)})
    df["label"] = df.x * 2 + (df.animal == "cat") + df.code
    pipe = Pipeline(stages=[
        F.FeatureHasher(inputCols=["x", "animal", "code", "w"], outputCol="features",
                        numFeatures=num_features, categoricalCols=["code"]),
        R.LinearRegression(regParam=0.01),
    ]).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    test = df.drop(columns="label").head(15).copy()
    test.loc[0, "animal"] = "never"
    rows = [tuple(None if (c == "x" and i == 1) else v for c, v in zip(test.columns, r, strict=True))
            for i, r in enumerate(test.itertuples(index=False))]
    spark_test = spark.createDataFrame(rows, "x double, animal string, code double, w double")
    want = np.array([r["prediction"] for r in pipe.transform(spark_test).select("prediction").collect()])
    test.loc[1, "x"] = np.nan   # the null, as the runtime sees it
    got = np.asarray(_omle_runtime(tmp_path / "pipe").predict(test)).ravel()
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


# ── VectorIndexer and RFormula ────────────────────────────────────────────────

def _formula_frame():
    import pandas as pd
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"x": rng.normal(size=n), "k": rng.choice([1.0, 2.0, 3.0], n),
                       "m": rng.choice([10.0, 20.0], n), "c": rng.choice(["a", "b", "c"], n),
                       "c2": rng.choice(["u", "v"], n)})
    df["y"] = df.x * 2 + df.k + (df.c == "b") * df.x
    df["label"] = df.y
    test = df.drop(columns=["y", "label"]).head(12).copy()
    test.loc[0, "k"] = 7.0   # unseen category for VectorIndexer
    return df, test


def test_vector_indexer_keep(spark, tmp_path):
    df, test = _formula_frame()
    _pipeline_prediction_matches(spark, tmp_path, [
        F.VectorAssembler(inputCols=["x", "k", "m"], outputCol="v"),
        F.VectorIndexer(inputCol="v", outputCol="features", maxCategories=3, handleInvalid="keep"),
        R.LinearRegression(),
    ], df, test, columns=["x", "k", "m"])


@pytest.mark.parametrize("formula,cols", [
    ("y ~ c + x + c:x", ["c", "x"]),
    ("y ~ x + k + c + c2", ["c", "c2", "x", "k"]),
])
def test_rformula(spark, tmp_path, formula, cols):
    """RFormulaModel converts as the pipeline of its own saved stages."""
    df, test = _formula_frame()
    _pipeline_prediction_matches(spark, tmp_path, [F.RFormula(formula=formula),
                                                   R.LinearRegression()],
                                 df, test, columns=cols)


def test_rformula_string_label_is_not_an_input(spark, tmp_path):
    """The StringIndexer RFormula adds for a string label is skipped."""
    from pyspark.ml import Pipeline
    df, test = _formula_frame()
    df = df.assign(ys=np.where(df.y > 1, "hi", "lo")).drop(columns=["y", "label"])
    pipe = Pipeline(stages=[F.RFormula(formula="ys ~ c + x"),
                            C.LogisticRegression()]).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    t = test[["c", "x"]]
    want = np.array([r["probability"].toArray() for r in
                     pipe.transform(spark.createDataFrame(t)).select("probability").collect()])
    ir = from_spark(str(tmp_path / "pipe"))
    assert sorted(i.name for i in ir.inputs) == ["c", "x"]
    np.testing.assert_allclose(_omle_runtime(tmp_path / "pipe").predict_proba(t), want,
                               rtol=1e-6, atol=1e-6)


# ── Factorization machines, AFT survival regression, bisecting k-means ────────

def _cluster_frame():
    import pandas as pd
    rng = np.random.default_rng(0)
    centers = [(0, 0, 0), (5, 5, 1), (0, 6, 2), (6, 0, -1), (3, 3, 3)]
    X = np.vstack([rng.normal(loc=c, size=(60, 3)) for c in centers])
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    df["label"] = df.a * df.b - df.c + rng.normal(size=len(df)) * 0.1
    return df, df[["a", "b", "c"]].sample(40, random_state=1)


def _fit_assembled(spark, tmp_path, df, est):
    from pyspark.ml import Pipeline
    pipe = Pipeline(stages=[F.VectorAssembler(inputCols=["a", "b", "c"], outputCol="features"),
                            est]).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    return pipe


@pytest.mark.parametrize("est", ["FMRegressor", "AFTSurvivalRegression"])
def test_regressors_fm_aft(spark, tmp_path, est):
    df, test = _cluster_frame()
    if est == "AFTSurvivalRegression":
        rng = np.random.default_rng(1)
        df = df.assign(label=np.exp(0.3 * df.a - 0.2 * df.b + 1) * rng.weibull(2, len(df)),
                       censor=1.0)
        model = R.AFTSurvivalRegression(censorCol="censor")
    else:
        model = R.FMRegressor(factorSize=3, maxIter=50, seed=1)
    pipe = _fit_assembled(spark, tmp_path, df, model)
    want = np.array([r["prediction"] for r in pipe.transform(spark.createDataFrame(test)).collect()])
    got = np.asarray(_omle_runtime(tmp_path / "pipe").predict(test)).ravel()
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


def test_fm_classifier(spark, tmp_path):
    df, test = _cluster_frame()
    df = df.assign(label=(df.label > df.label.median()).astype(float))
    pipe = _fit_assembled(spark, tmp_path, df, C.FMClassifier(factorSize=3, maxIter=50, seed=1))
    rows = pipe.transform(spark.createDataFrame(test)).collect()
    model = _omle_runtime(tmp_path / "pipe")
    np.testing.assert_array_equal(np.asarray(model.predict(test)).ravel(),
                                  [r["prediction"] for r in rows])
    np.testing.assert_allclose(model.predict_proba(test),
                               [r["probability"].toArray() for r in rows], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("measure", ["euclidean", "cosine"])
@pytest.mark.parametrize("k", [2, 5, 8])
def test_bisecting_kmeans(spark, tmp_path, measure, k):
    """Spark descends the cluster tree; that differs from the nearest leaf
    center for some rows, which these data include."""
    df, test = _cluster_frame()
    pipe = _fit_assembled(spark, tmp_path, df.drop(columns="label"),
                          CL.BisectingKMeans(k=k, seed=1, distanceMeasure=measure))
    full = df[["a", "b", "c"]]
    want = np.array([r["prediction"] for r in pipe.transform(spark.createDataFrame(full)).collect()])
    got = np.asarray(_omle_runtime(tmp_path / "pipe").predict(full)).ravel()
    np.testing.assert_array_equal(got, want)


# ── Missing values in Spark trees ─────────────────────────────────────────────

def test_tree_missing_value_goes_right(spark, tmp_path):
    """Spark sends NaN right (`NaN <= threshold` is false). The converter
    used to point default_child at the root, and a NaN hung the runtime."""
    from pyspark.ml.linalg import Vectors
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2))
    sdf = spark.createDataFrame([(Vectors.dense(x), float(x[0] + x[1])) for x in X],
                                ["features", "label"])
    model = R.DecisionTreeRegressor(maxDepth=3).fit(sdf)
    model.save(str(tmp_path / "m"))
    test = np.array([[np.nan, 0.5], [0.2, np.nan], [np.nan, np.nan]])
    want = [r["prediction"] for r in model.transform(spark.createDataFrame(
        [(Vectors.dense(x),) for x in test], ["features"])).collect()]
    np.testing.assert_allclose(np.asarray(_omle_runtime(tmp_path / "m").predict(test)).ravel(),
                               want)


# ── LSH and ALS ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("d", [5, 300])
@pytest.mark.parametrize("kind", ["brp", "minhash"])
def test_lsh_hashes(spark, tmp_path, kind, d):
    """Spark's array of 1-element vectors comes out as one row of
    numHashTables values."""
    import pandas as pd
    from pyspark.ml import Pipeline
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, d)) * (rng.random((50, d)) < 0.3)
    X[0] = 0
    X[0, 3] = 1.0
    df = pd.DataFrame(X, columns=[f"f{j}" for j in range(d)])
    df = df[df.abs().sum(axis=1) > 0]          # MinHash rejects an all-zero row
    lsh = (F.BucketedRandomProjectionLSH(inputCol="v", outputCol="h", bucketLength=0.7,
                                         numHashTables=4, seed=3) if kind == "brp" else
           F.MinHashLSH(inputCol="v", outputCol="h", numHashTables=4, seed=3))
    pipe = Pipeline(stages=[F.VectorAssembler(inputCols=list(df.columns), outputCol="v"),
                            lsh]).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    want = np.array([[v[0] for v in r["h"]] for r in
                     pipe.transform(spark.createDataFrame(df)).collect()])
    np.testing.assert_array_equal(np.asarray(_omle_runtime(tmp_path / "pipe").predict(df)), want)


def _als_case(spark, rank=4):
    import pandas as pd
    from pyspark.ml.recommendation import ALS
    rng = np.random.default_rng(0)
    r = pd.DataFrame({"u": rng.integers(0, 40, 600), "i": rng.integers(0, 30, 600)})
    r["rating"] = rng.integers(1, 6, len(r)).astype(float)
    r = r.drop_duplicates(["u", "i"])
    als = ALS(userCol="u", itemCol="i", rank=rank, maxIter=5, seed=1, coldStartStrategy="nan")
    test = pd.DataFrame({"u": [0, 7, 39, 1, 999], "i": [0, 5, 29, 99, 3]})   # 2 unknown ids
    return als, spark.createDataFrame(r), test


def _als_matches(spark, model, path, test):
    """Spark's transform is a join and reorders rows: compare by (user, item).
    Spark predicts in float32, and so does the converted graph: bit for bit."""
    got = np.asarray(_omle_runtime(path).predict(test), dtype=float).ravel()
    spark_rows = {(r["u"], r["i"]): r["prediction"] for r in
                  model.transform(spark.createDataFrame(test)).collect()}
    want = np.array([spark_rows[(u, i)] for u, i in zip(test.u, test.i, strict=True)],
                    dtype=float)
    np.testing.assert_array_equal(got, want)       # NaN == NaN here
    assert np.isnan(got[3:]).all()


@pytest.mark.parametrize("rank", [1, 4, 10, 25])
def test_als_standalone(spark, tmp_path, rank):
    als, train, test = _als_case(spark, rank)
    model = als.fit(train)
    model.save(str(tmp_path / "als"))
    assert [i.name for i in from_spark(str(tmp_path / "als")).inputs] == ["u", "i"]
    _als_matches(spark, model, tmp_path / "als", test)


def test_als_in_pipeline(spark, tmp_path):
    from pyspark.ml import Pipeline
    als, train, test = _als_case(spark)
    model = Pipeline(stages=[als]).fit(train)
    model.save(str(tmp_path / "pipe"))
    _als_matches(spark, model, tmp_path / "pipe", test)


# ── LDA ───────────────────────────────────────────────────────────────────────

def test_breeze_gamma_draws_match_the_jvm():
    """Values drawn on the JVM: Gamma(s, 1/s) on MersenneTwister(123456789012345L).
    Shape 100 is Spark's gammaShape; the others cover Breeze's other branches."""
    from omle_convert.spark._breeze_gamma import gamma_draws
    jvm = {
        100.0: [0.9268574124454599, 1.2120793667268892, 0.9227558157710197, 0.9376838171037537],
        3.0:   [0.5532347831526103, 0.5362748652853254, 0.5994559850979481, 0.8545000639884293],
        1.0:   [1.1898520293112025, 2.293912659429154, 0.6292821308477449, 0.019769313174078023],
        0.5:   [0.18515594221799728, 0.7691221232511661, 4.958434663398676, 1.3380798744960969],
    }
    for shape, want in jvm.items():
        np.testing.assert_allclose(gamma_draws(shape, 1.0 / shape, 4, 123456789012345), want,
                                   rtol=1e-14)


def _lda_frame(n=80, v=12, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 6, size=(n, v)).astype(float) * (rng.random((n, v)) < 0.4)
    X[0] = 0                                   # an empty document
    return pd.DataFrame(X, columns=[f"w{j}" for j in range(v)])


def _skip_unless_lda_runs_spark_settings(got):
    """Row 0 is an empty document: Spark gives zeros. omle-runtime before 0.5.4
    ignores empty_document (and the other new attributes) and gives uniform."""
    if not np.all(got[0] == 0):
        pytest.skip("needs omle-runtime 0.5.4 (LatentDirichletAllocation attributes)")


@pytest.mark.parametrize("optimizer,k", [("online", 3), ("online", 6), ("em", 4)])
def test_lda_topic_distribution(spark, tmp_path, optimizer, k):
    """Online models match Spark to float precision: the converter reproduces
    Spark's starting point and the model names Spark's digamma (Commons Math).
    An EM model's inference is seeded at random on each load, so Spark itself
    moves by about 1e-5 between loads; the conversion lands inside that."""
    from pyspark.ml import Pipeline
    df = _lda_frame()
    pipe = Pipeline(stages=[F.VectorAssembler(inputCols=list(df.columns), outputCol="features"),
                            CL.LDA(k=k, seed=7, optimizer=optimizer, maxIter=15)]
                    ).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    want = np.array([r["topicDistribution"].toArray()
                     for r in pipe.transform(spark.createDataFrame(df)).collect()])
    got = np.asarray(_omle_runtime(tmp_path / "pipe").predict(df))
    _skip_unless_lda_runs_spark_settings(got)
    tol = 1e-13 if optimizer == "online" else 1e-4
    np.testing.assert_allclose(got, want, rtol=0, atol=tol)


def test_lda_standalone_and_feeding_a_classifier(spark, tmp_path):
    from pyspark.ml import Pipeline
    from pyspark.ml.linalg import Vectors
    df = _lda_frame(seed=1)
    lda = CL.LDA(k=4, seed=3, maxIter=10).fit(
        spark.createDataFrame([(Vectors.dense(x),) for x in df.to_numpy()], ["features"]))
    lda.save(str(tmp_path / "lda"))
    want = np.array([r["topicDistribution"].toArray() for r in lda.transform(
        spark.createDataFrame([(Vectors.dense(x),) for x in df.to_numpy()], ["features"])).collect()])
    got = np.asarray(_omle_runtime(tmp_path / "lda").predict(df.to_numpy()))
    _skip_unless_lda_runs_spark_settings(got)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-8)

    labelled = df.assign(label=(df.w0 + df.w1 > df.w2 + df.w3).astype(float))
    pipe = Pipeline(stages=[F.VectorAssembler(inputCols=list(df.columns), outputCol="counts"),
                            CL.LDA(k=4, seed=3, maxIter=10, featuresCol="counts",
                                   topicDistributionCol="topics"),
                            C.LogisticRegression(featuresCol="topics")]
                    ).fit(spark.createDataFrame(labelled))
    pipe.save(str(tmp_path / "pipe"))
    rows = pipe.transform(spark.createDataFrame(labelled)).collect()
    np.testing.assert_allclose(_omle_runtime(tmp_path / "pipe").predict_proba(df),
                               [r["probability"].toArray() for r in rows], rtol=0, atol=1e-8)


# ── FPGrowth ──────────────────────────────────────────────────────────────────

def _basket_rows(n=200, seed=0):
    rng = np.random.default_rng(seed)
    vocab = list("abcdefgh")
    p = np.linspace(2, 1, len(vocab))
    return [sorted({str(x) for x in rng.choice(vocab, size=rng.integers(1, 6), p=p / p.sum())})
            for _ in range(n)]


def _as_sets(rows):
    return [frozenset(s for s in r if s) for r in rows]


def test_fpgrowth_rules_rebuilt_as_spark_builds_them(spark, tmp_path):
    import pyarrow.parquet as pq
    from pyspark.ml.fpm import FPGrowth

    from omle_convert.spark._reader import _fpgrowth_rules
    model = FPGrowth(minSupport=0.05, minConfidence=0.3).fit(
        spark.createDataFrame([(r,) for r in _basket_rows()], ["items"]))
    model.save(str(tmp_path / "m"))
    d = pq.read_table(str(tmp_path / "m" / "data")).to_pydict()
    mine = {(frozenset(a), c) for a, c, _ in _fpgrowth_rules(d["items"], d["freq"], 0.3)}
    spark_rules = {(frozenset(r["antecedent"]), r["consequent"][0])
                   for r in model.associationRules.collect()}
    assert mine == spark_rules and len(mine) > 10


@pytest.mark.parametrize("min_confidence", [0.3, 0.6, 1.0])
def test_fpgrowth_prediction(spark, tmp_path, min_confidence):
    """The same items as Spark's prediction. Their order within a row follows
    Spark's rule order, which comes out of a distributed join, so rows compare
    as sets."""
    if not _runtime_returns_strings():
        pytest.skip("needs omle-runtime 0.5.4 (string outputs)")
    from pyspark.ml.fpm import FPGrowth
    train = _basket_rows()
    model = FPGrowth(minSupport=0.05, minConfidence=min_confidence).fit(
        spark.createDataFrame([(r,) for r in train], ["items"]))
    model.save(str(tmp_path / "m"))
    test = _basket_rows(60, seed=1) + [["a"], ["z"], ["a", "b", "c", "d", "e", "f", "g", "h"]]
    want = [r["prediction"] for r in model.transform(
        spark.createDataFrame([(r,) for r in test], ["items"])).collect()]
    width = max(len(r) for r in test)
    padded = np.array([r + [""] * (width - len(r)) for r in test], dtype=object)
    got = _omle_runtime(tmp_path / "m").predict(padded)   # a str matrix goes in whole
    assert _as_sets(got) == _as_sets(want)
    assert all(len(set(w)) == len(w) for w in want)   # Spark's output is distinct too


def test_fpgrowth_in_a_pipeline(spark, tmp_path):
    if not _runtime_returns_strings():
        pytest.skip("needs omle-runtime 0.5.4 (string outputs)")
    from pyspark.ml import Pipeline
    from pyspark.ml.fpm import FPGrowth
    texts = [" ".join(r) for r in _basket_rows()]
    pipe = Pipeline(stages=[F.Tokenizer(inputCol="text", outputCol="basket"),
                            FPGrowth(itemsCol="basket", predictionCol="suggested",
                                     minSupport=0.05, minConfidence=0.4)]
                    ).fit(spark.createDataFrame([(t,) for t in texts], ["text"]))
    pipe.save(str(tmp_path / "pipe"))
    test = [" ".join(r) for r in _basket_rows(40, seed=2)]
    want = [r["suggested"] for r in pipe.transform(
        spark.createDataFrame([(t,) for t in test], ["text"])).collect()]
    got = _predict_columns(_omle_runtime(tmp_path / "pipe"),
                           {"text": np.array(test, dtype=object)}, ["suggested"])
    assert _as_sets(got) == _as_sets(want)


def _embedded_case(ir):
    """The one verification case's input and expected output, as arrays."""
    ents = {e.id: e.dense for e in ir.tensor_entries}
    case = ir.verification.cases[0]
    inp, out = ents[case.inputs[0].id], ents[case.expected_outputs[0].id]
    as_array = lambda t: np.array(t.string_data, dtype=object).reshape(t.type.shape)  # noqa: E731
    return inp.name, as_array(inp), as_array(out)


@pytest.mark.parametrize("pipeline", [False, True])
def test_fpgrowth_embedded_verification(spark, pipeline):
    """Exported with a dataset, an FPGrowth model carries verification cases.
    They used to be dropped with a warning: Spark's prediction arrays arrive
    from toPandas as numpy arrays, which the exporter took for numbers. The
    expected rows hold Spark's items in the spec's order (rule order), padded
    to the declared width, so a runtime reproduces them exactly."""
    import warnings

    from pyspark.ml import Pipeline
    from pyspark.ml.fpm import FPGrowth

    from omle.proto.convert import ir_to_proto
    from omle_convert.spark import from_spark_live
    if not _runtime_returns_strings():
        pytest.skip("needs omle-runtime 0.5.4 (string outputs)")
    omr = pytest.importorskip("omle_runtime")
    if pipeline:
        df = spark.createDataFrame([(" ".join(r),) for r in _basket_rows()], ["text"])
        model = Pipeline(stages=[F.Tokenizer(inputCol="text", outputCol="basket"),
                                 FPGrowth(itemsCol="basket", minSupport=0.05,
                                          minConfidence=0.4)]).fit(df)
    else:
        df = spark.createDataFrame([(r,) for r in _basket_rows()], ["items"])
        model = FPGrowth(minSupport=0.05, minConfidence=0.4).fit(df)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ir = from_spark_live(model, dataset=df, n_verify=40, random_state=0)
    assert ir.warmup is not None and ir.sample_inputs is not None
    name, x, want = _embedded_case(ir)
    width = ir.outputs[0].type.shape[-1]
    assert want.shape == (40, width)
    rt = omr.load_bytes(ir_to_proto(ir).SerializeToString())
    if pipeline:
        got = _predict_columns(rt, {name: x.ravel()}, [ir.outputs[0].name])
    else:
        got = rt.predict(x)
    np.testing.assert_array_equal(np.asarray(got).reshape(want.shape), want)
    assert any(r[0] for r in want) and not all(r[0] for r in want)


def test_fpgrowth_expected_rows_must_match_spark():
    """A converted row with other items than Spark's is an error, not reordered."""
    from omle_convert.spark import _in_rule_order
    node = omle.Node(op="AssociationRules", attributes=[
        omle.Attribute(name="antecedents", strings=["a", "b"]),
        omle.Attribute(name="antecedent_offsets", ints=[0, 1, 2]),
        omle.Attribute(name="consequents", strings=["c", "d"]),
        omle.Attribute(name="consequent_offsets", ints=[0, 1, 2])])
    # Rule order, not Spark's: b -> d fires after a -> c.
    assert _in_rule_order(node, "p", [["b", "a"]], [["d", "c"]]) == [["c", "d"]]
    with pytest.raises(ValueError, match="Spark"):
        _in_rule_order(node, "p", [["a"]], [["d"]])


# ── HashingTF ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("binary", [False, True])
def test_hashing_tf_vectors(spark, tmp_path, binary):
    """MurmurHash3 with Spark's seed 42, recorded in the model. The non-ASCII
    rows used to come out wrong: the runtime Tokenizer lowercased and split
    through the C locale, which mangles UTF-8 bytes in a single-byte locale."""
    import pandas as pd
    from pyspark.ml import Pipeline
    docs = ["the quick brown fox", "jumps over the lazy dog", "hello world hello",
            "\u00fcn\u00efcode t\u00e8xt here", "\u00e0 la carte", "a b c d e f g", "ABC abc"]
    df = pd.DataFrame({"text": docs})
    pipe = Pipeline(stages=[F.Tokenizer(inputCol="text", outputCol="tok"),
                            F.HashingTF(inputCol="tok", outputCol="tf", numFeatures=16,
                                        binary=binary)]).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    ir = from_spark(str(tmp_path / "pipe"))
    hv = next(n for n in ir.nodes if n.op == "HashingVectorizer")
    attrs = {a.name: a for a in hv.attributes}
    assert attrs["hash_function"].s == "murmurhash3" and attrs["seed"].i == 42
    want = np.array([r["tf"].toArray() for r in pipe.transform(spark.createDataFrame(df)).collect()])
    if not _runtime_returns_strings():
        pytest.skip("needs omle-runtime 0.5.4 (UTF-8 safe Tokenizer, HashingVectorizer seed)")
    got = np.asarray(_omle_runtime(tmp_path / "pipe").predict(df))
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("to_lowercase", [True, False])
def test_regex_tokenizer_case(spark, tmp_path, to_lowercase):
    """toLowercase is a Lowercase node before the tokenizer (Java's full
    Unicode mapping); the runtime's tokenizers used to lowercase ASCII always,
    so toLowercase=False was ignored."""
    import pandas as pd
    from pyspark.ml import Pipeline
    if not _runtime_returns_strings():
        pytest.skip("needs omle-runtime 0.5.4 (string outputs)")
    docs = ["Hello World", "ÜBER Straße Été", "MiXeD case TEXT"]
    df = pd.DataFrame({"text": docs})
    pipe = Pipeline(stages=[F.RegexTokenizer(inputCol="text", outputCol="tok", pattern="\\s+",
                                             toLowercase=to_lowercase),
                            F.CountVectorizer(inputCol="tok", outputCol="v")]
                    ).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    want = np.array([r["v"].toArray() for r in pipe.transform(spark.createDataFrame(df)).collect()])
    got = np.asarray(_omle_runtime(tmp_path / "pipe").predict(df))
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, 1.5, float("inf")])
def test_normalizer_p(spark, tmp_path, p, precision_runtime):
    """p was written as an attribute the operator does not define, so every
    Normalizer ran as l2."""
    import pandas as pd
    from pyspark.ml import Pipeline
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(50, 4)), columns=list("abcd"))
    df.iloc[0] = [1e-17, -2e-17, 0.0, 3e-18]     # Spark divides any non-zero norm
    df.iloc[1] = 0.0
    pipe = Pipeline(stages=[F.VectorAssembler(inputCols=list("abcd"), outputCol="v"),
                            F.Normalizer(inputCol="v", outputCol="o", p=p)]).fit(spark.createDataFrame(df))
    pipe.save(str(tmp_path / "pipe"))
    want = np.array([r["o"].toArray() for r in pipe.transform(spark.createDataFrame(df)).collect()])
    np.testing.assert_allclose(np.asarray(_omle_runtime(tmp_path / "pipe").predict(df)), want,
                               rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("data", ["well-conditioned", "singular", "ill-conditioned"])
@pytest.mark.parametrize("k", [2, 3, 5])
def test_gaussian_mixture_probability(spark, tmp_path, k, data, precision_runtime):
    """The probability column, Spark's (eps + w * pdf) / sum, with densities by
    Spark's method: eigendecomposition and pseudo-inverse. A singular
    covariance (a constant feature) used to fail to load; Cholesky has no
    pseudo-inverse. With variances spanning 1e8, LAPACK (Spark) gets the small
    eigenvalues only to about eps * ||cov||, so Spark itself is 1e-12 off there."""
    from pyspark.ml.linalg import Vectors
    rng = np.random.default_rng(0)
    X = {"well-conditioned": rng.normal(size=(300, 4)) @ np.diag([1.0, 2.0, 0.5, 1.5]),
         "singular": np.c_[rng.normal(size=(300, 3)), np.full(300, 2.5)],
         "ill-conditioned": rng.normal(size=(300, 4)) * [1, 10, 100, 0.01]}[data]
    sdf = spark.createDataFrame([(Vectors.dense(x),) for x in X], ["features"])
    model = CL.GaussianMixture(k=k, seed=1).fit(sdf)
    model.save(str(tmp_path / "m"))
    rows = model.transform(sdf).collect()
    rt = _omle_runtime(tmp_path / "m")
    np.testing.assert_array_equal(np.asarray(rt.predict(X)).ravel(), [r["prediction"] for r in rows])
    np.testing.assert_allclose(rt.predict_proba(X), [r["probability"].toArray() for r in rows],
                               rtol=0, atol=1e-10 if data == "ill-conditioned" else 1e-13)
