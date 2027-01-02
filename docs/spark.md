# Spark ML — Full Support Reference

## Conversion modes

### No-JVM mode (`from_spark`)

Reads a saved `PipelineModel` or single model from disk using **pyarrow only** — no SparkSession or JVM required.  Pipeline vs single model is detected automatically from the saved metadata.

```python
from omle_convert.spark import from_spark

# PipelineModel saved to disk — auto-detected
model = from_spark("path/to/saved_pipeline", feature_names=["age", "income"])

# Single model saved to disk — also auto-detected
model = from_spark("path/to/saved_model", n_features=20)
```

### Live PySpark mode (`from_spark_live`)

Converts an **in-memory** fitted PySpark ML object. Dispatches automatically between `PipelineModel`, single models, and transformers.

omle-convert never imports `pyspark` itself — it calls `save()` on the object you hand it, so PySpark is necessarily already present if you have a model object to pass.

```python
from omle_convert.spark import from_spark_live

# Fitted PipelineModel in memory
pipeline_model = pipeline.fit(train_df)
model = from_spark_live(pipeline_model, feature_names=["age", "income"])

# Single fitted estimator already loaded via PySpark
from pyspark.ml.classification import RandomForestClassificationModel
rf = RandomForestClassificationModel.load("path/to/rf")
model = from_spark_live(rf, n_features=20)
```

The live mode saves the object to a temporary directory then delegates to the same no-JVM disk reader.  No Py4J access or active SparkSession is needed beyond the initial `save()` call.

### CLI

```bash
# PipelineModel vs single model is auto-detected from the saved metadata
omle-convert path/to/saved_model output.json

# Naming the raw feature columns
omle-convert model.zip output.omle --feature-names age,income,score

# Archive inputs (.zip or .tar.gz) are extracted automatically
omle-convert model.tar.gz output.omle
```

## Model inputs

A pipeline's raw columns are the model's inputs, named as in the DataFrame.
Numeric columns that all have one Spark SQL type (all `float`, all `double`,
all `int`, all `bigint`, …) are one input instead, as scikit-learn's `X` is:
`X`, `[-1, n]` and FLOAT64, whose features name the columns in the order the
pipeline first reads them. A `VectorAssembler` of all of them in that order is
`X` itself, with no `Concat`; a stage that reads one column alone reads it by
field (`NameRef { value: "X", field: <column> }`).

| Raw columns | Inputs |
|---|---|
| `a`, `b`, `c`, all `double` | `X` `[-1, 3]`, features `a`, `b`, `c` |
| `a`, `b` `double`, `c` `int` | `a`, `b`, `c`, each `[-1]` |
| `a` `double`, `s` `string` | `a`, `s`, each `[-1]` |

Every column stays an input of its own when:

- the columns differ in type, or one is not numeric (a string, a boolean, a vector);
- the types are unknown: a saved pipeline does not record them, so `from_spark`
  on a saved folder keeps every column, and `from_spark_live` with a `dataset`
  (which `convert()` passes) reads them from the DataFrame's schema;
- a column is read by a `FeatureHasher` (which takes strings and booleans too)
  or is an `ALSModel`'s user or item column (ids, not features);
- a stage needs a model input besides the columns, such as a GLM's `offsetCol`;
- there is only one column.

`X` is FLOAT64 whatever the columns' type, because Spark's `VectorAssembler`
reads every numeric column as a double. omle-spark (with omle-runtime 0.7.0 or
later) reads the columns `X`'s features name straight from the DataFrame, in
`X`'s order whatever their order in the DataFrame. In Python,
`omle_runtime`'s `predict` reorders a pandas DataFrame holding those columns
the same way.

## Supported stages

### Feature transformers

| Spark ML class | OMLE op | Notes |
|---|---|---|
| `StandardScalerModel` | `StandardScaler` | `withMean` / `withStd` preserved |
| `RobustScalerModel` | `RobustScaler` | `(x − median) / range`, each part per `withCentering` / `withScaling`; a zero range scales to 0, as in Spark |
| `MinMaxScalerModel` | `MinMaxScaler` | `data_max` stores `originalMax − originalMin`; feature range attrs |
| `MaxAbsScalerModel` | `MaxAbsScaler` | |
| `Normalizer` | `Normalizer` | `p` = 1, 2, ∞ as `norm` = `l1`, `l2`, `max`, any other `p` as the operator's general `p`; `zero_threshold` 0, since Spark divides any non-zero norm. Before, every Spark Normalizer ran as l2 |
| `Binarizer` | `Binarizer` | `thresholds`: shape [1] for `threshold`, one per column for `thresholds` with several `inputCols` (which need omle-runtime 0.6.0) |
| `StringIndexerModel` | `LabelEncoder` / `OrdinalEncoder` | per-column label arrays. `handleInvalid="keep"` maps an unseen label to `numLabels`; under `error` (the default) an unseen label or a null is a row error, as Spark raises (format 0.8, omle-runtime 0.8.0); under `skip` it gives NaN (Spark drops the row, which a model cannot) |
| `OneHotEncoderModel` | `OneHotEncoder` | `dropLast` attr. `handleInvalid="keep"` adds the extra category Spark adds, and maps invalid indices onto it |
| `Bucketizer` | `Bucketizer` | finite split boundaries; `QuantileDiscretizer.fit()` produces a `Bucketizer` and is therefore supported transparently. Several `inputCols` need omle-runtime 0.6.0 |
| `ImputerModel` | `Imputer` / `Derive` | strategy + surrogate values. One `Imputer` node whose output's `field_names` are the `outputCols`; a stage reading one of them on its own reads it by field (`NameRef.field`), with no `TakeSlots`. The inputs keep no missing policy: the imputed columns are values of their own, as in Spark. A non-NaN `missingValue` imputes the cells equal to it and leaves NaN alone, as Spark does (a `Derive` expression per column) |
| `TargetEncoderModel` | `OrdinalEncoder` | Spark 4.0+. Smoothed target mean per category, binary or continuous target; an unseen category gets the global mean under `handleInvalid="keep"`; under `error` an unseen value or a null is a row error, as Spark raises |
| `PolynomialExpansion` | `PolynomialFeatures` | explicit term exponents in Spark's order (grouped by the last variable's power), which differs from scikit-learn's; needs the input vector's width from an earlier stage |
| `IndexToString` | `MapValues` | index → label string, including after the estimator (`prediction` → label). An index with no label is a row error, as Spark raises "Unseen index"; a missing one gives null, as in Spark; needs omle-runtime 0.7.1 |
| `VectorSizeHint` | — | pass-through: it declares a vector's size and changes no values |
| `VectorIndexerModel` | `TakeSlots` + `OrdinalEncoder` + `Concat` | categorical features of the vector → category index, the rest unchanged; an unseen value → the number of categories under `handleInvalid="keep"`, a row error under `error` (an unseen value or a NaN, as Spark raises), NaN under `skip` (Spark drops the row) |
| `RFormulaModel` | its own stages | converts as the pipeline it saves (`StringIndexer`, `OneHotEncoder`, `Interaction`, `VectorAssembler`, …), standalone or inside a `PipelineModel`; its metadata-only stages are skipped, and so is the indexer of a string label, which is not an inference input |
| `BucketedRandomProjectionLSHModel` | `Linear` + `Derive` (floor) | hash i = floor(x·rᵢ / bucketLength). Spark's array of 1-element vectors is one row of `numHashTables` values. Only `transform` converts; the nearest-neighbour search and similarity join are dataset operations |
| `MinHashLSHModel` | `TreeEnsemble` per table + `Concat` | hash i = the smallest ((1+j)·aᵢ + bᵢ) mod p over the non-zero features j, run as a chain of `xⱼ ≠ 0` tests in order of increasing constant. Output as above; a row with no non-zero feature is a row error, as Spark rejects it |
| `DCT` | `Linear` | orthonormal DCT-II as a fixed matrix (its transpose when `inverse`); needs the input vector's width from an earlier stage |
| `LocalLDAModel` / `DistributedLDAModel` | `LatentDirichletAllocation` | `topicDistribution`, by Spark's variational inference: per-topic prior, no iteration cap, zeros for an empty document. An online (`LocalLDAModel`) model matches Spark to float precision: the converter reproduces Spark's starting point, Breeze `Gamma(gammaShape, 1/gammaShape)` draws from a Mersenne Twister seeded with `"org.apache.spark.ml.clustering.LocalLDAModel".hashCode`, which Spark uses whatever `seed` the model was trained with; and the model names Spark's digamma (Commons Math's `Gamma.digamma`, `digamma='commons-math'`), so online models match Spark to float precision. An EM (`DistributedLDAModel`) model starts from all ones, the mean of that draw: Spark seeds an EM model's inference at random on every load, so Spark's own output moves by about 1e-5 between loads, and the conversion is that close. Needs omle-runtime 0.5.4 |
| `FPGrowthModel` | `AssociationRules` | the `prediction` column: the consequents of every rule whose antecedent the row's items contain, minus items already in the row. The model saves only its frequent itemsets; the converter rebuilds the rules as Spark does on load (`minConfidence`). The items match Spark's; their order within a row follows Spark's rule order, which comes out of a distributed join and so depends on partitioning. Verification cases built from a `dataset` hold Spark's items in the model's rule order, each item once, and the export fails if any row's items differ from Spark's. The output is padded with `""` to the number of distinct consequent items. Input: one row's items as a `str` array padded with `""` (`model.predict(np.array(rows, dtype=object))`); on Spark, omle-spark reads the `array<string>` items column and writes `array<string>` predictions, as Spark does. String items only. Needs omle-runtime 0.5.4 |
| `FeatureHasher` | `FeatureHasher` | in a pipeline or saved alone; needs omle-runtime 0.5.4. Spark's buckets exactly (MurmurHash3 of the column name, or of `name=value` for strings, booleans and `categoricalCols`; collisions add). The output is dense, `numFeatures` wide (2^18 by default: 2 MB per row). A saved model does not record which inputs are strings, so they are declared float64 and recognised at run time. A missing value is skipped, as Spark skips a null; Spark adds a NaN value instead. Categorical numeric values are keyed by Java's `Double.toString`, which Java before 19 occasionally prints with more digits |
| `Interaction` | `Concat` + `PolynomialFeatures` | every product of one element per input, Spark's order. A `StringIndexer` output is one-hot encoded over all its categories first (plus `__unknown` under `keep`), as Spark does from the column's nominal metadata |
| `PCAModel` | `Linear` | the component matrix as coefficients (no intercept: Spark's PCA does not centre) |
| `ElementwiseProduct` | `WeightedSum` | per-feature scaling vector |
| `VectorAssembler` | `Concat` | input cols → single tensor; none when its inputs are all of the matrix input `X`, in order (see [Model inputs](#model-inputs)) |
| `VectorSlicer` | `TakeSlots` | sub-vector by index list |
| `ChiSqSelectorModel` | `TakeSlots` | selected feature indices |
| `UnivariateFeatureSelectorModel` | `TakeSlots` | selected feature indices |
| `VarianceThresholdSelectorModel` | `TakeSlots` | selected feature indices |
| `SQLTransformer` | `Derive` | row-level SQL expressions compiled to expression trees (see [below](#sqltransformer--supported-sql)); also saved alone |

### Where each node came from

Every node a stage converts to records the stage in `Node.metadata` (format 0.7): `omle.source.framework` = `spark`, `omle.source.class` = the stage's JVM class from its saved metadata (`org.apache.spark.ml.feature.PCAModel`), and `omle.source.step` = its uid. A stage that is a transform but converts to `Linear` (`PCAModel`, `DCT`, the random projections) has `task_type = TRANSFORM`.

### Stages with several columns

A stage given several `inputCols` (`Imputer`, `StringIndexer`, `OneHotEncoder`,
`Binarizer`, `Bucketizer`, `TargetEncoder`) converts to one node with one output:
an `[n, width]` tensor whose `field_names` name each column after the stage's
`outputCols`. A one-hot vector takes as many columns as it has, each named
`<outputCol>_<label>` as Spark names them, with the label a `StringIndexer` gave
its index (`__unknown` for the `handleInvalid="keep"` index), or the index itself:

| Stage | Inputs | Output | `field_names` |
|---|---|---|---|
| `Imputer(inputCols=["age", "fare"], outputCols=[…_imputed])` | `age`, `fare` | `[n, 2]` | `age_imputed`, `fare_imputed` |
| `StringIndexer(inputCols=["sex", "embarked"], outputCols=[…_indexed])` | `sex`, `embarked` | `[n, 2]` | `sex_indexed`, `embarked_indexed` |
| `OneHotEncoder(inputCols=[…_indexed], outputCols=[…_encoded])` | the indexer's `[n, 2]` | `[n, 5]` | `sex_encoded_female`, `sex_encoded_male`, `embarked_encoded_C`, … |

A later stage that reads all of a stage's output columns in order reads the
tensor itself; a `VectorAssembler` does so for each such run of its inputs, and
names every column of its own output from theirs. A stage that reads one of the
columns alone reads it by field, `NameRef { value: <tensor>, field: <column> }`
(a vector column, several slots, through a `TakeSlots` named after it). Converted on
its own, such a stage is a model with that one output. An `Imputer` with a
non-NaN `missingValue` is the exception: an expression per column, each its own
output.

### Estimators

| Spark ML class | OMLE op | Notes |
|---|---|---|
| `LogisticRegressionModel` | `Linear` | SIGMOID (binary) / SOFTMAX (multiclass); `numClasses` read from parquet data. `threshold` and `thresholds` as Spark applies them (see [Classification thresholds](#classification-thresholds)). Coefficients Spark saved as a `SparseMatrix` (most of them zero, under an L1 penalty) are read too |
| `LinearRegressionModel` | `Linear` | |
| `LinearSVCModel` | `SVM` | linear kernel. No probabilities: `prediction` and `rawPrediction`, role `SCORE`, the margin `d` in one column (Spark's own `rawPrediction` column is `[-d, d]`); verified against Spark's. A non-zero `threshold` predicts 1 where `d > threshold` |
| `GeneralizedLinearRegressionModel` | `Linear` + `Derive` | Every family and link. Spark's family default link is used when `link` is unset (log for poisson, logit for binomial, inverse for gamma), and tweedie's `linkPower` (default 1 − `variancePower`). Identity, log, logit, probit and cloglog are the Linear node's post_transform; inverse, sqrt and power links are in the Derive, which also clamps the mean to the family's range as Spark does. `offsetCol` becomes a model input added to the linear predictor. `linkPredictionCol` is not output. Probit is the normal CDF to full precision, where Spark's has none left below about 1e-8 (the absolute difference stays under 1e-16) |
| `DecisionTreeClassificationModel` | `TreeEnsemble` | binary: single tree; multiclass: one tree whose leaves hold the class distribution (vector leaves; no post-transform, the fractions already sum to 1) |
| `DecisionTreeRegressionModel` | `TreeEnsemble` | |
| `RandomForestClassificationModel` | `TreeEnsemble` | AVERAGE over trees; multiclass leaves hold the class distribution (vector leaves) |
| `RandomForestRegressionModel` | `TreeEnsemble` | AVERAGE aggregation |
| `GBTClassificationModel` | `TreeEnsemble` | SUM + SIGMOID; leaf values pre-multiplied by 2× tree weights to match Spark's `sigmoid(2*F)` convention |
| `GBTRegressionModel` | `TreeEnsemble` | SUM aggregation |
| `NaiveBayesModel` | `NaiveBayes` | gaussian / multinomial / bernoulli / complement. Complement scores θ·x with no class prior, as Spark does: a multinomial model with zero class log-priors |
| `MultilayerPerceptronClassificationModel` | `NeuralNetwork` | dense layers; SOFTMAX output |
| `IsotonicRegressionModel` | `NormContinuous` | piecewise-linear interpolation between breakpoints; values outside the boundary range are clamped (`as_extreme_values`). A vector features column is read at `featureIndex` (`TakeSlots` first); a scalar one is the feature |
| `KMeansModel` | `Clustering` | prototype clustering, euclidean or cosine (`distanceMeasure`) |
| `BisectingKMeansModel` | `Linear` + `TreeEnsemble` | Spark's descent of the cluster tree (nearer child at each node, which is not always the nearest leaf): each choice is a half-space test on one projection of the input; euclidean and cosine |
| `FMClassificationModel` / `FMRegressionModel` | `Linear` + `PolynomialFeatures` + `Concat` + `Linear` | the pairwise term as ½·[(xV)² − x²·(V²)], so size grows linearly in the features; classifier probabilities through the sigmoid |
| `ALSModel` | `TakeSlots` + `OrdinalEncoder` (factor lookups) + `Cast` (FLOAT32) + `PolynomialFeatures` + a chain of `Sum` | prediction = userFactors[user]·itemFactors[item], standalone or in a pipeline; inputs are the user and item columns. Computed in float32 in Spark's order (`dot += u(i) * v(i)`), so predictions are bit-identical to Spark's. An unknown id gives NaN (Spark's `coldStartStrategy="nan"`; under `"drop"` Spark drops the row). `recommendFor*` is not converted |
| `AFTSurvivalRegressionModel` | `Linear` (exp) | prediction = exp(β·x + b); `quantilesCol` as Spark gives it (see [Other output columns](#other-output-columns)) |
| `GaussianMixtureModel` | `Clustering` | full-covariance mixture; `prediction` and the `probability` column (the Clustering scores output), by Spark's own method: eigendecomposition with a pseudo-inverse (`factorization=EIGEN_PSEUDO_INVERSE`, so a singular covariance such as a constant feature works) and (eps + w·pdf)/Σ (`probability_epsilon`). Matches to about 1e-14; with covariances spanning many orders of magnitude to about 1e-12, LAPACK's own error on the small eigenvalues |
| `PipelineModel` | sequence of supported stages | auto-detected by `from_spark`; stages are chained in order, a nested `PipelineModel` spliced in place. Any supported stage converts wherever it is: after an estimator it reads the estimator's columns (`prediction` as a double, as in Spark; `probability`, `rawPrediction`), the original columns and any intermediate one, and several estimators chain (one reading another's probabilities) or run side by side. `IndexToString` without `labels` reads them from the StringIndexer that made its column. A column Spark disables (`predictionCol=""`) is not an output. The outputs are every estimator's and each column no later stage reads; `from_spark(..., outputs=[...])` makes them exactly the columns named, in order |
| `SparkXGBClassifierModel` | `TreeEnsemble` | Python `xgboost.spark` API; model chunks read from `model/part-*` |
| `SparkXGBRegressorModel` | `TreeEnsemble` | Python `xgboost.spark` API; model chunks read from `model/part-*` |
| `XGBoostClassificationModel` | `TreeEnsemble` | Scala XGBoost4J API; native binary read from `data/part-*` |
| `XGBoostRegressionModel` | `TreeEnsemble` | Scala XGBoost4J API; native binary read from `data/part-*` |
| `LightGBMClassificationModel` | `TreeEnsemble` | SynapseML API. The booster is the `lightGBMBooster` ComplexParam, which SynapseML writes outside the metadata (`complexParamLocs`, normally `complexParams/lightGBMBooster`) as a Java-serialized `LightGBMBooster`; its model text is read from that file without a JVM (older saves: metadata `paramMap.modelStr`). `startIteration` / `numIterations` trim the booster to the iterations the model predicts with. Tested with SynapseML 1.1.3 |
| `LightGBMRegressionModel` | `TreeEnsemble` | As `LightGBMClassificationModel` |
| `CrossValidatorModel` | delegates to `bestModel` | converts as its best model, a `PipelineModel` included (a whole pipeline tuned); saved alone or as a stage of a pipeline |
| `TrainValidationSplitModel` | delegates to `bestModel` | as `CrossValidatorModel` |
| `OneVsRestModel` | `K` binary classifiers + `TakeSlots` + `Concat` + `ArgMax` | Each binary sub-model is loaded from `models/{k}/` on Spark 3 or `model_{k}/` on Spark 4. Spark picks the class whose model has the largest `rawPrediction(1)`: the converter ranks by the positive-class probability for `LogisticRegression`, `GBTClassifier` and `RandomForestClassifier`, which orders the classes the same way, and by the margin for `LinearSVC`; the positive-class scores are concatenated and `ArgMax` picks the winner. Other sub-models (a decision tree's class counts, naive Bayes, MLP, FM) rank by a raw score the converted node does not give, and are refused. Spark's `OneVsRest` has no `probabilityCol`, so only a prediction is exported — unlike sklearn's OVR, there is no normalised `y_prob` |

### Other output columns

| Column | Given |
|---|---|
| `rawPrediction` | when named in `from_spark(..., outputs=[...])`, in Spark's form, for `LogisticRegression` and `FMClassifier` (the margins; binary `[-d, d]`), `LinearSVC` (`[-d, d]`; by default its `rawPrediction` output is the margin `d` alone), `DecisionTreeClassifier` (the leaf's class counts), `RandomForestClassifier` (the trees' class distributions summed), `GBTClassifier` (`[-F, F]`), `NaiveBayes` (the log joint per class) and `MultilayerPerceptronClassifier` (the last layer before its softmax). For a tree model it is a second copy of the trees, so it is not an output by default |
| `quantilesCol` (AFTSurvivalRegression) | when set: prediction × (−log(1 − p))^scale for each of `quantileProbabilities` |
| `linkPredictionCol` (GeneralizedLinearRegression) | when set: the linear predictor, the offset included |
| `varianceCol` (DecisionTreeRegressor) | when set: the variance of the training targets in the leaf a row reaches |
| `leafCol` (decision trees, random forests, GBTs) | when set: the leaf a row reaches, numbered among its tree's leaves in preorder, left child first (the tree node's `leaf` output, omle.ml 0.5): a double for a decision tree, a vector with one entry per tree for an ensemble |

### Classification thresholds

A classifier's `threshold` or `thresholds` decide its `prediction` from its
probabilities, and the converted model applies them as Spark does, in nodes
after the estimator's (`TakeSlots`, `Derive`, `Concat`, `ArgMax`):

| Classifier | Prediction |
|---|---|
| `LinearSVCModel` | 1 where the margin `d > threshold` (default 0) |
| binary `LogisticRegressionModel` | 1 where `p(1) > threshold` (default 0.5); `thresholds` `[t0, t1]` mean `threshold` = 1 / (1 + t0 / t1) |
| any other probabilistic classifier (`DecisionTree`, `RandomForest`, `GBT`, `NaiveBayes`, `MultilayerPerceptron`, `FM`, multiclass `LogisticRegression`) | the class with the largest `p(k) / thresholds(k)`, the first on a tie |

Without thresholds, or with equal ones, the estimator's own prediction is the
model's. A zero threshold, which Spark reads as an infinite scaled
probability (that class wins every row), is refused.

### Text transformers

| Spark ML class | OMLE op | Notes |
|---|---|---|
| `Tokenizer` | `Tokenizer` (`lowercase=true`) | full Unicode lowercase (Java's mapping, Greek final sigma included), then split on ASCII whitespace. The empty tokens Spark keeps between consecutive spaces are dropped. Earlier runtimes lowercased ASCII only and mangled non-ASCII text in a single-byte locale |
| `RegexTokenizer` | `RegexTokenizer` | `pattern`, `gaps`, `minTokenLength`, and `lowercase` from `toLowercase`. Java's `\w` is ASCII, as the runtime's is without `(?u)`. Earlier runtimes ignored `toLowercase=false` |
| `StopWordsRemover` | `StopWordsRemover` | stop word list stored as string tensor |
| `NGram` | `NGram` | `n_min = n_max = n` |
| `CountVectorizerModel` | `CountVectorizer` | vocabulary stored as string tensor |
| `HashingTF` | `HashingVectorizer` | MurmurHash3 x86_32, `seed=42` recorded in the model, non-negative remainder; `binary` attr. Exact |
| `IDFModel` | `TfIdfTransformer` | IDF weights stored as float tensor |
| `Word2VecModel` | `Word2Vec` | vocabulary + embedding matrix; `pooling=average` |

## SQLTransformer — supported SQL

`SQLTransformer` compiles a `SELECT ... FROM __THIS__` statement to one `Derive` node per computed column. Uses `sqlglot`, which ships with omle-convert. It converts as a stage of a `PipelineModel`, anywhere in it (after an estimator too), or saved alone.

A computed expression without an alias (`SELECT a + b FROM __THIS__`) becomes the column Spark names it, `(a + b)`. Spark's naming rules differ from function to function, so only a running Spark can tell: `from_spark_live` (and `to_omle` on a live model) asks it. From a saved pipeline alone such an expression needs an alias.

For `SQLTransformer`-only pipelines, the input column names are inferred from the column references in the SQL expression — `feature_names` does not need to be passed explicitly.

**Supported:**

| Category | SQL syntax |
|---|---|
| Literals | numbers, strings (raw strings `r'…'` too), `TRUE` `FALSE`, `NULL` (a string's null beside strings) |
| Arithmetic | `+` `-` `*` `/` `%` unary `-` · `DIV` `PMOD` · `TRY_ADD` `TRY_SUBTRACT` `TRY_MULTIPLY` `TRY_DIVIDE` `TRY_MOD` |
| Comparison | `=` `!=` `<>` `<` `<=` `>` `>=` · `EQUAL_NULL` (strings compare as strings; a number compared with a string literal reads it as a double, as Spark does) |
| Boolean | `AND` `OR` `NOT` · `x IN (a, b, …)` |
| Math | `ABS` `SQRT` `EXP` `EXPM1` `LN` `LOG` `LOG(base, x)` `LOG2` `LOG10` `LOG1P` `FLOOR` `CEIL` `CEILING` `ROUND` `BROUND` `RINT` `SIGN` `POW` `POWER` `HYPOT` `GREATEST` `LEAST` `NEGATIVE` `POSITIVE` · `CEIL(x, d)` `FLOOR(x, d)` · `CBRT` `PI` `E` `DEGREES` `RADIANS` `WIDTH_BUCKET` |
| Trigonometric | `SIN` `COS` `TAN` `ASIN` `ACOS` `ATAN` `ATAN2` `SINH` `COSH` `TANH` `ASINH` `ACOSH` `ATANH` `COT` `SEC` `CSC` (`ASINH`, `ACOSH`, `ATANH` by Spark's formulas, which it computes them by) |
| String | `CONCAT` `CONCAT_WS` `LOWER` / `LCASE` `UPPER` / `UCASE` `TRIM` `LTRIM` `RTRIM` `SUBSTRING` `SUBSTR` `REPLACE` `LENGTH` / `CHAR_LENGTH` `LPAD` `RPAD` `INSTR` `LOCATE` `STARTSWITH` `ENDSWITH` `CONTAINS` `TRANSLATE` `INITCAP` · `LEFT` `RIGHT` `REPEAT` `SPACE` `BTRIM` `ELT` · `REVERSE` `ASCII` `CHR` / `CHAR` `SUBSTRING_INDEX` `LEVENSHTEIN` (with a threshold too) `OCTET_LENGTH` `BIT_LENGTH` |
| Date and time | `YEAR` `QUARTER` `MONTH` `DAY` / `DAYOFMONTH` `DAYOFWEEK` `WEEKDAY` `DAYOFYEAR` `WEEKOFYEAR` `HOUR` `MINUTE` `SECOND` · `DATE_ADD` `DATE_SUB` `ADD_MONTHS` `DATEDIFF` `MONTHS_BETWEEN` `LAST_DAY` `MAKE_DATE` `TRUNC` `DATE_TRUNC` · `TO_DATE` `TO_TIMESTAMP` `DATE(s)` `TIMESTAMP(s)` and the casts · `UNIX_TIMESTAMP` `UNIX_SECONDS` `TIMESTAMP_SECONDS` `TIMESTAMP_MILLIS` `TIMESTAMP_MICROS` `UNIX_DATE` `UNIX_MILLIS` `UNIX_MICROS` · `MAKE_TIMESTAMP` `NEXT_DAY` · `DATE_PART` / `DATEPART` (year to second) · `date ± n`, a date compared with a string |
| Pattern | `LIKE` `ILIKE` `LIKE … ESCAPE` `RLIKE` / `REGEXP` / `REGEXP_LIKE` `REGEXP_REPLACE` `REGEXP_EXTRACT` `REGEXP_SUBSTR` `REGEXP_COUNT` `REGEXP_INSTR` · `SPLIT(s, p)[i]` `ELEMENT_AT(SPLIT(s, p), i)` `SPLIT_PART` |
| Conditional | `IF(cond, t, f)` · `CASE WHEN … THEN … [ELSE …] END` · `x [NOT] BETWEEN lo AND hi` · `COALESCE(…)` · `NVL` · `NVL2` · `NULLIF` (numbers) |
| Null | `IS NULL` · `IS NOT NULL` · `ISNULL` `ISNOTNULL` · `ISNAN` · `<=>` · `IFNULL` `ZEROIFNULL` `NULLIFZERO` (`NANVL` is refused: Spark tells NaN from null, the format does not) |
| Type cast | `CAST(x AS type)`, `TRY_CAST` and the function forms (`INT(x)`, `DOUBLE(x)`, …): a number cast to an integer type truncates toward zero, to `BOOLEAN` is `x != 0`; a string is parsed as Spark parses it (below) |
| Star | `SELECT *` — all input columns pass through |

String expressions, and `SINH` `COSH` `EXPM1` `RINT` `HYPOT` `LOG1P`, need omle-runtime 0.5.4; earlier runtimes return NaN for string functions. `LENGTH` and `SUBSTRING` count characters (code points); `LOWER` / `UPPER` map all of Unicode, as Spark does, Greek final sigma included.

Spark's semantics are kept where the spec's functions differ:

- `SUBSTRING(s, pos[, len])` is 1-based in Spark, 0 meaning 1, with a negative `pos` counting from the end; it is rewritten to the spec's 0-based `substring`, with the position computed from `length(s)` when it is negative or not a literal.
- `IF` and `CASE WHEN` take the else branch when the condition is null, where the spec's `if` gives null: both are `case_when` (omle.functions 0.3), which treats a null condition as not true. `BETWEEN` is `between`, `NULLIF` `nullif`.
- `GREATEST` and `LEAST` skip null arguments, as Spark does (`greatest` / `least`, omle.functions 0.3; a null argument used to make the result null). The spec's null in a float column is NaN, so a NaN input is skipped too, where Spark ranks NaN above every number.
- `%` and `MOD` keep the sign of the dividend, as the spec's `mod` does.
- `LOG(base, x)` is ln(x) / ln(base), as Spark computes it, bases 2 and 10 included: null where either is <= 0, ±∞ for base 1.
- `a <=> b` is true where both are null and false where one is; `CONCAT_WS` skips null arguments.
- Spark's ANSI mode (`spark.sql.ansi.enabled`, on by default in Spark 4) is not recorded in a saved pipeline: `from_spark(ansi=True)` says it is on, and `from_spark_live` reads the session's. On, a malformed `CAST`, `TO_DATE` / `TO_TIMESTAMP`, and a division or `MOD` by zero (a null dividend aside) are row errors, as Spark raises: omle-runtime's `predict` raises `RowError`, `predict_rows` gives the other rows. Off (`from_spark`'s default), they are null, as in Spark with it off. An index past `SPLIT`'s parts is null either way.
- `CAST` of a string parses it as Spark does with ANSI mode off: code points up to U+0020 (and U+007F for the integer types and `BOOLEAN`) are trimmed; an integer type takes a decimal and truncates it (`TRY_CAST`: digits only) and is null outside its range; `DOUBLE` and `FLOAT` take Java's syntax, `f` / `d` suffix included, and `inf` / `infinity`; `BOOLEAN` takes Spark's words (`true`, `yes`, `1`, …). Anything else is null, where ANSI mode would raise. A NaN string is null; a string with a NUL character is cut at it by omle-runtime's C API. A column the statement reads only in a cast is taken for a number: pass `column_types={"s": "string"}` to `from_spark`, or convert with `from_spark_live(dataset=...)`, which reads the schema.
- `CAST` of a number to a string writes it by its Spark type, as Spark does: a DOUBLE or FLOAT as Java's `Double.toString` / `Float.toString` (`1.0`, `0.001`, `1.0E7`; `number_to_string`, format 0.8), an integer plainly. The type comes from `column_types` (or the live schema) and the expression (`x / y` is a DOUBLE, `i + 1` an INT); a DECIMAL, or a number of no known type, is refused. The spec follows JDK 19 and later; Spark on Java 17 writes about 0.3% of doubles and 11% of floats with an extra digit. `DATE_FORMAT`, `FROM_UNIXTIME` and a date or timestamp cast to a string are `format_date`, in the date pattern dialect.
- The date and time functions use `omle.functions` 0.3: a DATE is days since 1970-01-01, a TIMESTAMP milliseconds since the epoch (Spark's microseconds rounded down). A saved pipeline does not record its columns' types or Spark's session time zone, so `from_spark` takes them: `column_types={"d": "date", "t": "timestamp", "s": "string"}` for the columns a statement reads in a date function, and `time_zone="UTC"` or a fixed offset (`"+08:00"`) where a function reads a timestamp as a calendar date and time (`HOUR(t)`, `TO_DATE(t)`, `TO_TIMESTAMP(s)`, `DATE_TRUNC`). A statement that needs one it was not given is refused; a zone with daylight saving (`America/Los_Angeles`) cannot be given, no runtime carrying a time-zone database. `from_spark_live(dataset=...)` reads the types from the schema and the zone from `spark.sql.session.timeZone` (or `time_zone=`). Patterns are in the spec's date pattern dialect, and strings are read as Spark reads them, but for a named time zone in the text (`GMT+8`, `America/New_York`), which is null here. Date formatting (`DATE_FORMAT`, `FROM_UNIXTIME`, a date cast to a string) and the time of scoring (`CURRENT_DATE`) are refused.
- The pattern functions and `LTRIM` … `INITCAP` use `omle.functions` 0.3 (format 0.8). A regular expression must be a literal, and is rewritten from Java's syntax into the OMLE dialect: Java's `.` (no line terminator) and `\v` are spelled out, `(?U)` becomes `(?u)`; lookaround, backreferences, possessive quantifiers and named groups are refused. `INSTR` and `LOCATE` stay 1-based (0 when not found), `ELEMENT_AT` and `SPLIT_PART` 1-based with negative indices from the end, `SPLIT(...)[i]` 0-based. An index past the parts gives null, as Spark with ANSI mode off does (on, it raises).

`ROUND(x, d)` rounds half away from zero and `BROUND(x, d)` half to even, at `d` decimal places (negative `d` rounds to tens, hundreds, …). They are computed as `round(x·10^d) / 10^d`; Spark rounds the decimal form of `x`, so a value whose double lies just below a tie (`ROUND(1.005, 2)`: Spark 1.01, the conversion 1.0) can round the other way. The scale is a constant, as Spark requires.

**Not supported (out of scope):** aggregations (`SUM`/`COUNT` with `GROUP BY`), `WHERE` filters, window functions, `JOIN`s, subqueries, `SPLIT` as an array, `CAST` of a DECIMAL to a string (see [Known gaps](#known-gaps) for each, with what it needs).

## Known gaps

Each gap is one of:

- **Not supported:** the format cannot express it (one output row per input
  row, rectangular tensors, one value for null and NaN in a float column,
  doubles for numbers, no portable form for a Python callable). The converter
  refuses it, or converts with a `ConversionWarning` that says what differs.
- **Needs a format change:** what the OMLE format would need added (an
  operator, a function, an output kind), reviewed in `omle` and the runtimes
  first.
- **Runtime or converter work:** buildable with the format as it is.

Coverage is checked against Spark itself: every class in `pyspark.ml` converts
but those below, and every Spark SQL function `SHOW FUNCTIONS` lists was run,
on its documented examples, through a `SQLTransformer` and compared with Spark
(Spark 4.0; `tests/test_spark_inference_gaps.py` holds the parity tests).

### Spark ML

| Gap | Kind | Why, or what it needs |
|---|---|---|
| `PowerIterationClustering` | Not supported | Not a model: it clusters a graph it is given and saves nothing that predicts |
| `FPGrowthModel` with non-string items | Needs a format change | `AssociationRules` with items that are not strings |
| `FPGrowthModel` predictions as variable-length lists | Not supported | A tensor is rectangular: a row's items are padded with `""` to the longest |
| `StringIndexerModel(handleInvalid="skip")` | Not supported (warns) | A model gives one output row per input row, so it cannot drop one: the row gets NaN |
| `ALSModel(coldStartStrategy="drop")` | Not supported (warns) | As above: an unknown user or item gives NaN, Spark's `"nan"` strategy |
| `FeatureHasher`: null and NaN | Not supported | One value in a float column, so a null and a NaN hash alike |
| `Tokenizer`'s empty tokens | Not supported | A row's tokens are padded with empty strings, so an empty token cannot be told from padding |
| `FeatureHasher`'s dense output | Needs a format change | Its output is dense, `numFeatures` wide (2^18, 2 MB a row, by default): sparse outputs from the operators |

### Spark SQL

| Gap | Kind | Why, or what it needs |
|---|---|---|
| `CURRENT_DATE`, `CURRENT_TIMESTAMP`, `NOW`, `UNIX_TIMESTAMP()` | Not supported | The time a row is scored is not a function of its inputs |
| Named time zones (daylight saving): `CONVERT_TIMEZONE`, `FROM_UTC_TIMESTAMP`, `TO_UTC_TIMESTAMP`, a named session zone | Needs a format change | A time-zone database in every runtime; UTC and fixed offsets convert |
| `MAKE_TIMESTAMP_NTZ`, `MAKE_TIMESTAMP` with a zone | Not supported / needs a format change | No timestamp without a zone; named zones as above |
| DECIMAL precision and scale, and DECIMAL rounding at floating-point boundaries | Not supported | No decimal type: decimals are read as float64 (`ROUND(1.005, 2)` rounds the double) |
| Integer overflow | Not supported | INT and BIGINT wrap (ANSI off) or raise (ANSI on) past their range, and `TRY_ADD` / `TRY_SUBTRACT` / `TRY_MULTIPLY` give null; the format's numbers are doubles, so the converted model gives the exact value |
| Arrays and maps: `ARRAY`, indexing, `ELEMENT_AT` (but of `SPLIT`), `SIZE`, `ARRAY_CONTAINS`, `ARRAY_POSITION`, `ARRAY_MIN` / `MAX`, `ARRAY_SORT` / `SORT_ARRAY`, `SLICE`, `ARRAY_DISTINCT`, the other array, map and higher-order functions (80 in all) | Not supported | An expression's value is one scalar per row. A lookup in a literal map is `map_values` |
| `vector_to_array`, `array_to_vector`, an element of `probability` | Not supported | DataFrame functions, not Spark SQL: a saved pipeline cannot hold them. A `VectorSlicer` takes a vector's element |
| JSON, XML, CSV, struct and variant values (`FROM_JSON`, `TO_JSON`, `NAMED_STRUCT`, `PARSE_JSON`, `XPATH`, …) | Not supported | Not value types |
| Binary values (`BASE64`, `ENCODE`, `DECODE`, `HEX`, `AES_ENCRYPT`, `X'…'` literals) | Not supported | No binary type |
| Bitwise operators and functions (`&`, `\|`, `^`, `~`, `<<`, `>>`, `SHIFTLEFT`, `BIT_COUNT`, `GETBIT`, …), `FACTORIAL`, `BIN`, `CONV` | Not supported | Exact 64-bit integers, which doubles (exact to 2^53) do not hold |
| `NANVL` | Not supported | Spark gives `y` for a NaN `x` and null for a null one; the format has one value for both |
| Session functions (`CURRENT_USER`, `CURRENT_CATALOG`, `VERSION`, `TYPEOF`, …) | Not supported | Not a function of the row |
| `SOUNDEX`, `FIND_IN_SET`, `LUHN_CHECK` | Needs a format change | Those functions in `omle.functions` |
| `FORMAT_NUMBER`, `FORMAT_STRING` / `PRINTF`, `TO_CHAR`, `TO_NUMBER`, `DAYNAME`, `MONTHNAME` | Needs a format change | Number patterns, and day and month names in the date pattern dialect |
| `PARSE_URL`, `URL_ENCODE`, `URL_DECODE`, `GET_JSON_OBJECT` | Needs a format change | URL and JSON-path functions |
| `MD5`, `SHA`, `SHA1`, `SHA2`, `CRC32`, `HASH`, `XXHASH64` | Needs a format change | Hash functions, giving a string or a 32 / 64-bit integer |
| Aggregate, window and generator functions (`SUM` … `GROUP BY`, `OVER`, `EXPLODE`), `WHERE`, `JOIN`, subqueries, random functions | Not supported | A `SQLTransformer` of one row: they are not functions of it |
