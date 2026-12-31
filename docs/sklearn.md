# sklearn — Full Support Reference

## Supported estimators

| Class | Task | OMLE Op | Notes |
|---|---|---|---|
| `DecisionTreeClassifier` | Binary, Multiclass | `Tree` | Single tree; each leaf holds the class distribution (vector leaves) |
| `DecisionTreeRegressor` | Regression | `Tree` | Single tree; several targets as vector leaves, one output column each |
| `ExtraTreeClassifier` / `ExtraTreeRegressor` | as the decision trees | `Tree` | |
| `RandomForestClassifier` | Binary, Multiclass | `TreeEnsemble` | One tree per estimator, each leaf holding the class distribution (vector leaves), averaged |
| `RandomForestRegressor` | Regression | `TreeEnsemble` | Several targets: vector leaves, averaged |
| `ExtraTreesClassifier` | Binary, Multiclass | `TreeEnsemble` | As RandomForest: one tree per estimator, vector leaves, averaged |
| `ExtraTreesRegressor` | Regression | `TreeEnsemble` | |
| `GradientBoostingClassifier` | Binary, Multiclass | `TreeEnsemble` | Leaf values scaled by `learning_rate`; base score inferred from init; multiclass per-class base scores embedded as single-leaf bias trees. An `init` estimator other than the default (any convertible classifier, a Pipeline included), or `loss='exponential'`: the trees' raw sums (`TreeEnsemble` per class) plus the link of `init_.predict_proba` (log-odds, half of it for the exponential loss; per-class log), then the sigmoid (of twice the score, exponential) or softmax, as `Derive` nodes |
| `GradientBoostingRegressor` | Regression | `TreeEnsemble` | An `init` estimator other than the default: its prediction plus the trees' sum. scikit-learn fits and runs `init_` on float32 X; the model casts X to float32 for it too, but an init whose own arithmetic is float32 (a linear model's float32 coefficients) agrees to float32 precision only |
| `HistGradientBoostingClassifier` | Binary, Multiclass | `TreeEnsemble` | Uses `_predictors` / `_baseline_prediction` internals; multiclass per-class baselines embedded as single-leaf bias trees |
| `HistGradientBoostingRegressor` | Regression | `TreeEnsemble` | |
| `SVC` | Binary, Multiclass | `SVM` (KernelSVM) | One-vs-one for multiclass: the label is libsvm's pairwise vote, as `predict` gives it; the second output is `predict_proba` with `probability=True` (Platt parameters, pairwise coupling), else `decision_function` (one-vs-rest shape); binary without Platt: label `d >= 0`, second output `d`. Without Platt parameters the second output is `decision_value`, role `SCORE`, and is verified against `decision_function`; with them it is `y_prob`, role `PROBABILITY`. Fitted on sparse data, its support vectors are stored dense |
| `SVR` | Regression | `SVM` (KernelSVM) | |
| `NuSVC` | Binary, Multiclass | `SVM` (KernelSVM) | As `SVC` |
| `NuSVR` | Regression | `SVM` (KernelSVM) | |
| `LinearSVC` | Binary, Multiclass | `SVM` (LinearSVM) | No probabilities: `y_pred` and `decision_value` (`decision_function`, role `SCORE`), one column for two classes and one per class otherwise (one-vs-rest, the largest wins) |
| `LinearSVR` | Regression | `SVM` (LinearSVM) | |
| `MLPClassifier` | Binary, Multiclass | `NeuralNetwork` | Each layer → `DenseLayer`; weights transposed to `[out, in]`; activation inferred per layer; `y_pred`=class label, `y_prob`=full probability matrix |
| `MLPRegressor` | Regression | `NeuralNetwork` | Weights transposed to `[out, in]` |
| `KNeighborsClassifier` | Binary, Multiclass | `KNN` | Metrics `euclidean`, `manhattan`, `minkowski` (any `p`), `chebyshev`, `cosine` (scikit-learn's effective metric); `uniform` or `distance` weights, a neighbour at distance 0 taking all the weight as in scikit-learn. `seuclidean` (`V`), `mahalanobis` (`VI` or `V`) and a weighted `minkowski` (`w`) as a linear map of the features (x / √V, Lᵀx for VI = LLᵀ, w^(1/p) x) followed by euclidean or minkowski; without `V` / `VI` scikit-learn's brute search estimates them from each query batch, which raises. Other metrics and callable weights raise `NotImplementedError`. Sparse `_fit_X` stored as `SparseTensor`, which omle 0.5.0 cannot serialise (fixed in the next release) |
| `KNeighborsRegressor` | Regression | `KNN` | As the classifier; several targets give one output column each |
| `RadiusNeighborsClassifier` | Binary, Multiclass | `KNN` | `neighbor_mode=radius`; `outlier_label_` as the class index; without it a row with no neighbour is an error, as scikit-learn raises |
| `RadiusNeighborsRegressor` | Regression | `KNN` | `neighbor_mode=radius`; a row with no neighbour is NaN, as in scikit-learn |
| `NearestCentroid` | Binary, Multiclass | `Clustering` (prototype) + `Clustering` (Gaussian mixture) | `predict` is the nearest centroid (euclidean or manhattan) with uniform priors, else the discriminant's argmax; `predict_proba` (euclidean) is a softmax of −d² + 2 log prior in within-class standard deviations, a spherical mixture |
| `LinearRegression` | Regression | `Linear` | Several targets: one output column each (as every linear regressor) |
| `Ridge` | Regression | `Linear` | |
| `Lasso` | Regression | `Linear` | |
| `ElasticNet` | Regression | `Linear` | |
| `Lars` / `LassoLars` | Regression | `Linear` | |
| `BayesianRidge` | Regression | `Linear` | Exports posterior covariance (`weight_covariance`) and noise precision (`noise_precision`) |
| `ARDRegression` | Regression | `Linear` | Same Bayesian fields as `BayesianRidge` |
| `MultiTaskLasso` / `MultiTaskElasticNet` | Regression (multi-output) | `Linear` | 2-D `coef_` stored in sklearn's native `(n_targets, n_features)` layout |
| `HuberRegressor` / `TheilSenRegressor` | Regression | `Linear` | |
| `QuantileRegressor` | Regression | `Linear` | |
| `OrthogonalMatchingPursuit` | Regression | `Linear` | |
| `IsotonicRegression` | Regression | `NormContinuous` | Linear interpolation between `X_thresholds_` and `y_thresholds_`, increasing or decreasing. Outside the fitted range `out_of_bounds='clip'` clamps and `'nan'` gives missing; `'raise'` also gives missing, since a model cannot raise |
| `RidgeCV`, `LassoCV`, `ElasticNetCV`, `LarsCV`, `LassoLarsCV`, `LassoLarsIC`, `OrthogonalMatchingPursuitCV`, `MultiTaskLassoCV`, `MultiTaskElasticNetCV` | Regression | `Linear` | The fitted coefficients |
| `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor` | Regression | `Linear` | `EXP` post-transform for the log link (Tweedie: `link='log'`, or `'auto'` with `power > 0`) |
| `LinearDiscriminantAnalysis` | Binary, Multiclass | `Linear` | `decision_function` with `SIGMOID` / `SOFTMAX`; as a pipeline step, `transform` (`StandardScaler` centring + `TruncatedSVD` of `scalings_`) |
| `QuadraticDiscriminantAnalysis` | Binary, Multiclass | `Clustering` (Gaussian mixture) | The class priors as weights and each class's covariance `R diag(S) Rᵀ`: the mixture's posterior is `predict_proba` |
| `PLSRegression`, `PLSCanonical`, `CCA` | Regression | `StandardScaler` + `Linear` | `predict`: `(X − _x_mean) @ coef_ᵀ + intercept_` |
| `KernelRidge` | Regression | `SVM` (regression body); other kernels `Linear` + `Derive` + `Sum` | `K(X, X_fit_) @ dual_coef_`; kernels `linear`, `rbf`, `poly`, `sigmoid` as the SVM node's, and `laplacian`, `chi2`, `additive_chi2` (a term with x + y = 0 skipped, as scikit-learn) and `cosine` from per-feature differences (`Normalizer` + `Linear` for cosine); several targets one column each |
| `GaussianProcessRegressor` | Regression | `StandardScaler` + `SVM` + `Derive`; other kernels `Linear` + `Derive` + `Sum` | The predictive mean `K(x, X_train) @ alpha_`, de-normalised (`normalize_y`). Several targets one column each, each de-normalised by its own mean and std. The kernel: `RBF`, `Matern` (`nu` 0.5, 1.5, 2.5, inf), `RationalQuadratic`, `ExpSineSquared`, `DotProduct`, `ConstantKernel` and `WhiteKernel` (isotropic or not), combined by sums, products and powers. Derive cannot multiply two matrices, so a product of two kernel matrices is `exp(log k1 + log k2)` (a `WeightedSum` of their logs): a `DotProduct` (which can be negative) or white noise inside such a product, and a power of either, raise. That product's ~1e-15 relative error is amplified by an ill-conditioned fit's large `alpha_` (about 3e-7 at condition number 1e14). A single RBF is the SVM node's RBF kernel sum over inputs divided by the length scales; otherwise the squared distances to the training points are summed a feature at a time from exact differences, as scikit-learn's `cdist`, and the kernels' closed forms applied. Agrees to about 1e-8 for an ill-conditioned kernel matrix, whose large `alpha_` cancels; 1e-13 otherwise |
| `LabelPropagation`, `LabelSpreading` | Binary, Multiclass | `SVM` + `Derive`; `KNN` + `Derive` | `rbf` kernel: the kernel-weighted `label_distributions_`, normalised per row; `knn` kernel: the summed distributions of the `n_neighbors` nearest training points (their KNN mean, the same once normalised) |
| `GaussianProcessClassifier` | Binary, Multiclass | `StandardScaler` + `SVM` + `Linear` + `Derive` | The Laplace approximation as scikit-learn computes it: the latent mean `K* (y − π)` and variance `k(x, x) − ‖L⁻¹ W^½ K*‖²` over the kernel's terms (the kernels of `GaussianProcessRegressor`; `k(x, x)` grows with ‖x‖² for a `DotProduct` term), then its five-term `erf` approximation of the expected sigmoid; `predict` is the latent mean's sign. One-vs-rest (probabilities normalised, as scikit-learn) and one-vs-one (`predict` only, as scikit-learn) through the wrapper converters. Probabilities agree to about 1e-12 |
| `SGDRegressor` / `PassiveAggressiveRegressor` | Regression | `Linear` | `PassiveAggressive*` up to scikit-learn 1.9; 1.10 removed them |
| `LogisticRegression` / `LogisticRegressionCV` | Binary, Multiclass | `Linear` | Binary → SIGMOID post-transform; multiclass → SOFTMAX |
| `RidgeClassifier` / `RidgeClassifierCV` | Binary, Multiclass | `Linear` | No probabilities: `y_pred` and `decision_value` (`decision_function`, role `SCORE`), one column for two classes and one per class otherwise |
| `SGDClassifier` / `PassiveAggressiveClassifier` / `Perceptron` | Binary, Multiclass | `Linear` | `y_pred` and `decision_value` (`decision_function`, role `SCORE`), as for `RidgeClassifier`, except an `SGDClassifier` whose loss gives `predict_proba`: `y_pred` and `y_prob`, computed as scikit-learn does, with `post_transform` `MODIFIED_HUBER` for `modified_huber`, and for `log_loss` `SIGMOID` with two classes and `SIGMOID_NORMALIZED` (one-vs-rest, normalized) with more. `PassiveAggressive*` up to scikit-learn 1.9; 1.10 removed them |
| `KMeans` | Clustering | `Clustering` (prototype) | `cluster_centers_`; Euclidean distance |
| `MeanShift`, `AffinityPropagation` | Clustering | `Clustering` (prototype) | The nearest of `cluster_centers_` |
| `Birch` | Clustering | `Clustering` (prototype) + `Derive` | The nearest subcluster, mapped to its `subcluster_labels_` |
| `BisectingKMeans` | Clustering | `Clustering` (prototype) + `Derive` | Down the bisection tree, the nearer child at each split (the left on a tie), as `predict` walks it |
| `BayesianGaussianMixture` | Clustering | `Clustering` (Gaussian mixture) | Any `covariance_type` (diagonal and spherical as the covariances `precisions_cholesky_` implies, tied repeated per component); its per-component terms (digamma weights, degrees of freedom) folded into the mixture's weights |
| `MiniBatchKMeans` | Clustering | `Clustering` (prototype) | |
| `GaussianMixture` | Clustering | `Clustering` (gaussian_mixture) | `full`, `tied`, `diag`, `spherical`; `covariances` as the covariances, plus `precisions_cholesky_` for full and tied. `predict` and `predict_proba` (the Clustering scores output) match to float precision |
| `GaussianNB` | Binary, Multiclass | `NaiveBayes` (gaussian) | Stores `theta_` / `var_`; `var_` already includes the smoothing, so no `variance_epsilon` (setting it smoothed twice) |
| `MultinomialNB` | Binary, Multiclass | `NaiveBayes` (multinomial) | |
| `ComplementNB` | Binary, Multiclass | `NaiveBayes` (multinomial) | Same log-prob structure as MultinomialNB |
| `BernoulliNB` | Binary, Multiclass | `NaiveBayes` (bernoulli) | `binarize` threshold preserved |
| `CategoricalNB` | Binary, Multiclass | `NaiveBayes` (categorical) | Per-feature category arrays concatenated with offset/count index |
| `VotingClassifier` (`voting='soft'`) | Binary, Multiclass | child nodes + `SoftVote` | Each estimator exported as its own node; `SoftVote` averages `y_prob`; optional `weights` attr |
| `VotingClassifier` (`voting='hard'`) | Binary, Multiclass | child nodes + `MajorityVote` / `WeightedMajorityVote` | Hard majority vote on `y_pred` outputs |
| `VotingRegressor` | Regression | child nodes + `Average` / `WeightedAverage` | Averages `y_pred` outputs |
| `StackingClassifier` | Binary, Multiclass | child nodes + final estimator | Each member's `stack_method_` output, in order, as scikit-learn stacks them: `predict_proba` (the positive column only for a binary member), `decision_function` (a column per value, through a Pipeline member's own steps), or `predict` (the class index, which is what the members fitted on encoded labels predict); members set to `'drop'` skipped; `passthrough=True` appends the raw `X` after them |
| `StackingRegressor` | Regression | child nodes + final estimator | Each member's `predict`, then the raw `X` with `passthrough=True` |
| `BaggingClassifier` | Binary, Multiclass | child classifier nodes + `SoftVote` | Each estimator's `y_prob` averaged; optional `TakeSlots` per estimator when `max_features < 1.0` |
| `BaggingRegressor` | Regression | child regressor nodes + `Average` | Each estimator's `y_pred` averaged; optional `TakeSlots` per estimator when `max_features < 1.0` |
| `AdaBoostClassifier` | Binary, Multiclass | child classifier nodes + `SAMMEVote` / `WeightedMajorityVote` | When base estimators support `predict_proba`: `SAMMEVote` aggregates `y_pred` hard votes using the SAMME decision function (weighted sum + softmax) to match sklearn 1.6+ exactly; otherwise: `WeightedMajorityVote` on `y_pred`. `estimator_weights_` stored as `weights` attr; the class positions `[0 … K−1]` as `classes` (INT64 tensor) |
| `AdaBoostRegressor` | Regression | child regressor nodes + `WeightedMedian` | Each weak learner's `y_pred` aggregated via `WeightedMedian`; `estimator_weights_` stored as `weights` attr |
| `XGBClassifier` | Binary, Multiclass | `TreeEnsemble` | Delegates to the XGBoost converter; works anywhere a sklearn estimator can (Pipeline, Stacking, etc.); emits two `SourceFramework` entries (sklearn + xgboost) |
| `XGBRegressor` | Regression | `TreeEnsemble` | Same dispatch as `XGBClassifier` |
| `LGBMClassifier` | Binary, Multiclass | `TreeEnsemble` | Delegates to the LightGBM converter; works in any sklearn Pipeline or meta-estimator; emits two `SourceFramework` entries (sklearn + lightgbm) |
| `LGBMRegressor` | Regression | `TreeEnsemble` | Same dispatch as `LGBMClassifier` |
| `CatBoostClassifier` | Binary, Multiclass | `TreeEnsemble` | Delegates to the CatBoost converter; works in any sklearn Pipeline or meta-estimator; emits two `SourceFramework` entries (sklearn + catboost). Encode categorical columns in an earlier pipeline stage: models trained with `cat_features` raise `NotImplementedError` |
| `CatBoostRegressor` | Regression | `TreeEnsemble` | Same dispatch as `CatBoostClassifier` |
| `OneVsRestClassifier` | Binary, Multiclass | child binary nodes + `TakeSlots` + `SoftVote`; or `Concat` + `ArgMax` | Children without `predict_proba` (`LinearSVC`, `SVC` without Platt parameters): no probabilities, as in scikit-learn; `decision_value` is the children's decision values, one column each, and `y_pred` is the largest (the one child's label for two classes). Otherwise each binary child's single positive-class probability column is extracted via `TakeSlots`; `SoftVote` stacks the columns and normalises to sum-1 per row, so no `Concat` is needed. Multiclass probabilities are close but not bit-exact to sklearn due to L1 vs softmax normalisation differences |
| `MultiOutputClassifier` | Binary, Multiclass | child classifier nodes + `Concat` | One classifier node per output; `y_pred` outputs concatenated, each output's class index |
| `MultiOutputRegressor` | Regression | child regressor nodes + `Concat` | One regressor node per output; `y_pred` outputs concatenated |
| `ClassifierChain` | Binary, Multiclass | sequential child nodes + `Concat` | Each link receives `Concat(X, prior predictions)`, the predicted labels (not their class indices) as scikit-learn appends them; final outputs re-ordered to original column order. `chain_method='predict'` only: the probability and decision-function chains raise |
| `RegressorChain` | Regression | sequential child nodes + `Concat` | Same chaining pattern as `ClassifierChain` |
| (all anomaly detectors) | | | Three outputs: `anomaly_score` (`score_samples`, role `SCORE`), `decision_value` (`decision_function`, the score less `offset_`, role `TRANSFORMED_VALUE`) and `prediction` (`predict`: +1 inlier, −1 outlier, role `PREDICTION`), which `predict()` returns |
| `IsolationForest` | Anomaly detection | `AnomalyDetection` (IsolationForest) | Each `ExtraTreeRegressor` converted to a `Tree`; leaf values precomputed as `depth + c(n_samples)` so the runtime averages path lengths directly; `max_samples_` and `offset_` stored |
| `LocalOutlierFactor` (`novelty=True`) | Anomaly detection | `AnomalyDetection` (LocalOutlierFactor) | Training data stored as `reference_samples`; `n_neighbors`, the effective metric (euclidean, manhattan or minkowski with its `p`) and `offset_` stored; `seuclidean`, `mahalanobis` and a weighted minkowski as for KNN, the samples and the input mapped; chebyshev and cosine raise; requires `novelty=True` |
| `EllipticEnvelope` | Anomaly detection | `AnomalyDetection` (EllipticEnvelope) | `location_`, `covariance_`, `precision_`, and `offset_` stored |
| `OneClassSVM` | Anomaly detection | `AnomalyDetection` (OneClassSVM) | `support_vectors_`, `dual_coef_`, kernel and its `_gamma`/`degree`/`coef0` stored. No intercept is written: sklearn sets `offset_ = -intercept_`, so `score_samples` is the plain kernel sum and the intercept stays recoverable as `-offset`. `kernel='precomputed'` is rejected |
| `SGDOneClassSVM` | Anomaly detection | `AnomalyDetection` (LinearOneClassSVM) | `coef_` stored as the linear coefficients with `offset_` kept separately, matching sklearn's `score_samples(X) = X @ coef_` and `decision_function = score_samples - offset_` |
| `GridSearchCV`, `RandomizedSearchCV`, `HalvingGridSearchCV`, `HalvingRandomSearchCV` | as the best estimator | its nodes | `best_estimator_` (a Pipeline included); `refit=False` raises |
| `RANSACRegressor`, `SelfTrainingClassifier`, `FrozenEstimator` | as the inner estimator | its nodes | `estimator_` (`estimator`) |
| `RFE`, `RFECV` | as the inner estimator | `TakeSlots` + its nodes | `support_`, then `estimator_` |
| `TransformedTargetRegressor` | Regression | the regressor's nodes + `Derive` | Several targets inverted column by column. A `QuantileTransformer`: the normal CDF (`output_distribution='normal'`), then `NormContinuous` from `references_` to `quantiles_`, values within 1e-7 of 0 or 1 the end quantiles, as `_transform_col`. The inverse of `func` (`inverse_func` any numpy function `FunctionTransformer` maps, below, with its `inv_kw_args`) or of a `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler` or `RobustScaler`; one target |
| `FixedThresholdClassifier`, `TunedThresholdClassifierCV` | Binary | the estimator's nodes + `TakeSlots` + `Derive` | The positive class's probability against the threshold, `pos_label` respected; a threshold on `decision_function` raises |
| `CalibratedClassifierCV` | Binary, Multiclass | per fold: scores + calibrators; `Concat` + `ArgMax` | Each fold's sigmoid or isotonic calibration of `decision_function` (linear models, `LinearSVC`, `SVC`, and `GradientBoostingClassifier` / `HistGradientBoostingClassifier` as their raw scores: a regression `TreeEnsemble` per class, plus the init's centred link) or `predict_proba`, normalised as scikit-learn does, averaged over the folds. From scikit-learn 1.10 calibration reads `predict_proba` first (sigmoid its logits), as scikit-learn does. `method="temperature"` is refused |
| `OneVsOneClassifier` | Binary, Multiclass | pairwise nodes + `Derive` + `ArgMax` | Votes plus the transformed summed confidences, as `_ovr_decision_function`; no `y_prob` |
| `OutputCodeClassifier` | Binary, Multiclass | estimator scores + `Concat` + `Clustering` | The nearest code word of `code_book_` |
| `DummyClassifier` (`most_frequent`, `prior`, `constant`), `DummyRegressor` | as fitted | `TakeSlots` + `Derive` | Constants; the random strategies raise. Several outputs: `y_pred` one column per output (a classifier's class indices, as `MultiOutputClassifier`), and `y_prob` of each positive class when every output is binary |

## Input dtypes

`InputSpec.type.dtype` is the data the model takes: the training data's dtype, from the sample `X` (a runtime converts supplied data to it). Without `X`, a float input is declared at the estimator's own precision: `FLOAT32` for a bare XGBoost, CatBoost or scikit-learn tree estimator (DecisionTree, ExtraTree, RandomForest, ExtraTrees, GradientBoosting, IsolationForest, RandomTreesEmbedding), else `FLOAT64`. A feature has its input's type.

The precision the model computes in is the one scikit-learn used, step by step (format 0.6.2: each step's constants carry it; see [precision.md](precision.md)):

- With a sample `X`, the converter runs the fitted model on it and reads the dtype each step returns. A step scikit-learn computes in float32 (it keeps float32 data: the scalers, PCA, linear models, naive Bayes, MLP, KMeans, GaussianMixture) gets `FLOAT32` constants, rounded as scikit-learn rounds them; one it computes in float64 (liblinear, libsvm, HistGradientBoosting, integer or mixed float32/int64 data) gets `FLOAT64` ones, which widen float32 data. No `Cast` is written for either.
- scikit-learn's own trees cast X to float32 before comparing. Their thresholds are stored as `FLOAT32`, each rounded down, which makes the comparison exact, and a tree with `FLOAT32` thresholds rounds its inputs to float32 (omle.proto, `split_threshold`). The same holds for XGBoost and CatBoost, also behind preprocessing.
- Within float32 the order of operations still shows in the last bit: scikit-learn's float32 BLAS sums against the runtime's.

## Per-column inputs (DataFrame)

When `X` is a pandas DataFrame and the model has no preprocessing pipeline, `from_sklearn` generates **per-column `InputSpec`s** (one per DataFrame column) instead of a single `X` matrix spec. The estimator node receives one `NodeInput` per column so the runtime's `gather_slots` concatenates them automatically. Pipelines with preprocessing steps always fall back to a single `X` tensor input.

## Graph shape

Most operators — preprocessing, estimators, and meta-estimators like `StackingClassifier` — accept multiple inputs directly, so no intermediate `Concat` node is emitted. `StackingClassifier` base-estimator outputs feed straight into the final estimator, including the `passthrough=True` case where raw features are appended.

`XGBClassifier`, `LGBMClassifier` and `CatBoostClassifier` inside a `Pipeline` are handled transparently by delegation to the xgboost, lightgbm and catboost converters.

When a `ColumnTransformer` selects columns by string name (i.e. the pipeline was fitted on a pandas DataFrame), the converter emits `TakeSlots` with a `names` attribute (e.g. `names=["feat_a", "feat_b"]`) instead of integer `indices`. The runtime resolves names to indices at model load time using the model schema, so the graph stays self-describing while execution remains index-based. Integer-indexed `ColumnTransformer` groups emit `TakeSlots` with `indices` as before.

### Where each node came from

Every node a step converts to records the step in `Node.metadata` (format 0.7): `omle.source.framework` (`sklearn`, or `xgboost`, `lightgbm`, `catboost`, `category_encoders` for a step from that package, which is then also listed in `metadata.source_frameworks`), `omle.source.class` (the step's class by its public path, e.g. `sklearn.decomposition.PCA`; a search's best estimator, not the search), and `omle.source.step` (its path in the pipeline, as scikit-learn joins it: `preprocessor__num__imputer`; none for a lone estimator). A node the converter adds between steps, such as a precision `Cast`, has none. A step that is a transform but converts to `Linear` (`PCA`, `SparsePCA`, random features, the kernel steps of a Gaussian process) has `task_type = TRANSFORM`, so it is told from a linear model without its metadata.

### `SoftVote` column-stacking

When every input to `SoftVote` is an `(n, 1)` column tensor, the operator stacks
them column-wise into an `(n, k)` matrix instead of averaging. `OneVsRestClassifier`
relies on this: each binary child's positive-class column flows straight into
`SoftVote`, so no `Concat` node is emitted. `normalize_rows=true` then applies the
row-wise L1 normalization that matches sklearn's OVR `predict_proba`.

Binary OVR (a single child estimator) is the exception — the child already emits a
normalized `(n, 2)` distribution, so its `y_prob` is passed through whole and
`normalize_rows` is omitted.

## Output type annotations

Every node output — preprocessing, estimator, and aggregation nodes such as `MajorityVote`, `Average` and `WeightedMedian` — carries a `TensorType` with `dtype` and `shape`:

| Output | dtype | shape |
|---|---|---|
| Preprocessing (`StandardScaler`, `PCA`, `OHE`, …) | `FLOAT64` (`BOOL` for `MissingIndicator`) | `[-1, n_features_out]` |
| Estimator `y_pred` (classifier) | `INT64` | `[-1]` |
| Estimator `y_pred` (regressor) | `FLOAT64` | `[-1]` |
| Estimator `y_prob` | `FLOAT64` | `[-1, n_classes]` |
| Clustering `cluster_id` | `INT32` | `[-1]` |
| Anomaly `anomaly_score` | `FLOAT64` | `[-1]` |
| Anomaly `decision_value` | `FLOAT64` | `[-1]` |
| Classifier `decision_value` (no probabilities) | `FLOAT64` | `[-1]` for two classes, else `[-1, n_classes]` |
| Anomaly `prediction` | `INT64` | `[-1]` |
| Multi-target regressor `y_pred` | `FLOAT64` | `[-1, n_targets]` |
| Transformer-only model `transformed` | `FLOAT64` | `[-1, n_features_out]` |

These match the model-level `OutputSpec` types. The test suite verifies the contract across every supported estimator class, preprocessing pipeline, ensemble method and meta-estimator via the `_assert_std_io` helper.

## Preprocessing (inside `Pipeline` or `ColumnTransformer`)

| Class | OMLE Op | Notes |
|---|---|---|
| `StandardScaler` | `StandardScaler` | Stores `mean_`, `scale_` tensors |
| `MinMaxScaler` | `MinMaxScaler` | Stores `data_min_`, `data_max_` (= `data_range_`); `feature_range` as float attrs |
| `RobustScaler` | `RobustScaler` | Falls back to zero center / unit scale when `with_centering/scaling=False` |
| `MaxAbsScaler` | `MaxAbsScaler` | |
| `Normalizer` | `Normalizer` | `norm` (`l1`, `l2`, `max`); `zero_threshold` = 10·eps, below which scikit-learn leaves a row unchanged |
| `SimpleImputer` | (`Derive` →) `Imputer` (→ `TakeSlots`) (→ `MissingIndicator` + `Concat`) | An `Imputer` node, on raw input columns too (a step of the pipeline is a node; the inputs keep no missing policy): `statistics_` stored as `fill_tensor`. String columns (`most_frequent` or `constant`) get a STRING `fill_tensor` and a STRING output: a missing value, a null string at run time, takes its column's fill, and `""` is an ordinary value. scikit-learn's default `missing_values=np.nan` treats only NaN as missing and passes `None` through as a value, where OMLE has one null, so a `None` is imputed. Needs omle-runtime 0.6.0. A numeric `missing_values` other than NaN is read as missing by a `Derive` first (here, in `KNNImputer`, whose training rows have it replaced too, `MissingIndicator` and `IterativeImputer`); a string marker raises. A column with no value at fit time is dropped, as scikit-learn drops it, unless `keep_empty_features` or the constant strategy; `add_indicator=True` appends the fitted `indicator_`'s columns |
| `Binarizer` | `Binarizer` | `threshold` as `thresholds` of shape [1], one threshold for every column |
| `PCA` | `Linear` | `components_` as `(n_components, n_features)` coefficient tensor, divided by `sqrt(explained_variance_)` when `whiten=True`; intercept `= −mean_ @ components.T` |
| `OneHotEncoder` | `OneHotEncoder` + `Concat` | One node per feature column when `n_features > 1` |
| `OrdinalEncoder` | `OrdinalEncoder` + `Concat` | One node per feature column when `n_features > 1`; categories stored as tensor entries (string + INT64 offsets) |
| `ColumnTransformer` | `TakeSlots` + sub-transformer + `Concat` | Recurses into each named sub-transformer; `"drop"` groups skipped |
| `Pipeline` (as transformer) | chained sub-transformer nodes | Every step's `transform`, the last one's too (scikit-learn calls it there, not `predict`); used inside `ColumnTransformer` or `FeatureUnion`. A step with no transform converter raises |
| `KMeans`, `MiniBatchKMeans`, `BisectingKMeans`, `Birch` (as transformer) | `Linear` per feature + `Derive` + `Sum` | `transform`: the euclidean distance to each centre (Birch: subcluster centre), in a `FeatureUnion`, `ColumnTransformer` or Pipeline step. scikit-learn's `euclidean_distances` expands the square, so the two differ by rounding when a row is close to a centre |
| `FeatureUnion` | parallel sub-transformer nodes + `Concat` | Each branch transformer receives the same input; a branch with a `transformer_weights` entry is multiplied by it (a `Derive`); outputs concatenated |
| `FunctionTransformer` (passthrough) | — | Returns input unchanged when `func=None` |
| `FunctionTransformer` (numpy func) | `Derive` + optional `Concat` | See supported functions below |
| `LabelEncoder` | `LabelEncoder` | `classes_` stored as tensor entries (string labels + INT64 offsets) |
| `LabelBinarizer` | `LabelBinarizer` | `classes_` as string tensor; `neg_label`, `pos_label` as int attrs |
| `KBinsDiscretizer` | `Bucketizer` + `OneHotEncoder` + optional `Concat` + optional `DenseToSparse` | `ordinal`: `Bucketizer` per feature; `onehot-dense`: `Bucketizer` → `OneHotEncoder` per feature + `Concat`; `onehot`: same + `DenseToSparse` |
| `TargetEncoder` | `TargetEncoder` + optional `Concat` | sklearn ≥ 1.3; categories, encoded values, and default value as tensor refs; one node per feature column when `n_features > 1`. A multiclass target gives K columns per feature (`encoded_values` [C, K]); omle-runtime 0.5.4 and earlier, and omle.js before this release, only read one value per category |
| `PowerTransformer` | `PowerTransformer` | `method` (`box_cox`/`yeo_johnson`), `lambdas_` as tensor ref; when `standardize=True` also stores `mean_` and `scale_` from the inner scaler |
| `QuantileTransformer` | `QuantileTransformer` | `quantiles_` [Q, D] and `references_` [Q] as tensor refs; `output_distribution` as string attr |
| `SplineTransformer` | `SplineTransformer` | Full augmented knot vectors for all features stored as a [n_aug, n_features] tensor ref; `degree`, `include_bias`, `extrapolation`, `handle_missing` as attrs. Every extrapolation mode reproduces scikit-learn outside the fitted range. `extrapolation='linear'` with `degree <= 1` on more than one feature raises: scikit-learn extrapolates the second and later features inconsistently there |
| `PolynomialFeatures` | `PolynomialFeatures` | `min_degree`, `max_degree`, `interaction_only`, `include_bias` as attrs; `powers_` matrix stored as INT64 tensor ref for exact sklearn feature ordering |
| `MultiLabelBinarizer` | `MultiLabelBinarizer` | `classes_` as string tensor; input must be a collection-valued (label-set) column |
| `TruncatedSVD` | `TruncatedSVD` | `components_` [K, D] as tensor ref |
| `IncrementalPCA` | `Linear` | As `PCA` |
| `MiniBatchSparsePCA` | `Linear` | As `SparsePCA` |
| `GaussianRandomProjection`, `SparseRandomProjection` | `TruncatedSVD` | `components_` (dense) |
| `NeighborhoodComponentsAnalysis` | `TruncatedSVD` | `X @ components_ᵀ` (no centring) |
| `FeatureAgglomeration` | `TruncatedSVD` | The mean of each cluster's features (`pooling_func=np.mean` only) |
| `PLSSVD` (and the PLS models' `transform`) | `StandardScaler` + `TruncatedSVD` | `(X − _x_mean) / _x_std @ x_rotations_` (`x_weights_`) |
| `RBFSampler` | `Linear` + `Derive` | `cos(X @ random_weights_ + random_offset_) · √2/√n` |
| `SkewedChi2Sampler` | `Derive` + `Linear` + `Derive` | `cos(log(X + skewedness) @ W + offset) · √2/√n` |
| `AdditiveChi2Sampler` | `Derive` blocks + `Concat` | scikit-learn's dense transform, block by block |
| `Nystroem` | `SVM` (regression body) | `K(X, components_) @ normalization_ᵀ`; kernels `linear`, `rbf`, `poly`, `sigmoid` |
| `BernoulliRBM` | `Linear` + `Derive` | `expit(X @ components_ᵀ + intercept_hidden_)` |
| `RandomTreesEmbedding` | `Tree` per tree + `OneHotEncoder` | Each tree's leaf id, one-hot against the fitted encoder's categories |
| `PolynomialCountSketch` | `PolynomialFeatures` + `Linear` | The sketch scikit-learn takes by FFT is a fixed polynomial of degree `degree` in `[√γ x, √coef0]`: its coefficients on each monomial are summed at conversion (refused past 4 million feature tuples, `(n_features + 1)^degree`) |
| `DictionaryLearning`, `MiniBatchDictionaryLearning`, `SparseCoder` | `Linear` + `Derive` | `transform_algorithm='threshold'`: soft thresholding of `X @ dictionary.T` at `transform_alpha`, with `positive_code` and `split_sign`. The other algorithms (`omp`, the default, `lars`, `lasso_lars`, `lasso_cd`) choose each row's atoms with a solver and raise |
| `IterativeImputer` | `Imputer` + each step's estimator nodes + `Derive` + `Concat` | The initial `SimpleImputer`, then every fitted step of `imputation_sequence_` in order: its estimator (any that converts) predicts the feature from the current neighbour features, clipped to `min_value`/`max_value`, where the input is missing. Empty columns and `add_indicator` as scikit-learn. `sample_posterior=True` (random draws) raises. A numeric `missing_values` as for `SimpleImputer`. scikit-learn returns the initial imputation when every value of the batch is missing; the converted model imputes each row as it would in any other batch |
| `Isomap` | `KNN` + `WeightedSum` + `Derive` + `Min` + `KernelPCA` | The geodesic distance to each training point through the row's `n_neighbors` nearest (`min_i d(x, x_i) + dist_matrix_[i, :]`), then the fitted `KernelPCA`. Each neighbour is read from KNN means of the training points and `dist_matrix_`: the m-th neighbour is m times the mean of the m nearest less m − 1 times the mean of the m − 1 nearest. Metrics euclidean, manhattan, minkowski, chebyshev, and the scaled metrics of KNN. Radius neighbours (`n_neighbors=None`): every distance computed (as `RadiusNeighborsTransformer`), and for each training point i within the radius `d(x, x_i) + dist_matrix_[i, :]`, +inf otherwise, their minimum taken; n_train `Derive` nodes of n_train columns. A row with no training point in the radius comes out non-finite (scikit-learn raises). The model holds `dist_matrix_` (n_train²) |
| `LocallyLinearEmbedding` | `KNN` + `WeightedSum` + `Derive` + `Concat` | Any `method` (all transform alike): the barycenter weights of the row's neighbours (Cholesky of `C Cᵀ + reg · trace`, written out), applied to their `embedding_` rows |
| `KNeighborsTransformer` | `KNN` + `WeightedSum` + `Derive` + `Sum` | `kneighbors_graph`, dense: 1 (connectivity) or the distance to each of the nearest training rows, 0 elsewhere. Holds an n_train × n_train indicator table. `cosine` (here, in `RadiusNeighborsTransformer` and `Isomap`): rows and training rows normalised, neighbours by euclidean distance (the same order), the distance `(e² + 1 − ‖x̂‖²) / 2` clipped to [0, 2], as `cosine_distances`; an all-zero training row raises, and an all-zero query row ties with every training row. Training points fitted sparse (here, in `RadiusNeighborsTransformer` and `Isomap`) are stored dense, up to 10 million values; scikit-learn's brute search over them uses the expanded euclidean form, about 1e-8 from the exact distances |
| `RadiusNeighborsTransformer` | `Linear` per feature + `Derive` + `Sum`/`Max` | `radius_neighbors_graph`, dense: every distance computed, kept within `radius` |
| `FastICA` | `FastICA` | `components_` as tensor ref; when `whiten=True` also stores `mean_` and `whitening_` |
| `FactorAnalysis` | `FactorAnalysis` | `mean_`, `components_`, and `noise_variance_` as tensor refs |
| `KernelPCA` | `KernelPCA` | `X_fit_` as `fit_samples`; `eigenvectors_ / sqrt(eigenvalues_)` (zero for zero eigenvalues) as `dual_components`, shaped `(n_components, n_train)`; `gamma_`, `degree`, `coef0` as attrs; kernel centerer stats stored when present. Kernels: `linear`, `poly`, `rbf`, `sigmoid`, `cosine` and `precomputed` (the input is then the kernel rows against the training samples); a callable kernel does not convert |
| `SparsePCA` | `Linear` | scikit-learn's ridge-regression transform as the fixed linear map `(X − mean_) Cᵀ (C Cᵀ + ridge_alpha I)⁻¹` |
| `NMF` | `NMF` | `components_`; `l1_reg`, `l2_reg` from `alpha_W`, `l1_ratio` and n_features. The operator gives each row's exact non-negative least-squares code; scikit-learn stops at `tol`, measured over the whole batch, so it matches when run to convergence. Only the Frobenius loss converts (`beta_loss` KL or IS raises `NotImplementedError`) |
| `LatentDirichletAllocation` | `LatentDirichletAllocation` | `components_` as tensor ref; `doc_topic_prior_`, `topic_word_prior_`, `max_doc_update_iter` and `mean_change_tol` as attrs, and `digamma='scikit-learn'`, its own psi, so the transform matches to float precision. omle-runtime 0.5.4 runs sklearn's transform exactly; earlier runtimes approximated it |
| `MissingIndicator` | `MissingIndicator` | `features_mode` attr; `feature_indices` INT tensor ref when `features='missing-only'`; `error_on_new` bool attr |
| `KNNImputer` | `KNNImputer` (→ `TakeSlots`) (→ `MissingIndicator` + `Concat`) | `_fit_X` as `train_features`; `n_neighbors`, `weights`, `metric`, `keep_empty_features` (an empty column imputes 0, or is dropped without it), `add_indicator` as for `SimpleImputer`, and `distance_formula='expanded'`, scikit-learn's nan_euclidean formula. Neighbours are chosen per missing column among the rows that have it. With `weights='distance'` results agree to about 1e-9: scikit-learn's distances cancel, with rounding that depends on its BLAS, and its own output moves by about 6e-9 when the feature columns are merely reordered. Uniform weights are exact |

### `category_encoders` package

Nine transformers from the third-party
[category_encoders](https://contrib.scikit-learn.org/category_encoders/) package
convert inside a `Pipeline` or `ColumnTransformer`: `TargetEncoder`,
`MEstimateEncoder`, `WOEEncoder`, `JamesSteinEncoder`, `QuantileEncoder`,
`SummaryEncoder`, `CountEncoder`, `CatBoostEncoder` and `LeaveOneOutEncoder`. The
package is not a dependency — it is imported only when a model uses one.

See [category_encoders.md](category_encoders.md) for the lowering of each class,
the emitted node attributes, the sklearn `TargetEncoder` name collision, and what
is not supported.

### Supported numpy functions for `FunctionTransformer`

| `func` | `omle.functions` expression |
|---|---|
| `np.log`, `np.log2`, `np.log10`, `np.exp`, `np.expm1`, `np.sqrt` | `log`, `log2`, `log10`, `exp`, `expm1`, `sqrt` |
| `np.log1p` | `ln1p(x)` |
| `np.sin`, `np.cos`, `np.tan`, `np.arcsin`, `np.arccos`, `np.arctan`, `np.sinh`, `np.cosh`, `np.tanh` | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh` |
| `np.abs` / `np.absolute` / `np.fabs` | `abs(x)` |
| `np.negative`, `np.positive` | `neg(x)`, `x` |
| `np.floor`, `np.ceil`, `np.sign` | `floor`, `ceil`, `sign` |
| `np.rint`, `np.round` / `np.around` | `rint(x)` (half to even); with `kw_args={"decimals": d}` numpy's own steps, `rint(x · 10^d) / 10^d` |
| `np.trunc` / `np.fix` | `sign(x) · floor(abs(x))` |
| `np.square` | `x · x` |
| `np.cbrt` | `sign(x) · pow(abs(x), 1/3)` |
| `np.reciprocal` | `1 / x` |
| `np.exp2` | `pow(2, x)` |
| `np.clip` with scalar `kw_args` `a_min` / `a_max` (either may be `None`) | `clip(x, a_min, a_max)` |

Any other `kw_args` raise rather than be dropped.

Multi-feature transforms use `TakeSlots` per column → `Derive` → `Concat`.

Where numpy returns `-inf`, `inf` or `nan`, the functions return null (NaN) as the spec defines them: `log`, `log2` and `log10` of 0 or less, `sqrt` of a negative number, and `reciprocal` of 0.

## Feature selection (inside `Pipeline` or `ColumnTransformer`)

All sklearn feature selectors are converted to a single `TakeSlots` node (`omle.core`) using `get_support(indices=True)` to determine which feature columns to keep.

| Class | Notes |
|---|---|
| `SelectKBest` | Score function (e.g. `f_classif`, `chi2`) applied at fit time; top-k indices stored |
| `SelectPercentile` | Same as `SelectKBest`; percentile threshold applied at fit time |
| `SelectFdr` | False discovery rate selection; indices fixed after fit |
| `SelectFpr` | False positive rate selection |
| `SelectFwe` | Family-wise error rate selection |
| `GenericUnivariateSelect` | Any of its modes (`percentile`, `k_best`, `fpr`, `fdr`, `fwe`); indices fixed after fit |
| `VarianceThreshold` | Columns below the variance threshold are dropped |
| `SelectFromModel` | Uses a fitted estimator's `feature_importances_` or `coef_`; supports `prefit=True` |
| `RFE` | Recursive feature elimination; selected indices from `support_` |
| `RFECV` | RFE with cross-validation; selected indices from `support_` |
| `SequentialFeatureSelector` | Forward or backward stepwise selection |

## Text transformers (inside `Pipeline` or `ColumnTransformer`)

Each vectorizer lowers to the steps scikit-learn runs, in its order, and the converted model reproduces `transform` to float precision, Unicode text included (tested against scikit-learn with accented, CJK and combining-mark text).

| Class | Emitted node chain | Notes |
|---|---|---|
| `CountVectorizer` | `RegexTokenizer` → [`StopWordsRemover`] → [`NGram`] → `CountVectorizer` | the tokenizer's `lowercase` attribute is the vectorizer's (full Unicode, as `str.lower`); stop words from `get_stop_words()`, compared exactly; `NGram` when `ngram_range` is not `(1, 1)` |
| `TfidfTransformer` | [`Derive`] → [`TfIdfTransformer`] → [`Normalizer`] | `Derive` computes `1 + ln(tf)` when `sublinear_tf`; `TfIdfTransformer` when `use_idf`; `Normalizer` (`omle.feature`) for `norm='l1'`/`'l2'` |
| `TfidfVectorizer` | the `CountVectorizer` chain, then the `TfidfTransformer` chain | |
| `HashingVectorizer` | `RegexTokenizer` → [`StopWordsRemover`] → [`NGram`] → `HashingVectorizer` → [`Normalizer`] | `murmurhash3`, `seed=0`, `index_rule='abs_mod'`: scikit-learn's buckets; `alternate_sign`, `binary`; `norm` as a `Normalizer` |

### Text node attributes

| Node | Key attributes |
|---|---|
| `RegexTokenizer` | `pattern`: the `token_pattern`, with `(?u)` added when absent (a Python pattern is Unicode by default); `gaps=false`; `lowercase` |
| `StopWordsRemover` | `stop_words`: STRING tensor of the sorted stop words; `case_sensitive=true` |
| `NGram` | `n_min`, `n_max` |
| `CountVectorizer` | `vocabulary`: STRING tensor ordered by vocabulary index; `binary`; `output_dtype=FLOAT64` |
| `TfIdfTransformer` | `idf`: float64 tensor of per-term IDF weights |
| `HashingVectorizer` | `num_features`, `binary`, `alternate_sign`, `hash_function='murmurhash3'`, `seed=0`, `index_rule='abs_mod'`, `output_dtype=FLOAT64` |

The runtime matches `(?u)` word-run patterns, `\w+`-style with an optional `\b` on each side (the default `(?u)\b\w\w+\b` among them), with Python's Unicode word characters. Any other pattern runs with ASCII character classes, and the converter warns when it uses `\w`, `\b`, `\d` or `\s`: tokens of non-ASCII text can then differ. Lowercasing is full Unicode, final sigma included (Σ at the end of a word becomes ς, as in Python).

Refused with `NotImplementedError`, because no OMLE operator computes them: `analyzer='char'`/`'char_wb'` or a callable analyzer, a custom `preprocessor` or `tokenizer`, `strip_accents`, a `token_pattern` with a capturing group, and `input='file'`/`'filename'`.

## A transformer alone

`from_sklearn` also takes a fitted transformer, or a `Pipeline` that ends in one: the model's one output, `transformed`, is its `transform`, a sparse result (a one-hot) densified.

## Not supported

These raise `NotImplementedError` (or `ValueError` where the input itself is the problem) rather than convert to something that predicts differently.

| Class / feature | Reason |
|---|---|
| `DBSCAN`, `OPTICS`, `HDBSCAN`, `AgglomerativeClustering`, `SpectralClustering`, `SpectralBiclustering`, `SpectralCoclustering` | No prediction for new data |
| `TSNE`, `MDS`, `ClassicalMDS`, `SpectralEmbedding` | No transform for new data |
| `EmpiricalCovariance`, `LedoitWolf`, `OAS`, `ShrunkCovariance`, `MinCovDet`, `GraphicalLasso`, `GraphicalLassoCV`, `KernelDensity`, `NearestNeighbors` | No `predict` or `transform`: what they compute for new data (`mahalanobis`, `score_samples`, `kneighbors`) is not a prediction. `EllipticEnvelope`, the outlier detector built on `MinCovDet`, converts |
| `DictVectorizer`, `FeatureHasher`, `PatchExtractor`, `KernelCenterer` | Their input is not a feature table (dicts, strings, images, a kernel matrix) |
| `LocalOutlierFactor` with `novelty=False` | Transductive: fit with `novelty=True` |
| `DictionaryLearning`, `MiniBatchDictionaryLearning`, `SparseCoder` with `transform_algorithm` other than `threshold` | `omp`, `lars`, `lasso_lars` and `lasso_cd` pick each row's atoms with an iterative solver |
| Gaussian processes with `Matern` of another `nu`, a product or power of kernels | `Matern` needs a Bessel function for other `nu`; the others have no form the converter builds |
| `IterativeImputer(sample_posterior=True)` | Random draws |
| `MiniBatchNMF` | Its transform stops after a fixed number of multiplicative updates; the NMF operator solves exactly, and the two differ by more than the verification tolerance. Use `NMF` |
| KNN with `haversine`, `precomputed` or a callable metric, `seuclidean` / `mahalanobis` without `V` / `VI`, or callable `weights` | The runtimes compute euclidean, manhattan, minkowski, chebyshev and cosine, and the converter maps the scaled metrics onto them |
| A feature selector that selects no feature | Nothing to convert (`ValueError`) |
| `DummyClassifier` with a random strategy | |
| `FunctionTransformer` with a non-numpy `func` | Only the numpy functions listed above are mapped |
