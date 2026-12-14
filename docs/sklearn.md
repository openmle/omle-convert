# sklearn — Full Support Reference

## Supported estimators

| Class | Task | OMLE Op | Notes |
|---|---|---|---|
| `DecisionTreeClassifier` | Binary, Multiclass | `Tree` | Single tree; multiclass emits one tree per class |
| `DecisionTreeRegressor` | Regression | `Tree` | Single tree |
| `RandomForestClassifier` | Binary, Multiclass | `TreeEnsemble` | One tree per estimator; multiclass expands to n_classes sub-trees |
| `RandomForestRegressor` | Regression | `TreeEnsemble` | |
| `ExtraTreesClassifier` | Binary, Multiclass | `TreeEnsemble` | Same expansion as RandomForest |
| `ExtraTreesRegressor` | Regression | `TreeEnsemble` | |
| `GradientBoostingClassifier` | Binary, Multiclass | `TreeEnsemble` | Leaf values scaled by `learning_rate`; base score inferred from init; multiclass per-class base scores embedded as single-leaf bias trees |
| `GradientBoostingRegressor` | Regression | `TreeEnsemble` | |
| `HistGradientBoostingClassifier` | Binary, Multiclass | `TreeEnsemble` | Uses `_predictors` / `_baseline_prediction` internals; multiclass per-class baselines embedded as single-leaf bias trees |
| `HistGradientBoostingRegressor` | Regression | `TreeEnsemble` | |
| `SVC` | Binary, Multiclass | `SVM` (KernelSVM) | Always OVO for multiclass; sparse support vectors supported; `probability=True` stores Platt scaling params (`probA_`/`probB_`) in `KernelSVM.prob_a`/`prob_b`; binary Platt probability matches sklearn within ~0.003 (libsvm iterative algorithm); multiclass OVO Platt combination not yet implemented |
| `SVR` | Regression | `SVM` (KernelSVM) | |
| `NuSVC` | Binary, Multiclass | `SVM` (KernelSVM) | `probability=True` stores Platt scaling params; binary Platt implemented |
| `NuSVR` | Regression | `SVM` (KernelSVM) | |
| `LinearSVC` | Binary, Multiclass | `SVM` (LinearSVM) | |
| `LinearSVR` | Regression | `SVM` (LinearSVM) | |
| `MLPClassifier` | Binary, Multiclass | `NeuralNetwork` | Each layer → `DenseLayer`; weights transposed to `[out, in]`; activation inferred per layer; `y_pred`=class label, `y_prob`=full probability matrix |
| `MLPRegressor` | Regression | `NeuralNetwork` | Weights transposed to `[out, in]` |
| `KNeighborsClassifier` | Binary, Multiclass | `KNN` | `neighbor_mode=k_neighbors`; sparse `_fit_X` stored as `SparseTensor` when scipy available |
| `KNeighborsRegressor` | Regression | `KNN` | `neighbor_mode=k_neighbors` |
| `RadiusNeighborsClassifier` | Binary, Multiclass | `KNN` | `neighbor_mode=radius`; `outlier_label` stored as tensor ref when set |
| `RadiusNeighborsRegressor` | Regression | `KNN` | `neighbor_mode=radius` |
| `LinearRegression` | Regression | `Linear` | |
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
| `SGDRegressor` / `PassiveAggressiveRegressor` | Regression | `Linear` | |
| `LogisticRegression` / `LogisticRegressionCV` | Binary, Multiclass | `Linear` | Binary → SIGMOID post-transform; multiclass → SOFTMAX |
| `RidgeClassifier` / `RidgeClassifierCV` | Binary, Multiclass | `Linear` | |
| `SGDClassifier` / `PassiveAggressiveClassifier` / `Perceptron` | Binary, Multiclass | `Linear` | |
| `KMeans` | Clustering | `Clustering` (prototype) | `cluster_centers_`; Euclidean distance |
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
| `StackingClassifier` | Binary, Multiclass | child nodes + `Concat` + final estimator | Base `y_prob` tensors (or `y_pred` for `predict` method) concatenated; `passthrough=True` prepends raw `X` |
| `StackingRegressor` | Regression | child nodes + `Concat` + final estimator | Base `y_pred` scalars concatenated into meta-feature matrix |
| `BaggingClassifier` | Binary, Multiclass | child classifier nodes + `SoftVote` | Each estimator's `y_prob` averaged; optional `TakeSlots` per estimator when `max_features < 1.0` |
| `BaggingRegressor` | Regression | child regressor nodes + `Average` | Each estimator's `y_pred` averaged; optional `TakeSlots` per estimator when `max_features < 1.0` |
| `AdaBoostClassifier` | Binary, Multiclass | child classifier nodes + `SAMMEVote` / `WeightedMajorityVote` | When base estimators support `predict_proba`: `SAMMEVote` aggregates `y_pred` hard votes using the SAMME decision function (weighted sum + softmax) to match sklearn 1.6+ exactly; otherwise: `WeightedMajorityVote` on `y_pred`. `estimator_weights_` stored as `weights` attr; `n_classes` stored as int attr |
| `AdaBoostRegressor` | Regression | child regressor nodes + `WeightedMedian` | Each weak learner's `y_pred` aggregated via `WeightedMedian`; `estimator_weights_` stored as `weights` attr |
| `XGBClassifier` | Binary, Multiclass | `TreeEnsemble` | Delegates to the XGBoost converter; works anywhere a sklearn estimator can (Pipeline, Stacking, etc.); emits two `SourceFramework` entries (sklearn + xgboost) |
| `XGBRegressor` | Regression | `TreeEnsemble` | Same dispatch as `XGBClassifier` |
| `LGBMClassifier` | Binary, Multiclass | `TreeEnsemble` | Delegates to the LightGBM converter; works in any sklearn Pipeline or meta-estimator; emits two `SourceFramework` entries (sklearn + lightgbm) |
| `LGBMRegressor` | Regression | `TreeEnsemble` | Same dispatch as `LGBMClassifier` |
| `CatBoostClassifier` | Binary, Multiclass | `TreeEnsemble` | Delegates to the CatBoost converter; works in any sklearn Pipeline or meta-estimator; emits two `SourceFramework` entries (sklearn + catboost). Encode categorical columns in an earlier pipeline stage: models trained with `cat_features` raise `NotImplementedError` |
| `CatBoostRegressor` | Regression | `TreeEnsemble` | Same dispatch as `CatBoostClassifier` |
| `OneVsRestClassifier` | Binary, Multiclass | child binary nodes + `TakeSlots` + `SoftVote` | Each binary child's single positive-class probability column is extracted via `TakeSlots`; `SoftVote` stacks the columns and normalises to sum-1 per row, so no `Concat` is needed. Multiclass probabilities are close but not bit-exact to sklearn due to L1 vs softmax normalisation differences |
| `MultiOutputClassifier` | Binary, Multiclass | child classifier nodes + `Concat` | One classifier node per output; `y_pred` outputs concatenated |
| `MultiOutputRegressor` | Regression | child regressor nodes + `Concat` | One regressor node per output; `y_pred` outputs concatenated |
| `ClassifierChain` | Binary, Multiclass | sequential child nodes + `Concat` | Each link receives `Concat(X, prior y_pred)`; final outputs re-ordered to original column order |
| `RegressorChain` | Regression | sequential child nodes + `Concat` | Same chaining pattern as `ClassifierChain` |
| `IsolationForest` | Anomaly detection | `AnomalyDetection` (IsolationForest) | Each `ExtraTreeRegressor` converted to a `Tree`; leaf values precomputed as `depth + c(n_samples)` so the runtime averages path lengths directly; `max_samples_` and `offset_` stored |
| `LocalOutlierFactor` (`novelty=True`) | Anomaly detection | `AnomalyDetection` (LocalOutlierFactor) | Training data stored as `reference_samples`; `n_neighbors`, `metric`, `metric_params`, and `offset_` stored; requires `novelty=True` |
| `EllipticEnvelope` | Anomaly detection | `AnomalyDetection` (EllipticEnvelope) | `location_`, `covariance_`, `precision_`, and `offset_` stored |
| `OneClassSVM` | Anomaly detection | `AnomalyDetection` (OneClassSVM) | `support_vectors_`, `dual_coef_`, kernel and its `_gamma`/`degree`/`coef0` stored. No intercept is written: sklearn sets `offset_ = -intercept_`, so `score_samples` is the plain kernel sum and the intercept stays recoverable as `-offset`. `kernel='precomputed'` is rejected |
| `SGDOneClassSVM` | Anomaly detection | `AnomalyDetection` (LinearOneClassSVM) | `coef_` stored as the linear coefficients with `offset_` kept separately, matching sklearn's `score_samples(X) = X @ coef_` and `decision_function = score_samples - offset_` |

## Feature dtypes

`Feature.type.dtype` is set based on the estimator's internal precision:

| Estimator category | `Feature.type.dtype` |
|---|---|
| `XGBClassifier` / `XGBRegressor` | `FLOAT32` (XGBoost converts all inputs to float32 internally) |
| All other sklearn estimators (trees, forests, GB, HGB, linear, SVM, MLP, KNN, NB, clustering) | `FLOAT64` (sklearn stores thresholds and leaf values as float64) |

`InputSpec.type.dtype` is the precision the converted model computes in (a
runtime converts supplied data to it), so it follows the same rule rather than
the dtype of `X`: `FLOAT64`, except a bare XGBoost or CatBoost estimator, which
is `FLOAT32`. Behind preprocessing it is `FLOAT64`; a booster there still
compares in float32 because its thresholds are stored as float32. scikit-learn's
own trees (DecisionTree, RandomForest, ExtraTrees, GradientBoosting,
IsolationForest) cast X to float32 before comparing, so their thresholds are
stored as float32 too, each rounded down, which makes the comparison exact.

## Per-column inputs (DataFrame)

When `X` is a pandas DataFrame and the model has no preprocessing pipeline, `from_sklearn` generates **per-column `InputSpec`s** (one per DataFrame column) instead of a single `X` matrix spec. The estimator node receives one `NodeInput` per column so the runtime's `gather_slots` concatenates them automatically. Pipelines with preprocessing steps always fall back to a single `X` tensor input.

## Graph shape

Most operators — preprocessing, estimators, and meta-estimators like `StackingClassifier` — accept multiple inputs directly, so no intermediate `Concat` node is emitted. `StackingClassifier` base-estimator outputs feed straight into the final estimator, including the `passthrough=True` case where raw features are appended.

`XGBClassifier`, `LGBMClassifier` and `CatBoostClassifier` inside a `Pipeline` are handled transparently by delegation to the xgboost, lightgbm and catboost converters.

When a `ColumnTransformer` selects columns by string name (i.e. the pipeline was fitted on a pandas DataFrame), the converter emits `TakeSlots` with a `names` attribute (e.g. `names=["feat_a", "feat_b"]`) instead of integer `indices`. The runtime resolves names to indices at model load time using the model schema, so the graph stays self-describing while execution remains index-based. Integer-indexed `ColumnTransformer` groups emit `TakeSlots` with `indices` as before.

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

These match the model-level `OutputSpec` types. The test suite verifies the contract across every supported estimator class, preprocessing pipeline, ensemble method and meta-estimator via the `_assert_std_io` helper.

## Preprocessing (inside `Pipeline` or `ColumnTransformer`)

| Class | OMLE Op | Notes |
|---|---|---|
| `StandardScaler` | `StandardScaler` | Stores `mean_`, `scale_` tensors |
| `MinMaxScaler` | `MinMaxScaler` | Stores `data_min_`, `data_max_` (= `data_range_`); `feature_range` as float attrs |
| `RobustScaler` | `RobustScaler` | Falls back to zero center / unit scale when `with_centering/scaling=False` |
| `MaxAbsScaler` | `MaxAbsScaler` | |
| `Normalizer` | `Normalizer` | `norm` (`l1`, `l2`, `max`); `zero_threshold` = 10·eps, below which scikit-learn leaves a row unchanged |
| `SimpleImputer` | `Imputer` (→ `TakeSlots`) (→ `MissingIndicator` + `Concat`) | `statistics_` stored as `fill_tensor`. A column with no value at fit time is dropped, as scikit-learn drops it, unless `keep_empty_features` or the constant strategy; `add_indicator=True` appends the fitted `indicator_`'s columns |
| `Binarizer` | `Binarizer` | `threshold` stored as float attr |
| `PCA` | `Linear` | `components_` as `(n_components, n_features)` coefficient tensor, divided by `sqrt(explained_variance_)` when `whiten=True`; intercept `= −mean_ @ components.T` |
| `OneHotEncoder` | `OneHotEncoder` + `Concat` | One node per feature column when `n_features > 1` |
| `OrdinalEncoder` | `OrdinalEncoder` + `Concat` | One node per feature column when `n_features > 1`; categories stored as tensor entries (string + INT64 offsets) |
| `ColumnTransformer` | `TakeSlots` + sub-transformer + `Concat` | Recurses into each named sub-transformer; `"drop"` groups skipped |
| `Pipeline` (as transformer) | chained sub-transformer nodes | All steps converted as transformers; used inside `ColumnTransformer` or `FeatureUnion` |
| `FeatureUnion` | parallel sub-transformer nodes + `Concat` | Each branch transformer receives the same input; outputs concatenated; `transformer_weights` not applied |
| `FunctionTransformer` (passthrough) | — | Returns input unchanged when `func=None` |
| `FunctionTransformer` (numpy func) | `Derive` + optional `Concat` | See supported functions below |
| `LabelEncoder` | `LabelEncoder` | `classes_` stored as tensor entries (string labels + INT64 offsets) |
| `LabelBinarizer` | `LabelBinarizer` | `classes_` as string tensor; `neg_label`, `pos_label` as int attrs |
| `KBinsDiscretizer` | `Bucketizer` + `OneHotEncoder` + optional `Concat` + optional `DenseToSparse` | `ordinal`: `Bucketizer` per feature; `onehot-dense`: `Bucketizer` → `OneHotEncoder` per feature + `Concat`; `onehot`: same + `DenseToSparse` |
| `TargetEncoder` | `TargetEncoder` + optional `Concat` | sklearn ≥ 1.3; categories, encoded values, and default value as tensor refs; one node per feature column when `n_features > 1` |
| `PowerTransformer` | `PowerTransformer` | `method` (`box_cox`/`yeo_johnson`), `lambdas_` as tensor ref; when `standardize=True` also stores `mean_` and `scale_` from the inner scaler |
| `QuantileTransformer` | `QuantileTransformer` | `quantiles_` [Q, D] and `references_` [Q] as tensor refs; `output_distribution` as string attr |
| `SplineTransformer` | `SplineTransformer` | Full augmented knot vectors for all features stored as a [n_aug, n_features] tensor ref; `degree`, `include_bias`, `extrapolation` as attrs |
| `PolynomialFeatures` | `PolynomialFeatures` | `min_degree`, `max_degree`, `interaction_only`, `include_bias` as attrs; `powers_` matrix stored as INT64 tensor ref for exact sklearn feature ordering |
| `MultiLabelBinarizer` | `MultiLabelBinarizer` | `classes_` as string tensor; input must be a collection-valued (label-set) column |
| `TruncatedSVD` | `TruncatedSVD` | `components_` [K, D] as tensor ref |
| `FastICA` | `FastICA` | `components_` as tensor ref; when `whiten=True` also stores `mean_` and `whitening_` |
| `FactorAnalysis` | `FactorAnalysis` | `mean_`, `components_`, and `noise_variance_` as tensor refs |
| `KernelPCA` | `KernelPCA` | `X_fit_` as `fit_samples`; `eigenvectors_ / sqrt(eigenvalues_)` (zero for zero eigenvalues) as `dual_components`, shaped `(n_components, n_train)`; `gamma_`, `degree`, `coef0` as attrs; kernel centerer stats stored when present. Kernels: `linear`, `poly`, `rbf`, `sigmoid`, `cosine` and `precomputed` (the input is then the kernel rows against the training samples); a callable kernel does not convert |
| `SparsePCA` | `Linear` | scikit-learn's ridge-regression transform as the fixed linear map `(X − mean_) Cᵀ (C Cᵀ + ridge_alpha I)⁻¹` |
| `NMF` / `MiniBatchNMF` | `NMF` | `components_`; `l1_reg`, `l2_reg` from `alpha_W`, `l1_ratio` and n_features. The operator gives each row's exact non-negative least-squares code; scikit-learn stops at `tol`, measured over the whole batch, so it matches when run to convergence. Only the Frobenius loss converts (`beta_loss` KL or IS raises `NotImplementedError`) |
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
| `np.log` | `log(x)` |
| `np.log1p` | `ln1p(x)` |
| `np.log2` | `log2(x)` |
| `np.log10` | `log10(x)` |
| `np.exp` | `exp(x)` |
| `np.sqrt` | `sqrt(x)` |
| `np.abs` / `np.absolute` | `abs(x)` |
| `np.negative` | `neg(x)` |
| `np.floor` | `floor(x)` |
| `np.ceil` | `ceil(x)` |
| `np.sign` | `sign(x)` |
| `np.square` | `pow(x, 2)` |
| `np.cbrt` | `pow(x, 1/3)` |

Multi-feature transforms use `TakeSlots` per column → `Derive` → `Concat`.

Where numpy returns `-inf` or `nan`, the functions return null (NaN) as the spec defines them: `log`, `log2` and `log10` of 0 or less, and `sqrt` of a negative number.

## Feature selection (inside `Pipeline` or `ColumnTransformer`)

All sklearn feature selectors are converted to a single `TakeSlots` node (`omle.core`) using `get_support(indices=True)` to determine which feature columns to keep.

| Class | Notes |
|---|---|
| `SelectKBest` | Score function (e.g. `f_classif`, `chi2`) applied at fit time; top-k indices stored |
| `SelectPercentile` | Same as `SelectKBest`; percentile threshold applied at fit time |
| `SelectFdr` | False discovery rate selection; indices fixed after fit |
| `SelectFpr` | False positive rate selection |
| `SelectFwe` | Family-wise error rate selection |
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

The runtime matches `(?u)` word-run patterns, `\w+`-style with an optional `\b` on each side (the default `(?u)\b\w\w+\b` among them), with Python's Unicode word characters. Any other pattern runs with ASCII character classes, and the converter warns when it uses `\w`, `\b`, `\d` or `\s`: tokens of non-ASCII text can then differ. Final-sigma lowercasing (Σ at the end of a word becomes ς in Python) is not reproduced.

Refused with `NotImplementedError`, because no OMLE operator computes them: `analyzer='char'`/`'char_wb'` or a callable analyzer, a custom `preprocessor` or `tokenizer`, `strip_accents`, a `token_pattern` with a capturing group, and `input='file'`/`'filename'`.

## Not supported

### Hard unsupported — raise `NotImplementedError`

| Class / feature | Reason |
|---|---|
| `DBSCAN`, `AgglomerativeClustering`, `SpectralClustering`, other density/hierarchical clustering | No fixed cluster centers; cannot be represented as a `Clustering` prototype node |
| `OneVsOneClassifier`, `OutputCodeClassifier` | Require indexed pairwise voting operations not available in the current op set |
| `ColumnTransformer` with string column names | Column selection uses integer indices; pass `feature_names` to `from_sklearn` to work around |
| `FunctionTransformer` with non-numpy `func` | Only the numpy functions listed above are mapped; arbitrary callables cannot be serialised |

### Silent fallbacks / partial support

| Class / feature | Behaviour |
|---|---|
| `KNeighborsClassifier` / `KNeighborsRegressor` with unsupported distance metric | Falls back to `euclidean` silently |
| `KNeighborsClassifier` / `KNeighborsRegressor` with callable `weights` | Falls back to `'uniform'` silently |
| `GradientBoostingClassifier` / `GradientBoostingRegressor` with custom `init_` estimator | `base_score` extraction may fail for estimators other than `DummyClassifier` / `DummyRegressor` |
| `FeatureUnion` with `transformer_weights` | Weights are ignored; all branches are concatenated unweighted |
| `VotingClassifier` with dropped estimators | Dropped estimator weights are not renormalized |

### Estimators with no converter

| Category | Classes |
|---|---|
| Gaussian processes | `GaussianProcessClassifier`, `GaussianProcessRegressor` |
| Discriminant analysis | `LinearDiscriminantAnalysis`, `QuadraticDiscriminantAnalysis` |
| Calibration | `CalibratedClassifierCV` |
| Semi-supervised | `LabelPropagation`, `LabelSpreading` |
| Neighbors | `NearestCentroid` |

### Preprocessing transformers with no converter

| Category | Classes |
|---|---|
| Imputation | `IterativeImputer` |
