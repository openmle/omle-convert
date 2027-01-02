"""Converter: scikit-learn → OMLE.

Supports:
  - DecisionTree{Classifier,Regressor}
  - {RandomForest,ExtraTrees}{Classifier,Regressor}
  - GradientBoosting{Classifier,Regressor}
  - HistGradientBoosting{Classifier,Regressor}
  - SVC, SVR, NuSVC, NuSVR  (kernel SVM)
  - LinearSVC, LinearSVR    (linear SVM)
  - MLPClassifier, MLPRegressor
  - KNeighborsClassifier, KNeighborsRegressor
  - LinearRegression, Ridge, Lasso, ElasticNet, Lars, LassoLars,
    BayesianRidge, HuberRegressor, TheilSenRegressor,
    SGDRegressor, PassiveAggressiveRegressor
  - LogisticRegression, LogisticRegressionCV,
    RidgeClassifier, RidgeClassifierCV,
    SGDClassifier, PassiveAggressiveClassifier, Perceptron
  - KMeans, MiniBatchKMeans, GaussianMixture
  - GaussianNB, MultinomialNB, BernoulliNB, CategoricalNB, ComplementNB
  - VotingClassifier, VotingRegressor
  - StackingClassifier, StackingRegressor
  - OneVsRestClassifier
  - MultiOutputClassifier, MultiOutputRegressor
  - ClassifierChain, RegressorChain
  - Pipeline with preprocessing steps:
      StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler,
      Normalizer, SimpleImputer, Binarizer, PCA,
      OneHotEncoder, OrdinalEncoder, ColumnTransformer,
      FunctionTransformer (passthrough), FeatureUnion,
      nested Pipeline

Submodules
----------
_builder      : Builder — accumulates nodes/constants/imports
_trees        : parse_dt_tree, parse_histgb_nodes — low-level tree parsing
_estimators   : convert_estimator_to_node — tree ensemble model converters
_transformers : convert_transformer — preprocessing node converters

Usage::

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from omle_convert.sklearn import from_sklearn
    import omle

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(n_estimators=50)),
    ]).fit(X_train, y_train)

    model = from_sklearn(pipe)
    omle.save(model, "model.omle")
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

import omle

from .._common import (
    TaskType,
    _df_uniform_dtype,
    _is_str_dtype,
    attach_schema,
    declare_source_frameworks,
    framework_versions,
    label_predictions,
    make_auxiliary_data,
    make_function_imports,
    make_input_spec,
    make_input_specs,
    make_metadata,
    make_model_schema,
    make_output_specs,
    name_outputs_after_target,
    numpy_input_dtype,
    propagate_field_names,
    read_columns_by_field,
    str_or_null,
)
from ._builder import Builder, step_paths
from ._decomposition import operator_references
from ._estimators import (
    _ANOMALY_DETECTION_CLASSES,
    _CLUSTERING_CLASSES,
    _LINEAR_ESTIMATOR_CLASSES,
    _MULTICLASS_CLASSES,
    _MULTIOUTPUT_CLASSES,
    _NAIVE_BAYES_CLASSES,
    _SKLEARN_FLOAT32_CLASSES,
    _STACKING_CLASSES,
    _VOTING_CLASSES,
    convert_estimator_to_node,
)
from ._transformers import _placeholder_names, convert_transformer
from ._xgboost_lgbm import _CB_CLASSES, _LGB_CLASSES, _XGB_CLASSES

# ── Public API ────────────────────────────────────────────────────────────────

def from_sklearn(
    model,
    *,
    X=None,
    feature_names: Optional[list[str]] = None,
    target_name: str = "y",
    threshold_output: Optional[str] = None,
    class_labels: Optional[list] = None,
    model_name: str = "",
    model_version: str = "",
    copyright: str = "",
    n_verify: Union[int, float] = 10,
    n_warmup: Union[int, float] = 10,
    n_warmup_repeat: int = 3,
    n_sample: int = 3,
    verify_atol: float = 1e-4,
    verify_rtol: float = 1e-4,
    random_state: Optional[int] = None,
) -> omle.OMLEModel:
    """Convert a scikit-learn model or Pipeline to an OMLEModel.

    Parameters
    ----------
    model:
        A fitted scikit-learn estimator or ``Pipeline``.  Supported estimators:
        ``DecisionTree{Classifier,Regressor}``,
        ``{RandomForest,ExtraTrees}{Classifier,Regressor}``,
        ``GradientBoosting{Classifier,Regressor}``,
        ``HistGradientBoosting{Classifier,Regressor}``.

        Supported preprocessing steps inside a ``Pipeline`` or
        ``ColumnTransformer``:
        ``StandardScaler``, ``MinMaxScaler``, ``RobustScaler``, ``MaxAbsScaler``,
        ``Normalizer``, ``SimpleImputer``, ``Binarizer``,
        ``OneHotEncoder``, ``OrdinalEncoder``, ``PCA``, ``ColumnTransformer``,
        ``FunctionTransformer`` (passthrough only).
    X:
        Optional data (numpy array or DataFrame) used for schema inference and
        to populate verification cases, warmup inputs, and sample inputs.  When
        a DataFrame is provided (and no preprocessing pipeline), per-column
        InputSpecs are generated.  When ``None`` (the default), those sections
        are omitted.
    feature_names:
        Column names for the raw input tensor.  Inferred from the model when
        possible (``feature_names_in_``).
    target_name:
        Name for the target variable in ``OMLEModel.targets``.
    threshold_output:
        For a final FixedThresholdClassifier on probabilities, keep the base prediction
        and probabilities and export its positive-class decision as this extra 0/1 output.
    class_labels:
        Class label strings for classification models.  Inferred from
        ``model.classes_`` when available.
    model_name:
        Human-readable name stored in ``ModelMetadata.name``.
    model_version:
        Version string for the model artifact (e.g. ``"1.0.0"``), stored in
        ``ModelMetadata.version``.  Distinct from the framework version.
    copyright:
        Copyright notice stored in ``ModelMetadata.copyright``
        (e.g. ``"© 2025 Acme Corp"``).
    n_verify:
        Rows for verification — ``int`` (absolute) or ``float`` fraction of
        ``len(X)`` (e.g. ``0.1`` = 10 %).  ``0`` / ``0.0`` skips the section.
    n_warmup:
        Rows for warmup — same int-or-float semantics as ``n_verify``.
    n_warmup_repeat:
        How many times the runtime should repeat the warmup pass.
    n_sample:
        Number of single-row sample inputs to store (0 = skip).
    verify_atol:
        Absolute tolerance for verification comparisons.
    verify_rtol:
        Relative tolerance for verification comparisons.
    random_state:
        Seed for random row selection from ``X``.  ``None`` uses the first N
        rows; an integer seeds a reproducible draw.
    """
    try:
        import sklearn  # noqa: F401
    except ImportError as e:
        raise ImportError("scikit-learn is required: pip install scikit-learn") from e

    if threshold_output is not None:
        from ._threshold_output import (
            add_threshold_output,
            split_threshold_pipeline,
        )
        threshold_model = model
        model, policy, policy_step = split_threshold_pipeline(model)

    # A bare LightGBM or XGBoost estimator trained on string categorical
    # columns needs their encoding into the booster's category codes, which
    # only its own converter writes; it hands back here when there are none.
    if type(model).__name__ in (_LGB_CLASSES | _XGB_CLASSES):
        import pandas as pd

        from .._common import _is_string_categorical
        if isinstance(X, pd.DataFrame) and any(_is_string_categorical(X[c]) for c in X.columns):
            if threshold_output is not None:
                raise NotImplementedError(
                    "threshold_output on a native categorical booster requires an explicit preprocessing pipeline")
            if type(model).__name__ in _LGB_CLASSES:
                from ..lightgbm import from_lightgbm as native
            else:
                from ..xgboost import from_xgboost as native
            return native(
                model, X=X, feature_names=feature_names, target_name=target_name,
                class_labels=class_labels, model_name=model_name, model_version=model_version,
                copyright=copyright, n_verify=n_verify, n_warmup=n_warmup,
                n_warmup_repeat=n_warmup_repeat, n_sample=n_sample, verify_atol=verify_atol,
                verify_rtol=verify_rtol, random_state=random_state)

    builder = Builder()
    # The caller's sample, for a step that needs its values (CatBoost's
    # categories, which it keeps only as hashes).
    builder.sample_frame = X

    from ._more import unwrap
    model = unwrap(model)
    _record_precisions(model, X, builder)
    builder.step_paths = step_paths(model)
    raw_feat_names = feature_names or _infer_input_feature_names(model)
    estimator, pre_steps = _decompose_model(model)
    if _is_transformer(estimator):
        return _transformer_model(
            model, pre_steps + [(_last_step_name(model), estimator)], X, raw_feat_names,
            model_name, model_version, copyright, n_verify, n_warmup, n_warmup_repeat,
            n_sample, verify_atol, verify_rtol, random_state)

    # Detect text-vectorizer pipelines: first step consumes raw string documents.
    _text_input = _is_text_pipeline(pre_steps)
    if _text_input and raw_feat_names is None:
        raw_feat_names = ["text"]

    # For pipelines with preprocessing, use the pipeline's own n_features_in_
    # (which reflects the raw input), not the final estimator's (which reflects
    # the pre-processed input, e.g. PCA output dimension).
    n_features = _n_features_in(model if pre_steps else estimator, raw_feat_names)
    if raw_feat_names is None:
        raw_feat_names = [f"x{i}" for i in range(n_features)]

    task = _task_type(estimator)
    n_classes = _n_classes(estimator, task)
    if class_labels is None:
        class_labels = _class_labels(estimator, n_classes)

    # Per-column mode: use DataFrame columns when X is a DataFrame.
    # Pipelines with ColumnTransformer also benefit: string columns are routed correctly.
    try:
        import pandas as pd
        _df = X if isinstance(X, pd.DataFrame) else None
    except ImportError:
        _df = None

    # Track which input column names hold string values so _column_transformer
    # can choose StringHStack vs Concat for each group.
    if _df is not None:
        for col in _df.columns:
            # Not `dtype == object or str(dtype).startswith("string")`: pandas
            # 3.0 reports a string column's dtype as `str`, which satisfies
            # neither test, and the column would then be treated as numeric.
            if _is_str_dtype(_df[col].dtype):
                builder.str_columns.add(str(col))

    # Chain preprocessing nodes: X → ... → pre_out
    # For homogeneous DataFrames (all same non-string dtype), pass the whole matrix as "X"
    # so the estimator node receives a single tensor input rather than per-column inputs.
    if _df is not None:
        current = "X" if _df_uniform_dtype(_df) is not None else list(_df.columns)
    else:
        current = "X"
    for step_name, transformer in pre_steps:
        current = convert_transformer(transformer, current, step_name, builder)

    # Final estimator node — rename node (not outputs) with pipeline step name
    est_step_name: str = ""
    try:
        from sklearn.pipeline import Pipeline as _Pipeline
        if isinstance(model, _Pipeline):
            est_step_name = model.steps[-1][0]
    except ImportError:
        pass
    n_nodes_before = len(builder.nodes)
    convert_estimator_to_node(estimator, current, task, n_classes, builder)
    if est_step_name:
        for node in builder.nodes[n_nodes_before:]:
            node.name = f"{est_step_name}_{node.name}"

    feat_dtype = _feature_dtype(estimator)
    if _text_input:
        input_specs = [omle.InputSpec(
            name="X",
            type=omle.TensorType(dtype=omle.DataType.STRING, shape=[-1]),
        )]
    else:
        # The input's dtype is the training data's (X's); without X, the
        # framework's own precision (float32 for a bare tree estimator, XGBoost
        # or CatBoost; float64 behind preprocessing). The precision the model
        # computes in is the graph's: each step's constants carry the
        # precision scikit-learn computed it in (format 0.6.2, _precision).
        input_specs = make_input_specs(raw_feat_names, df=_df,
                                       feature_dtype=feat_dtype if not pre_steps
                                       else omle.DataType.FLOAT64,
                                       input_dtype=numpy_input_dtype(X))
    metadata = make_metadata("sklearn", _sk_version(), model_name, version=model_version, copyright=copyright)
    sec = _secondary_framework(estimator)
    if sec is not None:
        sec_name, sec_ver = sec
        metadata.source_frameworks.append(
            omle.SourceFramework(name=sec_name, version=sec_ver, role="model")
        )

    top_cls = type(estimator).__name__
    per_output = _output_classes(estimator)
    if top_cls in _MULTIOUTPUT_CLASSES or per_output is not None:
        n_outputs = (len(per_output) if per_output is not None
                     else len(getattr(estimator, "estimators_", [])))
        is_reg = "Regressor" in top_cls
        output_specs = [omle.OutputSpec(
            name="y_pred",
            role=omle.OutputRole.PREDICTION,
            type=omle.TensorType(
                dtype=omle.DataType.FLOAT64 if is_reg else omle.DataType.INT64,
                shape=[-1, n_outputs],
            ),
        )]
        if per_output is not None:
            # One positive-class probability per target: only when every
            # target is binary.
            if all(len(c) <= 2 for c in per_output):
                output_specs.append(omle.OutputSpec(
                    name="y_prob",
                    role=omle.OutputRole.PROBABILITY,
                    type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n_outputs]),
                ))
            # Else each output's probabilities, as many columns as its classes.
            produced = {o.name for nd in builder.nodes for o in nd.outputs}
            for j, classes in enumerate(per_output):
                if f"y_prob_{j}" in produced:
                    output_specs.append(omle.OutputSpec(
                        name=f"y_prob_{j}", role=omle.OutputRole.PROBABILITY,
                        type=omle.TensorType(dtype=omle.DataType.FLOAT64,
                                             shape=[-1, len(classes)])))
    elif task == TaskType.REGRESSION and _n_targets(estimator) > 1:
        # One column per target (a multi-target LinearRegression, MultiTaskLasso,
        # tree or forest, ...).
        output_specs = [omle.OutputSpec(
            name="y_pred", role=omle.OutputRole.PREDICTION,
            type=omle.TensorType(dtype=omle.DataType.FLOAT64,
                                 shape=[-1, _n_targets(estimator)]))]
        for node in builder.nodes:
            for o in node.outputs:
                if o.name == "y_pred" and o.type is not None:
                    o.type = omle.TensorType(dtype=o.type.dtype,
                                             shape=[-1, _n_targets(estimator)])
    elif (top_cls == "VotingClassifier" and
          getattr(estimator, "voting", "hard") == "hard"):
        # Hard voting produces no y_prob — only y_pred.
        output_specs = [omle.OutputSpec(
            name="y_pred",
            role=omle.OutputRole.PREDICTION,
            type=omle.TensorType(dtype=omle.DataType.INT64, shape=[-1]),
        )]
    elif task == TaskType.ANOMALY_DETECTION:
        # The detector node's outputs: score, decision value and prediction.
        from ._anomaly_detection import anomaly_outputs
        output_specs = [omle.OutputSpec(name=o.name, role=o.role, type=o.type)
                        for o in anomaly_outputs()]
    else:
        output_specs = make_output_specs(task, n_classes)
    if task == TaskType.CLUSTERING and type(estimator).__name__ in (
            "GaussianMixture", "BayesianGaussianMixture"):
        output_specs.append(omle.OutputSpec(
            name="probability", role=omle.OutputRole.PROBABILITY,
            type=omle.TensorType(dtype=omle.DataType.FLOAT64,
                                 shape=[-1, int(estimator.n_components)])))

    # The outputs some node makes: a classifier without probabilities (a
    # nearest centroid with a manhattan metric, one-vs-one voting) has none.
    produced = {o.name for n in builder.nodes for o in n.outputs}
    output_specs = [o for o in output_specs if o.name in produced] or output_specs
    # A classifier without probabilities (an SVM without Platt parameters)
    # exposes its decision function instead, as scikit-learn's
    # decision_function does.
    if task in (TaskType.BINARY, TaskType.MULTICLASS) and \
            "decision_value" not in {o.name for o in output_specs}:
        score = next((o for n in builder.nodes for o in n.outputs
                      if o.name == "decision_value" and o.role == omle.OutputRole.SCORE), None)
        if score is not None:
            output_specs.append(omle.OutputSpec(name=score.name, role=score.role,
                                                type=score.type))
    omle_model = omle.OMLEModel(
        metadata=metadata,
        operator_imports=builder.namespace_imports(),
        function_imports=make_function_imports(builder.nodes),
        inputs=input_specs,
        outputs=output_specs,
        nodes=builder.nodes,
        tensor_entries=builder.tensor_entries,
    )
    attach_schema(omle_model, make_model_schema(raw_feat_names, task, target_name, class_labels,
                                       df=_df,
                                       # Picks the features' measure level;
                                       # a feature has its input's type.
                                       feature_dtype=omle.DataType.STRING if _text_input
                                       else feat_dtype if not pre_steps
                                       else omle.DataType.FLOAT64))
    propagate_field_names(omle_model)
    # One named column is read by field, not through a TakeSlots.
    read_columns_by_field(omle_model)
    declare_source_frameworks(omle_model, framework_versions())
    # The prediction is what predict gives: the model's own class label (not
    # its position) when its classes are not 0..K-1. Names a caller passes in
    # class_labels label the target only.
    if task in (TaskType.BINARY, TaskType.MULTICLASS) and _output_classes(model) is None:
        label_predictions(omle_model, _class_labels(estimator, n_classes), "y_pred")
    elif per_output is not None:
        # Several outputs: a target each, with its own classes (y_pred's column
        # j is an index into target j's).
        _per_output_targets(omle_model, per_output, target_name)

    renamed = name_outputs_after_target(omle_model, target_name)
    if threshold_output is not None:
        positive_class = add_threshold_output(omle_model, policy, policy_step, threshold_output, class_labels)
    if X is not None:
        output_map = None
        if n_verify > 0:
            with operator_references():
                output_map = _get_sklearn_outputs(model, X, task)
        if output_map:
            output_map = {renamed.get(k, k): v for k, v in output_map.items()}
            if threshold_output is not None:
                output_map[threshold_output] = (threshold_model.predict(X) == positive_class).astype(np.int64)
        make_auxiliary_data(
            omle_model, X, output_map,
            n_verify=n_verify, n_warmup=n_warmup, n_warmup_repeat=n_warmup_repeat,
            n_sample=n_sample, verify_atol=verify_atol, verify_rtol=verify_rtol,
            random_state=random_state,
        )

    return omle_model


# ── Decomposition helpers ─────────────────────────────────────────────────────

def _is_transformer(estimator) -> bool:
    """A fitted step that transforms rather than predicts (a scaler, PCA, an
    encoder, ...): a Pipeline ending in one, or one alone, converts to a
    model whose output is the transformed data."""
    try:
        from sklearn.base import is_classifier, is_regressor
        if is_classifier(estimator) or is_regressor(estimator):
            return False
    except Exception:
        return False
    # FeatureAgglomeration is a ClusterMixin that only transforms.
    return hasattr(estimator, "transform") and not hasattr(estimator, "predict")


def _last_step_name(model) -> str:
    steps = getattr(model, "steps", None)
    return steps[-1][0] if steps else _cls_snake_name(model)


def _cls_snake_name(obj) -> str:
    import re
    return re.sub(r"(?<!^)(?=[A-Z])", "_", type(obj).__name__).lower()


def _transformer_model(model, steps, X, raw_feat_names, model_name, model_version, copyright,
                       n_verify, n_warmup, n_warmup_repeat, n_sample, verify_atol, verify_rtol,
                       random_state) -> omle.OMLEModel:
    """A Pipeline of transformers, or one transformer: its transform, as the
    model's one output, ``transformed``, [N, n_features_out]."""
    builder = Builder()
    _record_precisions(model, X, builder)
    builder.step_paths = step_paths(model)
    text_input = _is_text_pipeline(steps)
    if text_input and raw_feat_names is None:
        raw_feat_names = ["text"]
    if raw_feat_names is None:
        raw_feat_names = [f"x{i}" for i in range(_n_features_in(model, None))]
    try:
        import pandas as pd
        df = X if isinstance(X, pd.DataFrame) else None
    except ImportError:
        df = None
    if df is not None:
        for col in df.columns:
            if _is_str_dtype(df[col].dtype):
                builder.str_columns.add(str(col))
        current = "X" if _df_uniform_dtype(df) is not None else list(df.columns)
    else:
        current = "X"
    for step_name, transformer in steps:
        current = convert_transformer(transformer, current, step_name, builder)
    if isinstance(current, list):
        # Per-column outputs (feature-engine's): one matrix when they are all
        # numbers or all strings; columns of both types are outputs of their own.
        def is_str(t):
            prod = next((n for n in reversed(builder.nodes)
                         if any(o.name == t for o in n.outputs)), None)
            if prod is None:
                return t in builder.str_columns
            o = next(o for o in prod.outputs if o.name == t)
            return o.type is not None and o.type.dtype == omle.DataType.STRING
        kinds = {is_str(t) for t in current}
        if len(kinds) > 1:
            raise NotImplementedError("from_sklearn: a transformer whose output is several "
                                      "columns of different types")
        if len(current) == 1:
            current = current[0]
        else:
            merged = builder.unique_name("transformed_columns")
            builder.add_node(omle.Node(
                name=merged, domain="omle.core", op="Concat",
                inputs=[omle.NodeInput(name=t) for t in current],
                outputs=[omle.NodeOutput(name=merged, type=omle.TensorType(
                    dtype=omle.DataType.STRING if kinds == {True} else omle.DataType.FLOAT64,
                    shape=[-1, len(current)]))]))
            current = merged
    # A sparse result (a one-hot) is the output densified, as a dense matrix.
    producer = next((n for n in reversed(builder.nodes)
                     if any(o.name == current for o in n.outputs)), None)
    # The width the graph declares, else one column per get_feature_names_out()
    # name; the names only when there is one per column (see _names_fit).
    src = (next(o for o in producer.outputs if o.name == current)
           if producer is not None else None)
    try:
        names = [str(n) for n in model.get_feature_names_out()]
    except Exception:
        names = []
    if _placeholder_names(names):
        names = []
    declared = (src.type.shape[-1] if src is not None and src.type is not None
                and len(src.type.shape) >= 2 else -1)
    width = declared if declared > 0 else (len(names) or -1)
    field_names = (names if len(names) == width
                   else list(src.field_names) if src is not None
                   and len(src.field_names) == width else [])
    # The dtype the last step computes in (format 0.6.2: a float32 step's
    # result is FLOAT32); FLOAT64 when the graph does not declare one.
    out_dtype = (src.type.dtype if src is not None and src.type is not None
                 and src.type.dtype in (omle.DataType.FLOAT32, omle.DataType.FLOAT64,
                                        omle.DataType.STRING)
                 else omle.DataType.FLOAT64)
    out = "transformed"
    final_op = "SparseToDense" if producer is not None and producer.op == "DenseToSparse" \
        else "Identity"
    builder.add_node(omle.Node(
        name=builder.unique_name("transformed_output"), domain="omle.core", op=final_op,
        inputs=[omle.NodeInput(name=current)],
        outputs=[omle.NodeOutput(name=out, role=omle.OutputRole.TRANSFORMED_VALUE,
                                 field_names=field_names,
                                 type=omle.TensorType(dtype=out_dtype,
                                                      shape=[-1, width]))]))
    if text_input:
        input_specs = [omle.InputSpec(name="X", type=omle.TensorType(
            dtype=omle.DataType.STRING, shape=[-1]))]
    else:
        input_specs = make_input_specs(raw_feat_names, df=df, feature_dtype=omle.DataType.FLOAT64,
                                       input_dtype=numpy_input_dtype(X))
    omle_model = omle.OMLEModel(
        metadata=make_metadata("sklearn", _sk_version(), model_name, version=model_version,
                               copyright=copyright),
        operator_imports=builder.namespace_imports(),
        function_imports=make_function_imports(builder.nodes),
        inputs=input_specs,
        outputs=[omle.OutputSpec(name=out, role=omle.OutputRole.TRANSFORMED_VALUE,
                                 field_names=field_names,
                                 type=omle.TensorType(dtype=out_dtype,
                                                      shape=[-1, width]))],
        nodes=builder.nodes,
        tensor_entries=builder.tensor_entries,
    )
    propagate_field_names(omle_model)
    read_columns_by_field(omle_model)
    declare_source_frameworks(omle_model, framework_versions())
    if X is not None:
        output_map = None
        if n_verify > 0:
            with operator_references():
                t = model.transform(X)
            t = t.toarray() if hasattr(t, "toarray") else t
            output_map = {out: np.asarray(t, dtype=object if out_dtype == omle.DataType.STRING
                                          else np.float64)}
        make_auxiliary_data(
            omle_model, X, output_map,
            n_verify=n_verify, n_warmup=n_warmup, n_warmup_repeat=n_warmup_repeat,
            n_sample=n_sample, verify_atol=verify_atol, verify_rtol=verify_rtol,
            random_state=random_state)
    return omle_model


def _is_sampler(step) -> bool:
    """An imbalanced-learn sampler (SMOTE, RandomUnderSampler, …): it resamples
    the training data and is skipped at prediction, as imblearn's Pipeline
    skips it."""
    return hasattr(step, "fit_resample") and not hasattr(step, "transform")


# imbalanced-learn's ensembles, each its scikit-learn base's prediction: they
# resample only to fit. A bagging ensemble's members are (sampler, estimator)
# pipelines.
_IMBLEARN_BASES = {
    "BalancedRandomForestClassifier": ("sklearn.ensemble", "RandomForestClassifier"),
    "RUSBoostClassifier": ("sklearn.ensemble", "AdaBoostClassifier"),
    "BalancedBaggingClassifier": ("sklearn.ensemble", "BaggingClassifier"),
    "EasyEnsembleClassifier": ("sklearn.ensemble", "BaggingClassifier"),
}


def _imblearn_equivalent(est):
    """The scikit-learn estimator an imbalanced-learn ensemble predicts as (its
    base class, with its fitted state), or est itself."""
    base = _IMBLEARN_BASES.get(type(est).__name__)
    if base is None or not type(est).__module__.startswith("imblearn"):
        return est
    import importlib
    cls = getattr(importlib.import_module(base[0]), base[1])
    if not isinstance(est, cls):
        return est
    out = cls.__new__(cls)
    out.__dict__.update(est.__dict__)
    if base[1] == "BaggingClassifier":
        members = []
        for m in est.estimators_:
            steps = [s for _, s in getattr(m, "steps", [(None, m)]) if not _is_sampler(s)]
            if len(steps) != 1:
                raise NotImplementedError(
                    f"{type(est).__name__} whose members are pipelines of {len(steps)} steps")
            members.append(steps[0])
        out.estimators_ = members
    return out


def _decompose_model(model):
    """Return (final_estimator, pre_steps).

    For a Pipeline, pre_steps are all steps except the last.
    For a plain estimator, pre_steps is empty. imbalanced-learn's samplers are
    left out (they act only when fitting), and its ensembles are their
    scikit-learn bases.
    """
    from ._more import unwrap
    try:
        from sklearn.pipeline import Pipeline
        if isinstance(model, Pipeline):
            last = _imblearn_equivalent(unwrap(model.steps[-1][1]))
            pre = [st for st in model.steps[:-1] if not _is_sampler(st[1])]
            if isinstance(last, Pipeline):     # a search over a Pipeline
                inner, inner_pre = _decompose_model(last)
                return inner, pre + inner_pre
            return last, pre
    except ImportError:
        pass
    return _imblearn_equivalent(model), []


def _infer_input_feature_names(model) -> Optional[list[str]]:
    fn = getattr(model, "feature_names_in_", None)
    if fn is not None:
        return [str(f) for f in fn]
    try:
        from sklearn.pipeline import Pipeline
        if isinstance(model, Pipeline) and model.steps:
            fn = getattr(model.steps[0][1], "feature_names_in_", None)
            if fn is not None:
                return [str(f) for f in fn]
    except ImportError:
        pass
    return None


def _n_features_in(estimator, feat_names) -> int:
    if feat_names:
        return len(feat_names)
    n = getattr(estimator, "n_features_in_", None)
    if n is not None:
        return int(n)
    tree_ = getattr(estimator, "tree_", None)
    if tree_ is not None:
        return int(tree_.n_features)
    return 0


# ── Task / label helpers ──────────────────────────────────────────────────────

def _task_type(estimator) -> TaskType:
    cls = type(estimator).__name__

    if cls in _ANOMALY_DETECTION_CLASSES:
        return TaskType.ANOMALY_DETECTION

    from ._more import MORE_CLUSTERING
    if cls in _CLUSTERING_CLASSES or cls in MORE_CLUSTERING:
        return TaskType.CLUSTERING

    # Multi-output wrappers: task determined by class name suffix
    if cls in _MULTIOUTPUT_CLASSES:
        if "Regressor" in cls:
            return TaskType.REGRESSION
        return TaskType.MULTICLASS

    # Voting/Stacking/multiclass meta-estimators
    if cls in _VOTING_CLASSES | _STACKING_CLASSES | _MULTICLASS_CLASSES:
        if "Regressor" in cls:
            return TaskType.REGRESSION
        classes = getattr(estimator, "classes_", None)
        if classes is not None:
            return TaskType.MULTICLASS if len(classes) > 2 else TaskType.BINARY
        # Fall through to generic detection below

    if "Regressor" in cls or "Ranker" in cls or cls in ("SVR", "NuSVR", "LinearSVR"):
        return TaskType.REGRESSION

    # scikit-learn's own estimator tags: a regressor is a regressor whatever
    # its name (ARDRegression, MultiTaskLasso, PLSRegression, KernelRidge, ...).
    # Without them a class missing from the list below would be taken for a
    # binary classifier.
    try:
        from sklearn.base import is_classifier, is_regressor
        if is_regressor(estimator):
            return TaskType.REGRESSION
        if is_classifier(estimator):
            classes = getattr(estimator, "classes_", None)
            n = getattr(estimator, "n_classes_", None)
            if n is None:
                n = len(classes) if classes is not None else 2
            if not np.ndim(n):
                return TaskType.MULTICLASS if int(n) > 2 else TaskType.BINARY
    except Exception:
        pass

    # sklearn linear regressors that don't have "Regressor" in the class name
    _REGRESSION_BY_NAME = {
        "LinearRegression", "Ridge", "Lasso", "ElasticNet", "Lars", "LassoLars",
        "BayesianRidge", "HuberRegressor", "TheilSenRegressor",
        "QuantileRegressor", "OrthogonalMatchingPursuit", "IsotonicRegression",
    }
    if cls in _REGRESSION_BY_NAME:
        return TaskType.REGRESSION

    n = getattr(estimator, "n_classes_", None)
    if n is None:
        classes = getattr(estimator, "classes_", None)
        n = len(classes) if classes is not None else 2
    # A multi-output classifier has one count per output.
    return TaskType.MULTICLASS if int(np.max(n)) > 2 else TaskType.BINARY


def _output_classes(estimator):
    """Each output's classes_ for a classifier of several outputs (a
    MultiOutputClassifier, a ClassifierChain, a multi-output
    DummyClassifier); None for any other estimator."""
    name = type(estimator).__name__
    if name == "MultiOutputClassifier":
        return [e.classes_ for e in estimator.estimators_]
    if name == "ClassifierChain":                  # estimators_ are in chain order
        order = list(getattr(estimator, "order_", range(len(estimator.estimators_))))
        return [estimator.estimators_[order.index(j)].classes_ for j in range(len(order))]
    classes = getattr(estimator, "classes_", None)
    return classes if isinstance(classes, list) else None


def _per_output_targets(model, per_output, target_name) -> None:
    """One target per output of a multi-output classifier, its classes its
    labels; the one target attach_schema made held 0..K-1."""
    base = target_name or "y"
    model.targets = [omle.Target(
        name=f"{base}_{j}",
        kind=omle.TargetKind.BINARY if len(classes) == 2 else omle.TargetKind.MULTICLASS,
        class_labels=[_label_scalar(c) for c in np.asarray(classes).tolist()],
    ) for j, classes in enumerate(per_output)]


def _label_scalar(v):
    from omle.ir.types import Scalar
    if isinstance(v, bool):
        return Scalar.bool(v)
    if isinstance(v, int):
        return Scalar.int(v)
    if isinstance(v, float):
        return Scalar.float(v)
    return Scalar.string(str(v))


def _output_indices(per_output, labels):
    """predict's labels [n, T] as each output's class indices, which y_pred holds."""
    labels = np.asarray(labels)
    cols = []
    for j, classes in enumerate(per_output):
        index = {c: i for i, c in enumerate(np.asarray(classes).tolist())}
        cols.append([index.get(v, v) for v in labels[:, j].tolist()])
    return np.array(cols, dtype=np.float32).T.reshape(labels.shape)


def _n_targets(estimator) -> int:
    """The number of regression targets a fitted regressor predicts."""
    n = getattr(estimator, "n_outputs_", None)
    if n is not None:
        return int(n)
    name = type(estimator).__name__
    if name == "PLSRegression":
        return int(np.shape(estimator.coef_)[0])
    if name == "TransformedTargetRegressor":
        return _n_targets(estimator.regressor_)
    if name == "GaussianProcessRegressor":
        alpha = np.asarray(estimator.alpha_)
        return int(alpha.shape[1]) if alpha.ndim == 2 else 1
    coef = getattr(estimator, "coef_", None)
    if coef is not None and np.ndim(coef) == 2 and type(estimator).__name__ not in (
            "PLSRegression", "CCA", "PLSCanonical"):
        return int(np.shape(coef)[0])
    return 1


def _n_classes(estimator, task: TaskType) -> int:
    if task in (TaskType.REGRESSION, TaskType.CLUSTERING, TaskType.ANOMALY_DETECTION):
        return 1
    n = getattr(estimator, "n_classes_", None)
    if n is not None and np.ndim(n) == 0:      # a list, one per output, for multi-output
        return int(n)
    classes = getattr(estimator, "classes_", None)
    return len(classes) if classes is not None else 2


def _class_labels(estimator, n_classes: int) -> list:
    classes = getattr(estimator, "classes_", None)
    if classes is None:
        return list(range(n_classes))
    # Multi-output: classes_ is a list of per-output arrays — not a single label
    # list. A string label has a length too, which this test used to take for
    # an array, so string classes came out as 0..K-1.
    if len(classes) > 0 and hasattr(classes[0], "__len__") and not isinstance(classes[0], (str, bytes)):
        return list(range(n_classes))
    return list(classes)


def _record_precisions(model, X, builder: Builder) -> None:
    """Record the precision scikit-learn computes each step in, by running
    the fitted model on (a slice of) the caller's sample: see _precision."""
    if X is None:
        return
    from ._precision import record
    try:
        sample = X.iloc[:256] if hasattr(X, "iloc") else X[:256]
    except TypeError:
        sample = X
    record(model, sample, builder.step_precision)


def _is_text_pipeline(pre_steps: list) -> bool:
    """Return True if the first preprocessing step is a text vectorizer."""
    if not pre_steps:
        return False
    from ._text import _TEXT_TRANSFORMER_CLASSES
    return type(pre_steps[0][1]).__name__ in _TEXT_TRANSFORMER_CLASSES


def _feature_dtype(estimator) -> omle.DataType:
    """Return the framework's internal float precision for *estimator*."""
    if type(estimator).__name__ in _SKLEARN_FLOAT32_CLASSES:
        return omle.DataType.FLOAT32
    return omle.DataType.FLOAT64


def _sk_version() -> str:
    try:
        import sklearn
        return sklearn.__version__
    except Exception:
        return "unknown"


def _secondary_framework(estimator) -> Optional[tuple[str, str]]:
    """Return (name, version) for the underlying boosting library, or None."""
    cls = type(estimator).__name__
    if cls in _XGB_CLASSES:
        try:
            import xgboost
            return ("xgboost", xgboost.__version__)
        except ImportError:
            pass
    if cls in _LGB_CLASSES:
        try:
            import lightgbm
            return ("lightgbm", lightgbm.__version__)
        except ImportError:
            pass
    if cls in _CB_CLASSES:
        try:
            import catboost
            return ("catboost", catboost.__version__)
        except ImportError:
            pass
    return None


# ── Auxiliary-data helpers ────────────────────────────────────────────────────

def _get_sklearn_outputs(model, X, task: TaskType) -> dict:
    """Run native sklearn predictions and return a dict of output_name → np.ndarray."""
    import numpy as np

    # Multi-output wrappers produce y_pred as (n, n_outputs).
    # ClassifierChain and all-binary MultiOutputClassifier also produce y_prob
    # as (n, n_outputs) positive-class probabilities.
    cls_name = type(model).__name__
    per_output = _output_classes(model)
    if cls_name in _MULTIOUTPUT_CLASSES or per_output is not None:
        if per_output is None:                              # the regressors
            return {"y_pred": np.asarray(model.predict(X), dtype=np.float32)}
        pred = _output_indices(per_output, model.predict(X))
        if not hasattr(model, "predict_proba"):
            return {"y_pred": pred}
        if not all(len(c) == 2 for c in per_output):
            out = {"y_pred": pred}
            if cls_name == "MultiOutputClassifier":
                for j, a in enumerate(model.predict_proba(X)):
                    out[f"y_prob_{j}"] = np.asarray(a, dtype=np.float64)
            return out
        if cls_name == "ClassifierChain":
            prob = np.asarray(model.predict_proba(X), dtype=np.float32)
        else:
            raw = model.predict_proba(X)  # list of (n, 2) arrays
            prob = np.column_stack([a[:, 1] for a in raw]).astype(np.float32)
        return {"y_pred": pred, "y_prob": prob}

    if task == TaskType.ANOMALY_DETECTION:
        score_fn = getattr(model, "score_samples", None)
        if score_fn is None:
            return {}
        try:
            return {"anomaly_score": np.asarray(score_fn(X), dtype=np.float32),
                    "decision_value": np.asarray(model.decision_function(X), dtype=np.float32),
                    "prediction": np.asarray(model.predict(X), dtype=np.float32)}
        except Exception:
            return {}

    if task == TaskType.REGRESSION:
        return {"y_pred": np.asarray(model.predict(X), dtype=np.float32)}
    if task == TaskType.CLUSTERING:
        out = {"cluster_id": np.asarray(model.predict(X), dtype=np.int32)}
        # A mixture's memberships (its "probability" output) are checked too:
        # verification used to hold the cluster ids alone.
        if hasattr(model, "predict_proba"):
            try:
                out["probability"] = np.asarray(model.predict_proba(X), dtype=np.float64)
            except Exception:
                pass
        return out

    predict_proba = getattr(model, "predict_proba", None)
    raw = None
    if predict_proba is not None:
        try:
            raw = predict_proba(X)
        except ValueError:      # a mode without probabilities (one-vs-one GPC)
            raw = None
    if raw is not None:
        if isinstance(raw, list):
            # MultiOutputClassifier: predict_proba returns a list of (n, k) arrays,
            # one per output. Only y_pred is meaningful here; skip y_prob entirely.
            pred = np.asarray(model.predict(X), dtype=np.float32)
            return {"y_pred": pred}
        raw = np.asarray(raw, dtype=np.float32)
        if task == TaskType.BINARY:
            return {"y_pred": _predicted_labels(model, model.predict(X)), "y_prob": raw}
        # predict, not the most probable class: an SVC's label is its
        # one-vs-one vote, which its probabilities need not agree with.
        return {"y_pred": _predicted_labels(model, model.predict(X)), "y_prob": raw}

    # Models without predict_proba (e.g. LinearSVC): the label, and the
    # decision function when the model declares it (decision_value).
    out = {"y_pred": _predicted_labels(model, model.predict(X))}
    scores = _decision_values(model, X)
    if scores is not None:
        out["decision_value"] = scores
    return out


def _decision_values(model, X):
    """decision_function's values, when they are what an OMLE runtime gives:
    not for an SVC with decision_function_shape='ovo' over more than two
    classes, whose pairwise columns the runtimes give one-vs-rest."""
    import numpy as np
    fn = getattr(model, "decision_function", None)
    final = model.steps[-1][1] if hasattr(model, "steps") else model
    if fn is None or (getattr(final, "decision_function_shape", "ovr") == "ovo"
                      and len(getattr(final, "classes_", ())) > 2):
        return None
    try:
        return np.asarray(fn(X), dtype=np.float64)
    except Exception:
        return None


def _predicted_labels(model, labels) -> np.ndarray:
    """What y_pred holds: predict's labels, which the model gives as they are
    unless its classes are 0..K-1 (then also their positions)."""
    import numpy as np
    labels = np.asarray(labels)
    if labels.dtype.kind in "OUS":
        return np.array([str_or_null(v) for v in labels.tolist()], dtype=object)
    return labels.astype(np.float64)
