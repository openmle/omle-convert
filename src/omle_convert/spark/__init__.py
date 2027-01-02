"""omle_convert.spark — convert Spark ML models to OMLE.

Two user-facing entry points:

``from_spark(path, ...)``
    Reads a saved PipelineModel or single model from disk using pyarrow.
    No SparkSession or JVM required.  The pipeline-vs-model distinction is
    detected automatically from the saved metadata.

``from_spark_live(model, ...)``
    Converts an in-memory fitted PySpark object (PipelineModel, model, or
    transformer).  Requires an active SparkSession.  Saves the object to a
    temporary directory then delegates to ``from_spark``.  Accepts an optional
    PySpark DataFrame ``dataset`` to populate verification, warmup, and sample
    inputs.

"""
from __future__ import annotations

import os
import shutil
import tempfile
import warnings
from typing import Optional, Union

import omle

from .._common import _token_row
from ._reader import (
    _read_metadata,
    _short_class,
    best_model_path,
    converts_as_pipeline,
    from_saved_model,
    from_saved_pipeline,
)

# ── Public API ────────────────────────────────────────────────────────────────

def from_spark(
    spark_save_path: str,
    *,
    feature_names: Optional[list[str]] = None,
    n_features: int = -1,
    target_name: Optional[str] = None,
    class_labels: Optional[list] = None,
    model_name: str = "",
    model_version: str = "",
    copyright: str = "",
    outputs: Optional[list[str]] = None,
    column_types: Optional[dict] = None,
    time_zone: Optional[str] = None,
    ansi: bool = False,
) -> omle.OMLEModel:
    """Load and convert a saved Spark ML model or PipelineModel to OMLE.

    No SparkSession or JVM is required.  The model type (pipeline vs single
    model) is detected automatically from the saved metadata.

    Parameters
    ----------
    spark_save_path:
        Path to the directory produced by ``model.save(path)`` or
        ``pipeline.save(path)``.
    feature_names:
        Names of the raw input scalar columns fed into the model, in the
        order they appear in the assembled feature vector.
    n_features:
        Total number of features for the input shape.  Automatically inferred
        from the saved model weights when omitted; only needed for pure
        transformer models/pipelines with no estimator stage (e.g. Normalizer,
        VectorSlicer).
    target_name:
        The target's name in ``OMLEModel.targets``. By default the column a
        StringIndexer in the pipeline indexed into the estimator's ``labelCol``,
        else ``labelCol`` itself (``"label"`` when unset).
    class_labels:
        Class label values for classifiers (e.g. ``[0, 1]`` or ``["cat", "dog"]``).
        Stored in ``OMLEModel.targets[0].class_labels``.
    model_name:
        Human-readable name stored in ``ModelMetadata.name``.
    model_version:
        Version string for the model artifact (e.g. ``"1.0.0"``), stored in
        ``ModelMetadata.version``.
    copyright:
        Copyright notice stored in ``ModelMetadata.copyright``
        (e.g. ``"© 2025 Acme Corp"``).
    outputs:
        The columns the model outputs, in this order: any column the pipeline
        computes (an estimator's, a later stage's, an intermediate one) or
        reads. By default, every estimator's outputs and each column no later
        stage reads.
    column_types:
        Input columns' Spark SQL types, where the pipeline does not show them:
        ``{"s": "string", "d": "date", "t": "timestamp"}``. A SQLTransformer
        column the statement only casts (``CAST(s AS INT)``) or reads in a
        date function (``YEAR(d)``) is otherwise taken for a number, or
        refused. ``from_spark_live`` with a dataset reads them from its schema.
    time_zone:
        The time zone Spark reads timestamps in where the model runs (its
        session time zone), as ``"UTC"`` or a fixed offset such as
        ``"+08:00"``. A SQLTransformer that reads a timestamp as a calendar
        date and time (``HOUR(t)``, ``TO_DATE(t)``, ``TO_TIMESTAMP(s)``) needs
        it, a saved pipeline not recording it; without it such a statement is
        refused. A zone with daylight saving (``America/Los_Angeles``) cannot
        be given.
    ansi:
        Whether Spark's ANSI mode (``spark.sql.ansi.enabled``) is on where the
        model runs; a saved pipeline does not record it. On (Spark 4's
        default), a SQLTransformer's malformed CAST, TO_DATE / TO_TIMESTAMP
        and division by zero raise a row error, as Spark does; off (the
        default here), they give null, as Spark does with it off.
    """
    return _from_spark(
        spark_save_path,
        feature_names=feature_names,
        n_features=n_features,
        target_name=target_name,
        class_labels=class_labels,
        model_name=model_name,
        model_version=model_version,
        copyright=copyright,
        outputs=outputs,
        column_types=column_types,
        time_zone=_given_zone(time_zone),
        ansi=ansi,
    )


def _given_zone(zone: Optional[str]) -> Optional[str]:
    """A time_zone argument in the spec's terms, or ValueError."""
    from ._sql_dates import spec_zone
    if zone is None:
        return None
    z = spec_zone(zone)
    if z is None:
        raise ValueError(f"time_zone {zone!r}: give 'UTC' or a fixed offset such as '+08:00'; "
                         "a zone with daylight saving cannot be read by every runtime")
    return z


def _session_ansi(model, dataset) -> bool:
    """Spark's session spark.sql.ansi.enabled (false when there is none)."""
    try:
        if dataset is not None:
            spark = dataset.sparkSession
        else:
            from pyspark.sql import SparkSession
            spark = SparkSession.getActiveSession()
        value = spark.conf.get("spark.sql.ansi.enabled") if spark is not None else "false"
        return str(value).lower() == "true"
    except Exception:                          # noqa: BLE001 - no session: off
        return False


def _session_time_zone(model, dataset) -> Optional[str]:
    """Spark's session time zone (spark.sql.session.timeZone), or None."""
    try:
        if dataset is not None:
            spark = dataset.sparkSession
        else:
            from pyspark.sql import SparkSession
            spark = SparkSession.getActiveSession()
        return spark.conf.get("spark.sql.session.timeZone") if spark is not None else None
    except Exception:                          # noqa: BLE001 - no session: not known
        return None


def _sql_expression_names(model, dataset) -> dict:
    """The name Spark gives each computed expression without an alias in a
    SQLTransformer of *model*: its sqlglot text -> the column name, which
    Spark alone can tell (its rules differ from function to function). Each
    is read off an empty DataFrame of the stage's input."""
    try:
        import sqlglot
        import sqlglot.expressions as sge
        from pyspark.ml import PipelineModel
        from pyspark.ml.feature import SQLTransformer
    except ImportError:
        return {}
    names: dict = {}

    def walk(stage, frame):
        if isinstance(stage, PipelineModel):
            for inner in stage.stages:
                frame = walk(inner, frame)
            return frame
        if isinstance(stage, SQLTransformer):
            for item in sqlglot.parse_one(stage.getStatement(), read="spark").expressions:
                if not isinstance(item, (sge.Alias, sge.Column, sge.Star)):
                    text = item.sql(dialect="spark")
                    names[text] = SQLTransformer(
                        statement=f"SELECT {text} FROM __THIS__").transform(frame).columns[0]
        try:
            return stage.transform(frame)
        except Exception:                      # noqa: BLE001 - a stage needing its label
            return frame

    try:
        walk(model, dataset.limit(0))
    except Exception:                          # noqa: BLE001 - names are a best effort
        pass
    return names


def _from_spark(
    spark_save_path: str,
    *,
    feature_names: Optional[list[str]],
    n_features: int,
    target_name: Optional[str],
    class_labels: Optional[list],
    model_name: str,
    model_version: str,
    copyright: str,
    column_types: Optional[dict] = None,
    outputs: Optional[list[str]] = None,
    sql_names: Optional[dict] = None,
    time_zone: Optional[str] = None,
    session_zone: Optional[str] = None,
    ansi: bool = False,
) -> omle.OMLEModel:
    """from_spark, with the DataFrame's column types when they are known
    (from_spark_live): numeric columns of one type are one matrix input."""
    # A CrossValidatorModel / TrainValidationSplitModel is its best model, a
    # PipelineModel among them.
    spark_save_path = best_model_path(spark_save_path)
    meta = _read_metadata(spark_save_path)
    # RFormulaModel, ALSModel, FeatureHasher and stages with several inputCols
    # convert as pipelines of their own (see converts_as_pipeline).
    if _short_class(meta.get("class", "")) == "PipelineModel" or converts_as_pipeline(meta):
        return from_saved_pipeline(
            spark_save_path,
            feature_names=feature_names,
            n_features=n_features,
            target_name=target_name,
            class_labels=class_labels,
            model_name=model_name,
            model_version=model_version,
            copyright=copyright,
            outputs=outputs,
            column_types=column_types,
            sql_names=sql_names,
            time_zone=time_zone,
            session_zone=session_zone,
            ansi=ansi,
        )
    return from_saved_model(
        spark_save_path,
        feature_names=feature_names,
        n_features=n_features,
        target_name=target_name,
        class_labels=class_labels,
        model_name=model_name,
        model_version=model_version,
        copyright=copyright,
        outputs=outputs,
    )


def from_spark_live(
    model,
    *,
    dataset=None,
    feature_names: Optional[list[str]] = None,
    n_features: int = -1,
    target_name: Optional[str] = None,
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
    outputs: Optional[list[str]] = None,
    time_zone: Optional[str] = None,
    ansi: Optional[bool] = None,
) -> omle.OMLEModel:
    """Convert an in-memory fitted PySpark ML object to OMLE.

    Requires an active SparkSession.  The object is saved to a temporary
    directory and converted via the no-JVM disk reader.

    Parameters
    ----------
    model:
        A fitted ``pyspark.ml.PipelineModel``, a single model (e.g.
        ``LogisticRegressionModel``), or a transformer (e.g.
        ``StandardScalerModel``).
    dataset:
        Optional PySpark DataFrame used to populate verification cases, warmup
        inputs, and sample inputs.  ``model.transform(dataset)`` is called to obtain
        expected outputs. Standalone Binarizer and Bucketizer stages use
        rows with non-null inputs because numeric tensors cannot distinguish
        Spark SQL null from NaN. A standalone Imputer encodes SQL null as its
        configured missing value. When ``None``, those sections are omitted.
    feature_names:
        Names of the raw input scalar columns, in the order they appear in
        the assembled feature vector.
    n_features:
        Total number of features for the input shape.  Automatically inferred
        from the saved model weights when omitted; only needed for pure
        transformer models/pipelines with no estimator stage (e.g. Normalizer,
        VectorSlicer).
    target_name:
        The target's name in ``OMLEModel.targets``. By default the column a
        StringIndexer in the pipeline indexed into the estimator's ``labelCol``,
        else ``labelCol`` itself (``"label"`` when unset).
    class_labels:
        Class label values for classifiers (e.g. ``[0, 1]`` or ``["cat", "dog"]``).
    model_name:
        Human-readable name stored in ``ModelMetadata.name``.
    model_version:
        Version string for the model artifact (e.g. ``"1.0.0"``).
    copyright:
        Copyright notice stored in ``ModelMetadata.copyright``.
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
    time_zone:
        The time zone timestamps are read in where the model runs, ``"UTC"``
        or a fixed offset such as ``"+08:00"``. By default Spark's session
        time zone (``spark.sql.session.timeZone``), when it is one of those;
        a zone with daylight saving is not, and a statement that reads a
        timestamp as a calendar date and time is then refused.
    ansi:
        Whether Spark's ANSI mode is on where the model runs (see
        ``from_spark``). By default the session's ``spark.sql.ansi.enabled``.
    """
    if n_features < 0 and dataset is not None:
        n_features = _infer_n_features(model, dataset)
    tmp = tempfile.mkdtemp(prefix="omle_spark_")
    save_path = os.path.join(tmp, "model")
    try:
        model.save(save_path)
        zone, session = _given_zone(time_zone), None
        if zone is None:
            from ._sql_dates import spec_zone
            session = _session_time_zone(model, dataset)
            zone = spec_zone(session)
            session = None if zone is not None else session
        omle_model = _from_spark(
            save_path,
            feature_names=feature_names,
            n_features=n_features,
            target_name=target_name,
            class_labels=class_labels,
            model_name=model_name,
            model_version=model_version,
            copyright=copyright,
            outputs=outputs,
            column_types=None if dataset is None else {
                f.name: f.dataType.simpleString() for f in dataset.schema.fields},
            sql_names=None if dataset is None else _sql_expression_names(model, dataset),
            time_zone=zone,
            session_zone=session,
            ansi=_session_ansi(model, dataset) if ansi is None else ansi,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if dataset is not None:
        try:
            _attach_auxiliary(
                model, omle_model, dataset, feature_names,
                n_verify=n_verify, n_warmup=n_warmup, n_warmup_repeat=n_warmup_repeat,
                n_sample=n_sample, verify_atol=verify_atol, verify_rtol=verify_rtol,
                random_state=random_state,
            )
        except Exception as e:
            # Auxiliary data is optional, so this stays non-fatal — but swallowing
            # it silently leaves the caller with verification=None and no way to
            # tell a deliberate skip from a bug. Surface the cause as a warning.
            warnings.warn(
                f"Could not attach verification/warmup/sample data: "
                f"{type(e).__name__}: {e}",
                RuntimeWarning,
                stacklevel=2,
            )
    return omle_model


def _association_rules_node(omle_model: omle.OMLEModel, output: str):
    """The AssociationRules node producing ``output``, if any (top level)."""
    return next((n for n in omle_model.nodes if n.op == "AssociationRules"
                 and any(o.name == output for o in n.outputs)), None)


def _in_rule_order(node, output: str, baskets, spark_rows) -> list:
    """Spark's prediction rows in the order the AssociationRules spec defines.

    Spark's order within a row comes out of a distributed join and depends on
    partitioning; the spec's is rule order, each consequent item once. Each
    row must hold exactly Spark's items: a difference is a conversion error,
    not an ordering one, and is raised.
    """
    attrs = {a.name: a for a in node.attributes}
    ante, ao = attrs["antecedents"].strings, attrs["antecedent_offsets"].ints
    cons, co = attrs["consequents"].strings, attrs["consequent_offsets"].ints
    rules = [(set(ante[ao[r]:ao[r + 1]]), cons[co[r]:co[r + 1]]) for r in range(len(ao) - 1)]
    out = []
    for basket, want in zip(baskets, spark_rows, strict=True):
        have = {i for i in (_token_row(basket) or []) if i}
        row: dict = {}
        for antecedent, consequent in rules:
            if antecedent <= have:
                row.update((c, None) for c in consequent if c not in have)
        if set(row) != set(want):
            raise ValueError(
                f"{output!r}: the converted rules give {sorted(row)} for {sorted(have)}, "
                f"Spark {sorted(want)}")
        out.append(list(row))
    return out


def _temporal_as_numbers(frame):
    """frame with its DATE columns as days since 1970-01-01 and TIMESTAMP
    columns as milliseconds since the epoch (doubles; a null stays null)."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import DateType, TimestampType
    conv = {}
    for f in frame.schema.fields:
        if isinstance(f.dataType, DateType):
            conv[f.name] = F.datediff(frame[f.name], F.lit("1970-01-01").cast("date")) \
                .cast("double")
        elif isinstance(f.dataType, TimestampType):
            conv[f.name] = F.unix_millis(frame[f.name]).cast("double")
    return frame.withColumns(conv) if conv else frame


def _attach_auxiliary(
    spark_model,
    omle_model: omle.OMLEModel,
    dataset,
    feature_cols,
    n_verify,
    n_warmup,
    n_warmup_repeat,
    n_sample,
    verify_atol,
    verify_rtol,
    random_state,
) -> None:
    """Populate omle_model verification/warmup/sample sections from a Spark DataFrame."""
    import numpy as np
    from pyspark.ml.feature import Binarizer, Bucketizer, ImputerModel
    from pyspark.sql import functions as F

    from omle_convert._common import make_auxiliary_data

    # Spark SQL null and IEEE NaN both become NaN in pandas. Threshold
    # operators compare NaN, whereas Spark propagates SQL null. Select
    # representable examples before collecting either inputs or outputs.
    if isinstance(spark_model, (Binarizer, Bucketizer)):
        cols = _get_stage_cols(spark_model, "getInputCols") or [spark_model.getInputCol()]
        for col in cols:
            dataset = dataset.where(dataset[col].isNotNull())

    reference_dataset = dataset
    if isinstance(spark_model, ImputerModel):
        missing = spark_model.getMissingValue()
        if not np.isnan(missing):
            # Encode SQL null as the sentinel in the inputs only. Keep IEEE
            # NaN unchanged and get the expected outputs from the original rows.
            cols = _get_stage_cols(spark_model, "getInputCols") or [spark_model.getInputCol()]
            dataset = dataset.withColumns({
                col: F.coalesce(dataset[col], F.lit(missing)) for col in cols
            })

    # DATE and TIMESTAMP columns as the format's numbers, computed by Spark:
    # collected, a timestamp would come back in Python's local time zone.
    dataset = _temporal_as_numbers(dataset)

    # Build the feature input for make_auxiliary_data.
    # Per-column inputs (feature_cols provided): pass a pandas DataFrame.
    # Multi-col transformer (e.g. Imputer): stack all inputCols into a 2-D matrix.
    # Single-tensor input: extract the assembled feature vector as numpy.
    input_names = [s.name for s in omle_model.inputs]
    matrix_cols = _named_matrix_columns(omle_model)
    if matrix_cols and all(c in dataset.columns for c in matrix_cols):
        # One matrix input whose features name DataFrame columns: those
        # columns, in its order, as float64 (a null is NaN).
        X_in = (dataset.select(matrix_cols).toPandas()
                .apply(lambda c: c.astype("float64")).to_numpy(dtype=np.float64))
    elif len(input_names) > 1 and all(c in dataset.columns for c in input_names):
        # Several model inputs, all DataFrame columns (per-column inputs, or a
        # feature vector with a GLM's offset column): mapped by name.
        X_in = dataset.select(input_names).toPandas()
    elif feature_cols:
        X_pd = dataset.select(feature_cols).toPandas()
        X_in = X_pd
    else:
        input_cols = _get_stage_cols(spark_model, "getInputCols")
        if input_cols and all(c in dataset.columns for c in input_cols):
            # Pass as pandas DataFrame so make_auxiliary_data can map columns by name.
            X_in = dataset.select(input_cols).toPandas()
        else:
            features_col = _infer_features_col(spark_model)
            if features_col not in dataset.columns:
                # _infer_features_col returns an intermediate or generic column that
                # is not in the raw input dataset.  Resolution order:
                # 1. OMLE model's declared input names (text pipelines: "text")
                # 2. Forward-walk Spark stages to find the pipeline entry column
                #    (numeric pipelines: model input is "X", actual col is "features")
                omle_cols = [s.name for s in omle_model.inputs if s.name in dataset.columns]
                if omle_cols:
                    _x_pd = dataset.select(omle_cols).toPandas()
                    features_col = ""  # signal: X_in already built
                    if len(omle_cols) == 1:
                        _first = _x_pd[omle_cols[0]].iloc[0] if len(_x_pd) > 0 else None
                        if _first is not None and hasattr(_first, "toArray"):
                            X_in = np.stack(
                                _x_pd[omle_cols[0]].apply(lambda v: v.toArray())
                            ).astype(np.float64)
                        else:
                            X_in = _x_pd
                    else:
                        X_in = _x_pd
                else:
                    stages = list(getattr(spark_model, "stages", None) or [spark_model])
                    for stage in stages:
                        for method in ("getInputCol", "getFeaturesCol"):
                            try:
                                col = getattr(stage, method)()
                                if isinstance(col, str) and col in dataset.columns:
                                    features_col = col
                                    break
                            except Exception:
                                pass
                        if features_col and features_col in dataset.columns:
                            break
                    if not features_col or features_col not in dataset.columns:
                        return

            if features_col and features_col in dataset.columns:
                try:
                    X_pd = dataset.select(features_col).toPandas()
                except Exception:
                    return
                first_val = X_pd[features_col].iloc[0] if len(X_pd) > 0 else None
                if first_val is not None and hasattr(first_val, "toArray"):
                    # Dense vector column → float64 matrix
                    X_in = np.stack(
                        X_pd[features_col].apply(lambda v: v.toArray())
                    ).astype(np.float64)
                else:
                    # Scalar or string column → pass as pandas DataFrame
                    X_in = X_pd

    # Resolve output column names via standard Has*Col mixin methods.
    pred_col    = _get_stage_col(spark_model, "getPredictionCol",    "prediction")
    prob_col    = _get_stage_col(spark_model, "getProbabilityCol",   "probability")
    raw_col     = _get_stage_col(spark_model, "getRawPredictionCol", "rawPrediction")

    # Run Spark predictions.
    if len(X_in) == 0:
        raise ValueError("No input rows available for model examples")
    transformed_pd = _temporal_as_numbers(spark_model.transform(reference_dataset)).toPandas()

    # Map Spark output columns → OMLE output spec names.
    output_map = {}
    for spec in omle_model.outputs:
        if spec.role == omle.OutputRole.PREDICTION:
            if pred_col in transformed_pd.columns:
                output_map[spec.name] = np.asarray(transformed_pd[pred_col])
        elif spec.role == omle.OutputRole.ENTITY_ID:
            # Clustering: cluster assignment stored as int32 in predictionCol.
            if pred_col in transformed_pd.columns:
                output_map[spec.name] = np.asarray(transformed_pd[pred_col], dtype=np.int32)
        elif spec.role == omle.OutputRole.PROBABILITY:
            if prob_col in transformed_pd.columns:
                output_map[spec.name] = np.stack(
                    transformed_pd[prob_col].apply(lambda v: v.toArray())
                ).astype(np.float64)
        elif spec.role == omle.OutputRole.SCORE:
            for col in (raw_col, pred_col):
                if col in transformed_pd.columns:
                    values = transformed_pd[col]
                    first = values.iloc[0] if len(values) > 0 else None
                    if first is not None and hasattr(first, "toArray"):
                        # rawPrediction, a vector per row. A binary margin
                        # declared as one column is Spark's [-d, d]: its d.
                        mat = np.stack(values.apply(lambda v: v.toArray())).astype(np.float64)
                        shape = list(spec.type.shape) if spec.type else []
                        if len(shape) == 1 and mat.shape[1] == 2:
                            mat = mat[:, 1]
                        output_map[spec.name] = mat
                    else:
                        output_map[spec.name] = np.asarray(values, dtype=np.float64)
                    break
        elif spec.role == omle.OutputRole.TRANSFORMED_VALUE:
            out_cols = _get_stage_cols(spark_model, "getOutputCols")
            if (spec.name not in transformed_pd.columns and len(out_cols) > 1
                    and all(c in transformed_pd.columns for c in out_cols)):
                # A stage with several inputCols has one output: its Spark
                # columns side by side, each vector as its own columns.
                output_map[spec.name] = np.hstack(
                    [_column_matrix(transformed_pd[c]) for c in out_cols])
                continue
            # spec.name is the Spark column; fall back to getOutputCol() for a
            # single-column transformer whose output was renamed.
            col = spec.name if spec.name in transformed_pd.columns else \
                  _get_stage_col(spark_model, "getOutputCol", "")
            if col and col in transformed_pd.columns:
                col_data  = transformed_pd[col]
                first_val = col_data.iloc[0] if len(col_data) > 0 else None
                if first_val is not None and hasattr(first_val, "toArray"):
                    # Spark DenseVector / SparseVector → float64 matrix
                    output_map[spec.name] = np.stack(
                        col_data.apply(lambda v: v.toArray())
                    ).astype(np.float64)
                elif _token_row(first_val) is not None:
                    # An array column (tokens, FPGrowth's prediction): toPandas
                    # gives each row as a numpy array; _make_output_entries pads
                    # the lists into a 2-D STRING tensor.
                    rows = [_token_row(v) or [] for v in col_data]
                    node = _association_rules_node(omle_model, spec.name)
                    if node is not None:
                        rows = _in_rule_order(node, spec.name,
                                              transformed_pd[node.inputs[0].name.value], rows)
                    output_map[spec.name] = rows
                elif isinstance(first_val, str):
                    output_map[spec.name] = col_data.tolist()
                else:
                    output_map[spec.name] = np.asarray(col_data, dtype=np.float64)

    make_auxiliary_data(
        omle_model, X_in, output_map or None,
        n_verify=n_verify, n_warmup=n_warmup, n_warmup_repeat=n_warmup_repeat,
        n_sample=n_sample, verify_atol=verify_atol, verify_rtol=verify_rtol,
        random_state=random_state,
    )


def _named_matrix_columns(omle_model: omle.OMLEModel) -> list:
    """The column names of the model's one matrix input, from its features
    (a name range expanded), or [] when it has another input or they do not
    name every column."""
    if len(omle_model.inputs) != 1:
        return []
    spec = omle_model.inputs[0]
    shape = list(spec.type.shape) if spec.type is not None else []
    if len(shape) != 2 or shape[1] <= 0:
        return []
    names = [""] * shape[1]
    for f in spec.features:
        for k, col in enumerate(f.expand_names()):
            if 0 <= f.index + k < len(names):
                names[f.index + k] = col
    return names if all(names) else []


def _column_matrix(col_data):
    """A Spark column as an [n, width] float64 matrix: a vector's entries, or the value."""
    import numpy as np
    first = col_data.iloc[0] if len(col_data) > 0 else None
    if first is not None and hasattr(first, "toArray"):
        return np.stack(col_data.apply(lambda v: v.toArray())).astype(np.float64)
    return np.asarray(col_data, dtype=np.float64).reshape(-1, 1)


def _infer_n_features(spark_model, dataset) -> int:
    """Return feature vector size (>0), 0 for scalar/string columns, or -1 when unknown."""
    best = getattr(spark_model, "bestModel", None)
    if best is not None:
        return _infer_n_features(best, dataset)
    candidates = [
        _get_stage_col(spark_model, "getFeaturesCol", ""),
        _get_stage_col(spark_model, "getInputCol", ""),
        *_get_stage_cols(spark_model, "getInputCols"),
    ]
    for col in candidates:
        if not col or col not in dataset.columns:
            continue
        try:
            first = dataset.select(col).first()
            if first and first[0] is not None:
                if hasattr(first[0], "size"):
                    return first[0].size  # DenseVector → vector width
                else:
                    return 0              # scalar or string → 1-D
        except Exception:
            pass
    return -1


def _get_stage_col(spark_model, method: str, default: str) -> str:
    """Call a Has*Col getter on the last pipeline stage that supports it.

    Walks stages in reverse so the final estimator takes precedence over
    intermediate transformers that expose the same method name.
    Falls back to calling the method on the model itself, then to *default*.
    """
    stages = getattr(spark_model, "stages", None)
    if stages:
        for stage in reversed(stages):
            try:
                val = getattr(stage, method)()
                if isinstance(val, str):
                    return val
            except Exception:
                pass
    try:
        val = getattr(spark_model, method)()
        if isinstance(val, str):
            return val
    except Exception:
        pass
    return default


def _get_stage_cols(spark_model, method: str) -> list:
    """Like _get_stage_col but for multi-valued getters (e.g. getInputCols/getOutputCols)."""
    stages = getattr(spark_model, "stages", None)
    if stages:
        for stage in reversed(stages):
            try:
                val = getattr(stage, method)()
                if isinstance(val, (list, tuple)) and val:
                    return list(val)
            except Exception:
                pass
    try:
        val = getattr(spark_model, method)()
        if isinstance(val, (list, tuple)) and val:
            return list(val)
    except Exception:
        pass
    return []


def _infer_features_col(spark_model) -> str:
    """Infer the primary input column name, preferring plural form when available."""
    # getFeaturesCol / getInputCols take precedence over the scalar getInputCol default
    col = (
        _get_stage_col(spark_model, "getFeaturesCol", "") or
        (_get_stage_cols(spark_model, "getInputCols") or [""])[0]
    )
    return col or _get_stage_col(spark_model, "getInputCol", "features")


__all__ = [
    "from_spark",
    "from_spark_live",
]
