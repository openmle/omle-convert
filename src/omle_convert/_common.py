"""Shared utilities for omle-convert converters."""

from __future__ import annotations

import re as _re
from dataclasses import dataclass, field, replace
from typing import Optional, Union

import omle
from omle.ir.enums import TaskType


def _cls_snake(cls) -> str:
    """Convert a class (or class name string) to snake_case."""
    name = cls if isinstance(cls, str) else type(cls).__name__
    s = _re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', name)
    return _re.sub(r'([a-z\d])([A-Z])', r'\1_\2', s).lower()


# ── DataFrame column info ──────────────────────────────────────────────────────

def _scalar_for_value(v) -> omle.Scalar:
    """Create a Scalar preserving the Python/NumPy type of *v*."""
    try:
        import numpy as np
        if isinstance(v, (bool, np.bool_)):
            return omle.Scalar.bool(bool(v))
        if isinstance(v, (int, np.integer)):
            return omle.Scalar.int(int(v))
        if isinstance(v, (float, np.floating)):
            return omle.Scalar.float(float(v))
    except ImportError:
        if isinstance(v, bool):
            return omle.Scalar.bool(v)
        if isinstance(v, int):
            return omle.Scalar.int(v)
        if isinstance(v, float):
            return omle.Scalar.float(v)
    return omle.Scalar.string(str(v))


def _make_discrete_domain(categories) -> omle.ValueDomain:
    """Build a ValueDomain from a list of category values of any scalar type."""
    values = [omle.DomainValue(value=_scalar_for_value(c)) for c in categories]
    return omle.ValueDomain(discrete=omle.DiscreteDomain(values=values))


def _cat_data_type(cat_dtype) -> omle.DataType:
    """Map a pandas categories Index dtype to an omle DataType."""
    import pandas as pd
    if pd.api.types.is_bool_dtype(cat_dtype):
        return omle.DataType.BOOL
    if pd.api.types.is_integer_dtype(cat_dtype):
        return omle.DataType.INT64
    if cat_dtype == "float32":
        return omle.DataType.FLOAT32
    if pd.api.types.is_float_dtype(cat_dtype):
        return omle.DataType.FLOAT64
    return omle.DataType.STRING


def str_or_null(v) -> Optional[str]:
    """A value as a string cell: None, a null (missing) string, when it is
    missing -- None, a float NaN or pandas.NA -- and str(v) otherwise.

    str() would make a missing value the text "None" or "nan", which a model
    then matches as an ordinary category.
    """
    if v is None or type(v).__name__ == "NAType":
        return None
    if not isinstance(v, str):
        try:
            if v != v:  # NaN, numpy's included
                return None
        except (TypeError, ValueError):
            pass
    return str(v)


def _token_row(v):
    """Return *v* as a list of token strings, or None when it is a scalar.

    Spark's ``toPandas()`` materialises an ArrayType column as a numpy object
    array per row, not a Python list, so an ``isinstance(v, list)`` test misses
    it and the row gets stringified with ``str()``. That produces
    ``"['hello' 'world' 'foo']"`` -- brackets, quotes and all -- which no
    downstream tokenizer or vocabulary lookup can match, so every verification
    case built from a tokenised column scored as if the row were empty.
    """
    import numpy as _np
    if v is None or isinstance(v, (str, bytes)):
        return None
    if isinstance(v, (list, tuple, _np.ndarray)):
        return [str(t) for t in v]
    return None


def _is_str_dtype(dtype) -> bool:
    """Return True if *dtype* holds strings.

    ``dtype == object`` is not sufficient: pandas 3.0 stores string columns in a
    dedicated (Arrow-backed) ``StringDtype`` rather than ``object``, so the plain
    equality check silently reports False there and a string column gets treated
    as numeric. pandas 3.0 requires Python >= 3.11, which is why this only shows
    up on the newer interpreters in the matrix.
    """
    import pandas as pd
    return pd.api.types.is_object_dtype(dtype) or isinstance(dtype, pd.StringDtype)


def _is_string_categorical(series) -> bool:
    """Return True if *series* holds string/object categories that need integer encoding."""
    import pandas as pd
    dtype = series.dtype
    if _is_str_dtype(dtype):
        return True
    if isinstance(dtype, pd.CategoricalDtype):
        if dtype.categories is None:
            return True  # unknown; assume strings
        return (_is_str_dtype(dtype.categories.dtype) or
                pd.api.types.is_string_dtype(dtype.categories.dtype))
    return False


_NOMINAL_DTYPES = frozenset({omle.DataType.STRING, omle.DataType.BYTES})


def _measure_level_for_dtype(dtype: omle.DataType) -> omle.MeasureLevel:
    if dtype == omle.DataType.BOOL:
        return omle.MeasureLevel.FLAG
    if dtype in _NOMINAL_DTYPES:
        return omle.MeasureLevel.NOMINAL
    return omle.MeasureLevel.CONTINUOUS


def _col_series_info(series) -> tuple[omle.DataType, omle.MeasureLevel, Optional[omle.ValueDomain]]:
    """Return (DataType, MeasureLevel, ValueDomain | None) for a pandas Series.

    String/object categoricals stay as STRING; numeric categoricals use the real
    category dtype with typed scalars in the ValueDomain.
    """
    import pandas as pd
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return omle.DataType.BOOL, omle.MeasureLevel.FLAG, None
    if pd.api.types.is_integer_dtype(dtype):
        return omle.DataType.INT64, omle.MeasureLevel.CONTINUOUS, None
    if dtype == "float32":
        return omle.DataType.FLOAT32, omle.MeasureLevel.CONTINUOUS, None
    if pd.api.types.is_float_dtype(dtype):
        return omle.DataType.FLOAT64, omle.MeasureLevel.CONTINUOUS, None
    if isinstance(dtype, pd.CategoricalDtype):
        measure = omle.MeasureLevel.ORDINAL if dtype.ordered else omle.MeasureLevel.NOMINAL
        if dtype.categories is not None:
            cats = list(dtype.categories)
            data_type = _cat_data_type(dtype.categories.dtype)
        else:
            cats = sorted(series.dropna().unique(), key=str)
            data_type = omle.DataType.STRING
        return data_type, measure, _make_discrete_domain(cats)
    if _is_str_dtype(dtype):
        cats = sorted(str(v) for v in series.dropna().unique())
        return omle.DataType.STRING, omle.MeasureLevel.NOMINAL, _make_discrete_domain(cats)
    return omle.DataType.FLOAT64, omle.MeasureLevel.CONTINUOUS, None


def _try_name_range(names: list[str]) -> Optional[omle.NameRange]:
    """Return a NameRange if *names* follow the pattern ``prefix+str(i)`` for i in 0..n-1, else None."""
    if not names:
        return None
    import re
    m = re.match(r'^(.*?)(\d+)$', names[0])
    if not m:
        return None
    prefix = m.group(1)
    n = len(names)
    if all(name == f"{prefix}{i}" for i, name in enumerate(names)):
        return omle.NameRange(prefix=prefix, start=0, end=n)
    return None


def make_body_tensor_value(
    data,
    base_name: str,
    tensor_entries: list,
    dtype: "omle.DataType" = None,
) -> "omle.TensorValue":
    """Create a TensorValue for a model-body parameter following OMLE_INLINE_TENSOR_LIMIT.

    Used by converters that do not have a Builder (e.g. XGBoost, LightGBM).
    - data            : array-like, already in the correct dtype
    - base_name       : unique name stem for the TensorEntry id
    - tensor_entries  : model's tensor_entries list — appended to when external ref is used
    - dtype           : omle.DataType (FLOAT32 or FLOAT64); inferred when None
    """
    import numpy as np
    try:
        import numpy as _np
        arr = _np.asarray(data)
    except Exception:
        arr = data
    flat = arr.ravel()
    n    = len(flat)

    if dtype is None:
        dtype = omle.DataType.FLOAT32 if (hasattr(arr, 'dtype') and arr.dtype == np.float32) \
                else omle.DataType.FLOAT64

    shape = list(arr.shape) if arr.ndim > 1 else [n]
    ttype = omle.TensorType(dtype=dtype, shape=shape)

    def _make_tensor(name=""):
        if dtype == omle.DataType.FLOAT32:
            return omle.Tensor(name=name, type=ttype,
                                  float32_data=[float(v) for v in flat])
        return omle.Tensor(name=name, type=ttype,
                              float64_data=[float(v) for v in flat])

    if n <= _inline_threshold():
        return omle.TensorValue(tensor=_make_tensor())

    import uuid
    tid = f"{base_name}_{uuid.uuid4().hex[:8]}"
    tensor_entries.append(omle.TensorEntry(id=tid, dense=_make_tensor(tid)))
    return omle.TensorValue(tensor_ref=omle.TensorRef(id=tid))


def _inline_threshold() -> int:
    """Return the max tensor element count for inline-in-attribute storage.

    Tensors with more elements are promoted to named tensor entries and
    referenced via TensorRef.  Override with the OMLE_INLINE_TENSOR_LIMIT
    env var (default 100).  Set to -1 to always inline.
    """
    import os
    val = os.environ.get("OMLE_INLINE_TENSOR_LIMIT")
    if val is None:
        return 100
    try:
        v = int(val)
        return v if v >= 0 else 10 ** 18  # -1 → always inline
    except (ValueError, TypeError):
        return 100


def _str_attr_with_entry(
    attr_name: str,
    base_id: str,
    strings: list[str],
) -> tuple[omle.Attribute, Optional[omle.TensorEntry]]:
    if len(strings) <= _inline_threshold():
        return omle.Attribute(name=attr_name, tensor=omle.Tensor(
            name=attr_name,
            type=omle.TensorType(dtype=omle.DataType.STRING, shape=[len(strings)]),
            string_data=list(strings),
        )), None
    entry = omle.TensorEntry(id=base_id, dense=omle.Tensor(
        name=base_id,
        type=omle.TensorType(dtype=omle.DataType.STRING, shape=[len(strings)]),
        string_data=list(strings),
    ))
    return omle.Attribute(name=attr_name, tensor_ref=omle.TensorRef(id=base_id)), entry


def _int_attr_with_entry(
    attr_name: str,
    base_id: str,
    ints: list[int],
) -> tuple[omle.Attribute, Optional[omle.TensorEntry]]:
    if len(ints) <= _inline_threshold():
        return omle.Attribute(name=attr_name, tensor=omle.Tensor(
            name=attr_name,
            type=omle.TensorType(dtype=omle.DataType.INT64, shape=[len(ints)]),
            int64_data=ints,
        )), None
    entry = omle.TensorEntry(id=base_id, dense=omle.Tensor(
        name=base_id,
        type=omle.TensorType(dtype=omle.DataType.INT64, shape=[len(ints)]),
        int64_data=ints,
    ))
    return omle.Attribute(name=attr_name, tensor_ref=omle.TensorRef(id=base_id)), entry


def _encoded_name(col: str) -> str:
    """Tensor name produced by the LabelEncode node for *col*."""
    return f"{col}_encoded"


def _ct_stub_df(ct, numeric_dtype=None):
    """Build a 1-row stub DataFrame from a fitted ColumnTransformer.

    OrdinalEncoder columns get CategoricalDtype with the fitted categories.
    All other transformer/passthrough columns get *numeric_dtype* (float32 if None).
    Column order follows ct.feature_names_in_ (original fit order).
    Returns None when pandas is not available.
    """
    try:
        import numpy as np
        import pandas as pd
    except ImportError:
        return None

    if numeric_dtype is None:
        numeric_dtype = np.float32

    col_dtypes: dict = {}
    col_index: Optional[list] = list(ct.feature_names_in_) if hasattr(ct, "feature_names_in_") else None

    for step_name, transformer, columns in ct.transformers_:
        if step_name == "remainder":
            if transformer == "drop":
                continue
            for c in columns:
                col = col_index[c] if (isinstance(c, int) and col_index is not None) else str(c)
                col_dtypes[col] = numeric_dtype
        else:
            col_names: list = []
            for c in columns:
                col_names.append(col_index[c] if (isinstance(c, int) and col_index is not None) else str(c))
            if hasattr(transformer, "categories_"):
                for i, col in enumerate(col_names):
                    cats = [str(cat) for cat in transformer.categories_[i]]
                    col_dtypes[col] = pd.CategoricalDtype(categories=cats, ordered=False)
            else:
                for col in col_names:
                    col_dtypes[col] = numeric_dtype

    ordered_cols = (
        [c for c in col_index if c in col_dtypes]
        if col_index is not None
        else list(col_dtypes.keys())
    )

    data: dict = {}
    for col in ordered_cols:
        dtype = col_dtypes[col]
        if isinstance(dtype, pd.CategoricalDtype):
            cats = list(dtype.categories) if dtype.categories is not None else [""]
            data[col] = pd.Categorical([cats[0]], dtype=dtype)
        else:
            data[col] = np.array([0.0], dtype=dtype)

    return pd.DataFrame(data)


def _extract_pipeline_steps(model):
    """If *model* is a sklearn Pipeline return (ColumnTransformer_or_None, final_estimator).

    Walks the pipeline steps (all but last) looking for the first ColumnTransformer.
    Returns (None, model) when *model* is not a Pipeline.
    """
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
    except ImportError:
        return None, model
    if not isinstance(model, Pipeline):
        return None, model
    ct = None
    for _, step in model.steps[:-1]:
        if isinstance(step, ColumnTransformer):
            ct = step
            break
    return ct, model.steps[-1][1]


def make_label_encode_nodes_from_ct(
    ct,
    df=None,
) -> tuple[list[omle.Node], list[tuple[str, str]], list[omle.NodeInput], list[omle.TensorEntry]]:
    """Build LabelEncode nodes from a fitted ColumnTransformer.

    Returns ``(label_encode_nodes, ct_output_cols, ensemble_inputs, tensor_entries)`` where:
    - *ct_output_cols* is individual ``(col_name, col_name)`` pairs in CT output order,
      used to derive ``feat_names`` for tree feature-index mapping and schema.
    - *ensemble_inputs* is the model node's inputs: one ``NodeInput`` per OE step (the
      encoded matrix) plus one per passthrough column — no TakeSlots needed.
    """
    label_encode_nodes: list[omle.Node] = []
    ct_output_cols: list[tuple[str, str]] = []
    ensemble_inputs: list[omle.NodeInput] = []
    tensor_entries: list[omle.TensorEntry] = []

    col_index: Optional[list[str]] = None
    if hasattr(ct, "feature_names_in_"):
        col_index = list(ct.feature_names_in_)
    elif df is not None:
        col_index = list(df.columns)

    for step_name, transformer, columns in ct.transformers_:
        if step_name == "remainder":
            if transformer == "drop":
                continue
            for c in columns:
                # sklearn < 1.7 stores remainder cols as int indices; >= 1.7 as names
                if isinstance(c, int):
                    col = col_index[c] if col_index is not None else str(c)
                else:
                    col = str(c)
                ct_output_cols.append((col, col))
                ensemble_inputs.append(omle.NodeInput(name=col))
        else:
            col_names: list[str] = []
            for c in columns:
                if isinstance(c, int):
                    col_names.append(col_index[c] if col_index is not None else str(c))
                else:
                    col_names.append(str(c))

            if hasattr(transformer, "categories_"):
                all_cats: list[str] = []
                offsets: list[int] = [0]
                for i, _col in enumerate(col_names):
                    cats = [str(c) for c in transformer.categories_[i]]
                    all_cats.extend(cats)
                    offsets.append(offsets[-1] + len(cats))
                cats_attr, cats_entry = _str_attr_with_entry(
                    "categories", f"{step_name}_cats", all_cats)
                off_attr, off_entry = _int_attr_with_entry(
                    "category_offsets", f"{step_name}_cat_offsets", offsets)
                if cats_entry:
                    tensor_entries.append(cats_entry)
                if off_entry:
                    tensor_entries.append(off_entry)
                n_cols = len(col_names)
                encoded_matrix = f"{step_name}_encoded"
                matrix_type = omle.TensorType(dtype=omle.DataType.INT64, shape=[-1, n_cols])
                node_name = f"{step_name}_{_cls_snake(transformer)}"
                label_encode_nodes.append(omle.Node(
                    name=node_name,
                    domain="omle.feature",
                    op="OrdinalEncoder",
                    inputs=[omle.NodeInput(name=col) for col in col_names],
                    outputs=[omle.NodeOutput(name=encoded_matrix, type=matrix_type)],
                    attributes=[cats_attr, off_attr],
                ))
                for col in col_names:
                    ct_output_cols.append((col, col))
                ensemble_inputs.append(omle.NodeInput(name=encoded_matrix))
            else:
                for col in col_names:
                    ct_output_cols.append((col, col))
                    ensemble_inputs.append(omle.NodeInput(name=col))

    return label_encode_nodes, ct_output_cols, ensemble_inputs, tensor_entries


def make_label_encode_nodes(df) -> tuple[list[omle.Node], list[omle.TensorEntry]]:
    """Return one LabelEncoder node for all string-categorical columns in *df*.

    The node accepts all string-cat columns as inputs and produces a single
    ``[N, F]`` encoded matrix ``label_encoded``.  Downstream model operators
    receive the matrix directly — no TakeSlots splitting needed.
    Returns empty lists when *df* is None or has no string-categorical columns.
    """
    if df is None:
        return [], []
    import pandas as pd
    col_list: list[str] = []
    all_labels: list[str] = []
    offsets: list[int] = [0]
    for col in df.columns:
        series = df[col]
        if not _is_string_categorical(series):
            continue
        dtype = series.dtype
        if isinstance(dtype, pd.CategoricalDtype) and dtype.categories is not None:
            cats = [str(c) for c in dtype.categories]
        else:
            cats = sorted(str(v) for v in series.dropna().unique())
        col_list.append(str(col))
        all_labels.extend(cats)
        offsets.append(offsets[-1] + len(cats))

    if not col_list:
        return [], []

    labels_attr, labels_entry = _str_attr_with_entry(
        "labels", "label_encode_labels", all_labels)
    off_attr, off_entry = _int_attr_with_entry(
        "label_offsets", "label_encode_offsets", offsets)
    tensor_entries: list[omle.TensorEntry] = []
    if labels_entry:
        tensor_entries.append(labels_entry)
    if off_entry:
        tensor_entries.append(off_entry)

    n_cols = len(col_list)
    encoded_matrix = "label_encoded"
    matrix_type = omle.TensorType(dtype=omle.DataType.INT64, shape=[-1, n_cols])
    nodes: list[omle.Node] = [omle.Node(
        name="label_encoder",
        domain="omle.feature",
        op="LabelEncoder",
        inputs=[omle.NodeInput(name=col) for col in col_list],
        outputs=[omle.NodeOutput(name=encoded_matrix, type=matrix_type)],
        attributes=[labels_attr, off_attr],
    )]
    return nodes, tensor_entries


def df_column_info(df) -> list[tuple[str, omle.DataType, omle.MeasureLevel, Optional[omle.ValueDomain]]]:
    """Return [(col_name, DataType, MeasureLevel, ValueDomain|None)] for each column of *df*."""
    return [(str(col), *_col_series_info(df[col])) for col in df.columns]


def _df_uniform_dtype(df) -> Optional[omle.DataType]:
    """Return the shared DataType if all df columns share the same non-STRING dtype, else None."""
    col_info = df_column_info(df)
    if not col_info:
        return None
    dtypes = {dtype for _, dtype, _, _ in col_info}
    if len(dtypes) != 1:
        return None
    dtype = next(iter(dtypes))
    if dtype == omle.DataType.STRING:
        return None
    return dtype


# ── Input / schema builders ───────────────────────────────────────────────────

def make_feature_index(feature_names: list[str]) -> dict[str, int]:
    """Map feature name → 0-based column index."""
    return {name: i for i, name in enumerate(feature_names)}


def make_metadata(
    framework: str,
    framework_version: str,
    model_name: str = "",
    doc_string: str = "",
    version: str = "",
    timestamp: str = "",
    copyright: str = "",
) -> omle.ModelMetadata:
    from datetime import datetime, timezone
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    sf = omle.SourceFramework(name=framework, version=framework_version)
    return omle.ModelMetadata(
        format_version=omle.FORMAT_VERSION,
        name=model_name or framework.lower().replace(" ", "_") + "_model",
        version=version,
        timestamp=ts,
        producer="omle-convert",
        producer_version=_producer_version(),
        source_frameworks=[sf],
        doc_string=doc_string,
        copyright=copyright,
    )


def numpy_input_dtype(X) -> Optional[omle.DataType]:
    """Return the OMLE DataType matching a numpy array's dtype; None for non-numpy."""
    try:
        import numpy as np
        if isinstance(X, np.ndarray):
            if X.dtype == np.float32:
                return omle.DataType.FLOAT32
            if X.dtype == np.float64:
                return omle.DataType.FLOAT64
    except ImportError:
        pass
    return None


def make_input_spec(
    n_features: int,
    feature_names: list[str],
    feature_dtype: omle.DataType = omle.DataType.FLOAT32,
    input_dtype: Optional[omle.DataType] = None,
) -> omle.InputSpec:
    """Single-tensor input spec (no DataFrame)."""
    return make_input_specs(feature_names, feature_dtype=feature_dtype,
                            input_dtype=input_dtype)[0]


def make_input_specs(
    feature_names: list[str],
    df=None,
    feature_dtype: omle.DataType = omle.DataType.FLOAT32,
    input_dtype: Optional[omle.DataType] = None,
) -> list[omle.InputSpec]:
    """Return per-column InputSpecs when *df* is a DataFrame, else a single 'X' tensor.

    An InputSpec's dtype is the data the model takes: the training data's
    dtype, as the sample *df* or *input_dtype* (the sample array's dtype) shows
    it. A consumer converts supplied data to it. Without sample data the
    framework's own precision, *feature_dtype*, stands in. The precision the
    model computes in is the graph's (see widen_inputs).
    """
    if df is not None:
        uniform = _df_uniform_dtype(df)
        if uniform is not None:
            return [omle.InputSpec(
                name="X",
                type=omle.TensorType(dtype=uniform, shape=[-1, len(df.columns)]),
            )]
        col_info = df_column_info(df)
        return [
            omle.InputSpec(
                name=name,
                type=omle.TensorType(dtype=dtype, shape=[-1]),
            )
            for name, dtype, _, _domain in col_info
        ]
    n = len(feature_names)
    spec_dtype = input_dtype if input_dtype is not None else feature_dtype
    return [omle.InputSpec(
        name="X",
        type=omle.TensorType(dtype=spec_dtype, shape=[-1, n]),
    )]


def make_node_inputs(feature_names: list[str], df=None) -> list[omle.NodeInput]:
    """Return per-column NodeInputs when *df* is a DataFrame, else a single 'X'.

    All string-categorical columns are encoded together into a single ``label_encoded``
    matrix by the upstream LabelEncoder node; one ``NodeInput`` is emitted at the
    position of the first string-cat column, and subsequent string-cat columns are
    skipped (covered by the matrix columns).  Non-string-cat columns use their name.
    """
    if df is not None:
        if _df_uniform_dtype(df) is not None:
            return [omle.NodeInput(name="X")]
        inputs = []
        matrix_added = False
        for col in df.columns:
            if _is_string_categorical(df[col]):
                if not matrix_added:
                    inputs.append(omle.NodeInput(name="label_encoded"))
                    matrix_added = True
            else:
                inputs.append(omle.NodeInput(name=str(col)))
        return inputs
    return [omle.NodeInput(name="X")]


def make_output_specs(
    task: TaskType,
    n_classes: int = 2,
    dtype: omle.DataType = omle.DataType.FLOAT64,
) -> list[omle.OutputSpec]:
    if task == TaskType.REGRESSION:
        return [omle.OutputSpec(
            name="y_pred",
            role=omle.OutputRole.PREDICTION,
            type=omle.TensorType(dtype=dtype, shape=[-1]),
        )]
    if task == TaskType.CLUSTERING:
        return [omle.OutputSpec(
            name="cluster_id",
            role=omle.OutputRole.ENTITY_ID,
            type=omle.TensorType(dtype=omle.DataType.INT32, shape=[-1]),
        )]
    if task == TaskType.ANOMALY_DETECTION:
        return [omle.OutputSpec(
            name="anomaly_score",
            role=omle.OutputRole.SCORE,
            type=omle.TensorType(dtype=dtype, shape=[-1]),
        )]
    prob_shape = [-1, 2] if task == TaskType.BINARY else [-1, n_classes]
    return [
        omle.OutputSpec(
            name="y_pred",
            role=omle.OutputRole.PREDICTION,
            type=omle.TensorType(dtype=omle.DataType.INT64, shape=[-1]),
        ),
        omle.OutputSpec(
            name="y_prob",
            role=omle.OutputRole.PROBABILITY,
            type=omle.TensorType(dtype=dtype, shape=prob_shape),
        ),
    ]


def _dtype_for_class_labels(class_labels: list) -> omle.DataType:
    """Return the omle DataType that matches the Python type of the class labels."""
    if not class_labels:
        return omle.DataType.INT64
    first = class_labels[0]
    try:
        import numpy as np
        if isinstance(first, (bool, np.bool_)):
            return omle.DataType.BOOL
        if isinstance(first, (int, np.integer)):
            return omle.DataType.INT64
        if isinstance(first, (float, np.floating)):
            return omle.DataType.FLOAT64
    except ImportError:
        if isinstance(first, bool):
            return omle.DataType.BOOL
        if isinstance(first, int):
            return omle.DataType.INT64
        if isinstance(first, float):
            return omle.DataType.FLOAT64
    return omle.DataType.STRING


_FLOAT_DTYPES = frozenset({omle.DataType.FLOAT32, omle.DataType.FLOAT64})


def _Src(source: str, feature: omle.Feature) -> tuple[str, omle.Feature]:
    return (source, feature)


@dataclass
class ConverterSchema:
    """A model's features, each with the input it belongs to, and its targets.

    The converters build this before the model exists; attach_schema then puts
    each feature on its input (InputSpec.features) and the targets on the model.
    features and sources are parallel: sources[i] is the input features[i]
    describes.
    """

    features: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    targets: list = field(default_factory=list)


def attach_schema(model: omle.OMLEModel, schema: Optional[ConverterSchema]) -> omle.OMLEModel:
    """Put schema's features on their inputs and its targets on model.

    The feature of an [N] input carries no name (it is the input's); a feature
    type equal to its input's is left out; and a discrete domain, which the
    converters take from the training values, documents them rather than
    rejecting others (INVALID_AS_IS): the model's own encoders decide what an
    unseen value becomes.
    """
    if schema is None:
        return model
    model.targets = list(schema.targets)
    inputs = {i.name: i for i in model.inputs}
    for feat, src in zip(schema.features, schema.sources, strict=True):
        spec = inputs.get(src)
        if spec is None:
            continue
        column = spec.type is None or len(spec.type.shape) <= 1
        if column:
            feat = replace(feat, name=None, range=None, index=0)
        if feat.domain is not None and feat.domain.discrete is not None:
            feat = replace(feat, invalid_value_policy=omle.InvalidValuePolicy.INVALID_AS_IS)
        spec.features.append(feat)
    return model


def make_model_schema(
    feature_names: list[str],
    task: TaskType,
    target_name: str = "y",
    class_labels: Optional[list] = None,
    df=None,
    target_dtype: omle.DataType = omle.DataType.FLOAT64,
    feature_dtype: omle.DataType = omle.DataType.FLOAT32,
    per_feature_inputs: bool = False,
    no_targets: bool = False,
) -> "ConverterSchema":
    """Build the features and targets for a model (see ConverterSchema).

    A feature has its input's type (Feature has no type of its own);
    *feature_dtype* only picks the measure level of float columns.
    """
    if df is not None:
        col_info = df_column_info(df)
        uniform = _df_uniform_dtype(df)
        if uniform is not None:
            col_names = [name for name, *_ in col_info]
            nr = _try_name_range(col_names)
            measure = _measure_level_for_dtype(feature_dtype)
            if nr is not None:
                features = [_Src("X", omle.Feature(
                    range=nr,
                    index=0,
                    measure_level=measure,
                ))]
            else:
                features = [
                    _Src("X", omle.Feature(
                        name=name,
                        index=i,
                        measure_level=measure,
                    ))
                    for i, (name, *_) in enumerate(col_info)
                ]
        else:
            features = [
                _Src(name, omle.Feature(
                    name=name,
                    measure_level=measure,
                    domain=domain,
                ))
                for name, dtype, measure, domain in col_info
            ]
    else:
        measure = _measure_level_for_dtype(feature_dtype)
        if per_feature_inputs:
            features = [
                _Src(name, omle.Feature(
                    name=name,
                    measure_level=measure,
                ))
                for name in feature_names
            ]
        else:
            nr = _try_name_range(feature_names)
            if nr is not None:
                features = [_Src("X", omle.Feature(
                    range=nr,
                    index=0,
                    measure_level=measure,
                ))]
            else:
                features = [
                    _Src("X", omle.Feature(
                        name=name,
                        index=i,
                        measure_level=measure,
                    ))
                    for i, name in enumerate(feature_names)
                ]

    if no_targets:
        targets = []
    elif task in (TaskType.ANOMALY_DETECTION, TaskType.CLUSTERING):
        targets = []  # unsupervised — no label column
    elif task == TaskType.REGRESSION:
        targets = [omle.Target(
            name=target_name,
            kind=omle.TargetKind.REGRESSION,
            type=omle.TensorType(dtype=target_dtype, shape=[-1]),
        )]
    elif task == TaskType.BINARY:
        raw = class_labels or [0, 1]
        targets = [omle.Target(
            name=target_name,
            kind=omle.TargetKind.BINARY,
            type=omle.TensorType(dtype=_dtype_for_class_labels(raw), shape=[-1]),
            class_labels=[_scalar_for_value(c) for c in raw],
        )]
    else:
        raw = class_labels or list(range(2))
        targets = [omle.Target(
            name=target_name,
            kind=omle.TargetKind.MULTICLASS,
            type=omle.TensorType(dtype=_dtype_for_class_labels(raw), shape=[-1]),
            class_labels=[_scalar_for_value(c) for c in raw],
        )]

    return ConverterSchema(features=[f for _, f in features],
                           sources=[src for src, _ in features], targets=targets)


# Operator-set versions come from omle's registry, which is where they are
# declared (registries/*/namespaces/*.json). The table this replaced repeated
# them here, so bumping a namespace in the registry silently kept writing the
# old version into every converted model.
def _producer_version() -> str:
    """This package's version, for ModelMetadata.producer_version.

    Read from installed metadata rather than written down here: a literal is
    correct only until the next release, and then every model it stamps claims
    a version that never produced it. Falls back to the generated _version.py,
    then to empty — a descriptive field is not worth an import error over.
    """
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            return version("omle-convert")
        except PackageNotFoundError:
            pass
    except ImportError:
        pass
    try:
        from omle_convert._version import version as v  # type: ignore
        return str(v)
    except Exception:
        return ""


def _namespace_version(ns: str) -> str:
    """The registry version of *ns*; a vendor namespace with no registry entry
    gets the format's MAJOR.MINOR rather than a stale literal."""
    from omle.registry import namespace_versions
    found = namespace_versions().get(ns)
    if found:
        return found
    return ".".join(omle.FORMAT_VERSION.split(".")[:2])


def make_operator_imports(nodes: list[omle.Node]) -> list[omle.NamespaceImport]:
    """Return one NamespaceImport per distinct node domain, in stable order."""
    seen: dict[str, str] = {}
    for node in nodes:
        ns = node.domain
        if ns and ns not in seen:
            seen[ns] = _namespace_version(ns)
    return [omle.NamespaceImport(namespace=ns, version=ver) for ns, ver in seen.items()]


def make_node_outputs(
    task: TaskType,
    n_classes: int = 0,
    dtype: omle.DataType = omle.DataType.FLOAT64,
) -> list[omle.NodeOutput]:
    """Return typed NodeOutput list for an estimator node.

    ``n_classes=0`` means unknown; the probability shape dimension is set to
    ``-1`` (dynamic).  Pass the actual class count for a precise annotation.
    """
    if task == TaskType.REGRESSION:
        return [omle.NodeOutput(
            name="y_pred", role=omle.OutputRole.PREDICTION,
            type=omle.TensorType(dtype=dtype, shape=[-1]),
        )]
    if task == TaskType.CLUSTERING:
        return [omle.NodeOutput(
            name="cluster_id", role=omle.OutputRole.ENTITY_ID,
            type=omle.TensorType(dtype=omle.DataType.INT32, shape=[-1]),
        )]
    if task == TaskType.ANOMALY_DETECTION:
        return [omle.NodeOutput(
            name="anomaly_score", role=omle.OutputRole.SCORE,
            type=omle.TensorType(dtype=dtype, shape=[-1]),
        )]
    # Classification (binary or multiclass)
    n = n_classes if n_classes > 0 else -1
    prob_shape = [-1, 2] if task == TaskType.BINARY else [-1, n]
    return [
        omle.NodeOutput(
            name="y_pred", role=omle.OutputRole.PREDICTION,
            type=omle.TensorType(dtype=omle.DataType.INT64, shape=[-1]),
        ),
        omle.NodeOutput(
            name="y_prob", role=omle.OutputRole.PROBABILITY,
            type=omle.TensorType(dtype=dtype, shape=prob_shape),
        ),
    ]


# ── Auxiliary data (verification / warmup / sample inputs) ────────────────────

def _make_input_entries(
    prefix: str,
    model: omle.OMLEModel,
    X,
    indices,
) -> tuple[list[omle.TensorEntry], list[omle.TensorRef]]:
    """Build TensorEntry+TensorRef for each model input for the given row indices."""
    import numpy as np
    indices = list(indices)
    try:
        import pandas as pd
        _is_df = isinstance(X, pd.DataFrame)
    except ImportError:
        _is_df = False

    n_rows = len(indices)
    entries: list[omle.TensorEntry] = []
    refs: list[omle.TensorRef] = []

    def _is_single_flat(spec) -> bool:
        """True when the spec should be stored as a single tensor (2-D matrix or 1-D string).

        STRING inputs are always flat (one value or sequence per row) regardless
        of shape rank, so they share the single-tensor branch where _to_str handles
        list-of-tokens → space-joined and shape is [n_rows], not [n_rows, 1].
        """
        if spec.type is None:
            return True
        if spec.type.dtype == omle.DataType.STRING:
            return True
        return len(spec.type.shape) != 1

    def _spec_dtype(spec) -> omle.DataType:
        """Return the declared numeric dtype of a spec, defaulting to FLOAT32."""
        if spec.type is not None and spec.type.dtype in (
            omle.DataType.FLOAT64, omle.DataType.INT64, omle.DataType.INT32,
        ):
            return spec.type.dtype
        return omle.DataType.FLOAT32

    def _numeric_tensor(name: str, arr: "np.ndarray", dtype: omle.DataType) -> "omle.Tensor":
        """Build a numeric Tensor using the field that matches dtype."""
        shape = list(arr.shape)
        if dtype == omle.DataType.FLOAT64:
            return omle.Tensor(name=name, float64_data=arr.astype(np.float64).ravel().tolist(),
                                  type=omle.TensorType(dtype=dtype, shape=shape))
        if dtype == omle.DataType.INT64:
            return omle.Tensor(name=name, int64_data=arr.astype(np.int64).ravel().tolist(),
                                  type=omle.TensorType(dtype=dtype, shape=shape))
        if dtype == omle.DataType.INT32:
            return omle.Tensor(name=name, int32_data=arr.astype(np.int32).ravel().tolist(),
                                  type=omle.TensorType(dtype=dtype, shape=shape))
        return omle.Tensor(name=name, float32_data=arr.astype(np.float32).ravel().tolist(),
                              type=omle.TensorType(dtype=omle.DataType.FLOAT32, shape=shape))

    if _is_df:
        chunk = X.iloc[indices]
        single_flat = len(model.inputs) == 1 and _is_single_flat(model.inputs[0])
        if single_flat:
            in_name = model.inputs[0].name
            # String/object column (e.g. StringIndexer input) → STRING tensor
            if in_name in chunk.columns and _is_str_dtype(chunk[in_name].dtype):
                series = chunk[in_name]
                te_id = f"{prefix}_{in_name}"
                rows_in = series.tolist()
                first_in = rows_in[0] if rows_in else None
                if _token_row(first_in) is not None:
                    # Token list input (e.g. Word2Vec): pad to max length → 2-D STRING tensor.
                    rows_tok = [_token_row(r) or [] for r in rows_in]
                    max_len = max((len(r) for r in rows_tok), default=0)
                    flat = [t for row in rows_tok
                            for t in (row + [""] * (max_len - len(row)))]
                    in_shape = [n_rows, max_len]
                else:
                    # Scalar string input (e.g. Tokenizer sentence column).
                    flat = [str_or_null(v) for v in rows_in]
                    in_shape = [n_rows]
                tensor = omle.Tensor(
                    name=in_name,
                    string_data=flat,
                    type=omle.TensorType(dtype=omle.DataType.STRING, shape=in_shape),
                )
                entries.append(omle.TensorEntry(id=te_id, dense=tensor))
                refs.append(omle.TensorRef(id=te_id))
            else:
                dt  = _spec_dtype(model.inputs[0])
                arr = chunk.to_numpy(dtype=np.float64 if dt == omle.DataType.FLOAT64 else np.float32)
                te_id = f"{prefix}_{in_name}"
                entries.append(omle.TensorEntry(id=te_id, dense=_numeric_tensor(in_name, arr, dt)))
                refs.append(omle.TensorRef(id=te_id))
        else:
            for spec in model.inputs:
                col = spec.name
                if col not in chunk.columns:
                    continue
                te_id = f"{prefix}_{col}"
                series = chunk[col]
                first  = series.iloc[0] if len(series) else None
                # A vector column (a Spark feature vector) is object-typed too.
                is_vec = first is not None and (hasattr(first, "toArray")
                                                or isinstance(first, (list, np.ndarray)))
                is_str = (spec.type is not None and spec.type.dtype == omle.DataType.STRING) \
                         or (_is_str_dtype(series.dtype) and not is_vec)
                if is_str:
                    rows_in = series.tolist()
                    first_in = rows_in[0] if rows_in else None
                    if _token_row(first_in) is not None:
                        # Token list column: pad to a rectangular [n, max_len].
                        rows_tok = [_token_row(r) or [] for r in rows_in]
                        max_len = max((len(r) for r in rows_tok), default=0)
                        flat = [t for row in rows_tok
                                for t in (row + [""] * (max_len - len(row)))]
                        col_shape = [n_rows, max_len]
                    else:
                        flat = [str_or_null(v) for v in rows_in]
                        col_shape = [n_rows, 1]
                    tensor = omle.Tensor(
                        name=col,
                        string_data=flat,
                        type=omle.TensorType(dtype=omle.DataType.STRING, shape=col_shape),
                    )
                else:
                    dt     = _spec_dtype(spec)
                    if is_vec:
                        arr = np.stack([np.asarray(v.toArray() if hasattr(v, "toArray") else v,
                                                   dtype=np.float64) for v in series])
                    else:
                        arr = series.to_numpy()[:, np.newaxis]
                    tensor = _numeric_tensor(col, arr, dt)
                entries.append(omle.TensorEntry(id=te_id, dense=tensor))
                refs.append(omle.TensorRef(id=te_id))
    else:
        dt0 = _spec_dtype(model.inputs[0]) if model.inputs else omle.DataType.FLOAT32
        np_dtype = np.float64 if dt0 == omle.DataType.FLOAT64 else np.float32
        arr = np.asarray(X, dtype=np_dtype)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        chunk = arr[indices]
        single_flat = len(model.inputs) == 1 and _is_single_flat(model.inputs[0])
        if single_flat:
            in_name = model.inputs[0].name
            te_id   = f"{prefix}_{in_name}"
            entries.append(omle.TensorEntry(id=te_id, dense=_numeric_tensor(in_name, chunk, dt0)))
            refs.append(omle.TensorRef(id=te_id))
        else:
            n_cols = chunk.shape[1]
            for i, spec in enumerate(model.inputs):
                col   = spec.name
                te_id = f"{prefix}_{col}"
                dt    = _spec_dtype(spec)
                col_arr = chunk[:, i:i+1] if i < n_cols else np.zeros((n_rows, 1), dtype=np_dtype)
                entries.append(omle.TensorEntry(id=te_id, dense=_numeric_tensor(col, col_arr, dt)))
                refs.append(omle.TensorRef(id=te_id))

    return entries, refs


def _make_output_entries(
    prefix: str,
    model: omle.OMLEModel,
    output_map: dict,
    indices,
) -> tuple[list[omle.TensorEntry], list[omle.TensorRef]]:
    """Build TensorEntry+TensorRef for expected outputs for the given row indices."""
    import numpy as np
    indices = list(indices)
    entries: list[omle.TensorEntry] = []
    refs: list[omle.TensorRef] = []
    for spec in model.outputs:
        name = spec.name
        if name not in output_map:
            continue
        spec_dtype = spec.type.dtype if spec.type else omle.DataType.FLOAT64
        raw = output_map[name]
        te_id = f"{prefix}_{name}"
        # String / sequence outputs: each element is a str or list-of-str.
        if spec_dtype == omle.DataType.STRING or (
            hasattr(raw, "dtype") and _is_str_dtype(raw.dtype)
        ) or (
            isinstance(raw, list) and raw and isinstance(raw[0], (str, list))
        ):
            rows = [raw[i] for i in indices]
            n_r = len(rows)
            if rows and isinstance(rows[0], list):
                # Array output (e.g. Tokenizer tokens): pad with "" to the
                # declared width (AssociationRules' [N, K]), or else to the
                # longest row → 2-D STRING tensor.
                max_len = max((len(r) for r in rows), default=0)
                declared = spec.type.shape[-1] if spec.type and len(spec.type.shape) == 2 else -1
                if declared > 0:
                    if max_len > declared:
                        raise ValueError(
                            f"expected output {name!r} has a row of {max_len} values, "
                            f"wider than its declared {declared}")
                    max_len = declared
                flat = [str(t) for row in rows for t in (row + [""] * (max_len - len(row)))]
                shape = [n_r, max_len]
            else:
                # Scalar string output → 1-D STRING tensor.
                flat = [str(row) for row in rows]
                shape = [n_r]
            tensor = omle.Tensor(
                name=name,
                string_data=flat,
                type=omle.TensorType(dtype=omle.DataType.STRING, shape=shape),
            )
            entries.append(omle.TensorEntry(id=te_id, dense=tensor))
            refs.append(omle.TensorRef(id=te_id))
            continue
        arr = np.asarray(raw)
        arr = arr[indices]
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        n_r, n_c = arr.shape
        if spec_dtype == omle.DataType.FLOAT32:
            tensor = omle.Tensor(
                name=name,
                float32_data=arr.astype(np.float32).ravel().tolist(),
                type=omle.TensorType(dtype=omle.DataType.FLOAT32, shape=[n_r, n_c]),
            )
        elif spec_dtype == omle.DataType.INT32:
            tensor = omle.Tensor(
                name=name,
                int32_data=arr.astype(np.int32).ravel().tolist(),
                type=omle.TensorType(dtype=omle.DataType.INT32, shape=[n_r, n_c]),
            )
        elif spec_dtype == omle.DataType.INT64:
            tensor = omle.Tensor(
                name=name,
                int64_data=arr.astype(np.int64).ravel().tolist(),
                type=omle.TensorType(dtype=omle.DataType.INT64, shape=[n_r, n_c]),
            )
        else:
            tensor = omle.Tensor(
                name=name,
                float64_data=arr.astype(np.float64).ravel().tolist(),
                type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[n_r, n_c]),
            )
        entries.append(omle.TensorEntry(id=te_id, dense=tensor))
        refs.append(omle.TensorRef(id=te_id))
    return entries, refs


def make_auxiliary_data(
    model: omle.OMLEModel,
    X,
    output_map: Optional[dict],
    n_verify: Union[int, float] = 10,
    n_warmup: Union[int, float] = 10,
    n_warmup_repeat: int = 3,
    n_sample: int = 3,
    verify_atol: float = 1e-4,
    verify_rtol: float = 1e-4,
    random_state: Optional[int] = None,
) -> None:
    """Populate model.tensor_entries, .verification, .warmup, .sample_inputs in-place.

    ``n_verify`` and ``n_warmup`` accept either an ``int`` (absolute row count) or a
    ``float`` in ``(0.0, 1.0]`` (fraction of ``len(X)``).  ``0`` / ``0.0`` skips the
    corresponding section.  ``n_sample`` is always an absolute int count.

    When ``n_verify == n_warmup`` both sections share the same batch TensorEntry,
    avoiding duplicate storage.  ``random_state`` controls row selection: ``None``
    uses the first N rows; an integer seeds a reproducible random draw.
    """
    import numpy as np

    from omle.ir.verification import (
        ModelVerification,
        NumericTolerance,
        RuntimeWarmup,
        SampleInputCase,
        SampleInputSet,
        VerificationCase,
        WarmupCase,
    )
    N = len(X)
    all_entries: list[omle.TensorEntry] = []

    def _resolve(n_need: Union[int, float]) -> int:
        if isinstance(n_need, float):
            return max(1, round(N * n_need)) if n_need > 0.0 else 0
        return int(n_need)

    def _pick(n_need: Union[int, float]) -> list[int]:
        n = min(_resolve(n_need), N)
        if n <= 0:
            return []
        if random_state is None:
            return list(range(n))
        rng = np.random.default_rng(random_state)
        return sorted(int(i) for i in rng.choice(N, n, replace=False))

    verification = None
    warmup = None
    share_batch = (n_verify == n_warmup and n_verify > 0)

    if share_batch:
        batch_idx = _pick(n_verify)
        n = len(batch_idx)
        in_e, in_r = _make_input_entries("batch", model, X, batch_idx)
        all_entries.extend(in_e)
        if output_map is not None:
            out_e, out_r = _make_output_entries("batch", model, output_map, batch_idx)
            all_entries.extend(out_e)
            verification = ModelVerification(
                cases=[VerificationCase(
                    inputs=in_r,
                    expected_outputs=out_r,
                    description=f"{n} rows",
                )],
                tolerance=NumericTolerance(
                    atol=omle.Scalar(float_value=float(verify_atol)),
                    rtol=omle.Scalar(float_value=float(verify_rtol)),
                ),
            )
        warmup = RuntimeWarmup(cases=[WarmupCase(
            inputs=in_r,
            repeat=n_warmup_repeat,
            description=f"{n} rows × {n_warmup_repeat}",
        )])
    else:
        if n_verify > 0 and output_map is not None:
            verify_idx = _pick(n_verify)
            n = len(verify_idx)
            in_e, in_r = _make_input_entries("verify", model, X, verify_idx)
            out_e, out_r = _make_output_entries("verify", model, output_map, verify_idx)
            all_entries.extend(in_e)
            all_entries.extend(out_e)
            verification = ModelVerification(
                cases=[VerificationCase(
                    inputs=in_r,
                    expected_outputs=out_r,
                    description=f"{n} rows",
                )],
                tolerance=NumericTolerance(
                    atol=omle.Scalar(float_value=float(verify_atol)),
                    rtol=omle.Scalar(float_value=float(verify_rtol)),
                ),
            )
        if n_warmup > 0:
            warmup_idx = _pick(n_warmup)
            n = len(warmup_idx)
            in_e, in_r = _make_input_entries("warmup", model, X, warmup_idx)
            all_entries.extend(in_e)
            warmup = RuntimeWarmup(cases=[WarmupCase(
                inputs=in_r,
                repeat=n_warmup_repeat,
                description=f"{n} rows × {n_warmup_repeat}",
            )])

    sample_inputs = None
    if n_sample > 0:
        sample_idx = _pick(n_sample)
        cases = []
        for i, row_i in enumerate(sample_idx):
            in_e, in_r = _make_input_entries(f"sample_{i}", model, X, [row_i])
            all_entries.extend(in_e)
            cases.append(SampleInputCase(inputs=in_r, description=f"row {row_i}"))
        sample_inputs = SampleInputSet(cases=cases)

    model.tensor_entries = list(model.tensor_entries or []) + all_entries
    model.verification = verification
    model.warmup = warmup
    model.sample_inputs = sample_inputs


# ── Column names through the graph ───────────────────────────────────────────
# A node output's field_names name its columns (omle.proto: for [N, D], D
# names). An operator that keeps its input's columns, or selects some of them,
# passes their names on; one that makes new columns (PCA, a one-hot encoding
# without a converter naming it, a model's scores) leaves them unnamed, and so
# does any operator whose inputs are all unnamed. With several inputs of which
# some are named, an unnamed one is named after its tensor: <tensor> for an [N]
# column, <tensor>_0, <tensor>_1, … for an [N, k] one.

# Output column j is input column j, in order (counting every input's columns).
_KEEPS_COLUMNS = frozenset({
    "Identity", "Cast", "Clip", "SparseToDense", "DenseToSparse",
    "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "Normalizer",
    "PowerTransformer", "QuantileTransformer", "Bucketizer", "Discretizer",
    "NormContinuous", "OrdinalEncoder", "LabelEncoder", "NormDiscrete", "MapValues",
    "Imputer", "KNNImputer", "Binarizer", "TfIdfTransformer",
    "Concat",
})


def _width(t) -> int:
    """The column count a type declares: 1 for [N], else the last dim (-1 if unknown)."""
    if t is None or not t.shape:
        return -1
    return 1 if len(t.shape) == 1 else int(t.shape[-1])


def _ref(inp) -> tuple[str, str]:
    name = inp.name
    return (name.value, name.field) if hasattr(name, "value") else (str(name), "")


def propagate_field_names(model: omle.OMLEModel) -> omle.OMLEModel:
    """Name the columns of every node output that keeps or selects named columns.

    Only fills outputs that have no field_names, and only when the names fit the
    declared width; model outputs then take their node output's names. A matrix
    input's columns are named by its features, when they cover all of them.
    """
    names: dict[str, list[str]] = {}
    width = {i.name: _width(i.type) for i in model.inputs}
    rank1 = {i.name for i in model.inputs if i.type is not None and len(i.type.shape) == 1}
    for i in model.inputs:
        if width[i.name] > 1 and i.column_names():
            names[i.name] = i.column_names()

    def input_names(inp):
        value, fld = _ref(inp)
        if fld:
            return [fld]
        return names.get(value)

    def tensor_names(inp):
        """An unnamed input's columns, named after its tensor; None if its width is unknown."""
        value, _ = _ref(inp)
        w = width.get(value, -1)
        if value in rank1:
            return [value]
        return [f"{value}_{j}" for j in range(w)] if w > 0 else None

    def walk(nodes):
        for node in nodes:
            if node.composite is not None:
                walk(node.composite.nodes)
            for o in node.outputs:
                width[o.name] = _width(o.type)
                if o.type is not None and len(o.type.shape) == 1:
                    rank1.add(o.name)
                if o.field_names:
                    names[o.name] = list(o.field_names)
                    continue
                got = None
                if node.op in _KEEPS_COLUMNS:
                    parts = [input_names(i) for i in node.inputs]
                    if parts and any(parts):
                        parts = [p or tensor_names(i) for p, i in zip(parts, node.inputs,
                                                                     strict=True)]
                        if all(parts):
                            got = [n for p in parts for n in p]
                elif node.op == "TakeSlots" and len(node.inputs) == 1:
                    src = input_names(node.inputs[0])
                    idx = next((a.ints for a in node.attributes
                                if a.name == "indices" and a.ints is not None), None)
                    if src and idx and all(0 <= k < len(src) for k in idx):
                        got = [src[k] for k in idx]
                w = _width(o.type)
                if got and w > 0 and len(got) == w:
                    o.field_names = got
                    names[o.name] = got

    walk(model.nodes)
    for spec in model.outputs:
        if not spec.field_names and spec.name in names \
                and len(names[spec.name]) == _width(spec.type):
            spec.field_names = list(names[spec.name])
    return model


def labels_are_indices(class_labels) -> bool:
    """Whether a classifier's classes are 0..K-1, so the position of a class
    is its label."""
    try:
        return [int(c) for c in class_labels] == list(range(len(class_labels))) and all(
            not isinstance(c, (str, bytes)) and float(c) == int(c) for c in class_labels)
    except (TypeError, ValueError):
        return False


def label_predictions(model: omle.OMLEModel, class_labels: list,
                      pred_name: Optional[str] = None) -> omle.OMLEModel:
    """Make a classifier's prediction its class label, as the framework's
    predict gives it, instead of the class's position.

    The prediction output's producer is renamed ``<name>_index`` and a
    MapValues maps the position to class_labels[position] under the original
    name: a STRING output for string classes, else INT64 or FLOAT64. Nothing
    changes when the classes are 0..K-1, where the two are the same.
    """
    if not class_labels or labels_are_indices(class_labels):
        return model
    spec = next((o for o in model.outputs if o.role == omle.OutputRole.PREDICTION
                 and (pred_name is None or o.name == pred_name)), None)
    if spec is None:
        return model
    producer_out = next((o for n in model.nodes for o in n.outputs if o.name == spec.name), None)
    if producer_out is None:
        return model
    index_name = f"{spec.name}_index"
    producer_out.name = index_name
    strings = any(isinstance(c, (str, bytes)) for c in class_labels) or any(
        type(c).__name__ == "str_" for c in class_labels)
    n = len(class_labels)
    if strings:
        values = omle.Tensor(type=omle.TensorType(dtype=omle.DataType.STRING, shape=[n]),
                             string_data=[str_or_null(c) for c in class_labels])
        dtype = omle.DataType.STRING
    else:
        integral = all(float(c) == int(c) for c in class_labels)
        values = omle.Tensor(type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[n]),
                             float64_data=[float(c) for c in class_labels])
        dtype = omle.DataType.INT64 if integral else omle.DataType.FLOAT64
    keys = omle.Tensor(type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[n]),
                       float64_data=[float(i) for i in range(n)])
    shape = list(spec.type.shape) if spec.type is not None else [-1]
    model.nodes.append(omle.Node(
        name=f"{spec.name}_label", domain="omle.feature", op="MapValues",
        inputs=[omle.NodeInput(name=index_name)],
        outputs=[omle.NodeOutput(name=spec.name, role=omle.OutputRole.PREDICTION,
                                 type=omle.TensorType(dtype=dtype, shape=shape))],
        attributes=[omle.Attribute(name="keys", tensor=keys),
                    omle.Attribute(name="values", tensor=values),
                    omle.Attribute(name="output_dtype", s=dtype.name)]))
    spec.type = omle.TensorType(dtype=dtype, shape=shape)
    if not any(i.namespace == "omle.feature" for i in model.operator_imports):
        model.operator_imports.append(omle.NamespaceImport(
            namespace="omle.feature", version=_namespace_version("omle.feature")))
    return model


# What each output named after the default target becomes: y_pred -> <target>_pred.
_TARGET_OUTPUTS = {"y_pred": "pred", "y_prob": "prob"}


def name_outputs_after_target(model: omle.OMLEModel, target_name: Optional[str]) -> dict:
    """Name the y_pred and y_prob outputs after the target, <target>_pred and
    <target>_prob, when it is not the default "y". Returns old name -> new
    name, for anything keyed by output name (expected verification outputs).

    Every reference is renamed with the definition: node outputs and inputs,
    expression refs, composite aliases and predicate columns, at any depth,
    and the label lookup's helpers (y_pred_index, the y_pred_label node). A
    name already in use keeps the old one.
    """
    if not target_name or target_name == "y":
        return {}
    import dataclasses

    from omle.ir.expression import Expression

    taken = {i.name for i in model.inputs}

    def walk_names(obj, out):
        if isinstance(obj, list):
            for x in obj:
                walk_names(x, out)
        elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            if isinstance(obj, omle.NodeOutput):
                out.add(obj.name)
            for f in dataclasses.fields(obj):
                walk_names(getattr(obj, f.name), out)
    walk_names(model.nodes, taken)

    names = {}
    for spec in model.outputs:
        suffix = _TARGET_OUTPUTS.get(spec.name)
        if suffix:
            new = f"{target_name}_{suffix}"
            if new not in taken:
                names[spec.name] = new
    if "y_pred" in names and "y_pred_index" in taken and f"{names['y_pred']}_index" not in taken:
        names["y_pred_index"] = f"{names['y_pred']}_index"
    if not names:
        return {}

    def rename(obj):
        if isinstance(obj, list):
            for x in obj:
                rename(x)
            return
        if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
            return
        if isinstance(obj, omle.NodeOutput):
            obj.name = names.get(obj.name, obj.name)
        elif isinstance(obj, omle.NameRef):
            obj.value = names.get(obj.value, obj.value)
        elif isinstance(obj, Expression) and obj.ref is not None:
            obj.ref = names.get(obj.ref, obj.ref)
        elif isinstance(obj, omle.Node) and obj.name == "y_pred_label" and "y_pred" in names:
            obj.name = f"{names['y_pred']}_label"
        for attr in ("from_name", "to_name", "column"):
            v = getattr(obj, attr, None)
            if isinstance(v, str) and v in names:
                setattr(obj, attr, names[v])
        for f in dataclasses.fields(obj):
            rename(getattr(obj, f.name))

    rename(model.nodes)
    for spec in model.outputs:
        spec.name = names.get(spec.name, spec.name)
    return names


def widen_inputs(model: omle.OMLEModel, precision: omle.DataType) -> omle.OMLEModel:
    """Compute a FLOAT32 input at FLOAT64 where the framework does.

    An input declares the training data's dtype. A framework that computes in
    float64 (scikit-learn's linear models and preprocessing, LightGBM,
    statsmodels) reads float32 data widened: a Cast to FLOAT64 after each
    FLOAT32 input, the graph reading it instead. Widening is exact. A
    framework computing in float32 needs nothing here: its trees round their
    inputs to their FLOAT32 thresholds.
    """
    if precision != omle.DataType.FLOAT64:
        return model
    import dataclasses
    taken = {i.name for i in model.inputs} | {o.name for n in model.nodes for o in n.outputs}
    renames = {}
    for spec in model.inputs:
        if spec.type is None or spec.type.dtype != omle.DataType.FLOAT32:
            continue
        name = f"{spec.name}_f64"
        while name in taken:
            name += "_"
        taken.add(name)
        renames[spec.name] = name

    if not renames:
        return model

    def rename(obj):
        if isinstance(obj, list):
            for x in obj:
                rename(x)
            return
        if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
            return
        if isinstance(obj, omle.NameRef):
            obj.value = renames.get(obj.value, obj.value)
            return
        if isinstance(obj, omle.Node) and obj.composite is not None:
            # Keep the local namespace unchanged when the outer input is
            # widened. An unaliased input inherited its original name.
            aliases = obj.composite.input_aliases
            by_source = {a.from_name: a for a in aliases}
            for inp in obj.inputs:
                if inp.name is None or inp.name.value not in renames:
                    continue
                old = inp.name.value
                if old in by_source:
                    by_source[old].from_name = renames[old]
                else:
                    aliases.append(omle.NameAlias(from_name=renames[old], to_name=old))
            rename(obj.inputs)
            return
        if isinstance(obj, omle.Node):
            rename(obj.inputs)
            for a in obj.attributes:
                if a.expr is not None:
                    _rename_expr_refs(a.expr, renames)
            return
        for f in dataclasses.fields(obj):
            rename(getattr(obj, f.name))

    rename(model.nodes)
    for spec in model.outputs:
        spec.name = renames.get(spec.name, spec.name)
    casts = [omle.Node(
        name=new, domain="omle.core", op="Cast",
        inputs=[omle.NodeInput(name=old)],
        outputs=[omle.NodeOutput(name=new, type=omle.TensorType(
            dtype=omle.DataType.FLOAT64,
            shape=list(next(i for i in model.inputs if i.name == old).type.shape)))],
        attributes=[omle.Attribute(name="output_dtype", s="FLOAT64")]) for old, new in renames.items()]
    model.nodes[:0] = casts
    if not any(i.namespace == "omle.core" for i in model.operator_imports):
        model.operator_imports.append(omle.NamespaceImport(
            namespace="omle.core", version=_namespace_version("omle.core")))
    return model


def _rename_expr_refs(expr, renames: dict) -> None:
    if expr is None:
        return
    if getattr(expr, "ref", None) in renames:
        expr.ref = renames[expr.ref]
    apply = getattr(expr, "apply", None)
    if apply is not None:
        for arg in getattr(apply, "arguments", []) or []:
            _rename_expr_refs(arg, renames)


# ── Imputers folded into the inputs' features ────────────────────────────────

def _fill_values(node: omle.Node, model: omle.OMLEModel, n: int) -> Optional[list]:
    """An Imputer's per-column fills (numbers, strings or None), or None when
    they cannot be read."""
    attrs = {a.name: a for a in node.attributes}
    a = attrs.get("fill_tensor")
    if a is not None:
        t = a.tensor
        if t is None and a.tensor_ref is not None:
            e = next((e for e in model.tensor_entries if e.id == a.tensor_ref.id), None)
            t = e.dense if e is not None else None
        if t is None:
            return None
        if t.type is not None and t.type.dtype == omle.DataType.STRING:
            vals = list(t.string_data or [])
        else:
            vals = next((list(v) for v in (t.float64_data, t.float32_data, t.int64_data,
                                           t.int32_data) if v), None)
        return vals if vals is not None and len(vals) == n else None
    a = attrs.get("fill_value")
    if a is not None:
        v = a.s if a.s is not None else a.f64 if a.f64 is not None else a.f32 if a.f32 is not None else a.i
        return [v] * n if v is not None else None
    return None


def _references(model: omle.OMLEModel) -> "dict[str, int]":
    """How many times each value name is read, at any depth: node inputs,
    expression refs, aliases and model outputs."""
    import dataclasses
    from collections import Counter

    from omle.ir.expression import Expression
    refs: Counter = Counter()

    def walk(obj):
        if isinstance(obj, list):
            for x in obj:
                walk(x)
            return
        if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
            return
        if isinstance(obj, omle.NameRef):
            refs[obj.value] += 1
            return
        if isinstance(obj, Expression) and obj.ref is not None:
            refs[obj.ref] += 1
        if isinstance(obj, omle.NameAlias):
            refs[obj.from_name] += 1
            return
        for f in dataclasses.fields(obj):
            walk(getattr(obj, f.name))
    walk(model.nodes)
    for spec in model.outputs:
        refs[spec.name] += 1
    return refs


def fold_input_imputers(model: omle.OMLEModel) -> omle.OMLEModel:
    """Express an Imputer that fills raw input columns as those columns'
    missing policy (MISSING_AS_VALUE and the fill) instead of a node.

    It folds only when that changes nothing: the Imputer reads [N] model
    inputs directly (at the top level, or inside a composite that passes them
    in under their own names), no other node reads those inputs, and every
    reader of the Imputer's output takes a variadic list of logical columns,
    so it can read the inputs in its place (a Concat only when the dtypes
    still agree). Any other Imputer (after another transformer, fed by a
    missing-value marker, beside a MissingIndicator, a KNN or iterative
    imputer) stays a node. A column whose fill is missing (null, NaN) keeps
    the missing value as the Imputer did; an integer column, which cannot
    hold one, takes only an integral fill.
    """
    import math

    from omle.ir.types import Scalar
    from omle.registry import load_operator_registry
    try:
        reg = load_operator_registry()
    except Exception:
        return model
    inputs = {i.name: i for i in model.inputs}

    def variadic_reader(node: omle.Node) -> bool:
        if node.composite is not None or node.op == "Derive":
            return False
        op = reg.get(node.domain, node.op)
        return op is not None and op.has_variadic_input

    def graphs(nodes, depth=0):
        yield nodes
        for n in nodes:
            if n.composite is not None:
                yield from graphs(n.composite.nodes, depth + 1)

    changed = True
    while changed:
        changed = False
        refs = _references(model)
        for nodes in graphs(model.nodes):
            for node in list(nodes):
                if node.domain != "omle.feature" or node.op != "Imputer" or len(node.outputs) != 1:
                    continue
                names = [i.name.value for i in node.inputs]
                specs = [inputs.get(n) for n in names]
                if any(s is None or s.type is None or len(s.type.shape) > 1 for s in specs):
                    continue
                # Each input is read here and, inside a composite, by the
                # composite node that passes it in: nothing else.
                depth_ok = all(refs[n] <= (1 if nodes is model.nodes else 2) for n in names)
                if not depth_ok:
                    continue
                out = node.outputs[0].name
                readers = [n for n in nodes if any(i.name.value == out for i in n.inputs)]
                if refs[out] != sum(sum(1 for i in r.inputs if i.name.value == out) for r in readers):
                    continue            # read by an expression, an alias or an output
                if not readers or not all(variadic_reader(r) for r in readers):
                    continue
                if any(r.op == "Concat" for r in readers):
                    dtypes = {s.type.dtype for s in specs}
                    others = {inputs[i.name.value].type.dtype for r in readers for i in r.inputs
                              if i.name.value != out and i.name.value in inputs}
                    if len(dtypes | others) > 1:
                        continue
                fills = _fill_values(node, model, len(names))
                if fills is None:
                    continue
                for spec, fill in zip(specs, fills, strict=True):
                    if fill is None or (isinstance(fill, float) and math.isnan(fill)):
                        continue                  # stays missing, as the Imputer leaves it
                    dtype = spec.type.dtype
                    if dtype == omle.DataType.STRING:
                        value = Scalar.string(str(fill))
                    elif dtype in (omle.DataType.FLOAT32, omle.DataType.FLOAT64):
                        value = Scalar.float(float(fill))
                    elif float(fill) == int(float(fill)):
                        value = Scalar.int(int(float(fill)))
                    else:
                        continue                  # an integer column holds no missing value
                    if not spec.features:
                        spec.features.append(omle.Feature())
                    f = spec.features[0]
                    f.missing_value_policy = omle.MissingValuePolicy.MISSING_AS_VALUE
                    f.missing_replacement_value = value
                for r in readers:
                    new = []
                    for i in r.inputs:
                        new.extend([omle.NodeInput(name=n) for n in names]
                                   if i.name.value == out else [i])
                    r.inputs = new
                nodes.remove(node)
                changed = True
                break
            if changed:
                break
    return model
