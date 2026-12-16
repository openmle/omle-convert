"""Read Spark ML saved models from disk without a Spark/JVM dependency.

Uses pyarrow to read Parquet files and plain JSON for metadata.
All Spark VectorUDT / MatrixUDT structs are decoded locally.

Supported classes:
  Transformers : StandardScalerModel, MinMaxScalerModel, MaxAbsScalerModel,
                 Normalizer, Binarizer, StringIndexerModel, OneHotEncoderModel,
                 Bucketizer, ImputerModel, PCAModel, ElementwiseProduct, VectorAssembler,
                 VectorSlicer, ChiSqSelectorModel, UnivariateFeatureSelectorModel,
                 VarianceThresholdSelectorModel, SQLTransformer,
                 Tokenizer, RegexTokenizer, StopWordsRemover, NGram,
                 CountVectorizerModel, HashingTF, IDFModel, Word2VecModel
  Estimators   : LinearRegressionModel, IsotonicRegressionModel, LogisticRegressionModel,
                 DecisionTree{Classification,Regression}Model,
                 RandomForest{Classification,Regression}Model,
                 GBT{Classification,Regression}Model,
                 NaiveBayesModel, KMeansModel, LinearSVCModel,
                 MultilayerPerceptronClassificationModel, GaussianMixtureModel,
                 GeneralizedLinearRegressionModel, OneVsRestModel,
                 CrossValidatorModel, TrainValidationSplitModel
"""
from __future__ import annotations

import glob as _glob
import json
import math
import os
import re as _re
import warnings
from typing import List, Optional

import numpy as np

import omle
from omle.ir.bodies import (
    SVM,
    BernoulliNaiveBayes,
    Clustering,
    DenseLayer,
    GaussianMixtureClustering,
    GaussianNaiveBayes,
    Linear,
    LinearSVM,
    MultinomialNaiveBayes,
    NeuralNetwork,
    PrototypeClustering,
    Tree,
    TreeEnsemble,
)
from omle.ir.bodies import (
    NaiveBayes as NaiveBayesBody,
)
from omle.ir.enums import (
    CovarianceType,
    DistanceMeasure,
    NeuralNetworkActivation,
    PostTransform,
    TreeAggregation,
    TreeNodeKind,
    TreeSplitOp,
)
from omle.ir.enums import (
    DataType as IRDataType,
)
from omle.ir.tensor import Tensor as IRTensor
from omle.ir.types import TensorType as IRTensorType
from omle_convert._common import (
    TaskType,
    make_model_schema,
    make_node_outputs,
)

from ._breeze_gamma import gamma_draws
from ._builder import Builder, core_node, feature_node
from ._sql_transforms import apply_sql_transformer, sql_statement_columns


def _f64_tensor(arr) -> IRTensor:
    a = np.asarray(arr, dtype=np.float64).ravel()
    return IRTensor(float64_data=list(a), type=IRTensorType(dtype=IRDataType.FLOAT64, shape=[len(a)]))


# ── Low-level I/O ──────────────────────────────────────────────────────────────

def _read_metadata(model_path: str) -> dict:
    meta_dir   = os.path.join(model_path, "metadata")
    candidates = sorted(_glob.glob(os.path.join(meta_dir, "part-*")))
    if not candidates:
        raise FileNotFoundError(f"No metadata part file found in {meta_dir}")
    with open(candidates[0], "r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_parquet_dict(model_path: str, subdir: str = "data") -> dict:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError(
            "pyarrow is required for no-Spark model reading. "
            "Install it with: pip install pyarrow"
        ) from None
    data_dir = os.path.join(model_path, subdir)
    return pq.read_table(data_dir).to_pydict()


def _short_class(full_class: str) -> str:
    return full_class.rsplit(".", 1)[-1]



def _cls_to_snake(cls: str) -> str:
    """Convert a Spark ML class name to snake_case node name.

    e.g. StandardScalerModel → standard_scaler_model
         RandomForestClassificationModel → random_forest_classification_model
    """
    s = _re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', cls)
    return _re.sub(r'([a-z\d])([A-Z])', r'\1_\2', s).lower()


def _column_of(data: dict, want: type) -> Optional[list]:
    """First column whose values are all of `want`.

    Used to read a frame Spark saved without column names, where the fields
    arrive as _1/_2/_3 and only their types distinguish them.
    """
    for values in data.values():
        if not values:
            continue
        # bool is a subclass of int, so exclude it explicitly rather than let a
        # boolean column masquerade as the tree id.
        if want is int and all(isinstance(v, int) and not isinstance(v, bool)
                               for v in values):
            return list(values)
        if want is float and all(isinstance(v, float) for v in values):
            return list(values)
    return None


def _read_gbt_tree_weights(path: str) -> List[float]:
    """Read per-tree weights from treesMetadata/ parquet (GBT regressor / classifier).

    These are the step sizes Spark scales each tree by — (1.0, lr, lr, ...) —
    so dropping them does not degrade the model, it changes it: every tree after
    the first counts about ten times too much.

    Spark does not always name the columns of this frame. Spark 4.x writes it
    from an unnamed tuple, so the fields come back as _1/_2/_3 and a lookup by
    name finds nothing. Match on name first, then fall back to picking the
    columns out by type.
    """
    trees_meta_dir = os.path.join(path, "treesMetadata")
    if not os.path.isdir(trees_meta_dir):
        return []
    data = _read_parquet_dict(path, subdir="treesMetadata")

    ids = data.get("treeID")
    weights = data.get("weights")
    if ids is None or weights is None:
        ids = _column_of(data, int)
        weights = _column_of(data, float)
    if ids is None or weights is None:
        return []

    pairs = sorted(zip(ids, weights, strict=True))
    return [float(w) for _, w in pairs]


def _gbt_weights_or_fail(path: str, meta: dict, n_trees: int, what: str) -> List[float]:
    """Per-tree weights for a GBT, or a clear error.

    Defaulting a missing weight to 1.0 is never right for a GBT: only the first
    tree has weight 1.0 and the rest carry the learning rate. Silently doing it
    produced a model that loaded, scored, and was wrong by a factor of ten on
    every tree but the first.
    """
    weights = _read_gbt_tree_weights(path) or list(meta.get("treeWeights", []))
    if len(weights) < n_trees:
        raise ValueError(
            f"{what}: found {len(weights)} tree weights for {n_trees} trees. "
            "Spark stores them in treesMetadata/; without them every tree after "
            "the first would be scaled wrongly. This usually means an "
            "unrecognised layout — please report the Spark version."
        )
    return [float(w) for w in weights]


# ── Spark type decoders ────────────────────────────────────────────────────────

def _to_array(v) -> np.ndarray:
    """Spark VectorUDT struct → numpy 1-D float64 array."""
    if not isinstance(v, dict):
        return np.asarray(v, dtype=np.float64)
    if v.get("type", 1) == 1:          # dense
        return np.asarray(v["values"], dtype=np.float64)
    size    = int(v["size"])
    indices = v.get("indices") or []
    values  = v.get("values")  or []
    arr     = np.zeros(size, dtype=np.float64)
    for i, val in zip(indices, values, strict=True):
        arr[int(i)] = float(val)
    return arr


def _to_matrix(m) -> np.ndarray:
    """Spark MatrixUDT struct → numpy 2-D float64 array (numRows × numCols)."""
    if not isinstance(m, dict):
        return np.asarray(m, dtype=np.float64)
    n_rows        = int(m["numRows"])
    n_cols        = int(m["numCols"])
    is_transposed = bool(m.get("isTransposed", False))
    col_ptrs      = m.get("colPtrs")
    if col_ptrs is not None:
        raise NotImplementedError("SparseMatrix reading is not supported")
    values = np.asarray(m["values"], dtype=np.float64)
    if not is_transposed:
        return values.reshape(n_rows, n_cols, order="F")
    else:
        return values.reshape(n_cols, n_rows, order="F").T


# ── Tree construction from parquet rows ────────────────────────────────────────

def _regression_leaf(row: dict) -> float:
    return float(row["prediction"])


def _class_prob_leaf(k: int):
    def fn(row: dict) -> float:
        stats = row.get("impurityStats") or []
        total = sum(float(s) for s in stats)
        return float(stats[k]) / total if total > 0 else 0.0
    return fn


def _gbt_leaf(weight: float):
    def fn(row: dict) -> float:
        return float(row["prediction"]) * weight
    return fn


def _build_tree(node_rows: List[dict], leaf_fn, builder=None) -> Tree:
    rows     = sorted(node_rows, key=lambda r: int(r["id"]))
    n        = len(rows)

    node_kind:       List[TreeNodeKind] = []
    split_feature:   List[int]          = []
    split_threshold: List[float]        = []
    split_op:        List[TreeSplitOp]  = []
    children_index:  List[int]          = []
    children_offset: List[int]          = []
    children_count:  List[int]          = []
    default_child:   List[int]          = []
    leaf_value:      List[float]        = []
    category_set:    List[int]          = []
    cat_set_offset:  List[int]          = []
    cat_set_count:   List[int]          = []
    has_cat  = False
    child_ptr = 0

    for row in rows:
        lc = int(row["leftChild"])
        rc = int(row["rightChild"])
        children_offset.append(child_ptr)
        cat_set_offset.append(len(category_set))

        if lc == -1:                                    # leaf
            node_kind.append(TreeNodeKind.LEAF)
            split_feature.append(0)
            split_threshold.append(0.0)
            split_op.append(TreeSplitOp.SPLIT_OP_UNSPECIFIED)
            children_count.append(0)
            default_child.append(0)
            leaf_value.append(leaf_fn(row))
            cat_set_count.append(0)
        else:                                           # branch
            node_kind.append(TreeNodeKind.BRANCH)
            children_count.append(2)
            # default_child is a node index. Spark sends NaN right: `NaN <=
            # threshold` is false, and NaN is in no category set. (It was 0,
            # the root: a missing value looped forever.)
            default_child.append(rc)
            leaf_value.append(float(row["prediction"]))

            split = row["split"]
            split_feature.append(int(split["featureIndex"]))

            if "leftCategoriesOrThreshold" in split:    # PySpark 4.x
                num_cat = int(split["numCategories"])
                if num_cat < 0:
                    split_threshold.append(float(split["leftCategoriesOrThreshold"][0]))
                    split_op.append(TreeSplitOp.LESS_OR_EQUAL)
                    cat_set_count.append(0)
                else:
                    has_cat = True
                    split_threshold.append(0.0)
                    split_op.append(TreeSplitOp.IN_SET)
                    cats = [int(c) for c in split["leftCategoriesOrThreshold"]]
                    cat_set_count.append(len(cats))
                    category_set.extend(cats)
            elif int(split.get("featureType", 0)) == 0: # PySpark 3.x continuous
                split_threshold.append(float(split["threshold"]))
                split_op.append(TreeSplitOp.LESS_OR_EQUAL)
                cat_set_count.append(0)
            else:                                       # PySpark 3.x categorical
                has_cat = True
                split_threshold.append(0.0)
                split_op.append(TreeSplitOp.IN_SET)
                cats = [int(c) for c in (split.get("categories") or [])]
                cat_set_count.append(len(cats))
                category_set.extend(cats)

            children_index.extend([lc, rc])
            child_ptr += 2

    if builder is not None:
        st_tv = builder.body_tensor_value("split_threshold", np.array(split_threshold))
        lv_tv = builder.body_tensor_value("leaf_value", np.array(leaf_value))
    else:
        from omle.ir.tensor import Tensor
        from omle.ir.types import TensorValue
        st_tv = TensorValue.of_tensor(Tensor(float64_data=split_threshold))
        lv_tv = TensorValue.of_tensor(Tensor(float64_data=leaf_value))

    return Tree(
        num_nodes       = n,
        node_kind       = node_kind,
        split_feature   = split_feature,
        split_threshold = st_tv,
        split_op        = split_op,
        children_index  = children_index,
        children_offset = children_offset,
        children_count  = children_count,
        default_child   = default_child,
        leaf_value      = lv_tv,
        category_set         = category_set   if has_cat else [],
        category_set_offset  = cat_set_offset if has_cat else [],
        category_set_count   = cat_set_count  if has_cat else [],
    )


def _dt_node_rows(data: dict) -> List[dict]:
    if "nodeData" in data:
        return data["nodeData"]
    keys = list(data.keys())
    return [dict(zip(keys, vals, strict=True)) for vals in zip(*[data[k] for k in keys], strict=True)]


def _group_by_tree(data: dict) -> dict:
    tree_dict: dict = {}
    for tid, nd in zip(data["treeID"], data["nodeData"], strict=True):
        tree_dict.setdefault(int(tid), []).append(nd)
    return tree_dict


def _tree_ensemble_node(
    input_name: str,
    task: TaskType,
    ensemble: TreeEnsemble,
    builder: Builder,
    node_name: str = "tree_ensemble",
) -> List[str]:
    builder.require_namespace("omle.ml")
    outputs = make_node_outputs(task)
    builder.add_node(omle.Node(
        name        = node_name,
        domain      = "omle.ml",
        op          = "TreeEnsemble",
        inputs      = [omle.NodeInput(name=input_name)],
        outputs     = outputs,
        tree_ensemble = ensemble,
    ))
    return [o.name for o in outputs]


# ── Transformer loaders ────────────────────────────────────────────────────────

def _load_standard_scaler(path, input_name, prefix, builder, meta):
    pm   = meta.get("paramMap", {})
    def _f64_out_type(n: int) -> omle.TensorType:
        return omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n])

    data = _read_parquet_dict(path)
    attrs = []
    n_feat = 0
    if pm.get("withMean", False) and data.get("mean") and data["mean"][0] is not None:
        mean_arr = _to_array(data["mean"][0])
        attrs.append(builder.tensor_attr("mean", f"{prefix}_mean", mean_arr))
        n_feat = len(mean_arr)
    if pm.get("withStd", True) and data.get("std") and data["std"][0] is not None:
        std_arr = _to_array(data["std"][0])
        attrs.append(builder.tensor_attr("scale", f"{prefix}_scale", std_arr))
        if not n_feat:
            n_feat = len(std_arr)
    if n_feat:
        builder.n_features = n_feat
    out = meta.get("paramMap", {}).get("outputCol") or builder.unique_name(f"{prefix}_out")
    out_type = _f64_out_type(n_feat) if n_feat else None
    return feature_node("StandardScaler", input_name, out, attrs, builder, output_type=out_type,
                        node_name=builder.unique_name("standard_scaler_model"))


def _load_min_max_scaler(path, input_name, prefix, builder, meta):
    pm       = meta.get("paramMap", {})
    data     = _read_parquet_dict(path)
    orig_min = _to_array(data["originalMin"][0])
    orig_max = _to_array(data["originalMax"][0])
    n_feat   = len(orig_min)
    if n_feat:
        builder.n_features = n_feat
    out      = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    out_type = omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n_feat]) if n_feat else None
    # Runtime interprets data_max as per-feature scale (max - min), not absolute maximum.
    return feature_node("MinMaxScaler", input_name, out, [
        builder.tensor_attr("data_min", f"{prefix}_min", orig_min),
        builder.tensor_attr("data_max", f"{prefix}_max", orig_max - orig_min),
        builder.attr_f("feature_range_min", float(pm.get("min", 0.0))),
        builder.attr_f("feature_range_max", float(pm.get("max", 1.0))),
    ], builder, output_type=out_type, node_name=builder.unique_name("min_max_scaler_model"))


def _load_max_abs_scaler(path, input_name, prefix, builder, meta):
    data    = _read_parquet_dict(path)
    scale   = _to_array(data["maxAbs"][0])
    n_feat  = len(scale)
    if n_feat:
        builder.n_features = n_feat
    out     = meta.get("paramMap", {}).get("outputCol") or builder.unique_name(f"{prefix}_out")
    out_type = omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n_feat]) if n_feat else None
    return feature_node("MaxAbsScaler", input_name, out, [
        builder.tensor_attr("scale", f"{prefix}_scale", scale),
    ], builder, output_type=out_type, node_name=builder.unique_name("max_abs_scaler_model"))


def _load_normalizer(path, input_name, prefix, builder, meta):
    """Spark's p-norm: norm for p = 1, 2, infinity, the operator's general p
    otherwise. Spark divides unless the norm is exactly 0 (zero_threshold 0)."""
    pm  = meta.get("paramMap", {})
    out = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    p = float(_spark_param(meta, "p", 2.0))
    norm = {1.0: "l1", 2.0: "l2", float("inf"): "max"}.get(p)
    attrs = [builder.attr_s("norm", norm)] if norm else [builder.attr_f("p", p)]
    attrs.append(builder.attr_f("zero_threshold", 0.0))
    return feature_node("Normalizer", input_name, out, attrs, builder,
                        node_name=builder.unique_name("normalizer"))


def _load_binarizer(path, input_name, prefix, builder, meta):
    pm          = meta.get("paramMap", {})
    input_cols  = pm.get("inputCols", [])
    output_cols = pm.get("outputCols", [])
    # Multi-col Spark uses "thresholds" (list); single-col uses "threshold" (scalar).
    raw = pm.get("thresholds") or [pm.get("threshold", 0.5)]
    thresholds  = np.array([float(v) for v in raw], dtype=np.float64)

    if input_cols and output_cols:
        col_inputs = [input_name] + list(input_cols[1:])
        out_names  = [builder.unique_name(oc) for oc in output_cols]
        builder.require_namespace("omle.feature")
        builder.add_node(omle.Node(
            name=builder.unique_name("binarizer"),
            domain="omle.feature", op="Binarizer",
            inputs=[omle.NodeInput(name=c) for c in col_inputs],
            outputs=[omle.NodeOutput(name=n, role=omle.OutputRole.TRANSFORMED_VALUE)
                     for n in out_names],
            attributes=[builder.tensor_attr("thresholds", f"{prefix}_thresholds", thresholds)],
        ))
        return out_names[-1]

    out = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    return feature_node("Binarizer", input_name, out, [
        builder.tensor_attr("thresholds", f"{prefix}_thresholds", thresholds),
    ], builder, node_name=builder.unique_name("binarizer"))


def _spark_param(meta: dict, name: str, default=None):
    """A stage parameter as Spark resolves it: set explicitly, else its default."""
    pm = meta.get("paramMap", {})
    if name in pm:
        return pm[name]
    return meta.get("defaultParamMap", {}).get(name, default)


def _load_string_indexer(path, input_name, prefix, builder, meta):
    data = _read_parquet_dict(path)
    if "labelsArray" in data and data["labelsArray"]:
        labels_array = list(data["labelsArray"][0])
    elif "labels" in data and data["labels"]:
        labels_array = [list(data["labels"][0])]
    else:
        raise ValueError(f"StringIndexerModel at {path}: cannot find labels data")

    explicit_pm = meta.get("paramMap", {})

    # Concatenate all per-column label lists and build offsets for the variadic spec.
    all_labels: List[str] = []
    offsets: List[int] = [0]
    for labels in labels_array:
        all_labels.extend(list(labels))
        offsets.append(len(all_labels))
    offsets_arr = np.array(offsets, dtype=np.int64)

    # handleInvalid decides what an unseen label becomes:
    #   keep  → index numLabels (one past the last label), per column
    #   error → Spark raises; skip → Spark drops the row
    # A converted model can neither raise nor drop rows, so error and skip give
    # NaN for an unseen label (the LabelEncoder's "no match"), and keep is an
    # OrdinalEncoder table whose unseen value is numLabels.
    if _spark_param(meta, "handleInvalid", "error") == "keep":
        col_inputs = (list(explicit_pm.get("inputCols") or []) or [input_name]
                      if len(labels_array) > 1 else [input_name])
        return _string_indexer_keep(labels_array, all_labels, offsets_arr, col_inputs,
                                    prefix, builder, explicit_pm)[-1]

    if len(labels_array) == 1:
        out = (explicit_pm.get("outputCol") or
               (explicit_pm.get("outputCols") or [None])[0] or
               builder.unique_name(f"{prefix}_out"))
        _le_type = omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1])
        return feature_node("LabelEncoder", input_name, out, [
            builder.string_tensor_attr("labels", f"{prefix}_labels", all_labels),
            builder.int_tensor_attr("label_offsets", f"{prefix}_offsets", offsets_arr),
        ], builder, node_name=builder.unique_name("string_indexer_model"),
           output_type=_le_type)
    else:
        # Multi-col: single LabelEncoder with variadic xs/ys — one node, no Concat.
        input_cols  = explicit_pm.get("inputCols", [])
        output_cols = explicit_pm.get("outputCols", [])
        col_inputs  = list(input_cols) if input_cols else [input_name]
        out_names   = ([builder.unique_name(oc) for oc in output_cols]
                       if output_cols else
                       [builder.unique_name(f"{prefix}_col{i}_out") for i in range(len(labels_array))])
        builder.require_namespace("omle.feature")
        builder.add_node(omle.Node(
            name=builder.unique_name("string_indexer_model"),
            domain="omle.feature", op="LabelEncoder",
            inputs=[omle.NodeInput(name=n) for n in col_inputs],
            outputs=[omle.NodeOutput(
                         name=n, role=omle.OutputRole.TRANSFORMED_VALUE,
                         type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]),
                     ) for n in out_names],
            attributes=[
                builder.string_tensor_attr("labels", f"{prefix}_labels", all_labels),
                builder.int_tensor_attr("label_offsets", f"{prefix}_offsets", offsets_arr),
            ],
        ))
        return out_names[-1]


def _string_indexer_keep(labels_array, all_labels, offsets_arr, col_inputs,
                         prefix, builder, pm):
    """StringIndexer with handleInvalid='keep': unseen labels → numLabels.

    col_inputs: the input tensor per column, already resolved. Returns the
    output tensor names, one per column.
    """
    values = np.array([float(i) for labels in labels_array for i in range(len(labels))],
                      dtype=np.float64)
    defaults = np.array([float(len(labels)) for labels in labels_array], dtype=np.float64)
    attrs = [
        builder.string_tensor_attr("categories", f"{prefix}_labels", all_labels),
        builder.int_tensor_attr("category_offsets", f"{prefix}_offsets", offsets_arr),
        builder.tensor_attr("encoded_values", f"{prefix}_indices", values),
        builder.tensor_attr("default_values", f"{prefix}_unseen", defaults),
    ]
    if len(labels_array) == 1:
        out = (pm.get("outputCol") or (pm.get("outputCols") or [None])[0]
               or builder.unique_name(f"{prefix}_out"))
        return [feature_node("OrdinalEncoder", col_inputs[0], out, attrs, builder,
                             node_name=builder.unique_name("string_indexer_model"),
                             output_type=omle.TensorType(dtype=omle.DataType.FLOAT64,
                                                         shape=[-1]))]
    # Multi-column: the OrdinalEncoder writes one [n, k] tensor (the runtime
    # op has a single output); TakeSlots splits it into the per-column outputs.
    output_cols = pm.get("outputCols", [])
    k = len(labels_array)
    encoded = builder.unique_name(f"{prefix}_encoded")
    builder.require_namespace("omle.feature")
    builder.add_node(omle.Node(
        name=builder.unique_name("string_indexer_model"),
        domain="omle.feature", op="OrdinalEncoder",
        inputs=[omle.NodeInput(name=n) for n in col_inputs],
        outputs=[omle.NodeOutput(name=encoded, type=omle.TensorType(
            dtype=omle.DataType.FLOAT64, shape=[-1, k]))],
        attributes=attrs,
    ))
    out_names = ([builder.unique_name(oc) for oc in output_cols] if output_cols else
                 [builder.unique_name(f"{prefix}_col{i}_out") for i in range(k)])
    for i, name in enumerate(out_names):
        core_node("TakeSlots", [encoded], name, [builder.attr_is("indices", [i])], builder,
                  output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]))
    return out_names


def _load_one_hot_encoder(path, input_name, prefix, builder, meta):
    pm   = meta.get("paramMap", {})
    data = _read_parquet_dict(path)
    sizes = list(data["categorySizes"][0])
    drop  = bool(_spark_param(meta, "dropLast", True))
    # handleInvalid='keep' adds one category, index `size`, that every invalid
    # index (out of range, negative, fractional) falls into; dropLast then drops
    # that extra category rather than the last real one. Invalid inputs are
    # first mapped onto it by an OrdinalEncoder below.
    keep = _spark_param(meta, "handleInvalid", "error") == "keep"

    # Build concatenated categories and offsets for all columns.
    all_cats: list[str] = []
    offsets = [0]
    for sz in sizes:
        n_out = sz + (1 if keep else 0) - (1 if drop else 0)
        all_cats.extend(str(j) for j in range(n_out))
        offsets.append(len(all_cats))
    offsets_arr = np.array(offsets, dtype=np.int64)
    n_total = offsets[-1]

    if keep:
        input_name = _ohe_map_invalid(sizes, input_name, prefix, builder,
                                      pm.get("inputCols", []))

    if len(sizes) == 1:
        out = (pm.get("outputCol") or
               (pm.get("outputCols") or [None])[0] or
               builder.unique_name(f"{prefix}_out"))
        out_type = omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n_total])
        return feature_node("OneHotEncoder", input_name, out, [
            builder.string_tensor_attr("categories", f"{prefix}_categories", all_cats),
            builder.int_tensor_attr("category_offsets", f"{prefix}_offsets", offsets_arr),
        ], builder, output_type=out_type, node_name=builder.unique_name("one_hot_encoder_model"))
    else:
        # Single variadic OHE node: xs=[col0, col1, …], ys=[out0, out1, …].
        input_cols  = pm.get("inputCols", [])
        output_cols = pm.get("outputCols", [])
        # Under keep, input_name is already the per-column mapped tensors.
        col_inputs  = (input_name if isinstance(input_name, list) else
                       list(input_cols) if input_cols else [input_name])
        out_names   = []
        for i, _sz in enumerate(sizes):
            n_out = offsets[i + 1] - offsets[i]
            name  = (builder.unique_name(output_cols[i]) if i < len(output_cols)
                     else builder.unique_name(f"{prefix}_col{i}_ohe"))
            out_names.append((name, n_out))
        builder.require_namespace("omle.feature")
        builder.add_node(omle.Node(
            name=builder.unique_name("one_hot_encoder_model"),
            domain="omle.feature", op="OneHotEncoder",
            inputs=[omle.NodeInput(name=c) for c in col_inputs],
            outputs=[omle.NodeOutput(
                name=name,
                role=omle.OutputRole.TRANSFORMED_VALUE,
                type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n_out]),
            ) for name, n_out in out_names],
            attributes=[
                builder.string_tensor_attr("categories", f"{prefix}_categories", all_cats),
                builder.int_tensor_attr("category_offsets", f"{prefix}_offsets", offsets_arr),
            ],
        ))
        return out_names[-1][0]


def _ohe_map_invalid(sizes, input_name, prefix, builder, input_cols):
    """Map each column's invalid indices onto its extra 'keep' category.

    Returns the tensor name(s) the OneHotEncoder should read: a valid index
    0..size-1 passes through, anything else becomes `size`.
    """
    cats = [str(j) for sz in sizes for j in range(sz)]
    offsets = np.array([0] + list(np.cumsum(sizes)), dtype=np.int64)
    values = np.array([float(j) for sz in sizes for j in range(sz)], dtype=np.float64)
    defaults = np.array([float(sz) for sz in sizes], dtype=np.float64)
    cols = (list(input_cols) if len(sizes) > 1 and input_cols else [input_name])
    k = len(sizes)
    mapped = builder.unique_name(f"{prefix}_valid")
    builder.require_namespace("omle.feature")
    builder.add_node(omle.Node(
        name=builder.unique_name("one_hot_keep_invalid"),
        domain="omle.feature", op="OrdinalEncoder",
        inputs=[omle.NodeInput(name=c) for c in cols],
        outputs=[omle.NodeOutput(name=mapped, type=omle.TensorType(
            dtype=omle.DataType.FLOAT64, shape=[-1, k] if k > 1 else [-1]))],
        attributes=[
            builder.string_tensor_attr("categories", f"{prefix}_valid_idx", cats),
            builder.int_tensor_attr("category_offsets", f"{prefix}_valid_offsets", offsets),
            builder.tensor_attr("encoded_values", f"{prefix}_valid_values", values),
            builder.tensor_attr("default_values", f"{prefix}_invalid_value", defaults),
        ],
    ))
    if k == 1:
        return mapped
    names = []
    for i in range(k):
        name = builder.unique_name(f"{prefix}_valid{i}")
        core_node("TakeSlots", [mapped], name, [builder.attr_is("indices", [i])], builder,
                  output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]))
        names.append(name)
    return names


def _load_bucketizer(path, input_name, prefix, builder, meta):
    pm          = meta.get("paramMap", {})
    input_cols  = pm.get("inputCols", [])
    output_cols = pm.get("outputCols", [])
    splits_arr  = pm.get("splitsArray", [])

    if input_cols and output_cols and splits_arr:
        all_bounds: list[float] = []
        offsets_list = [0]
        for splits in splits_arr:
            bounds = [float(v) for v in splits if not math.isinf(float(v))]
            all_bounds.extend(bounds)
            offsets_list.append(len(all_bounds))
        col_inputs = [input_name] + list(input_cols[1:])
        out_names  = [builder.unique_name(oc) for oc in output_cols]
        builder.require_namespace("omle.feature")
        builder.add_node(omle.Node(
            name=builder.unique_name("bucketizer"),
            domain="omle.feature", op="Bucketizer",
            inputs=[omle.NodeInput(name=c) for c in col_inputs],
            outputs=[omle.NodeOutput(name=n, role=omle.OutputRole.TRANSFORMED_VALUE)
                     for n in out_names],
            attributes=[
                builder.tensor_attr("boundaries", f"{prefix}_boundaries",
                                    np.array(all_bounds, dtype=np.float64)),
                builder.int_tensor_attr("boundary_offsets", f"{prefix}_boundary_offsets",
                                        np.array(offsets_list, dtype=np.int64)),
            ],
        ))
        return out_names[-1]

    splits  = [float(v) for v in pm.get("splits", []) if not math.isinf(float(v))]
    offsets = np.array([0, len(splits)], dtype=np.int64)
    out     = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    return feature_node("Bucketizer", input_name, out, [
        builder.tensor_attr("boundaries",           f"{prefix}_boundaries",
                            np.array(splits, dtype=np.float64)),
        builder.int_tensor_attr("boundary_offsets", f"{prefix}_boundary_offsets", offsets),
    ], builder, node_name=builder.unique_name("bucketizer"))


def _load_imputer(path, input_name, prefix, builder, meta):
    pm          = meta.get("paramMap", {})
    data        = _read_parquet_dict(path)
    input_cols  = pm.get("inputCols", [])
    output_cols = pm.get("outputCols", [])

    # missingValue other than NaN: Spark imputes the cells equal to it and
    # leaves NaN alone. The Imputer op imputes NaN, so express it per column as
    # if(x == missingValue, surrogate, x) instead; NaN never compares equal.
    missing = float(_spark_param(meta, "missingValue", float("nan")))
    if not math.isnan(missing):
        if input_cols and output_cols:
            cols  = [input_name] + list(input_cols[1:])
            fills = [float(data.get(c, [0.0])[0]) for c in input_cols]
            outs  = list(output_cols)
        else:
            surrogate_cols = [k for k in data if not k.startswith("__")]
            cols, fills = [input_name], [float(data[surrogate_cols[0]][0])]
            outs = [pm.get("outputCol") or f"{prefix}_out"]
        return _impute_value(missing, cols, fills, outs, builder)[-1]

    if input_cols and output_cols:
        # Multi-column mode: single Imputer node with variadic xs/ys.
        # input_name is the resolved tensor name for inputCols[0]; remaining columns
        # use their Spark column name directly (standalone, where inputCols == graph inputs).
        # Pipeline callers use the _load_pipeline special case to pre-resolve all names.
        col_inputs = [input_name] + list(input_cols[1:])
        fills      = np.array([float(data.get(c, [0.0])[0]) for c in input_cols], dtype=np.float64)
        out_names  = [builder.unique_name(oc) for oc in output_cols]
        builder.require_namespace("omle.feature")
        builder.add_node(omle.Node(
            name=builder.unique_name("imputer_model"), domain="omle.feature", op="Imputer",
            inputs=[omle.NodeInput(name=n) for n in col_inputs],
            outputs=[omle.NodeOutput(name=n, role=omle.OutputRole.TRANSFORMED_VALUE)
                     for n in out_names],
            attributes=[builder.tensor_attr("fill_tensor", f"{prefix}_fill", fills)],
        ))
        return out_names[-1]

    # Single-column (inputCol) or vector fallback.
    surrogate_cols = [k for k in data if not k.startswith("__")]
    surrogates = np.array([float(data[k][0]) for k in surrogate_cols], dtype=np.float64)
    out = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    return feature_node("Imputer", input_name, out, [
        builder.tensor_attr("fill_tensor", f"{prefix}_fill", surrogates),
    ], builder, node_name=builder.unique_name("imputer_model"))


def _impute_value(missing, cols, fills, outs, builder):
    """Imputer with a non-NaN missingValue: one Derive node per column.

    cols: the resolved input tensor per column. Returns the output names.
    """
    from omle.ir.expression import Expression
    from omle.ir.types import Scalar

    builder.require_namespace("omle.core")
    names = []
    for col, fill, out in zip(cols, fills, outs, strict=True):
        x = Expression.from_ref(col)
        expr = Expression.from_apply(
            "omle.functions.if",
            Expression.from_apply("omle.functions.equal", x,
                                  Expression.from_literal(Scalar.float(missing))),
            Expression.from_literal(Scalar.float(fill)),
            x)
        name = builder.unique_name(out)
        builder.add_node(omle.Node(
            name=builder.unique_name("imputer_model"), domain="omle.core", op="Derive",
            inputs=[omle.NodeInput(name=col)],
            outputs=[omle.NodeOutput(name=name, role=omle.OutputRole.TRANSFORMED_VALUE,
                                     type=omle.TensorType(dtype=omle.DataType.FLOAT64,
                                                          shape=[-1]))],
            attributes=[omle.Attribute(name="expr", expr=expr)],
        ))
        names.append(name)
    return names


def _tensor_width(builder, name) -> int:
    """Columns of a tensor an earlier node produced, or -1 if not declared."""
    for nd in builder.nodes:
        for o in nd.outputs:
            if o.name == name and o.type is not None and o.type.shape:
                shape = list(o.type.shape)
                return int(shape[-1]) if len(shape) >= 2 else 1
    return builder.n_features if builder.n_features > 0 else -1


def _load_robust_scaler(path, input_name, prefix, builder, meta):
    """RobustScalerModel: (x − median) / range, each part optional.

    Spark scales a feature whose interquartile range is 0 to 0; the runtime's
    RobustScaler divides only by a non-zero scale, so that range is stored as
    +inf, which gives the same 0.
    """
    data   = _read_parquet_dict(path)
    rng    = _to_array(data["range"][0])
    median = _to_array(data["median"][0])
    center = median if _spark_param(meta, "withCentering", False) else np.zeros_like(median)
    if _spark_param(meta, "withScaling", True):
        scale = np.where(rng == 0.0, np.inf, rng)
    else:
        scale = np.ones_like(rng)
    out = _spark_param(meta, "outputCol") or builder.unique_name(f"{prefix}_out")
    return feature_node("RobustScaler", input_name, out, [
        builder.tensor_attr("center", f"{prefix}_center", center),
        builder.tensor_attr("scale", f"{prefix}_scale", scale),
    ], builder, node_name=builder.unique_name("robust_scaler_model"),
       output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, len(rng)]))


def _spark_polynomial_powers(n_features: int, degree: int) -> np.ndarray:
    """Exponents of Spark's PolynomialExpansion terms, in Spark's order.

    Spark groups terms by the power of the last variable, ascending, and
    orders each group by the same rule over the remaining variables:
    [a, b] at degree 2 gives a, a², b, ab, b². The constant term is dropped.
    (scikit-learn orders by total degree instead: a, b, a², ab, b².)
    """
    def terms(n: int, max_deg: int) -> list:
        if n == 1:
            return [[p] for p in range(max_deg + 1)]
        out = []
        for p in range(max_deg + 1):
            out += [rest + [p] for rest in terms(n - 1, max_deg - p)]
        return out
    return np.array(terms(n_features, degree)[1:], dtype=np.int64)


def _load_polynomial_expansion(path, input_name, prefix, builder, meta):
    degree = int(_spark_param(meta, "degree", 2))
    width = _tensor_width(builder, input_name)
    if width <= 0:
        raise ValueError(
            "PolynomialExpansion: the width of its input vector is unknown, and the "
            "terms depend on it. Convert it inside a PipelineModel whose "
            "VectorAssembler declares the width, or pass feature_names=.")
    powers = _spark_polynomial_powers(width, degree)
    out = _spark_param(meta, "outputCol") or builder.unique_name(f"{prefix}_out")
    return feature_node("PolynomialFeatures", input_name, out, [
        builder.int_tensor_attr("powers", f"{prefix}_powers", powers),
    ], builder, node_name=builder.unique_name("polynomial_expansion"),
       output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, len(powers)]))


_TARGET_ENCODER_UNSEEN = 2147483647.0   # Int.MaxValue: the row holding global stats


def _target_encoder_tables(data, meta):
    """Per input column: (categories, encodings, unseen value).

    encoding = (count·mean + smoothing·global) / (count + smoothing), where a
    binary target stores the positive count in `stats` (mean = stats/count) and
    a continuous one stores the mean itself. Spark keeps the global statistics
    under the category Int.MaxValue; an unseen category gets the global mean
    under handleInvalid='keep', and NaN otherwise (Spark raises).
    """
    binary    = _spark_param(meta, "targetType", "binary") == "binary"
    smoothing = float(_spark_param(meta, "smoothing", 0.0))
    keep      = _spark_param(meta, "handleInvalid", "error") == "keep"
    rows = sorted(zip(data["index"], data["categories"], data["counts"], data["stats"],
                      strict=True), key=lambda r: r[0])
    tables = []
    for _idx, cats, counts, stats in rows:
        means = [(s / c if binary else s) if c else 0.0
                 for s, c in zip(stats, counts, strict=True)]
        glob = means[list(cats).index(_TARGET_ENCODER_UNSEEN)]
        enc_cats, enc_vals = [], []
        for cat, c, m in zip(cats, counts, means, strict=True):
            if cat == _TARGET_ENCODER_UNSEEN:
                continue
            enc_cats.append(float(cat))
            enc_vals.append((c * m + smoothing * glob) / (c + smoothing) if c + smoothing else glob)
        tables.append((enc_cats, enc_vals, glob if keep else float("nan")))
    return tables


def _target_encoder_node(tables, col_inputs, out_names, prefix, builder):
    cats    = np.array([c for t in tables for c in t[0]], dtype=np.float64)
    vals    = np.array([v for t in tables for v in t[1]], dtype=np.float64)
    offsets = np.array([0] + list(np.cumsum([len(t[0]) for t in tables])), dtype=np.int64)
    unseen  = np.array([t[2] for t in tables], dtype=np.float64)
    attrs = [
        builder.tensor_attr("categories", f"{prefix}_categories", cats),
        builder.int_tensor_attr("category_offsets", f"{prefix}_offsets", offsets),
        builder.tensor_attr("encoded_values", f"{prefix}_encodings", vals),
        builder.tensor_attr("default_values", f"{prefix}_unseen", unseen),
    ]
    if len(tables) == 1:
        return [feature_node("OrdinalEncoder", col_inputs[0], out_names[0], attrs, builder,
                             node_name=builder.unique_name("target_encoder_model"),
                             output_type=omle.TensorType(dtype=omle.DataType.FLOAT64,
                                                         shape=[-1]))]
    encoded = builder.unique_name(f"{prefix}_encoded")
    builder.require_namespace("omle.feature")
    builder.add_node(omle.Node(
        name=builder.unique_name("target_encoder_model"), domain="omle.feature",
        op="OrdinalEncoder", inputs=[omle.NodeInput(name=c) for c in col_inputs],
        outputs=[omle.NodeOutput(name=encoded, type=omle.TensorType(
            dtype=omle.DataType.FLOAT64, shape=[-1, len(tables)]))],
        attributes=attrs,
    ))
    names = []
    for i, out in enumerate(out_names):
        name = builder.unique_name(out)
        core_node("TakeSlots", [encoded], name, [builder.attr_is("indices", [i])], builder,
                  output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]))
        names.append(name)
    return names


def _load_target_encoder(path, input_name, prefix, builder, meta):
    """TargetEncoderModel (Spark 4.0+): category → smoothed target mean."""
    tables = _target_encoder_tables(_read_parquet_dict(path), meta)
    input_cols  = _spark_param(meta, "inputCols") or []
    output_cols = _spark_param(meta, "outputCols") or []
    if len(tables) > 1:
        col_inputs = [input_name] + list(input_cols[1:])
        outs = list(output_cols)
    else:
        col_inputs = [input_name]
        outs = [_spark_param(meta, "outputCol") or (output_cols or [f"{prefix}_out"])[0]]
    return _target_encoder_node(tables, col_inputs, outs, prefix, builder)[-1]


def _index_to_string(input_name, out, labels, builder):
    """IndexToString: index → labels[index], as a string output.

    An index with no label, or a missing one, gives the empty string; Spark
    raises there. A fractional index (which Spark truncates) has no label.
    """
    builder.require_namespace("omle.feature")
    keys = np.arange(len(labels), dtype=np.float64)
    builder.add_node(omle.Node(
        name=builder.unique_name("index_to_string"), domain="omle.feature", op="MapValues",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=out, role=omle.OutputRole.TRANSFORMED_VALUE,
                                 type=omle.TensorType(dtype=omle.DataType.STRING, shape=[-1]))],
        attributes=[
            builder.tensor_attr("keys", f"{out}_keys", keys),
            builder.string_tensor_attr("values", f"{out}_labels", [str(x) for x in labels]),
        ],
    ))
    return out


def _load_index_to_string(path, input_name, prefix, builder, meta):
    labels = _spark_param(meta, "labels") or []
    if not labels:
        raise NotImplementedError(
            "IndexToString without a labels parameter reads them from its input "
            "column's metadata, which a saved model does not keep; set labels.")
    out = _spark_param(meta, "outputCol") or builder.unique_name(f"{prefix}_out")
    return _index_to_string(input_name, out, labels, builder)


def _load_dct(path, input_name, prefix, builder, meta):
    """DCT: Spark's orthonormal DCT-II (inverse=True: its transpose, DCT-III).

    A fixed linear map, so it runs as the PCA operator — (x − 0) · Mᵀ — with
    the DCT matrix as its components.
    """
    n = _tensor_width(builder, input_name)
    if n <= 0:
        raise ValueError(
            "DCT: the width of its input vector is unknown, and the transform "
            "depends on it. Convert it inside a PipelineModel whose VectorAssembler "
            "declares the width, or pass feature_names=.")
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] /= np.sqrt(2.0)
    if _spark_param(meta, "inverse", False):
        m = m.T
    out = _spark_param(meta, "outputCol") or builder.unique_name(f"{prefix}_out")
    return feature_node("PCA", input_name, out, [
        builder.attr_i("n_components", n),
        builder.tensor_attr("components", f"{prefix}_dct", m),
    ], builder, node_name=builder.unique_name("dct"),
       output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n]))


def _string_indexer_sizes(stage_path, meta) -> List[int]:
    """Categories per output column, as Spark's nominal metadata counts them:
    the labels, plus "__unknown" under handleInvalid='keep'."""
    data = _read_parquet_dict(stage_path)
    if "labelsArray" in data and data["labelsArray"]:
        arrays = list(data["labelsArray"][0])
    else:
        arrays = [list(data["labels"][0])]
    extra = 1 if _spark_param(meta, "handleInvalid", "error") == "keep" else 0
    return [len(a) + extra for a in arrays]


def _interaction(input_tensors, out, prefix, builder):
    """Interaction: every product of one element from each input.

    Spark orders the products row-major, the first input outermost, and
    one-hot encodes a nominal input (a StringIndexer output) over all its
    categories first. Concatenated, that is PolynomialFeatures with one
    exponent per input in each term.
    """
    import itertools
    groups = []
    for t in input_tensors:
        size = builder.nominal_sizes.get(t)
        if size is not None:
            onehot = builder.unique_name(f"{prefix}_{t}_onehot")
            feature_node("OneHotEncoder", t, onehot, [
                builder.tensor_attr("categories", f"{onehot}_cats",
                                    np.arange(size, dtype=np.float64)),
                builder.int_tensor_attr("category_offsets", f"{onehot}_offsets",
                                        np.array([0, size], dtype=np.int64)),
            ], builder, output_type=omle.TensorType(dtype=omle.DataType.FLOAT64,
                                                    shape=[-1, size]))
            groups.append((onehot, size))
        else:
            produced = {o.name for nd in builder.nodes for o in nd.outputs}
            # A raw pipeline column is one scalar; only a produced tensor can
            # be a vector (and _tensor_width's model-width fallback would
            # misread a raw column as the whole feature vector).
            w = _tensor_width(builder, t) if t in produced else 1
            if w <= 0:
                raise ValueError(f"Interaction: the width of input '{t}' is unknown.")
            groups.append((t, w))
    offsets = np.cumsum([0] + [w for _, w in groups])
    total = int(offsets[-1])
    rows = []
    for combo in itertools.product(*(range(w) for _, w in groups)):
        r = np.zeros(total, dtype=np.int64)
        for g, j in enumerate(combo):
            r[offsets[g] + j] = 1
        rows.append(r)
    powers = np.array(rows, dtype=np.int64)
    merged = builder.unique_name(f"{prefix}_inputs")
    core_node("Concat", [t for t, _ in groups], merged, [], builder,
              output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, total]))
    return feature_node("PolynomialFeatures", merged, out, [
        builder.int_tensor_attr("powers", f"{prefix}_powers", powers),
    ], builder, node_name=builder.unique_name("interaction"),
       output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, len(powers)]))


def _feature_hasher(meta, input_tensors, in_cols, out, builder):
    """FeatureHasher: the runtime operator of the same name.

    Which inputs are strings is not in the saved model, so the operator reads
    it off each input tensor at run time; categoricalCols marks the numeric
    columns hashed by value instead of added as values.
    """
    nf  = int(_spark_param(meta, "numFeatures", 1 << 18))
    cat = set(_spark_param(meta, "categoricalCols") or [])
    builder.require_namespace("omle.feature")
    builder.add_node(omle.Node(
        name=builder.unique_name("feature_hasher"), domain="omle.feature", op="FeatureHasher",
        inputs=[omle.NodeInput(name=t) for t in input_tensors],
        outputs=[omle.NodeOutput(name=out, role=omle.OutputRole.TRANSFORMED_VALUE,
                                 type=omle.TensorType(dtype=omle.DataType.FLOAT64,
                                                      shape=[-1, nf]))],
        attributes=[
            builder.attr_i("num_features", nf),
            omle.Attribute(name="column_names", strings=[str(c) for c in in_cols]),
            builder.attr_is("categorical", [1 if c in cat else 0 for c in in_cols]),
        ],
    ))
    return out


def _load_vector_indexer(path, input_name, prefix, builder, meta):
    """VectorIndexerModel: categorical features of a vector → category index.

    Features with a category map are encoded (value → index; an unseen value
    → the number of categories under handleInvalid='keep', NaN otherwise, as
    Spark raises or drops the row); the others pass through. Split, encode,
    then put the columns back in their order.
    """
    data = _read_parquet_dict(path)
    n    = int(data["numFeatures"][0])
    maps = {int(f): sorted(m, key=lambda kv: kv[1]) for f, m in data["categoryMaps"][0]}
    keep = _spark_param(meta, "handleInvalid", "error") == "keep"
    out  = _spark_param(meta, "outputCol") or builder.unique_name(f"{prefix}_out")
    vec_t = omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n])
    if not maps:
        core_node("TakeSlots", [input_name], out, [builder.attr_is("indices", list(range(n)))],
                  builder, output_type=vec_t)
        return out
    cat  = sorted(maps)
    rest = [i for i in range(n) if i not in maps]
    cats = np.array([v for f in cat for v, _ in maps[f]], dtype=np.float64)
    vals = np.array([float(i) for f in cat for _, i in maps[f]], dtype=np.float64)
    offs = np.array([0] + list(np.cumsum([len(maps[f]) for f in cat])), dtype=np.int64)
    unseen = np.array([float(len(maps[f])) if keep else float("nan") for f in cat])
    sel = builder.unique_name(f"{prefix}_categorical")
    core_node("TakeSlots", [input_name], sel, [builder.attr_is("indices", cat)], builder,
              output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, len(cat)]))
    enc = builder.unique_name(f"{prefix}_indexed")
    feature_node("OrdinalEncoder", sel, enc, [
        builder.tensor_attr("categories", f"{prefix}_values", cats),
        builder.int_tensor_attr("category_offsets", f"{prefix}_offsets", offs),
        builder.tensor_attr("encoded_values", f"{prefix}_indices", vals),
        builder.tensor_attr("default_values", f"{prefix}_unseen", unseen),
    ], builder, node_name=builder.unique_name("vector_indexer_model"),
       output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, len(cat)]))
    parts = [enc]
    if rest:
        kept = builder.unique_name(f"{prefix}_continuous")
        core_node("TakeSlots", [input_name], kept, [builder.attr_is("indices", rest)], builder,
                  output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, len(rest)]))
        parts.append(kept)
    merged = builder.unique_name(f"{prefix}_merged")
    core_node("Concat", parts, merged, [], builder, output_type=vec_t)
    order = cat + rest
    core_node("TakeSlots", [merged], out, [builder.attr_is("indices", [order.index(i) for i in range(n)])],
              builder, output_type=vec_t)
    return out


def _load_brp_lsh(path, input_name, prefix, builder, meta):
    """BucketedRandomProjectionLSHModel: hash i = floor(x·rᵢ / bucketLength).

    Spark's output is an array of 1-element vectors; here it is one row of
    numHashTables values. Only transform converts: approxNearestNeighbors and
    approxSimilarityJoin search a dataset, which a per-row model cannot.
    """
    from omle.ir.expression import Expression
    from omle.ir.types import Scalar

    r = _to_matrix(_read_parquet_dict(path)["randUnitVectors"][0])   # tables × dim
    t, d = r.shape
    if builder.n_features < 0:
        builder.n_features = d
    length = float(_spark_param(meta, "bucketLength"))
    f64 = omle.DataType.FLOAT64
    proj = feature_node("PCA", input_name, builder.unique_name(f"{prefix}_projection"), [
        builder.attr_i("n_components", t),
        builder.tensor_attr("components", f"{prefix}_unit_vectors", r),
    ], builder, node_name=builder.unique_name("brp_projection"),
       output_type=omle.TensorType(dtype=f64, shape=[-1, t]))
    out = _spark_param(meta, "outputCol") or builder.unique_name(f"{prefix}_out")
    expr = Expression.from_apply("omle.functions.floor", Expression.from_apply(
        "omle.functions.div", Expression.from_ref(proj),
        Expression.from_literal(Scalar.float(length))))
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name=builder.unique_name("bucketed_random_projection_lsh_model"),
        domain="omle.core", op="Derive", inputs=[omle.NodeInput(name=proj)],
        outputs=[omle.NodeOutput(name=out, role=omle.OutputRole.TRANSFORMED_VALUE,
                                 type=omle.TensorType(dtype=f64, shape=[-1, t]))],
        attributes=[omle.Attribute(name="expr", expr=expr)],
    ))
    return out


_MINHASH_PRIME = 2038074743   # MinHashLSH.HASH_PRIME


def _load_minhash_lsh(path, input_name, prefix, builder, meta):
    """MinHashLSHModel: hash i = min over non-zero j of ((1 + j)·aᵢ + bᵢ) mod p.

    Every ((1 + j)·aᵢ + bᵢ) mod p is a constant, so hash i is the constant of
    the first non-zero feature in order of increasing constant: a chain of
    "xⱼ ≠ 0" tests, one decision tree per hash table, then Concat. A NaN
    counts as non-zero, as Spark keeps it in the sparse vector. A row with no
    non-zero feature, which Spark rejects, gives NaN. Output as for
    BucketedRandomProjectionLSHModel: one row of numHashTables values.
    """
    coef = [int(c) for c in _read_parquet_dict(path)["randCoefficients"][0]]
    pairs = list(zip(coef[0::2], coef[1::2], strict=True))
    d = _tensor_width(builder, input_name)
    if d <= 0:
        d = builder.n_features
    if d <= 0:
        raise ValueError(
            "MinHashLSH: the width of its input vector is unknown, and the hashes "
            "depend on it. Convert it inside a PipelineModel whose VectorAssembler "
            "declares the width, or pass n_features=.")
    f64 = omle.DataType.FLOAT64
    builder.require_namespace("omle.ml")
    parts = []
    for i, (a, b) in enumerate(pairs):
        consts = [((1 + j) * a + b) % _MINHASH_PRIME for j in range(d)]
        order = sorted(range(d), key=lambda j: (consts[j], j))
        n = 2 * d + 1
        # node 2m tests feature order[m]: ≠ 0 → leaf 2m+1, else → node 2m+2.
        kind, feat, ops, leaf, cidx, coff, ccount, dflt = [], [], [], [], [], [], [], []
        for m, j in enumerate(order):
            kind += [TreeNodeKind.BRANCH, TreeNodeKind.LEAF]
            feat += [j, 0]
            ops += [TreeSplitOp.NOT_EQUAL, TreeSplitOp.SPLIT_OP_UNSPECIFIED]
            leaf += [0.0, float(consts[j])]
            coff += [len(cidx), len(cidx) + 2]
            cidx += [2 * m + 1, 2 * m + 2]
            ccount += [2, 0]
            dflt += [2 * m + 1, 0]          # NaN is a non-zero entry
        kind.append(TreeNodeKind.LEAF)
        feat.append(0)
        ops.append(TreeSplitOp.SPLIT_OP_UNSPECIFIED)
        leaf.append(float("nan"))
        coff.append(len(cidx))
        ccount.append(0)
        dflt.append(0)
        tree = Tree(
            num_nodes=n, node_kind=kind, split_feature=feat,
            split_threshold=builder.body_tensor_value(f"{prefix}_thresholds_{i}", np.zeros(n)),
            split_op=ops, children_index=cidx, children_offset=coff, children_count=ccount,
            default_child=dflt,
            leaf_value=builder.body_tensor_value(f"{prefix}_hashes_{i}", np.array(leaf)),
        )
        part = builder.unique_name(f"{prefix}_hash_{i}")
        builder.add_node(omle.Node(
            name=builder.unique_name("min_hash_lsh_table"), domain="omle.ml", op="TreeEnsemble",
            inputs=[omle.NodeInput(name=input_name)],
            outputs=[omle.NodeOutput(name=part, role=omle.OutputRole.TRANSFORMED_VALUE,
                                     type=omle.TensorType(dtype=f64, shape=[-1]))],
            tree_ensemble=TreeEnsemble(task_type=TaskType.REGRESSION, trees=[tree],
                                       aggregation=TreeAggregation.SUM),
        ))
        parts.append(part)
    out = _spark_param(meta, "outputCol") or builder.unique_name(f"{prefix}_out")
    core_node("Concat", parts, out, [], builder,
              output_type=omle.TensorType(dtype=f64, shape=[-1, len(parts)]))
    return out


def _load_pca(path, input_name, prefix, builder, meta):
    pm   = meta.get("paramMap", {})
    data = _read_parquet_dict(path)
    k    = int(pm.get("k", 1))
    pc   = _to_matrix(data["pc"][0])
    comp = pc.T
    builder.n_features = pc.shape[0]
    attrs = [
        builder.attr_i("n_components", k),
        builder.tensor_attr("components", f"{prefix}_components", comp),
    ]
    if "mean" in data and data["mean"] and data["mean"][0] is not None:
        mean_arr = _to_array(data["mean"][0])
        if len(mean_arr) > 0:
            attrs.append(builder.tensor_attr("mean", f"{prefix}_mean", mean_arr))
    out      = meta.get("paramMap", {}).get("outputCol") or builder.unique_name(f"{prefix}_out")
    fn       = [f"pca{i}" for i in range(k)]
    out_type = omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, k])
    return feature_node("PCA", input_name, out, attrs, builder, field_names=fn, output_type=out_type,
                        node_name=builder.unique_name("pca_model"))


# The seed Spark's LocalLDAModel starts every document's inference from. The ml
# model builds its mllib model, seeding it with getSeed, while it is being
# constructed: before fit() or load() sets the seed param. So the seed is always
# the param's default, the Java hashCode of the class name,
# "org.apache.spark.ml.clustering.LocalLDAModel".hashCode, whatever seed the
# model was trained with.
_LOCAL_LDA_SEED = 1421925485


def _load_lda(path, input_name, prefix, builder, meta):
    """LocalLDAModel (online) or DistributedLDAModel (EM) → LatentDirichletAllocation.

    Spark's transform is the variational E-step the operator specifies, with
    Spark's settings: per-topic alpha, no iteration cap, 1e-100 added to the phi
    normaliser, and zeros for an empty document.
    """
    if _short_class(meta.get("class", "")) == "DistributedLDAModel":
        old   = os.path.join(path, "oldModel")
        ometa = _read_metadata(old)
        k, vocab = int(ometa["k"]), int(ometa["vocabSize"])
        # Term vertices of the EM graph carry the topic counts; vertex id
        # -(1 + term) holds term `term`. A term no document used has no vertex.
        counts = _read_parquet_dict(old, "data/topicCounts")
        lam = np.zeros((k, vocab))
        for vid, weights in zip(counts["id"], counts["topicWeights"], strict=True):
            if vid < 0:
                lam[:, -(1 + vid)] = _to_array(weights)
        alpha = np.asarray(ometa["docConcentration"], dtype=np.float64)
        # Spark seeds an EM model's inference at random each time it is loaded,
        # so its own output moves by about 1e-5 from load to load. All ones, the
        # mean of the Gamma(s, 1/s) draw, is the honest fixed point.
        init = None
    else:
        data  = _read_parquet_dict(path)
        lam   = _to_matrix(data["topicsMatrix"][0]).T          # [vocab, k] → [k, vocab]
        k     = lam.shape[0]
        alpha = _to_array(data["docConcentration"][0])
        shape = float(data["gammaShape"][0])
        init  = np.asarray(gamma_draws(shape, 1.0 / shape, k, _LOCAL_LDA_SEED))
    if alpha.size == 1:
        alpha = np.full(k, float(alpha[0]))
    builder.n_features = lam.shape[1]
    attrs = [
        builder.tensor_attr("components", f"{prefix}_components", lam),
        builder.attr_fs("doc_topic_prior", alpha.tolist()),
        builder.attr_i("max_doc_update_iter", 0),
        builder.attr_f("mean_change_tol", 1e-3),
        builder.attr_f("phi_norm_epsilon", 1e-100),
        builder.attr_s("empty_document", "zeros"),
        builder.attr_s("digamma", "commons-math"),     # Breeze -> Commons Math Gamma.digamma
    ]
    if init is not None:
        attrs.append(builder.attr_fs("initial_doc_topic", init.tolist()))
    out = _spark_param(meta, "topicDistributionCol") or builder.unique_name(f"{prefix}_out")
    return feature_node("LatentDirichletAllocation", input_name, out, attrs, builder,
                        field_names=[f"topic{i}" for i in range(k)],
                        output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, k]),
                        node_name=builder.unique_name("lda_model"))


def _fpgrowth_rules(itemsets, freqs, min_confidence):
    """The association rules FPGrowthModel derives from its frequent itemsets.

    The saved model holds only the itemsets; Spark rebuilds the rules on load
    (mllib AssociationRules): for each itemset of two or more items and each
    item c in it, (itemset without c) -> c, kept when the confidence
    freq(itemset) / freq(itemset without c) reaches minConfidence. Every subset
    of a frequent itemset is frequent, so its frequency is always on hand.
    """
    freq = {frozenset(items): f for items, f in zip(itemsets, freqs, strict=True)}
    rules = []
    for items, f in zip(itemsets, freqs, strict=True):
        if len(items) < 2:
            continue
        for c in items:
            antecedent = [i for i in items if i != c]
            if f / freq[frozenset(antecedent)] >= min_confidence:
                rules.append((antecedent, c, f / freq[frozenset(antecedent)]))
    return rules


def _load_fpgrowth(path, input_name, prefix, builder, meta):
    """FPGrowthModel → AssociationRules: the transform's prediction column."""
    data = _read_parquet_dict(path)
    itemsets = data["items"]
    if any(not isinstance(i, str) for items in itemsets for i in items):
        raise NotImplementedError(
            "FPGrowthModel: only string items convert; the model's items are not all strings")
    rules = _fpgrowth_rules(itemsets, data["freq"],
                            float(_spark_param(meta, "minConfidence", 0.8)))
    antecedents, ante_off, consequents, conf = [], [0], [], []
    for antecedent, consequent, confidence in rules:
        antecedents += antecedent
        ante_off.append(len(antecedents))
        consequents.append(consequent)
        conf.append(confidence)
    width = max(1, len(set(consequents)))
    out = _spark_param(meta, "predictionCol") or builder.unique_name(f"{prefix}_out")
    builder.require_namespace("omle.ml")
    builder.add_node(omle.Node(
        name=builder.unique_name("fp_growth_model"), domain="omle.ml", op="AssociationRules",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=out, role=omle.OutputRole.TRANSFORMED_VALUE,
                                 type=omle.TensorType(dtype=omle.DataType.STRING,
                                                      shape=[-1, width]))],
        attributes=[
            builder.attr_ss("antecedents", antecedents),
            builder.attr_is("antecedent_offsets", ante_off),
            builder.attr_ss("consequents", consequents),
            builder.attr_is("consequent_offsets", list(range(len(consequents) + 1))),
            builder.attr_fs("confidence", conf),
        ],
    ))
    return out


def _load_vector_assembler(input_names, prefix, builder):
    out = builder.unique_name(f"{prefix}_out")
    # field_names: the individual column names assembled into the vector
    fn = list(input_names) if isinstance(input_names, (list, tuple)) else []
    return core_node("Concat", input_names, out, [], builder, field_names=fn)


# ── Estimator loaders ──────────────────────────────────────────────────────────

def _load_linear_regression(path, input_name, builder, meta):
    data    = _read_parquet_dict(path)
    coef    = _to_array(data["coefficients"][0])
    if builder.n_features < 0:
        builder.n_features = len(coef)
    builder.require_namespace("omle.ml")
    outputs = make_node_outputs(TaskType.REGRESSION)
    builder.add_node(omle.Node(
        name="linear_regression_model", domain="omle.ml", op="Linear",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=outputs,
        linear=Linear(
            task_type=TaskType.REGRESSION,
            coefficients=builder.body_tensor_value("linear_weights", coef),
            intercept=builder.body_tensor_value("linear_intercept",
                                                np.array([float(data["intercept"][0])])),
        ),
    ))
    return [o.name for o in outputs]


def _load_logistic_regression(path, input_name, builder, meta):
    data        = _read_parquet_dict(path)
    # numClasses is stored in the parquet data (not in the metadata JSON) for Spark LR.
    num_classes = int(data["numClasses"][0]) if "numClasses" in data else int(meta.get("numClasses", 2))
    task        = TaskType.BINARY if num_classes == 2 else TaskType.MULTICLASS
    coef_col = "coefficientMatrix" if "coefficientMatrix" in data else "coefficients"
    bias_col = "interceptVector"   if "interceptVector"   in data else "intercept"
    coef_mat = _to_matrix(data[coef_col][0])
    bias_vec = _to_array(data[bias_col][0])
    if builder.n_features < 0:
        builder.n_features = coef_mat.shape[1]
    if num_classes == 2:
        coef_data = coef_mat.ravel()
        post      = PostTransform.SIGMOID
    else:
        coef_data = coef_mat
        post      = PostTransform.SOFTMAX
    builder.require_namespace("omle.ml")
    builder.n_classes = num_classes
    outputs = make_node_outputs(task)
    builder.add_node(omle.Node(
        name="logistic_regression_model", domain="omle.ml", op="Linear",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=outputs,
        linear=Linear(
            task_type=task,
            coefficients=builder.body_tensor_value("linear_weights", coef_data),
            intercept=builder.body_tensor_value("linear_intercept", bias_vec),
            post_transform=post,
        ),
    ))
    return [o.name for o in outputs]


def _load_dt_classifier(path, input_name, builder, meta):
    num_classes = int(meta.get("numClasses", 2))
    task        = TaskType.BINARY if num_classes == 2 else TaskType.MULTICLASS
    builder.n_classes = num_classes
    if meta.get("numFeatures") and builder.n_features < 0:
        builder.n_features = int(meta["numFeatures"])
    data        = _read_parquet_dict(path)
    rows        = _dt_node_rows(data)
    if num_classes == 2:
        tree     = _build_tree(rows, _class_prob_leaf(1), builder)
        ensemble = TreeEnsemble(task_type=task, trees=[tree], aggregation=TreeAggregation.AVERAGE)
    else:
        trees, tree_group = [], []
        for k in range(num_classes):
            trees.append(_build_tree(rows, _class_prob_leaf(k), builder))
            tree_group.append(k)
        # Per-class leaf fractions already sum to 1; SOFT_VOTE without SOFTMAX is correct.
        ensemble = TreeEnsemble(
            task_type=task, trees=trees, aggregation=TreeAggregation.SOFT_VOTE, tree_group=tree_group,
        )
    return _tree_ensemble_node(input_name, task, ensemble, builder, "decision_tree_classification_model")


def _load_dt_regressor(path, input_name, builder, meta):
    if meta.get("numFeatures") and builder.n_features < 0:
        builder.n_features = int(meta["numFeatures"])
    data     = _read_parquet_dict(path)
    tree     = _build_tree(_dt_node_rows(data), _regression_leaf, builder)
    ensemble = TreeEnsemble(task_type=TaskType.REGRESSION, trees=[tree], aggregation=TreeAggregation.AVERAGE)
    return _tree_ensemble_node(input_name, TaskType.REGRESSION, ensemble, builder, "decision_tree_regression_model")


def _load_rf_classifier(path, input_name, builder, meta):
    num_classes = int(meta.get("numClasses", 2))
    task        = TaskType.BINARY if num_classes == 2 else TaskType.MULTICLASS
    builder.n_classes = num_classes
    if meta.get("numFeatures") and builder.n_features < 0:
        builder.n_features = int(meta["numFeatures"])
    data        = _read_parquet_dict(path)
    tree_dict   = _group_by_tree(data)
    if num_classes == 2:
        trees    = [_build_tree(tree_dict[i], _class_prob_leaf(1), builder) for i in sorted(tree_dict)]
        ensemble = TreeEnsemble(task_type=task, trees=trees, aggregation=TreeAggregation.AVERAGE)
    else:
        trees, tree_group = [], []
        for i in sorted(tree_dict):
            for k in range(num_classes):
                trees.append(_build_tree(tree_dict[i], _class_prob_leaf(k), builder))
                tree_group.append(k)
        # Per-class leaf fractions already sum to 1; SOFT_VOTE without SOFTMAX is correct.
        ensemble = TreeEnsemble(
            task_type=task, trees=trees, aggregation=TreeAggregation.SOFT_VOTE, tree_group=tree_group,
        )
    return _tree_ensemble_node(input_name, task, ensemble, builder, "random_forest_classification_model")


def _load_rf_regressor(path, input_name, builder, meta):
    if meta.get("numFeatures") and builder.n_features < 0:
        builder.n_features = int(meta["numFeatures"])
    data      = _read_parquet_dict(path)
    tree_dict = _group_by_tree(data)
    trees     = [_build_tree(tree_dict[i], _regression_leaf, builder) for i in sorted(tree_dict)]
    ensemble  = TreeEnsemble(task_type=TaskType.REGRESSION, trees=trees, aggregation=TreeAggregation.AVERAGE)
    return _tree_ensemble_node(input_name, TaskType.REGRESSION, ensemble, builder, "random_forest_regression_model")


def _load_gbt_classifier(path, input_name, builder, meta):
    builder.n_classes = 2
    if meta.get("numFeatures") and builder.n_features < 0:
        builder.n_features = int(meta["numFeatures"])
    data      = _read_parquet_dict(path)
    tree_dict = _group_by_tree(data)
    weights   = _gbt_weights_or_fail(path, meta, len(tree_dict), "GBTClassifier")
    # Spark binary GBT converts raw score F → P via sigmoid(2*F); multiply weights by 2
    # so the runtime's sigmoid(sum) matches Spark's sigmoid(2*sum).
    trees = [
        _build_tree(tree_dict[i], _gbt_leaf(2.0 * weights[i]), builder)
        for i in sorted(tree_dict)
    ]
    ensemble = TreeEnsemble(
        task_type=TaskType.BINARY, trees=trees, aggregation=TreeAggregation.SUM,
        post_transform=PostTransform.SIGMOID,
    )
    return _tree_ensemble_node(input_name, TaskType.BINARY, ensemble, builder, "gbt_classification_model")


def _load_gbt_regressor(path, input_name, builder, meta):
    if meta.get("numFeatures") and builder.n_features < 0:
        builder.n_features = int(meta["numFeatures"])
    data      = _read_parquet_dict(path)
    tree_dict = _group_by_tree(data)
    weights   = _gbt_weights_or_fail(path, meta, len(tree_dict), "GBTRegressor")
    trees = [
        _build_tree(tree_dict[i], _gbt_leaf(weights[i]), builder)
        for i in sorted(tree_dict)
    ]
    ensemble = TreeEnsemble(task_type=TaskType.REGRESSION, trees=trees, aggregation=TreeAggregation.SUM)
    return _tree_ensemble_node(input_name, TaskType.REGRESSION, ensemble, builder, "gbt_regression_model")


def _load_naive_bayes(path, input_name, builder, meta):
    pm         = meta.get("paramMap", {})
    model_type = pm.get("modelType", "multinomial")
    data       = _read_parquet_dict(path)
    pi_arr    = _to_array(data["pi"][0])
    theta_mat = _to_matrix(data["theta"][0])
    num_classes, num_features = theta_mat.shape
    builder.n_classes = num_classes
    if builder.n_features < 0:
        builder.n_features = num_features
    builder.require_namespace("omle.ml")
    outputs = make_node_outputs(TaskType.MULTICLASS)
    if model_type == "gaussian":
        sigma_mat = _to_matrix(data["sigma"][0])
        nb_body   = NaiveBayesBody(
            task_type=TaskType.MULTICLASS,
            class_log_priors=builder.body_tensor_value("nb_class_log_priors", pi_arr),
            gaussian=GaussianNaiveBayes(
                means=builder.body_tensor_value("nb_means", theta_mat),
                variances=builder.body_tensor_value("nb_variances", sigma_mat),
            ),
        )
    elif model_type == "bernoulli":
        nb_body = NaiveBayesBody(
            task_type=TaskType.MULTICLASS,
            class_log_priors=builder.body_tensor_value("nb_class_log_priors", pi_arr),
            bernoulli=BernoulliNaiveBayes(
                feature_log_prob=builder.body_tensor_value("nb_feature_log_prob", theta_mat),
            ),
        )
    else:
        nb_body = NaiveBayesBody(
            task_type=TaskType.MULTICLASS,
            class_log_priors=builder.body_tensor_value("nb_class_log_priors", pi_arr),
            multinomial=MultinomialNaiveBayes(
                feature_log_prob=builder.body_tensor_value("nb_feature_log_prob", theta_mat),
            ),
        )
    builder.add_node(omle.Node(
        name="naive_bayes_model", domain="omle.ml", op="NaiveBayes",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=outputs,
        naive_bayes=nb_body,
    ))
    return [o.name for o in outputs]


def _load_kmeans(path, input_name, builder, meta):
    data       = _read_parquet_dict(path)
    idx_col    = data["clusterIdx"]
    center_col = data["clusterCenter"]
    centers    = [_to_array(c) for _, c in sorted(zip(idx_col, center_col, strict=True))]
    mat        = np.vstack(centers)
    if builder.n_features < 0:
        builder.n_features = mat.shape[1]
    builder.require_namespace("omle.ml")
    outputs = make_node_outputs(TaskType.CLUSTERING)
    builder.add_node(omle.Node(
        name="k_means_model", domain="omle.ml", op="Clustering",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=outputs,
        clustering=Clustering(
            task_type=TaskType.CLUSTERING,
            prototype=PrototypeClustering(
                centers=builder.body_tensor_value("kmeans_centers", mat),
                distance_measure=DistanceMeasure.EUCLIDEAN,
            )
        ),
    ))
    return [o.name for o in outputs]


def _load_linear_svc(path, input_name, builder, meta):
    builder.n_classes = 2
    data    = _read_parquet_dict(path)
    if builder.n_features < 0:
        builder.n_features = len(_to_array(data["coefficients"][0]))
    builder.require_namespace("omle.ml")
    outputs = make_node_outputs(TaskType.BINARY)
    builder.add_node(omle.Node(
        name="linear_svc_model", domain="omle.ml", op="SVM",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=outputs,
        svm=SVM(
            task_type=TaskType.BINARY,
            linear=LinearSVM(
                coefficients=builder.body_tensor_value("svm_coef", _to_array(data["coefficients"][0])),
                intercept=builder.body_tensor_value("svm_intercept",
                                                    np.array([float(data["intercept"][0])])),
            ),
        ),
    ))
    return [o.name for o in outputs]


def _load_mlp_classifier(path, input_name, builder, meta):
    pm          = meta.get("paramMap", {})
    layer_sizes = list(pm["layers"])
    data        = _read_parquet_dict(path)
    weights_flat = _to_array(data["weights"][0])
    n_layers  = len(layer_sizes)
    task      = TaskType.BINARY if layer_sizes[-1] == 2 else TaskType.MULTICLASS
    builder.n_classes = layer_sizes[-1]
    if builder.n_features < 0:
        builder.n_features = layer_sizes[0]
    dense_layers: List[DenseLayer] = []
    offset = 0
    for layer in range(n_layers - 1):
        in_size, out_size = layer_sizes[layer], layer_sizes[layer + 1]
        w_slice = weights_flat[offset:offset + out_size * in_size]
        b_slice = weights_flat[offset + out_size * in_size:offset + out_size * in_size + out_size]
        offset += out_size * in_size + out_size
        w    = w_slice.reshape(out_size, in_size, order="F")
        is_output  = layer == n_layers - 2
        activation = NeuralNetworkActivation.SOFTMAX if is_output else NeuralNetworkActivation.LOGISTIC
        dense_layers.append(DenseLayer(
            weights=builder.body_tensor_value(f"mlp_w{layer}", w),
            bias=builder.body_tensor_value(f"mlp_b{layer}", b_slice),
            activation=activation,
            name=f"layer_{layer}",
        ))
    builder.require_namespace("omle.ml")
    outputs = make_node_outputs(task)
    builder.add_node(omle.Node(
        name="multilayer_perceptron_classification_model", domain="omle.ml", op="NeuralNetwork",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=outputs,
        neural_network=NeuralNetwork(task_type=TaskType.MULTICLASS, layers=dense_layers),
    ))
    return [o.name for o in outputs]


def _load_gaussian_mixture(path, input_name, builder, meta):
    data = _read_parquet_dict(path)
    # Spark 4.0+: single-row list columns "weights"/"mus"/"sigmas"
    # Spark 3.x:  per-component rows "weight"/"mean"/"cov"
    if "weights" in data:
        weights = np.asarray(data["weights"][0], dtype=np.float64)
        means   = np.array([_to_array(m) for m in data["mus"][0]], dtype=np.float64)
        covs    = np.array([_to_matrix(c) for c in data["sigmas"][0]], dtype=np.float64)
    else:
        weights = np.asarray(data["weight"], dtype=np.float64)
        means   = np.array([_to_array(m) for m in data["mean"]], dtype=np.float64)
        covs    = np.array([_to_matrix(c) for c in data["cov"]], dtype=np.float64)
    k, d    = means.shape
    if builder.n_features < 0:
        builder.n_features = d
    builder.require_namespace("omle.ml")
    outputs = make_node_outputs(TaskType.CLUSTERING) + [
        # The probability column: the Clustering scores output of a mixture.
        omle.NodeOutput(name="probability", role=omle.OutputRole.PROBABILITY,
                        type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, k]))]
    builder.add_node(omle.Node(
        name="gaussian_mixture_model", domain="omle.ml", op="Clustering",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=outputs,
        clustering=Clustering(
            task_type=TaskType.CLUSTERING,
            gaussian_mixture=GaussianMixtureClustering(
                weights=builder.body_tensor_value("gmm_weights", weights),
                means=builder.body_tensor_value("gmm_means", means),
                covariances=builder.body_tensor_value("gmm_covs", covs),     # [K, F, F]
                covariance_type=CovarianceType.FULL,
                # Spark's probability column: (eps + w * pdf) / sum, eps its
                # MLUtils.EPSILON.
                probability_epsilon=float(np.finfo(np.float64).eps),
                # Spark's MultivariateGaussian: eigendecomposition with a
                # pseudo-inverse (a singular covariance is allowed).
                factorization="EIGEN_PSEUDO_INVERSE",
            )
        ),
    ))
    return [o.name for o in outputs]


# Spark's GLM links. A family supplies its link when `link` is unset, and
# Spark saves no default for it, so the family's must be looked up.
_GLM_FAMILY_LINK = {"gaussian": "identity", "binomial": "logit", "poisson": "log",
                    "gamma": "inverse"}
_GLM_LINK_TO_POST: dict = {
    "identity": PostTransform.IDENTITY,
    "log":      PostTransform.EXP,
    "logit":    PostTransform.LOGIT,
    "probit":   PostTransform.PROBIT,
    "cloglog":  PostTransform.CLOGLOG,
}


def _glm_link(meta) -> tuple:
    """The link a GeneralizedLinearRegressionModel predicts with, as Spark
    resolves it: ("name",) or ("power", p) for a tweedie power link."""
    family = str(_spark_param(meta, "family", "gaussian")).lower()
    if family == "tweedie":
        # Tweedie ignores `link`: its link is mu^linkPower, linkPower
        # defaulting to 1 - variancePower, and 0 meaning log.
        power = _spark_param(meta, "linkPower")
        if power is None:
            power = 1.0 - float(_spark_param(meta, "variancePower", 0.0))
        power = float(power)
        return ("log",) if power == 0 else ("identity",) if power == 1 else ("power", power)
    link = _spark_param(meta, "link") or _GLM_FAMILY_LINK.get(family)
    if link is None:
        raise ValueError(f"GeneralizedLinearRegressionModel: unknown family {family!r}")
    return (str(link).lower(),)


def _glm_unlink(link: tuple, eta):
    """The inverse link applied to the expression eta."""
    from omle.ir.expression import Expression
    from omle.ir.types import Scalar

    def fn(name, *args):
        return Expression.from_apply(f"omle.functions.{name}", *args)

    def num(v):
        return Expression.from_literal(Scalar.float(v))

    name = link[0]
    if name == "identity":
        return eta
    if name == "log":
        return fn("exp", eta)
    if name == "logit":
        return fn("div", num(1.0), fn("add", num(1.0), fn("exp", fn("neg", eta))))
    if name == "probit":
        return fn("stdNormalCDF", eta)
    if name == "cloglog":
        return fn("sub", num(1.0), fn("exp", fn("neg", fn("exp", eta))))
    if name == "inverse":
        return fn("div", num(1.0), eta)
    if name == "sqrt":
        return fn("mul", eta, eta)
    if name == "power":
        return fn("pow", eta, num(1.0 / link[1]))
    raise ValueError(f"GeneralizedLinearRegressionModel: unknown link {name!r}")


def _glm_project(family: str, mu):
    """Spark's Family.project, which every prediction passes through: the
    mean clamped to the family's range, epsilon = 1e-16 away from its open
    end, and an infinite one to +-Double.MaxValue."""
    from omle.ir.expression import Expression
    from omle.ir.types import Scalar

    eps, big = 1e-16, float(np.finfo(np.float64).max)
    lo, hi = {"gaussian": (-big, big), "binomial": (eps, 1.0 - eps)}.get(family, (eps, big))
    return Expression.from_apply("omle.functions.clip", mu, Expression.from_literal(Scalar.float(lo)),
                                 Expression.from_literal(Scalar.float(hi)))


def _load_generalized_linear_regression(path, input_name, builder, meta):
    """prediction = project(link^-1(beta . x + b + offset)), the family and
    link resolved as Spark resolves them and project its Family.project.
    The Linear node applies the inverse link when it has a post_transform and
    nothing is added to the score first; a Derive after it applies the rest,
    an offsetCol becoming a model input."""
    from omle.ir.expression import Expression

    data    = _read_parquet_dict(path)
    coef    = _to_array(data["coefficients"][0])
    if builder.n_features < 0:
        builder.n_features = len(coef)
    family  = str(_spark_param(meta, "family", "gaussian")).lower()
    link    = _glm_link(meta)
    offset  = _spark_param(meta, "offsetCol") or ""
    post    = None if offset else _GLM_LINK_TO_POST.get(link[0])
    f64     = omle.DataType.FLOAT64
    eta     = builder.unique_name("glm_linear_predictor" if post is None else "glm_mean")
    builder.require_namespace("omle.ml")
    builder.add_node(omle.Node(
        name=builder.unique_name("generalized_linear_regression_linear"), domain="omle.ml",
        op="Linear", inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=eta, role=omle.OutputRole.INTERMEDIATE,
                                 type=omle.TensorType(dtype=f64, shape=[-1]))],
        linear=Linear(
            task_type=TaskType.REGRESSION,
            coefficients=builder.body_tensor_value("glm_coef", coef),
            intercept=builder.body_tensor_value("glm_intercept",
                                                np.array([float(data["intercept"][0])])),
            post_transform=post or PostTransform.IDENTITY,
        )))
    inputs = [omle.NodeInput(name=eta)]
    mu = Expression.from_ref(eta)
    if post is None:
        if offset:
            builder.add_input(omle.InputSpec(name=offset,
                                             type=omle.TensorType(dtype=f64, shape=[-1])))
            inputs.append(omle.NodeInput(name=offset))
            mu = Expression.from_apply("omle.functions.add", mu, Expression.from_ref(offset))
        mu = _glm_unlink(link, mu)
    outputs = make_node_outputs(TaskType.REGRESSION)
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name="generalized_linear_regression_model", domain="omle.core", op="Derive",
        inputs=inputs, outputs=outputs,
        attributes=[omle.Attribute(name="expr", expr=_glm_project(family, mu))]))
    return [o.name for o in outputs]


def _load_aft_survival_regression(path, input_name, builder, meta):
    """AFTSurvivalRegressionModel: prediction = exp(β·x + b), the scale
    parameter not entering it. Quantile outputs (quantilesCol) are not
    converted."""
    data = _read_parquet_dict(path)
    coef = _to_array(data["coefficients"][0])
    if builder.n_features < 0:
        builder.n_features = len(coef)
    if _spark_param(meta, "quantilesCol"):
        warnings.warn("AFTSurvivalRegressionModel: quantilesCol is not converted; "
                      "only the prediction is.", UserWarning, stacklevel=4)
    builder.require_namespace("omle.ml")
    outputs = make_node_outputs(TaskType.REGRESSION)
    builder.add_node(omle.Node(
        name="aft_survival_regression_model", domain="omle.ml", op="Linear",
        inputs=[omle.NodeInput(name=input_name)], outputs=outputs,
        linear=Linear(
            task_type=TaskType.REGRESSION,
            coefficients=builder.body_tensor_value("aft_coef", coef),
            intercept=builder.body_tensor_value("aft_intercept",
                                                np.array([float(data["intercept"][0])])),
            post_transform=PostTransform.EXP,
        ),
    ))
    return [o.name for o in outputs]


def _fm_terms(path, input_name, builder):
    """A factorization machine as a linear model over derived features.

        b + w·x + ½ Σ_f [(Σ_i v_if x_i)² − Σ_i v_if² x_i²]
      = b + [w, ½·1_k, −½·Σ_f v_if²] · [x, (xV)², x²]

    xV runs as a PCA operator with Vᵀ as its components, the squares as
    PolynomialFeatures; the result is linear in the number of features.
    """
    data = _read_parquet_dict(path)
    w = _to_array(data["linear"][0])
    v = _to_matrix(data["factors"][0])           # numFeatures × factorSize
    b = float(data["intercept"][0])
    d, k = v.shape
    if builder.n_features < 0:
        builder.n_features = d
    f64 = omle.DataType.FLOAT64
    z = feature_node("PCA", input_name, builder.unique_name("fm_projection"), [
        builder.attr_i("n_components", k),
        builder.tensor_attr("components", builder.unique_name("fm_factors"), v.T),
    ], builder, node_name=builder.unique_name("fm_projection"),
       output_type=omle.TensorType(dtype=f64, shape=[-1, k]))
    z2 = feature_node("PolynomialFeatures", z, builder.unique_name("fm_projection_sq"), [
        builder.int_tensor_attr("powers", builder.unique_name("fm_powers_k"),
                                2 * np.eye(k, dtype=np.int64)),
    ], builder, node_name=builder.unique_name("fm_projection_sq"),
       output_type=omle.TensorType(dtype=f64, shape=[-1, k]))
    x2 = feature_node("PolynomialFeatures", input_name, builder.unique_name("fm_input_sq"), [
        builder.int_tensor_attr("powers", builder.unique_name("fm_powers_d"),
                                2 * np.eye(d, dtype=np.int64)),
    ], builder, node_name=builder.unique_name("fm_input_sq"),
       output_type=omle.TensorType(dtype=f64, shape=[-1, d]))
    terms = builder.unique_name("fm_terms")
    core_node("Concat", [input_name, z2, x2], terms, [], builder,
              output_type=omle.TensorType(dtype=f64, shape=[-1, 2 * d + k]))
    weights = np.concatenate([w, np.full(k, 0.5), -0.5 * (v ** 2).sum(axis=1)])
    return terms, weights, b


def _load_fm(path, input_name, builder, meta, classifier):
    terms, weights, b = _fm_terms(path, input_name, builder)
    task = TaskType.BINARY if classifier else TaskType.REGRESSION
    if classifier:
        builder.n_classes = 2
    builder.require_namespace("omle.ml")
    outputs = make_node_outputs(task)
    builder.add_node(omle.Node(
        name="fm_classification_model" if classifier else "fm_regression_model",
        domain="omle.ml", op="Linear",
        inputs=[omle.NodeInput(name=terms)], outputs=outputs,
        linear=Linear(
            task_type=task,
            coefficients=builder.body_tensor_value("fm_weights", weights),
            intercept=builder.body_tensor_value("fm_intercept", np.array([b])),
            post_transform=PostTransform.SIGMOID if classifier else PostTransform.IDENTITY,
        ),
    ))
    return [o.name for o in outputs]


def _load_fm_classifier(path, input_name, builder, meta):
    return _load_fm(path, input_name, builder, meta, classifier=True)


def _load_fm_regressor(path, input_name, builder, meta):
    return _load_fm(path, input_name, builder, meta, classifier=False)


def _load_bisecting_kmeans(path, input_name, builder, meta):
    """BisectingKMeansModel: descend the cluster tree to a leaf, at each node
    taking the child whose center is nearer — not the nearest leaf center.

    Each choice is a half-space test, so the tree runs as a decision tree over
    one projection of x per internal node (a PCA operator):
      euclidean  x·(c₂ − c₁) ≤ (‖c₂‖² − ‖c₁‖²)/2  → first child
      cosine     x·(c₂/‖c₂‖ − c₁/‖c₁‖) ≤ 0        → first child
    Its leaves hold the cluster indices.
    """
    data = _read_parquet_dict(os.path.join(path, "data"))
    cosine = str(_spark_param(meta, "distanceMeasure", "euclidean")).lower() == "cosine"
    nodes = {int(i): (_to_array(c), [int(x) for x in (ch or [])])
             for i, c, ch in zip(data["index"], data["center"], data["children"], strict=True)}
    d = len(next(iter(nodes.values()))[0])
    if builder.n_features < 0:
        builder.n_features = d
    is_child = {c for _, ch in nodes.values() for c in ch}
    root = next(i for i in nodes if i not in is_child)

    proj: list = []
    rows: list = []                     # per tree node: kind, feature, threshold, op, n children, leaf
    cidx: list = []
    coff: list = []
    order = [root]                      # breadth-first: position in tree = order index
    pos = 0
    while pos < len(order):
        center, ch = nodes[order[pos]]
        coff.append(len(cidx))
        if not ch:
            rows.append((TreeNodeKind.LEAF, 0, 0.0, TreeSplitOp.SPLIT_OP_UNSPECIFIED, 0,
                         float(order[pos])))
        else:
            if len(ch) != 2:
                raise ValueError(f"BisectingKMeansModel: node {order[pos]} has "
                                 f"{len(ch)} children; expected 2")
            c1, c2 = nodes[ch[0]][0], nodes[ch[1]][0]
            if cosine:
                proj.append(c2 / np.linalg.norm(c2) - c1 / np.linalg.norm(c1))
                t = 0.0
            else:
                proj.append(c2 - c1)
                t = 0.5 * (c2 @ c2 - c1 @ c1)
            rows.append((TreeNodeKind.BRANCH, len(proj) - 1, t, TreeSplitOp.LESS_OR_EQUAL, 2, 0.0))
            cidx.extend([len(order), len(order) + 1])
            order.extend(ch)
        pos += 1
    kind, feat, thr, ops, ccount, leaf = (list(c) for c in zip(*rows, strict=True))
    if not proj:
        proj.append(np.zeros(d))
    m = np.vstack(proj)
    f64 = omle.DataType.FLOAT64
    projected = feature_node("PCA", input_name, builder.unique_name("bkm_projection"), [
        builder.attr_i("n_components", len(m)),
        builder.tensor_attr("components", builder.unique_name("bkm_directions"), m),
    ], builder, node_name=builder.unique_name("bkm_projection"),
       output_type=omle.TensorType(dtype=f64, shape=[-1, len(m)]))
    tree = Tree(
        num_nodes=len(order), node_kind=kind, split_feature=feat,
        split_threshold=builder.body_tensor_value("bkm_thresholds", np.array(thr)),
        split_op=ops, children_index=cidx, children_offset=coff, children_count=ccount,
        # A missing value makes both distances NaN; Spark's minBy then keeps
        # the first child.
        default_child=[cidx[coff[i]] if ccount[i] else 0 for i in range(len(order))],
        leaf_value=builder.body_tensor_value("bkm_leaves", np.array(leaf)),
    )
    builder.require_namespace("omle.ml")
    outputs = [omle.NodeOutput(name="cluster_id", role=omle.OutputRole.ENTITY_ID,
                               type=omle.TensorType(dtype=f64, shape=[-1]))]
    builder.add_node(omle.Node(
        name="bisecting_k_means_model", domain="omle.ml", op="TreeEnsemble",
        inputs=[omle.NodeInput(name=projected)], outputs=outputs,
        tree_ensemble=TreeEnsemble(task_type=TaskType.REGRESSION, trees=[tree],
                                   aggregation=TreeAggregation.AVERAGE),
    ))
    return [o.name for o in outputs]


def _als_factor_lookup(path, subdir, id_tensor, rank, tag, builder):
    """ids → their factor vectors: [n] → [n, rank], NaN for an unknown id.

    The id column is repeated rank times (TakeSlots) and OrdinalEncoder maps
    column f through the table id → factor f."""
    data = _read_parquet_dict(path, subdir)
    ids = np.asarray(data["id"], dtype=np.float64)
    fac = np.asarray(data["features"], dtype=np.float64).reshape(len(ids), rank)
    f64 = omle.DataType.FLOAT64
    rep = builder.unique_name(f"als_{tag}_ids")
    core_node("TakeSlots", [id_tensor], rep, [builder.attr_is("indices", [0] * rank)], builder,
              output_type=omle.TensorType(dtype=f64, shape=[-1, rank]))
    out = builder.unique_name(f"als_{tag}_factors")
    feature_node("OrdinalEncoder", rep, out, [
        builder.tensor_attr("categories", f"als_{tag}_ids", np.tile(ids, rank)),
        builder.int_tensor_attr("category_offsets", f"als_{tag}_offsets",
                                np.arange(rank + 1, dtype=np.int64) * len(ids)),
        builder.tensor_attr("encoded_values", f"als_{tag}_table", fac.T.ravel()),
        builder.tensor_attr("default_values", f"als_{tag}_unknown", np.full(rank, np.nan)),
    ], builder, node_name=builder.unique_name(f"als_{tag}_lookup"),
       output_type=omle.TensorType(dtype=f64, shape=[-1, rank]))
    return out


def _load_als(path, input_names, builder, meta):
    """ALSModel: prediction = userFactors[user] · itemFactors[item], in float32.

    Spark predicts with a float loop: dot = 0f; dot += u(i) * v(i) for each i,
    every product and sum rounded to float32. The graph does the same: the
    factors cast to FLOAT32, their products (PolynomialFeatures), then a chain
    of two-input Sums in Spark's order. A float32 product or sum of two float32
    values is the same whether computed in float or computed exactly and
    rounded, so the result matches Spark's bit for bit. An unknown user or item
    gives NaN: Spark's coldStartStrategy "nan"; under "drop" Spark drops the
    row instead. recommendFor* ranks over all users or items, which a per-row
    model cannot do.
    """
    user, item = input_names
    rank = int(_spark_param(meta, "rank", 0)) or len(
        _read_parquet_dict(path, "userFactors")["features"][0])
    u = _als_factor_lookup(path, "userFactors", user, rank, "user", builder)
    v = _als_factor_lookup(path, "itemFactors", item, rank, "item", builder)
    f32 = omle.DataType.FLOAT32
    both = builder.unique_name("als_factors")
    core_node("Concat", [u, v], both, [], builder,
              output_type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, 2 * rank]))
    both32 = builder.unique_name("als_factors_f32")
    core_node("Cast", [both], both32, [builder.attr_s("output_dtype", "FLOAT32")], builder,
              output_type=omle.TensorType(dtype=f32, shape=[-1, 2 * rank]))
    eye = np.eye(rank, dtype=np.int64)
    prods = feature_node("PolynomialFeatures", both32, builder.unique_name("als_products"), [
        builder.int_tensor_attr("powers", "als_powers", np.hstack([eye, eye])),
    ], builder, node_name=builder.unique_name("als_products"),
       output_type=omle.TensorType(dtype=f32, shape=[-1, rank]))
    terms = []
    for k in range(rank):
        name = builder.unique_name(f"als_product_{k}")
        core_node("TakeSlots", [prods], name, [builder.attr_is("indices", [k])], builder,
                  output_type=omle.TensorType(dtype=f32, shape=[-1]))
        terms.append(name)
    acc = terms[0]
    for k in range(1, rank - 1):
        name = builder.unique_name(f"als_sum_{k}")
        core_node("Sum", [acc, terms[k]], name, [], builder,
                  output_type=omle.TensorType(dtype=f32, shape=[-1]))
        acc = name
    outputs = make_node_outputs(TaskType.REGRESSION)
    for o in outputs:
        o.type = omle.TensorType(dtype=f32, shape=[-1])
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name=builder.unique_name("als_model"), domain="omle.core", op="Sum",
        inputs=[omle.NodeInput(name=acc)] + ([omle.NodeInput(name=terms[-1])] if rank > 1 else []),
        outputs=outputs,
    ))
    return [o.name for o in outputs]


def _merge_external_model(
    external_model: omle.OMLEModel,
    input_name: str,
    builder: Builder,
) -> List[str]:
    """Merge nodes from an externally-converted model (XGBoost, LightGBM) into the builder.

    The external model's first node is assumed to take a single input named "X",
    which is rewired to ``input_name`` so it connects to the preceding pipeline stage.
    All tensor entries and namespace imports are merged in as-is.
    """
    for ns_import in external_model.operator_imports:
        builder.require_namespace(ns_import.namespace)
    for entry in external_model.tensor_entries:
        builder.tensor_entries.append(entry)
    for i, node in enumerate(external_model.nodes):
        if i == 0:
            for inp in node.inputs:
                if inp.name == "X":
                    inp.name = omle.NameRef(value=input_name)
        builder.add_node(node)
    # Propagate n_classes so _make_outputs can set correct probability shape.
    for output in external_model.outputs:
        if output.role == omle.OutputRole.PROBABILITY:
            if output.type and output.type.shape and len(output.type.shape) >= 2:
                builder.n_classes = output.type.shape[-1]
            break
    return [o.name for o in external_model.nodes[-1].outputs] if external_model.nodes else []


def _load_xgboost_spark(path, input_name, builder, meta):
    """Load a saved XGBoost Spark model (Python xgboost.spark or Scala XGBoost4J)."""
    try:
        import xgboost as xgb
    except ImportError as e:
        raise ImportError("xgboost is required: pip install xgboost") from e

    booster = xgb.Booster()
    model_dir = os.path.join(path, "model")
    data_dir  = os.path.join(path, "data")

    if os.path.isdir(model_dir) and _glob.glob(os.path.join(model_dir, "part-*")):
        # Python xgboost.spark format: chunked JSON text in model/part-*
        part_files = sorted(_glob.glob(os.path.join(model_dir, "part-*")))
        lines: List[str] = []
        for pf in part_files:
            with open(pf, "r", encoding="utf-8") as fh:
                lines.extend(line.rstrip("\n") for line in fh)
        booster.load_model(bytearray("".join(lines).encode("utf-8")))
    elif os.path.isdir(data_dir) and _glob.glob(os.path.join(data_dir, "part-*")):
        # Scala XGBoost4J format: native binary in data/part-*
        import shutil
        import tempfile
        part_files = sorted(_glob.glob(os.path.join(data_dir, "part-*")))
        content = b"".join(open(pf, "rb").read() for pf in part_files)
        tmp = tempfile.mkdtemp(prefix="omle_xgb_")
        try:
            tmp_path = os.path.join(tmp, "model")
            with open(tmp_path, "wb") as fh:
                fh.write(content)
            booster.load_model(tmp_path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    else:
        raise FileNotFoundError(
            f"Cannot find XGBoost model data in {model_dir} or {data_dir}"
        )

    from omle_convert.xgboost import from_xgboost
    external = from_xgboost(booster, n_verify=0, n_warmup=0, n_sample=0)
    return _merge_external_model(external, input_name, builder)


def _java_modified_utf8(raw: bytes) -> str:
    """Decode Java's modified UTF-8 (NUL as C0 80, supplementary characters
    as surrogate pairs), as ObjectOutputStream writes strings."""
    text = raw.replace(b"\xc0\x80", b"\x00").decode("utf-8", "surrogatepass")
    return text.encode("utf-16", "surrogatepass").decode("utf-16")


def _lightgbm_model_from_java_object(data: bytes, where: str) -> str:
    """The LightGBM model text inside a Java-serialized SynapseML
    LightGBMBooster: its modelStr field, a scala.Some holding the string,
    written as TC_STRING (0x74, 2-byte length) or, past 64 KiB, TC_LONGSTRING
    (0x7C, 8-byte length). The text is found by its own header, "tree\n"
    then "version=", which no other field of the booster starts with."""
    import struct
    if data[:4] != b"\xac\xed\x00\x05":
        raise ValueError(f"{where}: not a Java-serialized object")
    start = data.find(b"tree\nversion=")
    while start != -1:
        if start >= 3 and data[start - 3] == 0x74:
            n = struct.unpack(">H", data[start - 2:start])[0]
        elif start >= 9 and data[start - 9] == 0x7C:
            n = struct.unpack(">Q", data[start - 8:start])[0]
        else:
            n = 0
        if n and start + n <= len(data):
            return _java_modified_utf8(data[start:start + n])
        start = data.find(b"tree\nversion=", start + 1)
    raise ValueError(f"{where}: no LightGBM model text in the saved booster (a booster "
                     "saved without its model string?)")


def _lightgbm_spark_model_string(path, meta) -> str:
    """The booster text of a saved SynapseML LightGBM model. SynapseML >= 1.0
    keeps it in the lightGBMBooster ComplexParam, which ComplexParamsWriter
    writes outside the metadata: complexParamLocs names the file (relative to
    the model directory), a Java-serialized LightGBMBooster. Older saves had
    it in paramMap as modelStr."""
    model_str = meta.get("paramMap", {}).get("modelStr")
    if model_str:
        return model_str
    loc = meta.get("complexParamLocs", {}).get("lightGBMBooster", "complexParams/lightGBMBooster")
    if "://" in loc or loc.startswith("file:"):
        loc = loc.split(":", 1)[1].lstrip("/")
        loc = "/" + loc if not os.path.isabs(loc) else loc
    file = loc if os.path.isabs(loc) else os.path.join(path, loc)
    if not os.path.isfile(file):
        raise ValueError(f"LightGBM SynapseML model at {path}: no saved booster (looked for "
                         f"{file}, and for modelStr in the metadata paramMap)")
    with open(file, "rb") as f:
        return _lightgbm_model_from_java_object(f.read(), file)


def _load_lightgbm_spark(path, input_name, builder, meta):
    """Load a saved SynapseML LightGBMClassificationModel / LightGBMRegressionModel:
    its booster text (_lightgbm_spark_model_string), trimmed to the
    iterations its startIteration / numIterations params predict with."""
    try:
        import lightgbm as lgb
    except ImportError as e:
        raise ImportError("lightgbm is required: pip install lightgbm") from e

    booster = lgb.Booster(model_str=_lightgbm_spark_model_string(path, meta))
    params = meta.get("paramMap", {})
    start = int(params.get("startIteration", 0) or 0)
    count = int(params.get("numIterations", -1) or -1)
    if start > 0 or count > 0:
        booster = lgb.Booster(model_str=booster.model_to_string(
            num_iteration=count if count > 0 else -1, start_iteration=start))
    from omle_convert.lightgbm import from_lightgbm
    external = from_lightgbm(booster, n_verify=0, n_warmup=0, n_sample=0)
    return _merge_external_model(external, input_name, builder)


def _load_isotonic_regression(path, input_name, builder, meta):
    data        = _read_parquet_dict(path)
    boundaries  = np.asarray(data["boundaries"][0], dtype=np.float64)
    predictions = np.asarray(data["predictions"][0], dtype=np.float64)
    n           = len(boundaries)
    offsets     = np.array([0, n], dtype=np.int64)
    builder.require_namespace("omle.feature")
    node_name = builder.unique_name("isotonic_regression_model")
    builder.add_node(omle.Node(
        name=node_name, domain="omle.feature", op="NormContinuous",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name="y_pred", role=omle.OutputRole.PREDICTION)],
        attributes=[
            builder.tensor_attr("orig_points", "ir_boundaries", boundaries),
            builder.tensor_attr("norm_points", "ir_predictions", predictions),
            builder.int_tensor_attr("point_offsets", "ir_offsets", offsets),
            omle.Attribute(name="outlier_treatment", s="as_extreme_values"),
        ],
    ))
    return ["y_pred"]


def _load_feature_selector(path, input_name, prefix, builder, meta):
    data     = _read_parquet_dict(path)
    raw      = data["selectedFeatures"]
    indices  = sorted(int(i) for i in (raw[0] if isinstance(raw[0], (list, tuple)) else raw))
    out      = meta.get("paramMap", {}).get("outputCol") or builder.unique_name(f"{prefix}_out")
    node_nm  = builder.unique_name(_cls_to_snake(_short_class(meta.get("class", ""))))
    out_type = omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, len(indices)]) if indices else None
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name=node_nm, domain="omle.core", op="TakeSlots",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=out, role=omle.OutputRole.TRANSFORMED_VALUE, type=out_type)],
        attributes=[omle.Attribute(name="indices", ints=indices)],
    ))
    return out


def _load_vector_slicer(path, input_name, prefix, builder, meta):
    pm      = meta.get("paramMap", {})
    indices = sorted(int(i) for i in pm.get("indices", []))
    out     = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    node_nm = builder.unique_name("vector_slicer")
    out_type = omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, len(indices)]) if indices else None
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name=node_nm, domain="omle.core", op="TakeSlots",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=out, role=omle.OutputRole.TRANSFORMED_VALUE, type=out_type)],
        attributes=[omle.Attribute(name="indices", ints=indices)],
    ))
    return out


# ── Text transformer loaders ───────────────────────────────────────────────────

def _text_node(op, input_name, output_name, attrs, builder, node_name=""):
    builder.require_namespace("omle.text")
    builder.add_node(omle.Node(
        name=node_name or output_name, domain="omle.text", op=op,
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=output_name, role=omle.OutputRole.TRANSFORMED_VALUE)],
        attributes=attrs,
    ))
    return output_name


def _load_tokenizer(path, input_name, prefix, builder, meta):
    # Spark's Tokenizer: toLowerCase, then split("\\s").
    pm  = meta.get("paramMap", {})
    out = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    return _text_node("Tokenizer", input_name, out, [
        omle.Attribute(name="lowercase", b=True),
    ], builder, node_name=builder.unique_name("tokenizer"))


def _load_regex_tokenizer(path, input_name, prefix, builder, meta):
    pm  = meta.get("paramMap", {})
    out = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    return _text_node("RegexTokenizer", input_name, out, [
        omle.Attribute(name="lowercase",        b=bool(_spark_param(meta, "toLowercase", True))),
        omle.Attribute(name="pattern",          s=str(pm.get("pattern", "\\s+"))),
        omle.Attribute(name="gaps",             b=bool(pm.get("gaps", True))),
        omle.Attribute(name="min_token_length", i=int(pm.get("minTokenLength", 1))),
    ], builder, node_name=builder.unique_name("regex_tokenizer"))


def _load_stop_words_remover(path, input_name, prefix, builder, meta):
    pm  = meta.get("paramMap", {})
    out = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    return _text_node("StopWordsRemover", input_name, out, [
        builder.string_tensor_attr("stop_words", f"{prefix}_stopwords", list(pm.get("stopWords", []))),
        omle.Attribute(name="case_sensitive", b=bool(pm.get("caseSensitive", False))),
    ], builder, node_name=builder.unique_name("stop_words_remover"))


def _load_ngram(path, input_name, prefix, builder, meta):
    pm  = meta.get("paramMap", {})
    n   = int(pm.get("n", 2))
    out = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    return _text_node("NGram", input_name, out, [
        omle.Attribute(name="n_min", i=n),
        omle.Attribute(name="n_max", i=n),
    ], builder, node_name=builder.unique_name("n_gram"))


def _load_count_vectorizer(path, input_name, prefix, builder, meta):
    pm    = meta.get("paramMap", {})
    data  = _read_parquet_dict(path)
    vocab = list(data.get("vocabulary", [pm.get("vocabulary", [])])[0])
    out   = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    return _text_node("CountVectorizer", input_name, out, [
        builder.string_tensor_attr("vocabulary", f"{prefix}_vocab", vocab),
        omle.Attribute(name="binary", b=bool(pm.get("binary", False))),
    ], builder, node_name=builder.unique_name("count_vectorizer_model"))


def _load_hashing_tf(path, input_name, prefix, builder, meta):
    pm  = meta.get("paramMap", {})
    out = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    return _text_node("HashingVectorizer", input_name, out, [
        omle.Attribute(name="num_features",   i=int(pm.get("numFeatures", 1 << 18))),
        omle.Attribute(name="binary",         b=bool(pm.get("binary", False))),
        # HashingTF.hashFunc: MurmurHash3 x86_32 of the term's UTF-8 bytes,
        # seed 42, non-negative remainder. It has no alternate sign.
        omle.Attribute(name="hash_function",  s="murmurhash3"),
        omle.Attribute(name="seed",           i=42),
    ], builder, node_name=builder.unique_name("hashing_tf"))


def _load_idf(path, input_name, prefix, builder, meta):
    data = _read_parquet_dict(path)
    pm   = meta.get("paramMap", {})
    out  = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    return _text_node("TfIdfTransformer", input_name, out, [
        builder.tensor_attr("idf", f"{prefix}_idf", _to_array(data["idf"][0])),
    ], builder, node_name=builder.unique_name("idf_model"))


def _load_word2vec(path, input_name, prefix, builder, meta):
    data       = _read_parquet_dict(path)
    pm         = meta.get("paramMap", {})
    vocab      = list(data["word"])
    embeddings = np.array([_to_array(v) for v in data["vector"]], dtype=np.float64)
    out        = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    return _text_node("Word2Vec", input_name, out, [
        builder.string_tensor_attr("vocabulary", f"{prefix}_vocab", vocab),
        builder.tensor_attr("embeddings", f"{prefix}_embeddings", embeddings),
        omle.Attribute(name="pooling", s="average"),
    ], builder, node_name=builder.unique_name("word2_vec_model"))


def _load_best_model(path, input_name, builder, meta):
    return _load_model(os.path.join(path, "bestModel"), input_name, builder)


def _load_one_vs_rest(path, input_name, builder, meta):
    """Convert a Spark OneVsRestModel.

    Spark's OneVsRest has no probabilityCol — it only produces a prediction.
    Each binary sub-model is loaded; its positive-class score is extracted via
    TakeSlots.  The K scores are concatenated and ArgMax picks the winning class.
    """
    num_classes = int(meta.get("numClasses", 2))
    builder.n_classes = num_classes

    def _ovr_model_path(k: int) -> str:
        # Spark 3.x: path/models/{k}/
        # Spark 4.x: path/model_{k}/  (flat, no "models" subdirectory)
        spark3 = os.path.join(path, "models", str(k))
        if os.path.isdir(spark3):
            return spark3
        spark4 = os.path.join(path, f"model_{k}")
        if os.path.isdir(spark4):
            return spark4
        raise FileNotFoundError(
            f"OneVsRestModel sub-model {k} not found under {path} "
            "(tried models/{k}/ and model_{k}/)"
        )

    score_names: List[str] = []
    for k in range(num_classes):
        model_path = _ovr_model_path(k)
        score_name = _load_ovr_binary_model(model_path, input_name, k, builder)
        score_names.append(score_name)

    # Sub-model loaders overwrite builder.n_classes with 2 (binary). Restore.
    builder.n_classes = num_classes

    # Concatenate the K per-class positive-class scores → [n, K] matrix (intermediate).
    scores_name = builder.unique_name("ovr_scores")
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name=scores_name, domain="omle.core", op="Concat",
        inputs=[omle.NodeInput(name=n) for n in score_names],
        outputs=[omle.NodeOutput(name=scores_name, role=omle.OutputRole.TRANSFORMED_VALUE)],
        attributes=[],
    ))

    # ArgMax over the K scores → the winning class index (multiclass prediction).
    pred_name = builder.unique_name("y_pred")
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name="one_vs_rest_model", domain="omle.core", op="ArgMax",
        inputs=[omle.NodeInput(name=scores_name)],
        outputs=[omle.NodeOutput(
            name=pred_name,
            role=omle.OutputRole.PREDICTION,
            type=omle.TensorType(dtype=omle.DataType.INT64, shape=[-1]),
        )],
        attributes=[],
    ))
    return [pred_name]


def _load_ovr_binary_model(model_path: str, input_name: str, k: int, builder) -> str:
    """Load one OVR binary sub-model and return the positive-class probability output name.

    All outputs of the newly added nodes are prefixed with ``ovr{k}_`` so that
    K binary models can coexist in the same graph without name collisions.
    PREDICTION and SCORE outputs of sub-model nodes are dropped: they are binary
    0/1 artifacts that must not appear as outputs of the OVR model.
    """
    prefix = f"ovr{k}_"
    n_before = len(builder.nodes)
    _load_model(model_path, input_name, builder)

    # Rename outputs of every newly added node; patch any intra-model input references.
    # After renaming, strip PREDICTION and SCORE outputs — they are binary (0/1)
    # sub-classifier artifacts and must not surface as final model outputs.
    _intermediate_roles = {omle.OutputRole.PREDICTION, omle.OutputRole.SCORE}
    name_remap: dict = {}
    for node in builder.nodes[n_before:]:
        node.name = prefix + node.name
        for inp in node.inputs:
            if inp.name in name_remap:
                inp.name = name_remap[inp.name]
        for out in node.outputs:
            new_name = prefix + out.name
            builder._used_names.add(new_name)
            name_remap[out.name] = new_name
            out.name = new_name
        node.outputs[:] = [o for o in node.outputs if o.role not in _intermediate_roles]

    # Extract the positive-class probability column for concatenation.
    last_node = builder.nodes[-1]
    prob_out = next(
        (o.name for o in last_node.outputs if o.role == omle.OutputRole.PROBABILITY),
        last_node.outputs[-1].name,
    )
    pos_name = builder.unique_name(f"ovr{k}_pos_prob")
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name=pos_name, domain="omle.core", op="TakeSlots",
        inputs=[omle.NodeInput(name=prob_out)],
        outputs=[omle.NodeOutput(name=pos_name, role=omle.OutputRole.TRANSFORMED_VALUE)],
        attributes=[omle.Attribute(name="indices", ints=[1])],
    ))
    return pos_name


# ── Dispatch tables ────────────────────────────────────────────────────────────

def _load_elementwise_product(path, input_name, prefix, builder, meta):
    pm      = meta.get("paramMap", {})
    scaling = _to_array(pm.get("scalingVec", []))
    out     = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
    n_feat  = len(scaling)
    out_type = omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n_feat]) if n_feat else None
    return core_node("WeightedSum", [input_name], out, [
        builder.tensor_attr("weights", f"{prefix}_weights", scaling),
    ], builder, output_type=out_type, node_name=builder.unique_name("elementwise_product"))


_TRANSFORMER_LOADERS: dict = {
    "StandardScalerModel":              _load_standard_scaler,
    "RobustScalerModel":                _load_robust_scaler,
    "PolynomialExpansion":              _load_polynomial_expansion,
    "TargetEncoderModel":               _load_target_encoder,
    "IndexToString":                    _load_index_to_string,
    "DCT":                              _load_dct,
    "VectorIndexerModel":               _load_vector_indexer,
    "BucketedRandomProjectionLSHModel": _load_brp_lsh,
    "MinHashLSHModel":                  _load_minhash_lsh,
    "MinMaxScalerModel":                _load_min_max_scaler,
    "MaxAbsScalerModel":                _load_max_abs_scaler,
    "Normalizer":                       _load_normalizer,
    "Binarizer":                        _load_binarizer,
    "StringIndexerModel":               _load_string_indexer,
    "OneHotEncoderModel":               _load_one_hot_encoder,
    "Bucketizer":                       _load_bucketizer,
    "ImputerModel":                     _load_imputer,
    "PCAModel":                         _load_pca,
    "LocalLDAModel":                    _load_lda,
    "FPGrowthModel":                    _load_fpgrowth,
    "DistributedLDAModel":              _load_lda,
    "ElementwiseProduct":               _load_elementwise_product,
    "Tokenizer":                        _load_tokenizer,
    "RegexTokenizer":                   _load_regex_tokenizer,
    "StopWordsRemover":                 _load_stop_words_remover,
    "NGram":                            _load_ngram,
    "CountVectorizerModel":             _load_count_vectorizer,
    "HashingTF":                        _load_hashing_tf,
    "IDFModel":                         _load_idf,
    "Word2VecModel":                    _load_word2vec,
    "VectorSlicer":                     _load_vector_slicer,
    "ChiSqSelectorModel":               _load_feature_selector,
    "UnivariateFeatureSelectorModel":   _load_feature_selector,
    "VarianceThresholdSelectorModel":   _load_feature_selector,
}

_ESTIMATOR_LOADERS: dict = {
    "LinearRegressionModel":                    _load_linear_regression,
    "LogisticRegressionModel":                  _load_logistic_regression,
    "DecisionTreeClassificationModel":          _load_dt_classifier,
    "DecisionTreeRegressionModel":              _load_dt_regressor,
    "RandomForestClassificationModel":          _load_rf_classifier,
    "RandomForestRegressionModel":              _load_rf_regressor,
    "GBTClassificationModel":                   _load_gbt_classifier,
    "GBTRegressionModel":                       _load_gbt_regressor,
    "NaiveBayesModel":                          _load_naive_bayes,
    "KMeansModel":                              _load_kmeans,
    "BisectingKMeansModel":                     _load_bisecting_kmeans,
    "ALSModel":                                 _load_als,
    "FMClassificationModel":                    _load_fm_classifier,
    "FMRegressionModel":                        _load_fm_regressor,
    "AFTSurvivalRegressionModel":               _load_aft_survival_regression,
    "LinearSVCModel":                           _load_linear_svc,
    "MultilayerPerceptronClassificationModel":  _load_mlp_classifier,
    "GaussianMixtureModel":                     _load_gaussian_mixture,
    "GeneralizedLinearRegressionModel":         _load_generalized_linear_regression,
    "IsotonicRegressionModel":                   _load_isotonic_regression,
    # XGBoost Spark — Python xgboost.spark API and Scala XGBoost4J
    "SparkXGBClassifierModel":                  _load_xgboost_spark,
    "SparkXGBRegressorModel":                   _load_xgboost_spark,
    "XGBoostClassificationModel":               _load_xgboost_spark,
    "XGBoostRegressionModel":                   _load_xgboost_spark,
    # LightGBM Spark — SynapseML LightGBMClassificationModel / LightGBMRegressionModel
    "LightGBMClassificationModel":              _load_lightgbm_spark,
    "LightGBMRegressionModel":                  _load_lightgbm_spark,
    "CrossValidatorModel":                      _load_best_model,
    "TrainValidationSplitModel":                _load_best_model,
    "OneVsRestModel":                           _load_one_vs_rest,
}

_ALL_SUPPORTED = sorted({*_TRANSFORMER_LOADERS, *_ESTIMATOR_LOADERS, "VectorAssembler",
                         "SQLTransformer", "VectorSizeHint", "Interaction", "FeatureHasher",
                         "RFormulaModel"})


# ── Single model / pipeline loaders ───────────────────────────────────────────

def _load_model(path: str, input_name: str, builder: Builder) -> List[str]:
    meta = _read_metadata(path)
    cls  = _short_class(meta.get("class", ""))
    if cls in _ESTIMATOR_LOADERS:
        return _ESTIMATOR_LOADERS[cls](path, input_name, builder, meta)
    if cls in _TRANSFORMER_LOADERS:
        prefix = builder.unique_name(cls.lower()[:8])
        out    = _TRANSFORMER_LOADERS[cls](path, input_name, prefix, builder, meta)
        return [out]
    raise NotImplementedError(
        f"No-Spark loader not implemented for: '{cls}'. "
        f"Supported: {_ALL_SUPPORTED}"
    )


def _load_pipeline(
    path: str,
    feature_cols: List[str],
    builder: Builder,
) -> List[str]:
    stages_dir = os.path.join(path, "stages")
    stage_dirs = _pipeline_stage_dirs(path)
    if not stage_dirs:
        raise FileNotFoundError(
            f"No stage directories found in {stages_dir}. "
            "Is this a PipelineModel save directory?"
        )

    # All feature_cols are raw pipeline inputs; each maps to itself as a tensor name.
    col_to_tensor: dict = {col: col for col in feature_cols}
    current = feature_cols[0] if feature_cols else "features"

    for idx, stage_path in enumerate(stage_dirs):
        stage_meta = _read_metadata(stage_path)
        cls        = _short_class(stage_meta.get("class", ""))
        pm         = stage_meta.get("paramMap", {})
        prefix     = builder.unique_name(f"s{idx}_{cls[:8].lower()}")

        if cls == "VectorAssembler":
            input_cols    = pm.get("inputCols", [])
            output_col    = pm.get("outputCol", "features")
            input_tensors = [col_to_tensor.get(c, c) for c in input_cols]
            # Compute the assembled feature width: vector inputs (e.g. OHE output)
            # contribute their actual column count; scalar inputs contribute 1.
            _prior = {o.name: o.type for nd in builder.nodes for o in nd.outputs}
            n_cols = 0
            for _tn in input_tensors:
                _t = _prior.get(_tn)
                if _t and _t.shape and len(_t.shape) >= 2:
                    _w = _t.shape[-1]
                    n_cols = (n_cols + _w) if n_cols >= 0 and _w > 0 else -1
                else:
                    n_cols = (n_cols + 1) if n_cols >= 0 else -1
            # If all inputs resolve to the same tensor (e.g. after a multi-col Imputer),
            # skip the Concat and pass through directly.
            unique = list(dict.fromkeys(input_tensors))
            if len(unique) == 1:
                out = unique[0]
                if builder.nodes:
                    for o in builder.nodes[-1].outputs:
                        if o.name == out and not o.field_names:
                            o.field_names = list(input_cols)
            else:
                out = _load_vector_assembler(input_tensors, prefix, builder)
                # Apply consistent naming: snake_case node name, outputCol tensor name,
                # field_names = inputCols, type = FLOAT64 vector of total assembled width.
                if builder.nodes:
                    last = builder.nodes[-1]
                    last.name = builder.unique_name(_cls_to_snake(cls))
                    for o in last.outputs:
                        if o.name == out:
                            o.field_names = list(input_cols)
                            o.type = omle.TensorType(
                                dtype=omle.DataType.FLOAT64,
                                shape=[-1, n_cols] if n_cols > 0 else [-1, -1],
                            )
                            if output_col != out:
                                o.name = output_col
                                builder._used_names.add(output_col)
                                out = output_col
            col_to_tensor[output_col] = out
            current = out
        elif cls == "SQLTransformer":
            stmt = pm.get("statement", "")
            if not stmt:
                raise ValueError(f"SQLTransformer at stage {idx} has no 'statement' in paramMap")
            col_to_tensor = apply_sql_transformer(stmt, col_to_tensor, prefix, builder)
            # After SQL transform, 'current' is the last known column (unchanged for SELECT *)
        elif cls == "StringIndexerModel" and len(pm.get("inputCols") or []) > 1:
            # Multi-column StringIndexer: resolve each inputCol through col_to_tensor,
            # then emit a single variadic LabelEncoder node (one node, no Concat).
            in_cols  = pm["inputCols"]
            out_cols = pm.get("outputCols", [])
            data     = _read_parquet_dict(stage_path)
            if "labelsArray" in data and data["labelsArray"]:
                labels_arr = list(data["labelsArray"][0])
            else:
                labels_arr = [[] for _ in in_cols]
            all_labels: List[str] = []
            offsets: List[int] = [0]
            for labels in labels_arr:
                all_labels.extend(list(labels))
                offsets.append(len(all_labels))
            resolved_ins = [col_to_tensor.get(c, c) for c in in_cols]
            if _spark_param(stage_meta, "handleInvalid", "error") == "keep":
                out_names = _string_indexer_keep(
                    labels_arr, all_labels, np.array(offsets, dtype=np.int64), resolved_ins,
                    prefix, builder, pm)
                for out_col, out_name in zip(out_cols, out_names, strict=True):
                    col_to_tensor[out_col] = out_name
                    if cls == "StringIndexerModel":
                        builder.nominal_sizes[out_name] = dict(zip(
                            out_cols, _string_indexer_sizes(stage_path, stage_meta),
                            strict=True))[out_col]
                current = out_names[-1]
                continue
            out_names    = ([builder.unique_name(oc) for oc in out_cols]
                            if out_cols else
                            [builder.unique_name(f"{prefix}_col{i}_out") for i in range(len(in_cols))])
            builder.require_namespace("omle.feature")
            builder.add_node(omle.Node(
                name=builder.unique_name("string_indexer_model"),
                domain="omle.feature", op="LabelEncoder",
                inputs=[omle.NodeInput(name=n) for n in resolved_ins],
                outputs=[omle.NodeOutput(
                             name=n, role=omle.OutputRole.TRANSFORMED_VALUE,
                             type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]),
                         ) for n in out_names],
                attributes=[
                    builder.string_tensor_attr("labels", f"{prefix}_labels", all_labels),
                    builder.int_tensor_attr("label_offsets", f"{prefix}_offsets",
                                           np.array(offsets, dtype=np.int64)),
                ],
            ))
            sizes = _string_indexer_sizes(stage_path, stage_meta)
            for out_col, out_name, size in zip(out_cols, out_names, sizes, strict=True):
                col_to_tensor[out_col] = out_name
                builder.nominal_sizes[out_name] = size
            current = out_names[-1]
        elif cls == "OneHotEncoderModel" and len(pm.get("inputCols") or []) > 1:
            # Single variadic OHE node: xs=resolved inputs, ys=named outputs per column.
            in_cols  = pm["inputCols"]
            out_cols = pm.get("outputCols", [])
            data     = _read_parquet_dict(stage_path)
            sizes    = list(data["categorySizes"][0])
            drop     = bool(_spark_param(stage_meta, "dropLast", True))
            keep     = _spark_param(stage_meta, "handleInvalid", "error") == "keep"
            all_cats: list[str] = []
            offsets = [0]
            for sz in sizes:
                n = sz + (1 if keep else 0) - (1 if drop else 0)
                all_cats.extend(str(j) for j in range(n))
                offsets.append(len(all_cats))
            offsets_arr = np.array(offsets, dtype=np.int64)
            resolved_ins = [col_to_tensor.get(c, c) for c in in_cols]
            if keep:   # invalid indices onto the extra category first
                resolved_ins = _ohe_map_invalid(sizes, resolved_ins[0], prefix, builder,
                                                resolved_ins)
            out_names = []
            for i, _sz in enumerate(sizes):
                n_out = offsets[i + 1] - offsets[i]
                name  = (builder.unique_name(out_cols[i]) if i < len(out_cols)
                         else builder.unique_name(f"{prefix}_col{i}_ohe"))
                out_names.append((name, n_out))
            builder.require_namespace("omle.feature")
            builder.add_node(omle.Node(
                name=builder.unique_name("one_hot_encoder_model"),
                domain="omle.feature", op="OneHotEncoder",
                inputs=[omle.NodeInput(name=c) for c in resolved_ins],
                outputs=[omle.NodeOutput(
                    name=name,
                    role=omle.OutputRole.TRANSFORMED_VALUE,
                    type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n_out]),
                ) for name, n_out in out_names],
                attributes=[
                    builder.string_tensor_attr("categories", f"{prefix}_categories", all_cats),
                    builder.int_tensor_attr("category_offsets", f"{prefix}_offsets", offsets_arr),
                ],
            ))
            for (name, _), out_col in zip(out_names, out_cols, strict=True):
                col_to_tensor[out_col] = name
            current = out_names[-1][0]
        elif cls == "ImputerModel" and pm.get("inputCols") and pm.get("outputCols"):
            # Single Imputer node with variadic xs/ys; resolve each inputCol through
            # col_to_tensor so nodes reference the correct graph tensors.
            in_cols      = pm["inputCols"]
            out_cols     = pm["outputCols"]
            data         = _read_parquet_dict(stage_path)
            resolved_ins = [col_to_tensor.get(c, c) for c in in_cols]
            fills        = np.array([float(data.get(c, [0.0])[0]) for c in in_cols], dtype=np.float64)
            missing      = float(_spark_param(stage_meta, "missingValue", float("nan")))
            if not math.isnan(missing):   # see _load_imputer
                out_names = _impute_value(missing, resolved_ins, list(fills), out_cols, builder)
                for out_col, out_name in zip(out_cols, out_names, strict=True):
                    col_to_tensor[out_col] = out_name
                    if cls == "StringIndexerModel":
                        builder.nominal_sizes[out_name] = dict(zip(
                            out_cols, _string_indexer_sizes(stage_path, stage_meta),
                            strict=True))[out_col]
                current = out_names[-1]
                continue
            out_names    = [builder.unique_name(oc) for oc in out_cols]
            builder.require_namespace("omle.feature")
            builder.add_node(omle.Node(
                name=builder.unique_name("imputer_model"), domain="omle.feature", op="Imputer",
                inputs=[omle.NodeInput(name=n) for n in resolved_ins],
                outputs=[omle.NodeOutput(name=n, role=omle.OutputRole.TRANSFORMED_VALUE)
                         for n in out_names],
                attributes=[builder.tensor_attr("fill_tensor", f"{prefix}_fill", fills)],
            ))
            for out_col, out_name in zip(out_cols, out_names, strict=True):
                col_to_tensor[out_col] = out_name
            current = out_names[-1]
        elif cls == "FeatureHasher":
            in_cols = pm.get("inputCols", [])
            out_col = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
            out = _feature_hasher(stage_meta, [col_to_tensor.get(c, c) for c in in_cols],
                                  in_cols, builder.unique_name(out_col), builder)
            col_to_tensor[out_col] = out
            current = out
        elif cls == "Interaction":
            in_cols = pm.get("inputCols", [])
            out_col = pm.get("outputCol") or builder.unique_name(f"{prefix}_out")
            out = _interaction([col_to_tensor.get(c, c) for c in in_cols],
                               builder.unique_name(out_col), prefix, builder)
            col_to_tensor[out_col] = out
            current = out
        elif cls == "VectorSizeHint":
            # Declares a vector column's size for downstream stages; it adds no
            # column and changes no values.
            continue
        elif cls == "TargetEncoderModel" and len(pm.get("inputCols") or []) > 1:
            in_cols  = pm["inputCols"]
            out_cols = pm["outputCols"]
            tables   = _target_encoder_tables(_read_parquet_dict(stage_path), stage_meta)
            out_names = _target_encoder_node(
                tables, [col_to_tensor.get(c, c) for c in in_cols], out_cols, prefix, builder)
            for out_col, out_name in zip(out_cols, out_names, strict=True):
                col_to_tensor[out_col] = out_name
            current = out_names[-1]
        elif cls in _TRANSFORMER_LOADERS:
            if cls in ("LocalLDAModel", "DistributedLDAModel"):
                in_col     = _spark_param(stage_meta, "featuresCol", "features")
                output_col = _spark_param(stage_meta, "topicDistributionCol", "topicDistribution")
            elif cls == "FPGrowthModel":
                in_col     = _spark_param(stage_meta, "itemsCol", "items")
                output_col = _spark_param(stage_meta, "predictionCol", "prediction")
            else:
                in_col     = pm.get("inputCol") or (pm.get("inputCols") or [current])[0]
                output_col = pm.get("outputCol") or (pm.get("outputCols") or [in_col])[0]
            in_tensor  = col_to_tensor.get(in_col, current)
            out        = _TRANSFORMER_LOADERS[cls](stage_path, in_tensor, prefix, builder, stage_meta)
            col_to_tensor[output_col] = out
            current = out
            if cls == "StringIndexerModel":
                builder.nominal_sizes[out] = _string_indexer_sizes(stage_path, stage_meta)[0]
        elif cls in _ESTIMATOR_LOADERS:
            if cls == "ALSModel":
                ucol = _spark_param(stage_meta, "userCol", "user")
                icol = _spark_param(stage_meta, "itemCol", "item")
                in_tensor = (col_to_tensor.get(ucol, ucol), col_to_tensor.get(icol, icol))
            else:
                feat_col  = pm.get("featuresCol", "features")
                in_tensor = col_to_tensor.get(feat_col, current)
            est_outs  = _ESTIMATOR_LOADERS[cls](stage_path, in_tensor, builder, stage_meta)
            # Name the outputs after Spark's columns now, so stages after the
            # estimator can find "prediction" by name, and remember the node:
            # those stages add nodes after it.
            builder.estimator_node = builder.nodes[-1]
            _rename_ml_outputs(builder, {**stage_meta.get("defaultParamMap", {}), **pm})
            for o in builder.estimator_node.outputs:
                col_to_tensor[o.name] = o.name
            post = stage_dirs[idx + 1:]
            _load_post_estimator_stages(post, col_to_tensor, builder)
            return [o.name for o in builder.estimator_node.outputs] if est_outs else est_outs
        else:
            raise NotImplementedError(
                f"No-Spark loader not implemented for stage '{cls}' "
                f"(stage directory: {stage_path}). Supported: {_ALL_SUPPORTED}"
            )

    return [current]


# Models saved alone that convert as a one-stage pipeline: RFormulaModel holds
# its stages; ALSModel reads two columns, which the pipeline path resolves.
_AS_OWN_PIPELINE = frozenset({"RFormulaModel", "ALSModel"})

# Stages that only rewrite column metadata or drop columns: nothing to convert.
_METADATA_ONLY_STAGES = frozenset({"VectorAttributeRewriter", "ColumnPruner"})


def _sorted_stage_dirs(stages_dir: str) -> list:
    return sorted(_glob.glob(os.path.join(stages_dir, "*")),
                  key=lambda p: int(os.path.basename(p).split("_")[0]))


def _expand_stage_dirs(stage_dirs) -> list:
    """Splice each RFormulaModel's inner pipeline in place of it.

    An RFormulaModel saves an ordinary PipelineModel of the stages its formula
    needs (StringIndexer, OneHotEncoder, Interaction, VectorAssembler, …) plus
    two that only touch metadata, which are dropped, as is the StringIndexer
    that indexes a string label: the label is not an inference input.
    """
    out = []
    for sd in stage_dirs:
        meta = _read_metadata(sd)
        cls  = _short_class(meta.get("class", ""))
        if cls == "RFormulaModel":
            label = _spark_param(meta, "labelCol", "label")
            inner = _sorted_stage_dirs(os.path.join(sd, "pipelineModel", "stages"))
            for isd in _expand_stage_dirs(inner):
                im = _read_metadata(isd)
                if (_short_class(im.get("class", "")) == "StringIndexerModel"
                        and _spark_param(im, "outputCol") == label):
                    continue
                out.append(isd)
        elif cls not in _METADATA_ONLY_STAGES:
            out.append(sd)
    return out


def _pipeline_stage_dirs(path: str) -> list:
    """The stages to convert for a PipelineModel save — or an RFormulaModel
    save, which converts as the pipeline of its own stages."""
    if _short_class(_read_metadata(path).get("class", "")) in _AS_OWN_PIPELINE:
        return _expand_stage_dirs([path])
    return _expand_stage_dirs(_sorted_stage_dirs(os.path.join(path, "stages")))


def _load_post_estimator_stages(stage_dirs, col_to_tensor, builder) -> None:
    """Stages after the estimator, which read its prediction columns.

    IndexToString (prediction → label) converts. Any other stage there used to
    be dropped without a word; it is still not converted, but now says so —
    the model's own outputs are unaffected, its column is just missing.
    """
    for stage_path in stage_dirs:
        meta = _read_metadata(stage_path)
        cls  = _short_class(meta.get("class", ""))
        if cls == "IndexToString":
            in_col = _spark_param(meta, "inputCol")
            out    = _spark_param(meta, "outputCol") or builder.unique_name("label")
            labels = _spark_param(meta, "labels") or []
            if not labels:
                warnings.warn(
                    "IndexToString after the estimator has no labels parameter "
                    "(it would read them from the input column's metadata, which a "
                    "saved model does not keep); not converted.", stacklevel=3)
                continue
            col_to_tensor[out] = _index_to_string(col_to_tensor.get(in_col, in_col),
                                                  builder.unique_name(out), labels, builder)
        else:
            warnings.warn(
                f"Pipeline stage {cls!r} after the estimator is not converted: its "
                "output column is missing from the model (the estimator's own "
                "outputs are unaffected).", stacklevel=3)


# ── Helpers ────────────────────────────────────────────────────────────────────

_STRING_INPUT_CLASSES = frozenset({
    "StringIndexerModel",
    "Tokenizer",
    "RegexTokenizer",
})

# Transformers whose input column is a sequence (array) of strings, not a scalar string.
# Their InputSpec uses shape [-1, -1] (n_rows × variable_tokens).
_SEQUENCE_INPUT_CLASSES = frozenset({
    "FPGrowthModel",
    "StopWordsRemover",
    "NGram",
    "CountVectorizerModel",
    "HashingTF",
    "Word2VecModel",
})

_SCALAR_INPUT_CLASSES = frozenset({
    "OneHotEncoderModel",
    "Bucketizer",
})


def _make_inputs(
    feature_cols: List[str],
    n_features: int,
    input_name: str = "features",
    input_dtype: omle.DataType = omle.DataType.FLOAT64,
    scalar_input: bool = False,
    sequence_input: bool = False,
) -> List[omle.InputSpec]:
    """Build InputSpec list. Always includes dtype and shape.

    n_features > 0   → 2-D float matrix with known column count
    n_features == 0  → 1-D scalar column (runtime-detected; also triggered by scalar_input)
    n_features < 0   → 2-D float matrix with unknown column count (shape [-1, -1])
    input_dtype STRING, sequence_input=False → 1-D string column  (scalar string per row)
    input_dtype STRING, sequence_input=True  → 2-D string array   (token list per row)
    scalar_input     → 1-D float column (class-detected; overrides n_features)
    """
    if feature_cols:
        col_shape = [-1, -1] if sequence_input else [-1]
        return [
            omle.InputSpec(
                name=col,
                type=omle.TensorType(dtype=input_dtype, shape=col_shape),
            )
            for col in feature_cols
        ]
    if input_dtype == omle.DataType.STRING:
        shape = [-1, -1] if sequence_input else [-1]
        return [omle.InputSpec(
            name=input_name,
            type=omle.TensorType(dtype=omle.DataType.STRING, shape=shape),
        )]
    if scalar_input or n_features == 0:
        return [omle.InputSpec(
            name=input_name,
            type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]),
        )]
    if n_features > 0:
        return [omle.InputSpec(
            name=input_name,
            type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n_features]),
        )]
    # n_features < 0: 2-D matrix with unknown column count
    return [omle.InputSpec(
        name=input_name,
        type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, -1]),
    )]


_TEXT_STRING_OUTPUT_OPS = frozenset({
    "Tokenizer", "RegexTokenizer", "StopWordsRemover", "NGram",
})


def _make_outputs(builder: Builder) -> List[omle.OutputSpec]:
    if not builder.nodes:
        return []

    # Tensor names consumed as inputs by any node — used to identify leaf outputs.
    # The estimator's outputs stay outputs even when a later stage reads them
    # (IndexToString turning the prediction into its label).
    consumed = {inp.name for nd in builder.nodes for inp in nd.inputs}
    if builder.estimator_node is not None:
        consumed -= {o.name for o in builder.estimator_node.outputs}

    # Pre-build a map of tensor name → annotated type for Concat field-name lookup.
    tensor_type_map = {
        nd_out.name: nd_out.type
        for nd in builder.nodes
        for nd_out in nd.outputs
    }

    specs = []
    n_classes = builder.n_classes
    for nd in builder.nodes:
        for o in nd.outputs:
            if o.name in consumed:
                continue  # intermediate tensor, not a model output
            if o.role == omle.OutputRole.PROBABILITY:
                shape = [-1, n_classes] if n_classes > 2 else [-1, 2] if n_classes == 2 else [-1, -1]
                if n_classes == 0 and o.type is not None and o.type.shape:
                    shape = list(o.type.shape)     # a mixture's component probabilities
                specs.append(omle.OutputSpec(
                    name=o.name, role=o.role,
                    type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=shape),
                ))
            elif o.role == omle.OutputRole.PREDICTION:
                pred_dtype = omle.DataType.FLOAT64 if n_classes == 0 else omle.DataType.INT64
                specs.append(omle.OutputSpec(
                    name=o.name, role=o.role,
                    type=omle.TensorType(dtype=pred_dtype, shape=[-1]),
                ))
            elif o.role == omle.OutputRole.TRANSFORMED_VALUE:
                is_text_seq = (nd.domain == "omle.text" and nd.op in _TEXT_STRING_OUTPUT_OPS)
                if o.field_names and nd.op == "Concat":
                    # Multi-col transformer with a Concat (e.g. StringIndexer outputCols):
                    # emit one OutputSpec per field, resolved to each input's annotated type.
                    for fn, inp in zip(o.field_names, nd.inputs, strict=True):
                        t = tensor_type_map.get(inp.name)
                        specs.append(omle.OutputSpec(name=fn, role=o.role, type=t))
                elif o.type is not None and not is_text_seq:
                    specs.append(omle.OutputSpec(name=o.name, role=o.role, type=o.type))
                else:
                    out_dtype = omle.DataType.STRING if is_text_seq else omle.DataType.FLOAT64
                    out_shape = [-1, -1] if is_text_seq else [-1]
                    specs.append(omle.OutputSpec(
                        name=o.name, role=o.role,
                        type=omle.TensorType(dtype=out_dtype, shape=out_shape),
                    ))
            elif o.role == omle.OutputRole.ENTITY_ID:
                specs.append(omle.OutputSpec(
                    name=o.name, role=o.role,
                    type=omle.TensorType(dtype=omle.DataType.INT32, shape=[-1]),
                ))
            else:  # SCORE and any other roles
                specs.append(omle.OutputSpec(
                    name=o.name, role=o.role,
                    type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]),
                ))
    return specs


def _rename_ml_outputs(builder: Builder, pm: dict) -> None:
    """Rename the last node's ML output tensors to the Spark standard column names.

    Spark models expose well-known column names (prediction, probability,
    rawPrediction) that should be reflected in the OMLE model interface
    instead of generic names like y_pred / y_prob.  The actual names are read
    from the model's paramMap so user-configured column names are preserved.
    """
    if not builder.nodes:
        return
    node = builder.estimator_node or builder.nodes[-1]
    for o in node.outputs:
        if o.role == omle.OutputRole.PREDICTION:
            o.name = pm.get("predictionCol", "prediction")
        elif o.role == omle.OutputRole.PROBABILITY:
            o.name = pm.get("probabilityCol", "probability")
        elif o.role == omle.OutputRole.SCORE:
            o.name = pm.get("rawPredictionCol", "rawPrediction")
        elif o.role == omle.OutputRole.ENTITY_ID:
            o.name = pm.get("predictionCol", "prediction")


def _task_from_builder(builder: Builder) -> TaskType:
    """Infer task type from builder state."""
    if builder.nodes:
        last_outs = (builder.estimator_node or builder.nodes[-1]).outputs
        if any(o.role == omle.OutputRole.ENTITY_ID for o in last_outs):
            return TaskType.CLUSTERING
    n = builder.n_classes
    if n == 0:
        return TaskType.REGRESSION
    if n == 2:
        return TaskType.BINARY
    return TaskType.MULTICLASS


def _is_transformer_only(builder: Builder) -> bool:
    """Return True when all outputs of the final graph node are TRANSFORMED_VALUE (no ML estimator)."""
    if not builder.nodes:
        return True
    node = builder.estimator_node or builder.nodes[-1]
    return all(o.role == omle.OutputRole.TRANSFORMED_VALUE for o in node.outputs)


# ── Public API ─────────────────────────────────────────────────────────────────

def from_saved_pipeline(
    spark_save_path: str,
    feature_names: Optional[List[str]] = None,
    n_features: int = -1,
    target_name: str = "label",
    class_labels: Optional[List] = None,
    model_name: str = "",
    model_version: str = "",
    copyright: str = "",
) -> omle.OMLEModel:
    """Load and convert a saved PipelineModel without a Spark/JVM dependency.

    Parameters
    ----------
    spark_save_path:
        Path to the directory produced by ``pipeline.save(path)``.
    feature_names:
        Names of the raw input scalar columns fed into the pipeline.
    n_features:
        Total number of features for the input shape.  Automatically inferred from
        the saved model weights (coefficient matrix, cluster centres, etc.) when
        omitted; only needed when auto-inference is not possible (e.g. pure
        transformer pipelines with no estimator stage).
    target_name:
        Name for the prediction output column in ``ModelSchema`` (default ``"label"``).
    class_labels:
        Class label values for classifiers (e.g. ``[0, 1]`` or ``["cat", "dog"]``).
        Stored in ``ModelSchema.targets[0].class_labels``.
    model_name:
        Human-readable name stored in ``ModelMetadata.name``.
    model_version:
        Version string for the model artifact (e.g. ``"1.0.0"``), stored in
        ``ModelMetadata.version``.
    copyright:
        Copyright notice stored in ``ModelMetadata.copyright``.
    """
    feature_cols  = list(feature_names) if feature_names else []
    meta          = _read_metadata(spark_save_path)
    spark_version = meta.get("sparkVersion", "")

    # Scan stage directories once: infer pipeline entry columns + input dtype from
    # the first stage, and find the last estimator stage for output renaming.
    stage_dirs  = _pipeline_stage_dirs(spark_save_path)

    # Scan ALL stages to collect every raw pipeline input column, its dtype, and
    # whether it is a "scalar" or "vector" column.
    #   scalar  — individual column assembled by VectorAssembler / Imputer (inputCols)
    #   vector  — dense feature vector consumed by numeric transformer (inputCol singular)
    # A raw input is any column needed by a stage but not produced by a preceding stage.
    _SCALAR = "scalar"
    _VECTOR = "vector"
    raw_inputs: "dict[str, tuple]" = {}  # col → (dtype, kind)
    produced:   "set[str]" = set()

    for sd in stage_dirs:
        sm = _read_metadata(sd)
        sc = _short_class(sm.get("class", ""))
        sp = {**sm.get("defaultParamMap", {}), **sm.get("paramMap", {})}

        # Single inputCol — kind depends on the stage class
        if sp.get("inputCol"):
            col = sp["inputCol"]
            if col not in produced and col not in raw_inputs:
                if sc in _STRING_INPUT_CLASSES:
                    raw_inputs[col] = (omle.DataType.STRING, _SCALAR)
                elif sc in _SEQUENCE_INPUT_CLASSES:
                    raw_inputs[col] = (omle.DataType.STRING, _SCALAR)
                else:
                    # Numeric transformer consuming a single inputCol → dense vector
                    raw_inputs[col] = (omle.DataType.FLOAT64, _VECTOR)

        # Multiple inputCols — dtype depends on the stage class
        for col in sp.get("inputCols", []):
            if col not in produced and col not in raw_inputs:
                if sc in _STRING_INPUT_CLASSES:
                    raw_inputs[col] = (omle.DataType.STRING, _SCALAR)
                else:
                    raw_inputs[col] = (omle.DataType.FLOAT64, _SCALAR)

        # ALS reads two id columns
        if sc == "ALSModel":
            for key, default in (("userCol", "user"), ("itemCol", "item")):
                col = sp.get(key, default)
                if col not in produced and col not in raw_inputs:
                    raw_inputs[col] = (omle.DataType.FLOAT64, _SCALAR)

        # SQLTransformer: the columns its statement reads are inputs unless an
        # earlier stage made them; the ones it creates are not
        if sc == "SQLTransformer" and sp.get("statement"):
            reads, creates = sql_statement_columns(sp["statement"])
            for col, is_text in reads:
                if col not in produced and col not in raw_inputs:
                    raw_inputs[col] = (omle.DataType.STRING if is_text else omle.DataType.FLOAT64,
                                       _SCALAR)
            produced.update(creates)

        # FPGrowth reads a list of items per row
        if sc == "FPGrowthModel":
            col = sp.get("itemsCol", "items")
            if col not in produced and col not in raw_inputs:
                raw_inputs[col] = (omle.DataType.STRING, _SCALAR)

        # featuresCol for estimators → dense vector
        feat = sp.get("featuresCol")
        if feat and feat not in produced and feat not in raw_inputs:
            raw_inputs[feat] = (omle.DataType.FLOAT64, _VECTOR)

        # Mark columns produced by this stage
        if sp.get("outputCol"):
            produced.add(sp["outputCol"])
        for col in sp.get("outputCols", []):
            produced.add(col)
        for key in ("predictionCol", "probabilityCol", "rawPredictionCol",
                    "topicDistributionCol"):
            if sp.get(key):
                produced.add(sp[key])

    # Classify the raw inputs:
    #   "per_col" mode  — multiple SCALAR columns (assembled downstream by VectorAssembler)
    #   "single"  mode  — one VECTOR column (dense feature vector, e.g. "features")
    scalar_inputs = [(col, dt) for col, (dt, k) in raw_inputs.items() if k == _SCALAR]
    vector_inputs = [(col, dt) for col, (dt, k) in raw_inputs.items() if k == _VECTOR]

    # If the caller provided explicit feature_names, honour them.
    if not feature_cols:
        if scalar_inputs:
            # Multiple named scalar columns → per-column mode
            feature_cols = [c for c, _ in scalar_inputs]
        elif len(vector_inputs) == 1:
            # Single vector column → keep old single-tensor approach (with real col name)
            feature_cols = []   # use single-tensor path
        elif vector_inputs:
            # Multiple vector inputs (unusual) → fall back to first
            feature_cols = []

    # The primary vector-input column name (used when feature_cols is empty)
    single_vector_col = vector_inputs[0][0] if vector_inputs and not scalar_inputs else "features"

    # Build InputSpecs:
    #   scalar cols  → per-column, shape [-1]
    #   single vector → one 2-D InputSpec named after the actual Spark column
    def _build_inputs() -> List[omle.InputSpec]:
        if feature_cols:
            # Per-column scalar inputs
            specs = []
            for col in feature_cols:
                dtype = raw_inputs.get(col, (omle.DataType.FLOAT64, _SCALAR))[0]
                specs.append(omle.InputSpec(
                    name=col,
                    type=omle.TensorType(dtype=dtype, shape=[-1]),
                ))
            return specs
        # Single tensor (vector column or unknown)
        dtype = vector_inputs[0][1] if vector_inputs else omle.DataType.FLOAT64
        shape = [-1, n_features] if n_features > 0 else [-1, -1]
        return [omle.InputSpec(
            name=single_vector_col,
            type=omle.TensorType(dtype=dtype, shape=shape),
        )]

    # Extract per-column discrete domains from StringIndexer stages so the schema
    # captures category values for string features (e.g. color → ["cat","dog","bird"]).
    col_domains: "dict[str, omle.ValueDomain]" = {}
    for sd in stage_dirs:
        sm = _read_metadata(sd)
        sc = _short_class(sm.get("class", ""))
        if sc != "StringIndexerModel":
            continue
        sp_exp = sm.get("paramMap", {})
        in_col = sp_exp.get("inputCol")
        if not in_col:
            continue
        try:
            data = _read_parquet_dict(sd)
            # Follow the same unpacking as _load_string_indexer:
            # labelsArray row 0 is a list of per-column label arrays.
            if "labelsArray" in data and data["labelsArray"]:
                labels_arr = list(data["labelsArray"][0])  # [["cat","dog",...], ...]
                labels = list(labels_arr[0]) if labels_arr else []
            elif "labels" in data and data["labels"]:
                labels = list(data["labels"][0])
            else:
                labels = []
            if labels:
                from omle_convert._common import _make_discrete_domain
                col_domains[in_col] = _make_discrete_domain(labels)
        except Exception:
            pass

    # Find the last estimator stage's paramMap for output column renaming.
    last_est_pm: dict = {}
    for sd in reversed(stage_dirs):
        sm  = _read_metadata(sd)
        sc  = _short_class(sm.get("class", ""))
        if sc in _ESTIMATOR_LOADERS:
            last_est_pm = {**sm.get("defaultParamMap", {}), **sm.get("paramMap", {})}
            break

    # Pass ALL raw inputs to _load_pipeline so it can wire scalar AND vector columns.
    all_input_cols = feature_cols if feature_cols else ([single_vector_col] if single_vector_col != "X" else [])
    builder = Builder()
    _load_pipeline(spark_save_path, all_input_cols, builder)
    _rename_ml_outputs(builder, last_est_pm)

    # For transformer-only pipelines (e.g. SQLTransformer) where no inputCol/
    # inputCols/featuresCol appear in metadata, infer feature_cols from Derive node
    # inputs so that _attach_auxiliary can find the right DataFrame columns.
    # NodeInput.name is a NameRef; extract .value to get the plain column name.
    if not feature_cols:
        derive_inputs = list(dict.fromkeys(
            (inp.name.value if hasattr(inp.name, "value") else str(inp.name))
            for nd in builder.nodes if nd.op == "Derive"
            for inp in nd.inputs
        ))
        if derive_inputs:
            feature_cols = derive_inputs
            for col in feature_cols:
                if col not in raw_inputs:
                    # Use STRING dtype if this column exclusively feeds string-output Derive nodes.
                    feeding = [
                        nd for nd in builder.nodes if nd.op == "Derive"
                        and any(
                            (inp.name.value if hasattr(inp.name, "value") else str(inp.name)) == col
                            for inp in nd.inputs
                        )
                    ]
                    is_str = bool(feeding) and all(
                        any(
                            o.type is not None and o.type.dtype == omle.DataType.STRING
                            for o in nd.outputs
                        )
                        for nd in feeding
                    )
                    raw_inputs[col] = (
                        omle.DataType.STRING if is_str else omle.DataType.FLOAT64,
                        _SCALAR,
                    )

    task             = _task_from_builder(builder)
    effective_target = last_est_pm.get("labelCol") or target_name
    effective_labels = class_labels if class_labels is not None else (
        list(range(builder.n_classes)) if builder.n_classes > 0 else None
    )
    # per_feature_inputs=True only for multi-scalar-column pipelines (assembled by VectorAssembler)
    if _is_transformer_only(builder):
        schema = None
    else:
        schema = make_model_schema(feature_cols, task, effective_target, effective_labels,
                                   per_feature_inputs=bool(feature_cols),
                                   feature_dtype=omle.DataType.FLOAT64)

    # Correct schema features: apply each column's actual dtype (STRING vs FLOAT64)
    # and attach discrete domain (categories) extracted from StringIndexer stages.
    for f in (schema.features if schema else []):
        col = f.name
        if not col:
            continue
        col_dtype, _ = raw_inputs.get(col, (omle.DataType.FLOAT64, _SCALAR))
        if f.type is not None:
            f.type = omle.TensorType(dtype=col_dtype, shape=f.type.shape)
        if col in col_domains:
            f.domain  = col_domains[col]
            f.measure_level = omle.MeasureLevel.NOMINAL   # string categorical

    # Use the feature count inferred from model weights if the caller didn't specify it.
    if n_features <= 0 and builder.n_features > 0:
        n_features = builder.n_features  # noqa: PLW0621 — intentional rebind of enclosing var

    built_inputs = _build_inputs()
    return builder.build_model(
        inputs=built_inputs,
        outputs=_make_outputs(builder),
        model_name=model_name,
        version=model_version,
        copyright=copyright,
        model_schema=schema,
        framework_version=spark_version,
    )


def from_saved_model(
    spark_save_path: str,
    feature_names: Optional[List[str]] = None,
    n_features: int = -1,
    target_name: str = "label",
    class_labels: Optional[List] = None,
    model_name: str = "",
    model_version: str = "",
    copyright: str = "",
) -> omle.OMLEModel:
    """Load and convert a single saved Spark ML model without a Spark/JVM dependency.

    Parameters
    ----------
    spark_save_path:
        Path to the directory produced by ``model.save(path)``.
    feature_names:
        Names of the raw input scalar columns.
    n_features:
        Total number of features for the input shape.  Automatically inferred from
        the saved model weights (coefficient matrix, cluster centres, etc.) when
        omitted; only needed when auto-inference is not possible (e.g. pure
        transformer pipelines with no estimator stage).
    target_name:
        Name for the prediction output column in ``ModelSchema`` (default ``"label"``).
    class_labels:
        Class label values for classifiers (e.g. ``[0, 1]`` or ``["cat", "dog"]``).
        Stored in ``ModelSchema.targets[0].class_labels``.
    model_name:
        Human-readable name stored in ``ModelMetadata.name``.
    model_version:
        Version string for the model artifact (e.g. ``"1.0.0"``), stored in
        ``ModelMetadata.version``.
    copyright:
        Copyright notice stored in ``ModelMetadata.copyright``.
    """
    feature_cols = list(feature_names) if feature_names else []
    meta         = _read_metadata(spark_save_path)
    spark_version = meta.get("sparkVersion", "")
    cls           = _short_class(meta.get("class", ""))
    # Merge defaultParamMap (class defaults) under explicit paramMap values so
    # that columns using their default name (e.g. featuresCol="features") are
    # still reflected correctly even when not written into paramMap.
    pm = {**meta.get("defaultParamMap", {}), **meta.get("paramMap", {})}

    explicit_pm      = meta.get("paramMap", {})
    output_cols_list = explicit_pm.get("outputCols") or []
    multi_col        = bool(output_cols_list) and len(output_cols_list) > 1

    # Multi-column transformers (e.g. ImputerModel with inputCols): auto-infer
    # feature_cols from inputCols so the model gets one InputSpec per column.
    if not feature_cols and multi_col and explicit_pm.get("inputCols"):
        feature_cols = list(explicit_pm["inputCols"])

    # Use the actual Spark column names from the model metadata so the OMLE
    # model reflects the real data flow (e.g. "features" → "scaled_features").
    # Per-feature mode (feature_cols provided) always uses a single "X" graph input.
    # For multi-col models, graph_input is set to feature_cols[0] so _load_imputer
    # can use it as the resolved name for the first column.
    if feature_cols and multi_col:
        graph_input = feature_cols[0]
    elif feature_cols:
        graph_input = "X"
    else:
        graph_input = (pm.get("inputCol") or
                       (pm.get("inputCols") or [None])[0] or
                       (_spark_param(meta, "itemsCol", "items") if cls == "FPGrowthModel"
                        else None) or
                       pm.get("featuresCol") or "features")

    input_dtype     = (omle.DataType.STRING
                       if cls in _STRING_INPUT_CLASSES or cls in _SEQUENCE_INPUT_CLASSES
                       else omle.DataType.FLOAT64)
    scalar_input    = cls in _SCALAR_INPUT_CLASSES or (cls == "ImputerModel" and not multi_col)
    sequence_input  = cls in _SEQUENCE_INPUT_CLASSES

    builder = Builder()
    _load_model(spark_save_path, graph_input, builder)

    # Rename ML estimator outputs to Spark's standard column names.
    _rename_ml_outputs(builder, pm)

    task          = _task_from_builder(builder)
    effective_target = pm.get("labelCol") or target_name
    effective_labels = class_labels if class_labels is not None else (
        list(range(builder.n_classes)) if builder.n_classes > 0 else None
    )
    if _is_transformer_only(builder):
        schema = None
    else:
        schema = make_model_schema(feature_cols, task, effective_target, effective_labels,
                                   per_feature_inputs=bool(feature_cols),
                                   feature_dtype=omle.DataType.FLOAT64)

    outputs = _make_outputs(builder)

    resolved_n_features = n_features if n_features > 0 else builder.n_features
    return builder.build_model(
        inputs=_make_inputs(feature_cols, resolved_n_features, input_name=graph_input,
                            input_dtype=input_dtype, scalar_input=scalar_input,
                            sequence_input=sequence_input),
        outputs=outputs,
        model_name=model_name,
        version=model_version,
        copyright=copyright,
        model_schema=schema,
        framework_version=spark_version,
    )
