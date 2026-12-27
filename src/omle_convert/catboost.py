"""Converter: CatBoost → OMLE.

Supports:
  - CatBoostClassifier (binary and multiclass)
  - CatBoostRegressor
  - CatBoost native API (Pool)

Usage::

    import catboost as cb
    from omle_convert.catboost import from_catboost
    import omle

    clf = cb.CatBoostClassifier(n_estimators=50).fit(X_train, y_train)
    model = from_catboost(clf)
    omle.save(model, "model.omle")

Notes
-----
Models trained with ``cat_features`` convert, one-hot splits and CTRs alike,
single-feature or over combinations of features; pass the training categories
through ``X`` or ``categories=`` (see the categorical section below and
docs/catboost.md). Alternatively,
encode categories in an earlier sklearn or category_encoders stage of a
``Pipeline`` and convert the whole pipeline with ``from_sklearn``, which
delegates ``CatBoostClassifier`` and ``CatBoostRegressor`` to this module for
numeric inputs.

CatBoost uses *oblivious* (symmetric) trees where every node at the same
depth applies the same split.  Each such tree is expanded into a full
balanced binary tree for the OMLE representation.
"""

from __future__ import annotations

import json
import os
import re as _re
import tempfile
from typing import Optional, Union

import omle
from omle.ir.bodies import Tree, TreeEnsemble
from omle.ir.enums import (
    PostTransform,
    TreeAggregation,
    TreeNodeKind,
    TreeSplitOp,
)
from omle.ir.tensor import Tensor
from omle.ir.types import TensorValue

from ._common import (
    TaskType,
    attach_schema,
    label_predictions,
    labels_are_indices,
    make_auxiliary_data,
    make_input_specs,
    make_metadata,
    make_model_schema,
    make_node_inputs,
    make_node_outputs,
    make_operator_imports,
    make_output_specs,
    name_outputs_after_target,
    numpy_input_dtype,
    propagate_field_names,
    str_or_null,
)


def _thresholds(value: float) -> "omle.Attribute":
    """Binarizer's one threshold for every column: `thresholds` of shape [1],
    as the operator registry defines it (it has no scalar `threshold`)."""
    return omle.Attribute(name="thresholds", tensor=omle.Tensor(
        type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[1]),
        float64_data=[float(value)]))

# ── Public API ────────────────────────────────────────────────────────────────

def from_catboost_file(
    path,
    **kwargs,
) -> omle.OMLEModel:
    """Convert a saved CatBoost model file to an OMLEModel.

    Parameters
    ----------
    path:
        Path to a CatBoost model file.  Both the native binary format
        (``.cbm``) and the JSON export (``.json``) are accepted.
    **kwargs:
        Forwarded to :func:`from_catboost`.
    """
    try:
        import catboost as cb
    except ImportError as e:
        raise ImportError("catboost is required: pip install catboost") from e

    path = str(path)
    fmt = "json" if path.lower().endswith(".json") else "cbm"
    # Load as a generic CatBoost model first, then decide the subtype.
    model = cb.CatBoost()
    model.load_model(path, format=fmt)
    return from_catboost(model, **kwargs)


def from_catboost(
    model,
    *,
    X=None,
    categories: Optional[dict] = None,
    feature_names: Optional[list[str]] = None,
    target_name: str = "y",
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
    """Convert a CatBoost model to an OMLEModel.

    Parameters
    ----------
    model:
        A ``CatBoostClassifier``, ``CatBoostRegressor``, or bare ``CatBoost``
        object.
    X:
        Optional data (numpy array or DataFrame) used for schema inference
        (column names, per-column dtypes) and to populate verification cases,
        warmup inputs, and sample inputs.  When ``None`` (the default), those
        sections are omitted.  For a model trained with ``cat_features``, the
        categorical columns of ``X`` also supply the category values.
    categories:
        For a model trained with ``cat_features``: the category values of each
        categorical feature, as ``{column: values}``, merged with any found in
        ``X``.  CatBoost stores categories only as hashes, so the converter
        needs the values themselves; every category seen in training must be
        among them, or the conversion fails rather than silently treat those
        categories as unseen.  Integer and string values are the same category
        when their string forms match, as in CatBoost.
    feature_names:
        Column names for the input tensor.  Inferred from the model when
        possible (``feature_names_``).
    target_name:
        Name for the target variable in ``OMLEModel.targets``.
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
        import catboost as cb  # noqa: F401
    except ImportError as e:
        raise ImportError("catboost is required: pip install catboost") from e

    model_json = _load_model_json(model)

    task = _task_type(model)
    n_classes = _n_classes(model, task)
    feat_names = feature_names or _feature_names(model)
    df = _as_dataframe(X)

    if class_labels is None:
        class_labels = _class_labels(model, n_classes)

    scale, bias = _scale_and_bias(model_json)
    feat_index = _float_feature_index_map(model_json)

    # Multi-label classification (MultiLogloss): one independent yes/no per
    # label, so classes_ ([0..k-1]) would otherwise read as multiclass — or,
    # with two labels, as binary. Decided from the loss, before either.
    multilabel = _is_multilabel(model)
    n_targets = (_n_targets(model_json)
                 if task == TaskType.REGRESSION or multilabel else 1)
    if n_targets > 1 and _has_ctr_splits(model_json):
        raise NotImplementedError(
            f"CatBoost {'multi-label classification' if multilabel else 'multi-target regression'} "
            "with CTR splits is not supported: "
            "such a model keeps one CTR table per target, but CatBoost's JSON "
            "export, which the converter reads, keys tables by feature only and "
            "keeps just one of them. Retrain with one_hot_max_size above the "
            "categorical features' cardinality (one-hot splits convert), or "
            "encode the categories in an sklearn or category_encoders stage.")

    encoder_nodes: list[omle.Node] = []
    resolve_split = None
    ensemble_inputs = make_node_inputs(feat_names, df)
    schema_df = df
    cat_entries: list[omle.TensorEntry] = []
    if _has_categorical_features(model_json):
        encoder_nodes, cat_entries, ensemble_inputs, resolve_split = _categorical_graph(
            model_json, feat_names, df, categories)
        schema_df = _categorical_schema_df(model_json, feat_names, df)

    # Multi-target regression (MultiRMSE): every leaf holds one value per
    # target, laid out like a multiclass leaf, so the trees convert the same
    # way — one single-output tree per target, grouped by tree_group — while
    # the task stays regression, with no post-transform.
    trees, tree_group, tensor_entries = _convert_all_trees(
        model_json, feat_index, scale, bias,
        TaskType.MULTICLASS if n_targets > 1 else task,
        n_targets if n_targets > 1 else n_classes, resolve_split
    )
    tensor_entries = cat_entries + tensor_entries
    # resolve_split has now completed ensemble_inputs (see _categorical_graph).
    cast_nodes, ensemble_inputs = _float32_inputs(
        ensemble_inputs, {o.name for nd in encoder_nodes for o in nd.outputs},
        encoder_nodes)
    encoder_nodes = encoder_nodes + cast_nodes

    ensemble = TreeEnsemble(
        task_type=task,
        trees=trees,
        aggregation=TreeAggregation.SUM,
        # Multi-label: an independent sigmoid per label, not a softmax.
        post_transform=PostTransform.SIGMOID if multilabel else _post_transform(task),
        tree_group=tree_group,
    )

    ensemble_node = omle.Node(
        name=_estimator_node_name(model),
        domain="omle.ml",
        op="TreeEnsemble",
        inputs=ensemble_inputs,
        outputs=(make_node_outputs(task, n_classes) if n_targets == 1
                 # Multi-label: the ensemble yields the probabilities only. The
                 # runtime derives a two-output ensemble's y_pred by argmax, so
                 # per-label decisions come from a Binarizer below instead.
                 else [omle.NodeOutput(name="y_prob" if multilabel else "y_pred",
                                       type=_multi_target_type(n_targets))]),
        tree_ensemble=ensemble,
    )
    nodes = encoder_nodes + [ensemble_node]
    if multilabel:
        # CatBoost predicts a label when its probability exceeds 0.5 (raw
        # score > 0).
        nodes.append(omle.Node(
            name="multilabel_decision", domain="omle.feature", op="Binarizer",
            inputs=[omle.NodeInput(name="y_prob")],
            outputs=[omle.NodeOutput(name="y_pred", type=omle.TensorType(
                dtype=omle.DataType.FLOAT64, shape=[-1, n_targets]))],
            attributes=[_thresholds(0.5)],
        ))

    cb_version = _catboost_version()
    omle_model = omle.OMLEModel(
        metadata=make_metadata("catboost", cb_version, model_name, version=model_version, copyright=copyright),
        operator_imports=make_operator_imports(nodes),
        inputs=make_input_specs(feat_names, schema_df, feature_dtype=omle.DataType.FLOAT32,
                                input_dtype=numpy_input_dtype(X)),
        # Multi-target and multi-label: one column per target or label, as
        # sklearn's MultiOutputRegressor / MultiOutputClassifier export them.
        outputs=_output_specs(task, n_classes, n_targets, multilabel),
        nodes=nodes,
        tensor_entries=tensor_entries,
    )
    attach_schema(omle_model, _model_schema(feat_names, task, target_name, class_labels,
                                   schema_df, n_targets, multilabel))
    propagate_field_names(omle_model)
    # The prediction is what predict gives: the model's own class label (not
    # its position) when its classes are not 0..K-1.
    if task in (TaskType.BINARY, TaskType.MULTICLASS) and not multilabel and n_targets <= 1:
        label_predictions(omle_model, _class_labels(model, n_classes), "y_pred")

    renamed = name_outputs_after_target(omle_model, target_name)
    if X is not None:
        output_map = _get_catboost_outputs(model, X, task, n_classes) if n_verify > 0 else None
        if output_map:
            output_map = {renamed.get(k, k): v for k, v in output_map.items()}
        make_auxiliary_data(
            omle_model, X, output_map,
            n_verify=n_verify, n_warmup=n_warmup, n_warmup_repeat=n_warmup_repeat,
            n_sample=n_sample, verify_atol=verify_atol, verify_rtol=verify_rtol,
            random_state=random_state,
        )

    return omle_model


# ── Internal helpers ──────────────────────────────────────────────────────────

def _estimator_node_name(model) -> str:
    cls = type(model).__name__
    s = _re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', cls)
    return _re.sub(r'([a-z\d])([A-Z])', r'\1_\2', s).lower()


def _as_dataframe(X):
    try:
        import pandas as pd
        return X if isinstance(X, pd.DataFrame) else None
    except ImportError:
        return None


def _reject_unsupported_feature_kinds(model) -> None:
    """Refuse text and embedding features with a clear error.

    CatBoost cannot export such a model to JSON at all ("Can save model with
    text features only in cbm format"), and their tokenizers, dictionaries and
    estimators have no OMLE equivalent; without this check the raw
    CatBoostError surfaced instead.
    """
    for kind, getter in (("text", "get_text_feature_indices"),
                         ("embedding", "get_embedding_feature_indices")):
        fn = getattr(model, getter, None)
        try:
            idx = list(fn()) if fn is not None else []
        except Exception:
            idx = []
        if idx:
            names = getattr(model, "feature_names_", None) or []
            cols = [str(names[i]) if i < len(names) else str(i) for i in idx]
            raise NotImplementedError(
                f"CatBoost {kind} features are not supported (columns: "
                f"{', '.join(cols)}). Retrain without {kind}_features, or turn "
                "those columns into numeric or categorical features first.")


def _load_model_json(model) -> dict:
    """Export model to JSON and parse it, regardless of model subclass."""
    _reject_unsupported_feature_kinds(model)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        fname = f.name
    try:
        model.save_model(fname, format="json")
        with open(fname) as f:
            return json.load(f)
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


def _task_type(model) -> TaskType:
    try:
        import catboost as cb
        if isinstance(model, cb.CatBoostRegressor):
            return TaskType.REGRESSION
        if isinstance(model, cb.CatBoostClassifier):
            n = getattr(model, "classes_", None)
            if n is not None and len(n) > 2:
                return TaskType.MULTICLASS
            return TaskType.BINARY
    except ImportError:
        pass
    # Bare CatBoost object: use class_params if available
    try:
        params = model.get_params()
        loss = params.get("loss_function", "") or ""
        if "MultiClass" in loss or "MultiLogloss" in loss:
            return TaskType.MULTICLASS
        if "Logloss" in loss or "CrossEntropy" in loss:
            return TaskType.BINARY
    except Exception:
        pass
    return TaskType.REGRESSION


def _n_classes(model, task: TaskType) -> int:
    if task == TaskType.REGRESSION:
        return 1
    classes = getattr(model, "classes_", None)
    if classes is not None:
        return len(classes)
    return 2


def _feature_names(model) -> list[str]:
    fn = getattr(model, "feature_names_", None)
    if fn:
        return [str(f) for f in fn]
    n = getattr(model, "n_features_in_", 0) or 0
    return [f"f{i}" for i in range(n)]


def _class_labels(model, n_classes: int) -> list:
    classes = getattr(model, "classes_", None)
    if classes is not None:
        return list(classes)
    return list(range(n_classes))


def _catboost_version() -> str:
    try:
        import catboost
        return catboost.__version__
    except Exception:
        return "unknown"


def _n_targets(model_json: dict) -> int:
    """Values per leaf: the number of targets for a regression model.

    1 for ordinary regression; k for multi-target losses such as MultiRMSE.
    Read off the first tree, as leaf values divided by leaves.
    """
    for tree in model_json.get("oblivious_trees", []):
        depth = len(tree.get("splits") or [])
        n_leaves = 1 << depth
        return max(1, len(tree.get("leaf_values") or []) // n_leaves)
    return 1


_MULTILABEL_LOSSES = ("MultiLogloss", "MultiCrossEntropy")


def _is_multilabel(model) -> bool:
    """True for CatBoost's multi-label losses (one sigmoid per label)."""
    for getter in ("get_all_params", "get_params"):
        try:
            loss = str(getattr(model, getter)().get("loss_function") or "")
        except Exception:
            continue
        if loss:
            return loss.split(":")[0] in _MULTILABEL_LOSSES
    return False


def _output_specs(task, n_classes, n_targets, multilabel):
    if n_targets == 1:
        return make_output_specs(task, n_classes)
    if not multilabel:
        return [omle.OutputSpec(name="y_pred", role=omle.OutputRole.PREDICTION,
                                type=_multi_target_type(n_targets))]
    # y_pred is the Binarizer's 0/1 floats: declared as what it holds.
    return [
        omle.OutputSpec(name="y_pred", role=omle.OutputRole.PREDICTION,
                        type=_multi_target_type(n_targets)),
        omle.OutputSpec(name="y_prob", role=omle.OutputRole.PROBABILITY,
                        type=_multi_target_type(n_targets)),
    ]


def _model_schema(feat_names, task, target_name, class_labels, df, n_targets,
                  multilabel):
    if not multilabel:
        return make_model_schema(feat_names, task, target_name, class_labels, df,
                                 feature_dtype=omle.DataType.FLOAT32)
    # OMLE has no multi-label target kind: describe it as one binary target per
    # label, which is what MultiLogloss trains.
    schema = make_model_schema(feat_names, TaskType.BINARY, target_name, [0, 1], df,
                               feature_dtype=omle.DataType.FLOAT32)
    template = schema.targets[0]
    schema.targets = [
        omle.Target(name=f"{target_name}_{i}", kind=template.kind,
                    type=template.type, class_labels=list(template.class_labels))
        for i in range(n_targets)]
    return schema


def _has_ctr_splits(model_json: dict) -> bool:
    return any(sp.get("split_type") == "OnlineCtr"
               for tree in model_json.get("oblivious_trees", [])
               for sp in tree.get("splits") or [])


def _multi_target_type(n_targets: int) -> omle.TensorType:
    return omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, n_targets])


def _scale_and_bias(model_json: dict) -> tuple[float, list[float]]:
    """Return (scale, bias_list) from scale_and_bias field."""
    sb = model_json.get("scale_and_bias", [1, [0]])
    scale = float(sb[0]) if sb else 1.0
    bias_raw = sb[1] if len(sb) > 1 else [0]
    if isinstance(bias_raw, list):
        bias = [float(b) for b in bias_raw]
    else:
        bias = [float(bias_raw)]
    return scale, bias


def _float_feature_index_map(model_json: dict) -> dict[int, int]:
    """Map float_feature_index → flat_feature_index (position in input vector)."""
    ff_list = model_json.get("features_info", {}).get("float_features", [])
    return {ff["feature_index"]: ff["flat_feature_index"] for ff in ff_list}


def _post_transform(task: TaskType) -> PostTransform:
    return {
        TaskType.REGRESSION:  PostTransform.POST_TRANSFORM_UNSPECIFIED,
        TaskType.BINARY:      PostTransform.SIGMOID_BINARY,
        TaskType.MULTICLASS:  PostTransform.SOFTMAX,
    }[task]


# ── Tree conversion ───────────────────────────────────────────────────────────

def _convert_all_trees(
    model_json: dict,
    feat_index: dict[int, int],
    scale: float,
    bias: list[float],
    task: TaskType,
    n_classes: int,
    resolve_split=None,
) -> tuple[list[Tree], list[int], list[omle.TensorEntry]]:
    """Convert all oblivious trees and prepend bias trees for non-zero bias.

    resolve_split, when given, maps each CatBoost split to a float split on a
    position in the ensemble's input (see _categorical_graph); without it only
    float splits are accepted.
    """
    raw_trees = model_json.get("oblivious_trees", [])
    # CatBoost records how a float feature treats NaN on the feature, not on
    # its splits; copy it onto each split, where the tree expansion reads it.
    nan_treatment = {
        ff["feature_index"]: ff.get("nan_value_treatment", "AsIs")
        for ff in model_json.get("features_info", {}).get("float_features", [])}
    trees: list[Tree] = []
    tree_group: list[int] = []
    tensor_entries: list[omle.TensorEntry] = []

    # Bias trees (single-leaf trees encoding the intercept per class)
    if task == TaskType.MULTICLASS:
        for c, b in enumerate(bias):
            if b != 0.0:
                bias_tree, te = _make_bias_tree(b, c, n_classes)
                trees.append(bias_tree)
                tree_group.append(c)
                tensor_entries.extend(te)
    else:
        b = bias[0] if bias else 0.0
        if b != 0.0:
            bias_tree, te = _make_bias_tree(b, 0, 1)
            trees.append(bias_tree)
            tensor_entries.extend(te)

    for ob_tree in raw_trees:
        splits = [
            {**sp, "nan_value_treatment": nan_treatment.get(sp["float_feature_index"], "AsIs")}
            if "float_feature_index" in sp and "nan_value_treatment" not in sp else sp
            for sp in ob_tree.get("splits") or []   # null for a depth-0 tree
        ]
        if resolve_split is None:
            _check_splits(splits)
        else:
            splits = [resolve_split(sp) for sp in splits]
        depth = len(splits)

        if task == TaskType.MULTICLASS:
            leaf_vals_flat = ob_tree["leaf_values"]
            for c in range(n_classes):
                # interleaved: leaf_vals_flat[leaf_idx * n_classes + c]
                n_leaves = 1 << depth
                class_leaves = [leaf_vals_flat[li * n_classes + c] for li in range(n_leaves)]
                trees.append(_expand_oblivious_tree(splits, class_leaves, scale, feat_index))
                tree_group.append(c)
        else:
            leaf_vals = ob_tree["leaf_values"]
            trees.append(_expand_oblivious_tree(splits, leaf_vals, scale, feat_index))

    return trees, tree_group, tensor_entries


def _check_splits(splits: list[dict]) -> None:
    for s in splits:
        if s.get("split_type") not in ("FloatFeature", "BinarizedFloatFeature"):
            raise NotImplementedError(
                f"CatBoost split type '{s.get('split_type')}' is not supported. "
                "Only FloatFeature splits are supported here; models trained "
                "with cat_features convert through from_catboost, not as a "
                "pipeline step."
            )


def _expand_oblivious_tree(
    splits: list[dict],
    leaf_values_catboost: list[float],
    scale: float,
    feat_index: dict[int, int],
) -> Tree:
    """Expand one CatBoost oblivious tree into a BFS-ordered OMLE Tree.

    CatBoost's symmetric tree has depth D, with 2^D leaves indexed by:
        leaf_idx = sum(bit_d * 2^d for d in 0..D-1)
    where bit_d = 1 if x[splits[d].feature] > splits[d].border.

    In BFS order the same leaf is reached by path position p where the
    BFS position and CatBoost index are related by bit-reversal of D bits.
    """
    depth = len(splits)
    n_internal = (1 << depth) - 1   # 2^D - 1
    n_nodes = (1 << (depth + 1)) - 1 # 2^{D+1} - 1

    node_kind:       list[TreeNodeKind] = []
    split_feature:   list[int]         = []
    split_threshold: list[float]       = []
    split_op:        list[TreeSplitOp] = []
    children_index:  list[int]         = []
    children_offset: list[int]         = []
    children_count:  list[int]         = []
    default_child:   list[int]         = []
    leaf_value:      list[float]       = []

    child_ptr = 0
    for i in range(n_nodes):
        children_offset.append(child_ptr)

        if i < n_internal:
            # Depth of node i in 0-indexed BFS: floor(log2(i+1))
            d = (i + 1).bit_length() - 1
            sp = splits[d]
            if "_position" in sp:
                flat_idx = sp["_position"]
            else:
                flat_idx = feat_index.get(sp["float_feature_index"], sp["float_feature_index"])

            node_kind.append(TreeNodeKind.BRANCH)
            split_feature.append(flat_idx)
            split_threshold.append(float(sp["border"]))
            split_op.append(TreeSplitOp.LESS_OR_EQUAL)

            left_child  = 2 * i + 1
            right_child = 2 * i + 2
            children_index.extend([left_child, right_child])
            children_count.append(2)
            child_ptr += 2

            # NaN goes right only under AsTrue (nan_mode=Max). AsFalse
            # (nan_mode=Min) and AsIs (no NaN in training) compare NaN > border
            # as false, so it goes left. Derived categorical columns never hold
            # NaN; their splits carry no treatment and default left too.
            nan_treat = sp.get("nan_value_treatment", "AsIs")
            default_child.append(right_child if nan_treat == "AsTrue" else left_child)
            leaf_value.append(0.0)
        else:
            # Leaf node
            bfs_leaf_pos = i - n_internal   # position within leaf level, 0-indexed
            cb_leaf_idx = _bit_reverse(bfs_leaf_pos, depth)
            lv = float(leaf_values_catboost[cb_leaf_idx]) * scale

            node_kind.append(TreeNodeKind.LEAF)
            split_feature.append(0)
            split_threshold.append(0.0)
            split_op.append(TreeSplitOp.SPLIT_OP_UNSPECIFIED)
            children_count.append(0)
            default_child.append(0)
            leaf_value.append(lv)

    return Tree(
        num_nodes=n_nodes,
        node_kind=node_kind,
        split_feature=split_feature,
        split_threshold=TensorValue.of_tensor(Tensor(float32_data=split_threshold)),
        split_op=split_op,
        children_index=children_index,
        children_offset=children_offset,
        children_count=children_count,
        default_child=default_child,
        leaf_value=TensorValue.of_tensor(Tensor(float64_data=leaf_value)),
    )


def _bit_reverse(value: int, n_bits: int) -> int:
    """Reverse the bits of `value` over `n_bits` bits."""
    result = 0
    for _ in range(n_bits):
        result = (result << 1) | (value & 1)
        value >>= 1
    return result


def _make_bias_tree(
    bias_value: float,
    class_idx: int,
    n_output_classes: int,
) -> tuple[Tree, list[omle.TensorEntry]]:
    """Single-leaf bias tree contributing `bias_value` as a constant base score."""
    tree = Tree(
        num_nodes=1,
        node_kind=[TreeNodeKind.LEAF],
        split_feature=[0],
        split_threshold=TensorValue.of_tensor(Tensor(float32_data=[0.0])),
        split_op=[TreeSplitOp.SPLIT_OP_UNSPECIFIED],
        children_index=[],
        children_offset=[0],
        children_count=[0],
        default_child=[0],
        leaf_value=TensorValue.of_tensor(Tensor(float64_data=[bias_value])),
    )
    return tree, []


# ── Prediction helpers ────────────────────────────────────────────────────────

def _get_catboost_outputs(model, X, task: TaskType, n_classes: int) -> dict:
    """Run native CatBoost predictions and return output_name → np.ndarray."""
    import numpy as np

    if _is_multilabel(model):
        proba = np.asarray(model.predict(X, prediction_type="Probability"))
        return {"y_pred": (proba > 0.5).astype(np.float64), "y_prob": proba}

    if task == TaskType.REGRESSION:
        pred = np.asarray(model.predict(X))
        # (n, n_targets) for multi-target regression; flat otherwise.
        return {"y_pred": pred if pred.ndim == 2 and pred.shape[1] > 1 else pred.ravel()}

    # predict(prediction_type="Probability") rather than predict_proba: a model
    # loaded from a file is a bare CatBoost object, which has no predict_proba.
    proba = np.asarray(model.predict(X, prediction_type="Probability"))
    index = ((proba[:, 1] >= 0.5).astype(np.int64) if task == TaskType.BINARY
             else np.argmax(proba, axis=1).astype(np.int64))
    # The class label at that position, as the model's prediction gives it.
    labels = _class_labels(model, n_classes)
    if not labels_are_indices(labels):
        if any(isinstance(c, str) for c in labels):
            return {"y_pred": np.array([str_or_null(labels[i]) for i in index], dtype=object),
                    "y_prob": proba}
        return {"y_pred": np.asarray(labels, dtype=np.float64)[index], "y_prob": proba}
    return {"y_pred": index, "y_prob": proba}


# ── Categorical features: one-hot and single-feature CTR splits ──────────────
#
# CatBoost hashes every categorical value (CityHash64 of its string, low 32
# bits; see _cityhash.py) and evaluates two kinds of split on the hash:
#
#   OneHotFeature  hash == value               (low-cardinality features)
#   OnlineCtr      ctr(hash) > border          (the rest)
#
# where ctr() looks the hash up in a table of per-category training counts
# stored in the model and applies (good + prior) / (total + prior_denom),
# shifted and scaled. The category strings themselves are not in the model, so
# the converter needs them from the caller (X, or ``categories``), hashes them
# itself, and precomputes each derived column as a category → value table:
#
#   one-hot split   → indicator column (1.0 for the matching category, else 0.0)
#                     split at 0.5
#   CTR             → the CTR value per category; unseen categories get the
#                     prior-only value ctr(0, 0), exactly as CatBoost does
#                     split at CatBoost's own border
#
# Each categorical column feeds one OrdinalEncoder node holding one table per
# derived column; the TreeEnsemble reads the float columns followed by those.
#
# CTRs over combinations of features (CatBoost's default once a model has two
# or more categorical features) give each component a digit and look up the
# combined code; see _categorical_graph.

_EMPTY_CTR_SLOT = (1 << 64) - 1   # hash-table filler in ctr_data, not a category
_SUPPORTED_CTR_TYPES = ("Borders", "Buckets", "Counter")


def _has_categorical_features(model_json: dict) -> bool:
    return bool(model_json.get("features_info", {}).get("categorical_features"))


def _ctr_value(ctr: dict, good: float, total: float) -> float:
    """CatBoost's CTR formula, in float32 like its C++ applier."""
    import numpy as np
    f = np.float32
    prior_denom = ctr.get("prior_denomerator", ctr.get("prior_denominator", 1))
    v = (f(good) + f(ctr["prior_numerator"])) / (f(total) + f(prior_denom))
    return float((v + f(ctr.get("shift", 0))) * f(ctr.get("scale", 1)))


def _ctr_counts_to_value(ctr: dict, table: dict, counts: Optional[list]) -> float:
    """Evaluate one CTR for one category's row of counts (None: not in table)."""
    if counts is None:
        return _ctr_value(ctr, 0, 0)
    kind = ctr["ctr_type"]
    if kind == "Counter":
        return _ctr_value(ctr, counts[0], table.get("counter_denominator", 0))
    tbi = int(ctr.get("target_border_idx", 0))
    if kind == "Buckets":
        return _ctr_value(ctr, counts[tbi], sum(counts))
    # Borders: classes above the target border are "good".
    if len(counts) > 2:
        good = sum(counts[tbi + 1:])
        return _ctr_value(ctr, good, sum(counts[:tbi + 1]) + good)
    return _ctr_value(ctr, counts[1], counts[0] + counts[1])


def _ctr_table(model_json: dict, ctr: dict) -> dict[int, list]:
    table = model_json.get("ctr_data", {}).get(ctr["identifier"])
    if table is None:
        raise ValueError(f"CatBoost model has no ctr_data for {ctr['identifier']}")
    stride = int(table["hash_stride"])
    hm = table["hash_map"]
    return {int(hm[i]): list(hm[i + 1:i + stride]) for i in range(0, len(hm), stride)}


def _binary_feature_layout(fi: dict) -> tuple[int, int, list[int]]:
    """Where each kind of binary feature starts in CatBoost's split_index space.

    split_index numbers every binary feature: each float border, then each
    one-hot value, then each CTR border, in features_info order. OnlineCtr
    splits carry nothing else that says which CTR they use.
    """
    n_float = sum(len(ff.get("borders") or []) for ff in fi.get("float_features", []))
    n_onehot = sum(len(cf.get("values") or []) for cf in fi.get("categorical_features", []))
    ctr_start = []
    pos = n_float + n_onehot
    for ctr in fi.get("ctrs", []):
        ctr_start.append(pos)
        pos += len(ctr.get("borders") or [])
    return n_float, n_onehot, ctr_start


def _known_categories(name: str, df, categories) -> list[str]:
    import pandas as pd
    seen: dict[str, None] = {}
    if categories is not None and name in categories:
        for v in categories[name]:
            seen.setdefault(str(v), None)
    if df is not None and name in df.columns:
        col = df[name]
        if isinstance(col.dtype, pd.CategoricalDtype):
            for v in col.cat.categories:
                seen.setdefault(str(v), None)
        for v in col.dropna().unique():
            seen.setdefault(str(v), None)
    return list(seen)


def _f64_attr_with_entry(attr_name: str, base_id: str, values: list[float]):
    from ._common import _inline_threshold
    t = omle.Tensor(
        name=attr_name if len(values) <= _inline_threshold() else base_id,
        type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[len(values)]),
        float64_data=[float(v) for v in values],
    )
    if len(values) <= _inline_threshold():
        return omle.Attribute(name=attr_name, tensor=t), None
    return (omle.Attribute(name=attr_name, tensor_ref=omle.TensorRef(id=base_id)),
            omle.TensorEntry(id=base_id, dense=t))


# Above this many combinations of known values, enumerating a combination CTR's
# keys is refused rather than left to run for minutes.
_MAX_COMBINATIONS = 5_000_000


def _ctr_components(ctr: dict) -> list[dict]:
    """A CTR's elements in CatBoost's hashing order.

    CatBoost folds a projection's key from its category hashes first, then its
    numeric-condition bits, then its one-hot-condition bits, each group in
    model order — which is also the order the JSON export lists them in.
    """
    elems = ctr.get("elements") or []
    order = {"cat_feature_value": 0, "float_feature": 1, "cat_feature_exact_value": 2}
    for e in elems:
        if e.get("combination_element") not in order:
            raise NotImplementedError(
                f"CatBoost CTR element {e.get('combination_element')!r} is not "
                f"supported ({ctr['identifier']}).")
    return sorted(elems, key=lambda e: order[e["combination_element"]])


def _categorical_graph(model_json: dict, feat_names: list[str], df, categories):
    """Build the encoder nodes and the split resolver for a categorical model.

    Returns (nodes, tensor_entries, ensemble_inputs, resolve_split).

    Derived columns, all float64 and one per tensor:

    * per categorical feature, from one OrdinalEncoder over that column (one
      [n, m] output — the runtime's OrdinalEncoder has a single output — split
      into columns with TakeSlots):
        ("onehot", v)  indicator of the category hashing to v
        ("ctr", k)     single-feature CTR k's value per category
        ("index",)     the category's position among the known values (unseen:
                       one past the end) — a digit of a combination's code
    * per numeric condition in a combination: a Binarizer bit, x > border
    * per combination CTR k: a WeightedSum of its digits gives the combination
      a mixed-radix code, and an OrdinalEncoder maps the codes CatBoost stored
      to their CTR values (every other code: the prior-only value).
    """
    from ._cityhash import catboost_cat_hash, catboost_combine_hash
    from ._common import _int_attr_with_entry, _str_attr_with_entry

    fi = model_json["features_info"]
    float_features = fi.get("float_features", [])
    float_by_index = {ff["feature_index"]: ff for ff in float_features}
    cat_features = {cf["feature_index"]: cf for cf in fi["categorical_features"]}
    ctrs = fi.get("ctrs", [])
    _, _, ctr_start = _binary_feature_layout(fi)

    def name_of(flat_index: int) -> str:
        return str(feat_names[flat_index]) if flat_index < len(feat_names) else f"f{flat_index}"

    # ── Which derived columns the splits need ────────────────────────────────
    ctr_at: dict[int, tuple[int, int]] = {}
    for k, ctr in enumerate(ctrs):
        for b in range(len(ctr.get("borders") or [])):
            ctr_at[ctr_start[k] + b] = (k, b)

    per_cat: dict[int, list[tuple]] = {}      # cat index → its encoder's columns
    combos: list[int] = []                     # combination CTRs used by splits
    float_bits: list[tuple[int, float]] = []   # (float feature_index, border)

    def need_cat(cat_index: int, col: tuple) -> None:
        cols = per_cat.setdefault(cat_index, [])
        if col not in cols:
            cols.append(col)

    for tree in model_json.get("oblivious_trees", []):
        for sp in tree.get("splits") or []:   # null for a depth-0 tree
            kind = sp.get("split_type")
            if kind in ("FloatFeature", "BinarizedFloatFeature"):
                continue
            if kind == "OneHotFeature":
                need_cat(int(sp["cat_feature_index"]), ("onehot", int(sp["value"])))
                continue
            if kind != "OnlineCtr":
                raise NotImplementedError(f"CatBoost split type {kind!r} is not supported.")
            if sp["split_index"] not in ctr_at:
                raise ValueError(
                    f"CatBoost OnlineCtr split_index {sp['split_index']} is not a CTR "
                    "border in features_info; unexpected model layout.")
            k, b = ctr_at[sp["split_index"]]
            ctr = ctrs[k]
            if float(ctr["borders"][b]) != float(sp["border"]):
                raise ValueError(
                    f"CatBoost OnlineCtr split_index {sp['split_index']} border "
                    f"{sp['border']} does not match CTR border {ctr['borders'][b]}; "
                    "unexpected model layout.")
            if ctr["ctr_type"] not in _SUPPORTED_CTR_TYPES:
                raise NotImplementedError(
                    f"CatBoost CTR type {ctr['ctr_type']!r} is not supported; "
                    f"supported: {', '.join(_SUPPORTED_CTR_TYPES)}.")
            comps = _ctr_components(ctr)
            if len(comps) == 1 and comps[0]["combination_element"] == "cat_feature_value":
                need_cat(int(comps[0]["cat_feature_index"]), ("ctr", k))
                continue
            if k in combos:
                continue
            combos.append(k)
            for e in comps:
                ce = e["combination_element"]
                if ce == "cat_feature_value":
                    need_cat(int(e["cat_feature_index"]), ("index",))
                elif ce == "cat_feature_exact_value":
                    need_cat(int(e["cat_feature_index"]), ("onehot", int(e["value"])))
                else:
                    fb = (int(e["float_feature_index"]), float(e["border"]))
                    if fb not in float_bits:
                        float_bits.append(fb)

    nodes: list[omle.Node] = []
    entries: list[omle.TensorEntry] = []
    tensor_of: dict[tuple, str] = {}   # (cat index, *col) / ("bit", f, b) / ("combo", k)
    known: dict[int, list[str]] = {}
    hashes: dict[int, list[int]] = {}

    def missing_error(col: str, n_missing: int, n_total: int, what: str) -> ValueError:
        return ValueError(
            f"CatBoost categorical feature '{col}': {n_missing} of the {n_total} "
            f"{what} seen in training are not among the known values, and would get "
            "the unseen-category value instead of their own. Pass X or "
            f"categories={{'{col}': [...]}} with every training category.")

    # ── One encoder per categorical feature ──────────────────────────────────
    for cat_index in sorted(per_cat):
        cf = cat_features[cat_index]
        col = name_of(cf["flat_feature_index"])
        cats = _known_categories(col, df, categories)
        if not cats:
            raise ValueError(
                f"CatBoost categorical feature '{col}' needs its category values to "
                f"convert: pass X containing the column, or categories={{'{col}': [...]}}.")
        hs = [catboost_cat_hash(c) for c in cats]
        known[cat_index], hashes[cat_index] = cats, hs
        all_vals: list[float] = []
        defaults: list[float] = []
        outs: list[str] = []
        for j, dcol in enumerate(per_cat[cat_index]):
            if dcol[0] == "onehot":
                if dcol[1] not in hs:
                    raise ValueError(
                        f"CatBoost categorical feature '{col}': a one-hot condition tests "
                        "a category that is not among the known values. Pass X or "
                        f"categories={{'{col}': [...]}} with every training category.")
                all_vals += [1.0 if h == dcol[1] else 0.0 for h in hs]
                defaults.append(0.0)
            elif dcol[0] == "ctr":
                ctr = ctrs[dcol[1]]
                table = _ctr_table(model_json, ctr)
                keys = [catboost_combine_hash(0, h) for h in hs]
                stored = set(table) - {_EMPTY_CTR_SLOT}
                missing = stored - set(keys)
                if missing:
                    raise missing_error(col, len(missing), len(stored), "categories")
                raw = model_json["ctr_data"][ctr["identifier"]]
                all_vals += [_ctr_counts_to_value(ctr, raw, table.get(kk)) for kk in keys]
                defaults.append(_ctr_counts_to_value(ctr, raw, None))
            else:   # ("index",)
                all_vals += [float(i) for i in range(len(cats))]
                defaults.append(float(len(cats)))
            out = f"{col}_catboost_{j}"
            outs.append(out)
            tensor_of[(cat_index, *dcol)] = out

        m = len(per_cat[cat_index])
        encoded = f"{col}_catboost_encoded"
        base = f"catboost_{col}"
        cats_attr, e1 = _str_attr_with_entry("categories", f"{base}_cats", cats * m)
        offs_attr, e2 = _int_attr_with_entry(
            "category_offsets", f"{base}_offsets", [i * len(cats) for i in range(m + 1)])
        vals_attr, e3 = _f64_attr_with_entry("encoded_values", f"{base}_values", all_vals)
        defs_attr, e4 = _f64_attr_with_entry("default_values", f"{base}_defaults", defaults)
        entries += [e for e in (e1, e2, e3, e4) if e is not None]
        nodes.append(omle.Node(
            name=f"{col}_catboost_encoder",
            domain="omle.feature",
            op="OrdinalEncoder",
            # One input per table: the same column, once for each derived column.
            inputs=[omle.NodeInput(name=col) for _ in range(m)],
            outputs=[omle.NodeOutput(name=encoded, type=omle.TensorType(
                dtype=omle.DataType.FLOAT64, shape=[-1, m]))],
            attributes=[cats_attr, offs_attr, vals_attr, defs_attr],
        ))
        for j, out in enumerate(outs):
            nodes.append(omle.Node(
                name=out, domain="omle.core", op="TakeSlots",
                inputs=[omle.NodeInput(name=encoded)],
                outputs=[omle.NodeOutput(name=out, type=omle.TensorType(
                    dtype=omle.DataType.FLOAT64, shape=[-1, 1]))],
                attributes=[omle.Attribute(name="indices", ints=[j])],
            ))

    # ── Numeric-condition bits ───────────────────────────────────────────────
    # bit = x > border, compared in float32: CatBoost rounds the feature to
    # float32 before binarizing, and a float64 value just above a border can
    # round onto it. NaN compares false (bit 0) except under AsTrue
    # (nan_mode=Max), where CatBoost puts NaN above every border: impute +inf
    # first so the comparison yields 1.
    for f_index, border in float_bits:
        ff = float_by_index[f_index]
        col = name_of(ff["flat_feature_index"])
        source = f"{col}_catboost_f32"
        if not any(nd.name == source for nd in nodes):
            nodes.append(omle.Node(
                name=source, domain="omle.core", op="Cast",
                inputs=[omle.NodeInput(name=col)],
                outputs=[omle.NodeOutput(name=source, type=omle.TensorType(
                    dtype=omle.DataType.FLOAT32, shape=[-1, 1]))],
                attributes=[omle.Attribute(name="output_dtype", s="FLOAT32")],
            ))
        if ff.get("nan_value_treatment") == "AsTrue":
            imputed = f"{col}_catboost_nan_high"
            if not any(nd.name == imputed for nd in nodes):
                nodes.append(omle.Node(
                    name=imputed, domain="omle.feature", op="Imputer",
                    inputs=[omle.NodeInput(name=source)],
                    outputs=[omle.NodeOutput(name=imputed)],
                    attributes=[omle.Attribute(name="fill_value", f64=float("inf"))],
                ))
            source = imputed
        out = f"{col}_catboost_gt_{len(nodes)}"
        nodes.append(omle.Node(
            name=out, domain="omle.feature", op="Binarizer",
            inputs=[omle.NodeInput(name=source)],
            outputs=[omle.NodeOutput(name=out)],
            attributes=[_thresholds(border)],
        ))
        tensor_of[("bit", f_index, border)] = out

    # ── Combination CTRs ─────────────────────────────────────────────────────
    for k in combos:
        ctr = ctrs[k]
        comps = _ctr_components(ctr)
        digits: list[tuple[str, list[int], list]] = []   # (tensor, digit values, hash inputs)
        for e in comps:
            ce = e["combination_element"]
            if ce == "cat_feature_value":
                ci = int(e["cat_feature_index"])
                digits.append((tensor_of[(ci, "index")], list(range(len(known[ci]))),
                               hashes[ci]))
            elif ce == "cat_feature_exact_value":
                ci = int(e["cat_feature_index"])
                digits.append((tensor_of[(ci, "onehot", int(e["value"]))], [0, 1], [0, 1]))
            else:
                fb = (int(e["float_feature_index"]), float(e["border"]))
                digits.append((tensor_of[("bit", *fb)], [0, 1], [0, 1]))
        # Radix per digit: a categorical index also takes the unseen value.
        radix = [len(d[1]) + (1 if c["combination_element"] == "cat_feature_value" else 0)
                 for d, c in zip(digits, comps, strict=True)]
        weights = []
        w = 1
        for r in reversed(radix):
            weights.append(float(w))
            w *= r
        weights.reverse()
        n_combos = 1
        for d in digits:
            n_combos *= len(d[1])
        if n_combos > _MAX_COMBINATIONS:
            raise NotImplementedError(
                f"CatBoost CTR {ctr['identifier']} combines {n_combos:,} combinations of "
                f"known values, over the limit of {_MAX_COMBINATIONS:,}. Retrain with a "
                "lower max_ctr_complexity, or pass fewer categories.")

        table = _ctr_table(model_json, ctr)
        stored = set(table) - {_EMPTY_CTR_SLOT}
        raw = model_json["ctr_data"][ctr["identifier"]]
        codes: list[float] = []
        values: list[float] = []
        found = 0
        import itertools
        for combo in itertools.product(*(range(len(d[1])) for d in digits)):
            key = 0
            for d, pos in zip(digits, combo, strict=True):
                key = catboost_combine_hash(key, d[2][pos])
            if key not in stored:
                continue   # never seen in training: the default value covers it
            found += 1
            codes.append(float(sum(d[1][pos] * wt for d, pos, wt in zip(digits, combo, weights, strict=True))))
            values.append(_ctr_counts_to_value(ctr, raw, table[key]))
        if found != len(stored):
            col_names = ", ".join(
                f"'{name_of(cat_features[int(e['cat_feature_index'])]['flat_feature_index'])}'"
                for e in comps if e["combination_element"] == "cat_feature_value")
            raise ValueError(
                f"CatBoost CTR over {col_names}: {len(stored) - found} of the "
                f"{len(stored)} combinations seen in training contain a category that "
                "is not among the known values, and would get the unseen value instead "
                "of their own. Pass X or categories= with every training category.")

        code = f"catboost_ctr{k}_code"
        nodes.append(omle.Node(
            name=code, domain="omle.core", op="WeightedSum",
            inputs=[omle.NodeInput(name=d[0]) for d in digits],
            outputs=[omle.NodeOutput(name=code, type=omle.TensorType(
                dtype=omle.DataType.FLOAT64, shape=[-1, 1]))],
            attributes=[omle.Attribute(name="weights", float64s=weights)],
        ))
        base = f"catboost_ctr{k}"
        cats_attr, e1 = _f64_attr_with_entry("categories", f"{base}_codes", codes)
        offs_attr, e2 = _int_attr_with_entry("category_offsets", f"{base}_offsets",
                                             [0, len(codes)])
        vals_attr, e3 = _f64_attr_with_entry("encoded_values", f"{base}_values", values)
        defs_attr, e4 = _f64_attr_with_entry("default_values", f"{base}_default",
                                             [_ctr_counts_to_value(ctr, raw, None)])
        entries += [e for e in (e1, e2, e3, e4) if e is not None]
        out = f"catboost_ctr{k}_value"
        nodes.append(omle.Node(
            name=out, domain="omle.feature", op="OrdinalEncoder",
            inputs=[omle.NodeInput(name=code)],
            outputs=[omle.NodeOutput(name=out, type=omle.TensorType(
                dtype=omle.DataType.FLOAT64, shape=[-1, 1]))],
            attributes=[cats_attr, offs_attr, vals_attr, defs_attr],
        ))
        tensor_of[("combo", k)] = out

    # ── Ensemble inputs: float columns, then every column a split reads ──────
    # Filled in as resolve_split meets each split, so the list is complete only
    # after the trees are converted; from_catboost builds the ensemble node then.
    ensemble_inputs = [omle.NodeInput(name=name_of(ff["flat_feature_index"]))
                       for ff in float_features]
    float_pos = {ff["feature_index"]: i for i, ff in enumerate(float_features)}
    position: dict[tuple, int] = {}

    def split_column(key: tuple) -> int:
        if key not in position:
            position[key] = len(ensemble_inputs)
            ensemble_inputs.append(omle.NodeInput(name=tensor_of[key]))
        return position[key]

    def resolve_split(sp: dict) -> dict:
        kind = sp.get("split_type")
        if kind in ("FloatFeature", "BinarizedFloatFeature"):
            return {**sp, "_position": float_pos[sp["float_feature_index"]]}
        if kind == "OneHotFeature":
            pos = split_column((int(sp["cat_feature_index"]), "onehot", int(sp["value"])))
            return {"_position": pos, "border": 0.5}
        k, _ = ctr_at[sp["split_index"]]
        comps = _ctr_components(ctrs[k])
        if len(comps) == 1 and comps[0]["combination_element"] == "cat_feature_value":
            pos = split_column((int(comps[0]["cat_feature_index"]), "ctr", k))
        else:
            pos = split_column(("combo", k))
        return {"_position": pos, "border": sp["border"]}

    return nodes, entries, ensemble_inputs, resolve_split


def _float32_inputs(ensemble_inputs, derived: set, existing: list):
    """Round the raw float inputs to float32 before the ensemble.

    CatBoost converts every float feature to float32 before comparing it with
    its (float32) borders. The runtime compares a float64 input as given, so a
    value just above a border in float64 that rounds onto it in float32 went
    the other way from CatBoost. Derived categorical columns hold exact small
    integers or CTR values computed in float32 already, and are left alone.

    Returns (new cast nodes, rewritten ensemble inputs). A cast the categorical
    graph already made for a column (``<col>_catboost_f32``) is reused.
    """
    have = {nd.name for nd in existing}
    nodes, inputs = [], []
    for inp in ensemble_inputs:
        name = inp.name.value if hasattr(inp.name, "value") else str(inp.name)
        if name in derived:
            inputs.append(inp)
            continue
        cast = f"{name}_catboost_f32"
        if cast not in have:
            nodes.append(omle.Node(
                name=cast, domain="omle.core", op="Cast",
                inputs=[omle.NodeInput(name=name)],
                outputs=[omle.NodeOutput(name=cast)],
                attributes=[omle.Attribute(name="output_dtype", s="FLOAT32")],
            ))
            have.add(cast)
        inputs.append(omle.NodeInput(name=cast))
    return nodes, inputs


def _categorical_schema_df(model_json: dict, feat_names: list[str], df):
    """A frame whose dtypes describe the converted model's inputs.

    With X, X itself: each categorical column keeps its dtype. The encoder
    tables are keyed by a category's string form, as CatBoost's hash is, and
    the runtime matches a numeric input against a numeric-looking category
    string by value, so an integer-coded column stays an integer input.
    Without X, a one-row stub declares categorical columns as strings.
    """
    if df is not None:
        return df
    import pandas as pd
    cat_flat = {cf["flat_feature_index"]
                for cf in model_json["features_info"]["categorical_features"]}
    return pd.DataFrame({
        str(name): pd.Series([""] if i in cat_flat else [0.0],
                             dtype=object if i in cat_flat else "float32")
        for i, name in enumerate(feat_names)})
