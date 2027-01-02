"""Adapters that let XGBoost/LightGBM/CatBoost sklearn-compatible estimators
run through the sklearn dispatcher (``convert_estimator_to_node``).

XGBClassifier, XGBRegressor, LGBMClassifier, LGBMRegressor, CatBoostClassifier
and CatBoostRegressor follow the sklearn estimator API and can appear anywhere
a sklearn estimator can: as the final step of a Pipeline, inside
StackingClassifier, etc. These adapters extract the underlying model and
delegate to the same tree conversion logic used by the standalone
xgboost/lightgbm/catboost converters.

For CatBoost this is also the supported route for categorical data: encode the
categories with an sklearn or category_encoders stage earlier in the pipeline,
so CatBoost sees only numeric columns. Models trained with ``cat_features``
still raise NotImplementedError, from the tree conversion.
"""
from __future__ import annotations

import omle

from .._common import TaskType, make_feature_index, make_node_outputs
from ._builder import Builder, _node_inputs

_XGB_CLASSES: frozenset[str] = frozenset({
    "XGBClassifier", "XGBRegressor",
    "XGBRFClassifier", "XGBRFRegressor",
    "XGBRanker",
})
_LGB_CLASSES: frozenset[str] = frozenset({"LGBMClassifier", "LGBMRegressor", "LGBMRanker"})
# The bare ``CatBoost`` class is not here: it is not an sklearn estimator (no
# classes_ or estimator type), so a Pipeline cannot tell its task. Use
# from_catboost for it.
_CB_CLASSES: frozenset[str] = frozenset({"CatBoostClassifier", "CatBoostRegressor"})


def _convert_xgb(
    estimator,
    input_name,
    task: TaskType,
    n_classes: int,
    builder: Builder,
) -> None:
    """Convert an XGBClassifier or XGBRegressor node into the builder."""
    from omle_convert.xgboost import (
        _base_scores,
        _convert_trees,
        _get_booster,
        _make_ensemble,
    )
    booster = _get_booster(estimator)
    fn = booster.feature_names or [f"f{i}" for i in range(booster.num_features())]
    feat_index = make_feature_index(fn)
    trees, tree_group = _convert_trees(booster, feat_index, n_classes, task,
                                       builder.tensor_entries)
    ensemble = _make_ensemble(trees, tree_group, task,
                              _base_scores(estimator, booster))
    builder.add_node(omle.Node(
        name="tree_ensemble",
        domain="omle.ml",
        op="TreeEnsemble",
        inputs=_node_inputs(input_name),
        outputs=make_node_outputs(task),
        tree_ensemble=ensemble,
    ))


def _convert_lgb(
    estimator,
    input_name,
    task: TaskType,
    n_classes: int,
    builder: Builder,
) -> None:
    """Convert an LGBMClassifier or LGBMRegressor node into the builder."""
    from omle_convert.lightgbm import (
        _convert_trees,
        _get_booster,
        _make_ensemble,
    )
    booster = _get_booster(estimator)
    model_dump = booster.dump_model()
    fn = (model_dump.get("feature_names")
          or [f"f{i}" for i in range(model_dump.get("max_feature_idx", -1) + 1)]
          or ["f0"])
    feat_index = make_feature_index(fn)
    trees, tree_group = _convert_trees(model_dump, feat_index, n_classes, task,
                                       builder.tensor_entries)
    ensemble = _make_ensemble(trees, tree_group, task)
    builder.add_node(omle.Node(
        name="tree_ensemble",
        domain="omle.ml",
        op="TreeEnsemble",
        inputs=_node_inputs(input_name),
        outputs=make_node_outputs(task),
        tree_ensemble=ensemble,
    ))


def _convert_cb(
    estimator,
    input_name,
    task: TaskType,
    n_classes: int,
    builder: Builder,
) -> None:
    """Convert a CatBoostClassifier or CatBoostRegressor node into the builder."""
    from omle.ir.bodies import TreeEnsemble
    from omle.ir.enums import TreeAggregation
    from omle_convert.catboost import (
        _categorical_graph,
        _convert_all_trees,
        _float_feature_index_map,
        _has_categorical_features,
        _load_model_json,
        _post_transform,
        _scale_and_bias,
    )
    model_json = _load_model_json(estimator)
    scale, bias = _scale_and_bias(model_json)
    # Positions in the input tensor, which is whatever the preceding pipeline
    # stages produced, in order — the same positional contract CatBoost itself
    # saw at fit time.
    feat_index = _float_feature_index_map(model_json)
    resolve_split, ensemble_inputs, encoders = None, _node_inputs(input_name), []
    cat_entries: list = []
    if _has_categorical_features(model_json):
        # Native cat_features: from_catboost's encoder graph, over the
        # DataFrame's own columns, which the step must read as they are (an
        # encoder before it would have turned the categories into numbers).
        feat_names = [str(f) for f in estimator.feature_names_]
        names = _input_list(input_name)
        if sorted(map(str, names)) != sorted(feat_names):
            raise NotImplementedError(
                f"{type(estimator).__name__} with cat_features reads the DataFrame's columns "
                f"{feat_names} as they are; here it reads {names}. Put it first in the "
                "pipeline, or pass its columns through unchanged.")
        import pandas as pd
        frame = getattr(builder, "sample_frame", None)
        frame = frame if isinstance(frame, pd.DataFrame) else None
        encoders, cat_entries, ensemble_inputs, resolve_split = _categorical_graph(
            model_json, feat_names, frame, None)
    trees, tree_group, tensor_entries = _convert_all_trees(
        model_json, feat_index, scale, bias, task, n_classes, resolve_split)
    # Names of its own: a meta-estimator can hold several CatBoost models.
    ids = _adopt(builder, encoders, cat_entries + tensor_entries, ensemble_inputs,
                 keep=set(map(str, _input_list(input_name))))
    ensemble = TreeEnsemble(
        task_type=task,
        trees=trees,
        aggregation=TreeAggregation.SUM,
        post_transform=_post_transform(task),
        tree_group=tree_group,
    )
    _rename_tensor_refs(ensemble, ids)
    builder.add_node(omle.Node(
        name="tree_ensemble",
        domain="omle.ml",
        op="TreeEnsemble",
        inputs=ensemble_inputs,
        outputs=make_node_outputs(task),
        tree_ensemble=ensemble,
    ))


def _input_list(input_name) -> list:
    return [input_name] if isinstance(input_name, str) else list(input_name)


def _rename_tensor_refs(obj, ids: dict) -> None:
    """Rename every TensorRef in *obj*, at any depth, by *ids*."""
    import dataclasses
    if isinstance(obj, list):
        for x in obj:
            _rename_tensor_refs(x, ids)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        if isinstance(obj, omle.TensorRef) and obj.id in ids:
            obj.id = ids[obj.id]
        for f in dataclasses.fields(obj):
            _rename_tensor_refs(getattr(obj, f.name), ids)


def _adopt(builder: Builder, nodes, entries, ensemble_inputs, keep) -> dict:
    """Add a converted graph's nodes and tensor entries to the builder under
    names no other has: node names, outputs and tensor entry ids made unique,
    and every reference to them (node inputs, the ensemble's inputs,
    expression refs, tensor refs at any depth) renamed with them. *keep*: the
    model inputs it reads, which keep their names."""
    from ._estimators import _rename_refs
    renamed = {}
    for node in nodes:
        for o in node.outputs:
            if o.name not in keep:
                renamed[o.name] = builder.unique_name(o.name)
    ids = {e.id: builder.unique_name(e.id) for e in entries}

    for e in entries:
        e.id = ids[e.id]
        if e.dense is not None:
            e.dense.name = e.id
    builder.tensor_entries.extend(entries)
    for node in nodes:
        node.name = builder.unique_node_name(node.name)
        for o in node.outputs:
            o.name = renamed.get(o.name, o.name)
        for i in node.inputs:
            if i.name is not None and i.name.value in renamed:
                i.name.value = renamed[i.name.value]
        for attr in node.attributes:
            if attr.expr is not None:
                _rename_refs(attr.expr, renamed)
        _rename_tensor_refs(node, ids)
        builder.add_node(node)
    for i in ensemble_inputs:
        if i.name is not None and i.name.value in renamed:
            i.name.value = renamed[i.name.value]
    return ids
