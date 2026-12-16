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
        _convert_all_trees,
        _float_feature_index_map,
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
    trees, tree_group, tensor_entries = _convert_all_trees(
        model_json, feat_index, scale, bias, task, n_classes)
    builder.tensor_entries.extend(tensor_entries)
    ensemble = TreeEnsemble(
        task_type=task,
        trees=trees,
        aggregation=TreeAggregation.SUM,
        post_transform=_post_transform(task),
        tree_group=tree_group,
    )
    builder.add_node(omle.Node(
        name="tree_ensemble",
        domain="omle.ml",
        op="TreeEnsemble",
        inputs=_node_inputs(input_name),
        outputs=make_node_outputs(task),
        tree_ensemble=ensemble,
    ))
