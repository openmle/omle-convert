"""sklearn.ensemble → OMLE: RF/ET, GBM, HistGBM, Voting, Stacking."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

import omle
from omle.ir.enums import PostTransform, TreeAggregation

from .._common import TaskType
from ._builder import Builder, _node_inputs, out_type, sklearn_at_least
from ._trees import (
    make_bias_tree,
    parse_dt_tree,
    parse_dt_tree_multiclass,
    parse_dt_tree_multitarget,
    parse_histgb_nodes,
)

_FOREST_CLASSES: frozenset[str] = frozenset({
    "RandomForestClassifier", "RandomForestRegressor",
    "ExtraTreesClassifier",   "ExtraTreesRegressor",
})
_GB_CLASSES: frozenset[str] = frozenset({
    "GradientBoostingClassifier", "GradientBoostingRegressor",
})
_HISTGB_CLASSES: frozenset[str] = frozenset({
    "HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
})
_VOTING_CLASSES: frozenset[str] = frozenset({
    "VotingClassifier", "VotingRegressor",
})
_STACKING_CLASSES: frozenset[str] = frozenset({
    "StackingClassifier", "StackingRegressor",
})
_BAGGING_CLASSES: frozenset[str] = frozenset({
    "BaggingClassifier", "BaggingRegressor",
})
_ADABOOST_CLASSES: frozenset[str] = frozenset({
    "AdaBoostClassifier",
    "AdaBoostRegressor",
})


def _forest(estimator, task: TaskType, n_classes: int, builder: Builder):
    base_estimators = estimator.estimators_

    if task == TaskType.REGRESSION and int(getattr(estimator, "n_outputs_", 1)) > 1:
        # Each tree's leaves hold every target's value; averaged as vectors.
        trees = [parse_dt_tree_multitarget(e.tree_, builder) for e in base_estimators]
        return trees, [], TreeAggregation.AVERAGE, PostTransform.POST_TRANSFORM_UNSPECIFIED, None

    if task == TaskType.REGRESSION:
        trees = [parse_dt_tree(e.tree_, lambda v: float(v[0]), builder) for e in base_estimators]
        return trees, [], TreeAggregation.AVERAGE, PostTransform.POST_TRANSFORM_UNSPECIFIED, None

    # A classifier: one tree per estimator, each leaf holding the whole class
    # distribution, averaged as vectors -- as scikit-learn averages
    # predict_proba. Multiclass forests used to be written as one copy of
    # every tree per class (SOFT_VOTE over tree_group): the same output, at
    # n_classes times the size and n_classes walks of each tree.
    trees = [parse_dt_tree_multiclass(e.tree_, n_classes if task != TaskType.BINARY else 2, builder)
             for e in base_estimators]
    return trees, [], TreeAggregation.AVERAGE, PostTransform.POST_TRANSFORM_UNSPECIFIED, None


def _gradient_boosting(estimator, task: TaskType, n_classes: int, builder: Builder):
    lr = estimator.learning_rate
    leaf_fn = lambda v: float(v[0]) * lr  # noqa: E731

    if task == TaskType.REGRESSION:
        trees = [parse_dt_tree(e[0].tree_, leaf_fn, builder) for e in estimator.estimators_]
        return trees, [], TreeAggregation.SUM, PostTransform.POST_TRANSFORM_UNSPECIFIED, _gb_base_score_regression(estimator)

    if task == TaskType.BINARY:
        trees = [parse_dt_tree(e[0].tree_, leaf_fn, builder) for e in estimator.estimators_]
        return trees, [], TreeAggregation.SUM, PostTransform.SIGMOID_BINARY, _gb_base_score_binary(estimator)

    trees, tree_group = [], []
    base_scores = _gb_base_scores_multiclass(estimator, n_classes)
    for k, bs in enumerate(base_scores):
        trees.append(make_bias_tree(bs, builder))
        tree_group.append(k)
    for iter_ests in estimator.estimators_:
        for k, est in enumerate(iter_ests):
            trees.append(parse_dt_tree(est.tree_, leaf_fn, builder))
            tree_group.append(k)
    return trees, tree_group, TreeAggregation.SUM, PostTransform.SOFTMAX, None


def gb_needs_init_graph(estimator) -> bool:
    """True when gradient boosting's starting score is not a constant the
    TreeEnsemble can take as its base score: an init estimator other than
    scikit-learn's own DummyRegressor / DummyClassifier(strategy='prior'),
    or the exponential loss, whose link is half the log-odds."""
    if getattr(estimator, "loss", None) == "exponential":
        return True
    init_ = getattr(estimator, "init_", None)
    if init_ is None or isinstance(init_, str):           # 'zero'
        return False
    name = type(init_).__name__
    return not (name == "DummyRegressor" or
                (name == "DummyClassifier" and init_.strategy == "prior"))


def _tree_sum(builder: Builder, base: str, input_name, trees, base_score=None) -> str:
    """The trees' summed leaf values (plus base_score), [N]: a regression
    TreeEnsemble, an intermediate."""
    from omle.ir.bodies import TreeEnsemble
    from omle.ir.tensor import Tensor
    from omle.ir.types import TensorValue
    out = builder.unique_name(base)
    builder.add_node(omle.Node(
        name=out, domain="omle.ml", op="TreeEnsemble", inputs=_node_inputs(input_name),
        outputs=[omle.NodeOutput(name=out, role=omle.OutputRole.INTERMEDIATE,
                                 type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]))],
        tree_ensemble=TreeEnsemble(
            task_type=TaskType.REGRESSION, trees=trees, aggregation=TreeAggregation.SUM,
            post_transform=PostTransform.POST_TRANSFORM_UNSPECIFIED,
            base_scores=(TensorValue.of_tensor(Tensor(float64_data=[base_score]))
                         if base_score is not None else None))))
    return out


def boosting_raw_scores(estimator, input_name, n_classes: int, builder: Builder,
                        prefix: str) -> list:
    """A gradient-boosting classifier's (or regressor's) raw scores, as its
    decision_function: one [N] tensor, or one per class for several classes."""
    name = type(estimator).__name__
    task = (TaskType.REGRESSION if "Regressor" in name else
            TaskType.BINARY if n_classes == 2 else TaskType.MULTICLASS)
    n_scores = n_classes if task == TaskType.MULTICLASS else 1
    if name in _GB_CLASSES and gb_needs_init_graph(estimator):
        return _gb_init_raw_scores(estimator, input_name, task, n_classes, builder, prefix)
    params = (_gradient_boosting if name in _GB_CLASSES else _hist_gradient_boosting)(
        estimator, task, n_classes, builder)
    trees, group, _, _, base_score = params
    if n_scores == 1:
        return [_tree_sum(builder, f"{prefix}raw", input_name, trees, base_score)]
    return [_tree_sum(builder, f"{prefix}raw{k}", input_name,
                      [t for t, g in zip(trees, group, strict=True) if g == k])
            for k in range(n_scores)]


def _gb_init_proba_eps() -> float:
    """What _init_raw_predictions clips the init probabilities to: float32's
    eps before scikit-learn 1.8, float64's from 1.8."""
    dtype = np.float64 if sklearn_at_least(1, 8) else np.float32
    return float(np.finfo(dtype).eps)


def _gb_init_raw_scores(estimator, input_name, task: TaskType, n_classes: int,
                        builder: Builder, prefix: str) -> list:
    """raw = link(init_.predict_proba) (classifiers; init_.predict for
    regressors) + learning_rate * the trees' sum, as scikit-learn's
    _init_raw_predictions and _raw_predict. The exponential loss's link is
    half the log-odds."""
    from ._more import _columns, _core, _derive, _fn, _num, _ref
    lr = estimator.learning_rate
    leaf_fn = lambda v: float(v[0]) * lr  # noqa: E731
    n_scores = n_classes if task == TaskType.MULTICLASS else 1
    sums = [_tree_sum(builder, f"{prefix}trees{k}", input_name,
                      [parse_dt_tree(stage[k].tree_, leaf_fn, builder)
                       for stage in estimator.estimators_])
            for k in range(n_scores)]
    init_ = estimator.init_
    if isinstance(init_, str):                             # 'zero'
        return sums
    init_x = input_name
    if isinstance(input_name, str):
        # scikit-learn validates X as float32 before init_ predicts on it.
        n_feat = int(estimator.n_features_in_)
        x32 = _core(builder, "Cast", f"{prefix}init_x32", [input_name],
                    [omle.Attribute(name="output_dtype", s="FLOAT32")],
                    dtype=omle.DataType.FLOAT32, shape=(-1, n_feat))
        init_x = _core(builder, "Cast", f"{prefix}init_x", [x32],
                       [omle.Attribute(name="output_dtype", s="FLOAT64")], shape=(-1, n_feat))
    if task == TaskType.REGRESSION:
        starts = [_convert_child_to_dag(init_, init_x, TaskType.REGRESSION, 1, builder,
                                        f"{prefix}init_")[0]]
    else:
        eps = _gb_init_proba_eps()
        outs = _convert_child_to_dag(init_, init_x, TaskType.BINARY if n_classes == 2 else
                                     TaskType.MULTICLASS, n_classes, builder, f"{prefix}init_")
        cols = _columns(builder, outs[1], n_classes, f"{prefix}init_p")
        if n_scores == 1:
            cols = cols[1:]
        starts = []
        for k, col in enumerate(cols):
            p = _fn("clip", _ref(col), _num(eps), _num(1 - eps))
            link = _fn("log", p) if n_scores > 1 else \
                _fn("log", _fn("div", p, _fn("sub", _num(1), p)))
            if estimator.loss == "exponential":
                link = _fn("mul", _num(0.5), link)
            starts.append(_derive(builder, f"{prefix}start{k}", link, [col]))
        if n_scores > 1:
            # The multinomial link is centred: log p - mean(log p).
            mean = _derive(builder, f"{prefix}start_mean", _fn("div", _fn("sum", *[
                _ref(st) for st in starts]), _num(n_scores)), starts)
            starts = [_derive(builder, f"{prefix}start_c{k}", _fn("sub", _ref(st), _ref(mean)),
                              [st, mean]) for k, st in enumerate(starts)]
    return [_derive(builder, f"{prefix}raw{k}", _fn("add", _ref(st), _ref(s)), [st, s])
            for k, (st, s) in enumerate(zip(starts, sums, strict=True))]


def gradient_boosting_with_init(estimator, input_name, task: TaskType, n_classes: int,
                                builder: Builder) -> None:
    """The raw scores (_gb_init_raw_scores), then the loss's inverse link:
    the sigmoid (of twice the score for the exponential loss) or softmax."""
    from ._more import _class_outputs, _core, _derive, _fn, _num, _ref
    raws = _gb_init_raw_scores(estimator, input_name, task, n_classes, builder, "gb_")
    if task == TaskType.REGRESSION:
        _core(builder, "Identity", "y_pred", raws, name="y_pred",
              role=omle.OutputRole.PREDICTION)
        return
    if len(raws) == 1:
        scale = 2.0 if estimator.loss == "exponential" else 1.0
        p1 = _derive(builder, "gb_p1", _fn("div", _num(1), _fn("add", _num(1), _fn(
            "exp", _fn("mul", _num(-scale), _ref(raws[0]))))), [raws[0]])
        p0 = _derive(builder, "gb_p0", _fn("sub", _num(1), _ref(p1)), [p1])
        _class_outputs(builder, [p0, p1])
        return
    top = _core(builder, "Max", "gb_raw_max", raws)
    exps = [_derive(builder, f"gb_exp{k}", _fn("exp", _fn("sub", _ref(r), _ref(top))), [r, top])
            for k, r in enumerate(raws)]
    total = _core(builder, "Sum", "gb_exp_sum", exps)
    _class_outputs(builder, [_derive(builder, f"gb_p{k}", _fn("div", _ref(e), _ref(total)),
                                     [e, total]) for k, e in enumerate(exps)])


def _gb_base_scores_multiclass(estimator, n_classes: int) -> list[float]:
    init_ = getattr(estimator, "init_", None)
    if init_ is None:
        return [0.0] * n_classes
    try:
        priors = np.asarray(init_.class_prior_).ravel()
        priors = np.clip(priors, 1e-9, 1 - 1e-9)
        # scikit-learn's multinomial link is centred, log p - mean(log p): the
        # softmax does not see the shift, decision_function does.
        logs = [math.log(p) for p in priors]
        return [v - sum(logs) / len(logs) for v in logs]
    except Exception:
        return [0.0] * n_classes


def _gb_base_score_regression(estimator) -> Optional[float]:
    init_ = getattr(estimator, "init_", None)
    if init_ is None:
        return None
    for attr in ("constant_", "quantiles_"):
        arr = getattr(init_, attr, None)
        if arr is not None:
            try:
                return float(np.asarray(arr).ravel()[0])
            except Exception:
                pass
    return None


def _gb_base_score_binary(estimator) -> Optional[float]:
    init_ = getattr(estimator, "init_", None)
    if init_ is None:
        return None
    try:
        p = float(np.asarray(init_.class_prior_).ravel()[1])
        p = max(min(p, 1 - 1e-9), 1e-9)
        return math.log(p / (1 - p))
    except Exception:
        return None


def _hist_gradient_boosting(estimator, task: TaskType, n_classes: int, builder: Builder):
    baseline = np.asarray(estimator._baseline_prediction).ravel()

    if task == TaskType.REGRESSION:
        trees = [parse_histgb_nodes(ip[0].nodes, builder) for ip in estimator._predictors]
        return trees, [], TreeAggregation.SUM, PostTransform.POST_TRANSFORM_UNSPECIFIED, float(baseline[0]) if len(baseline) == 1 else None

    if task == TaskType.BINARY:
        trees = [parse_histgb_nodes(ip[0].nodes, builder) for ip in estimator._predictors]
        return trees, [], TreeAggregation.SUM, PostTransform.SIGMOID_BINARY, float(baseline[0]) if len(baseline) == 1 else None

    trees, tree_group = [], []
    for k, bs in enumerate(baseline):
        trees.append(make_bias_tree(float(bs), builder))
        tree_group.append(k)
    for iter_preds in estimator._predictors:
        for k, pred in enumerate(iter_preds):
            trees.append(parse_histgb_nodes(pred.nodes, builder))
            tree_group.append(k)
    return trees, tree_group, TreeAggregation.SUM, PostTransform.SOFTMAX, None


# ── DAG helpers for Voting/Stacking ──────────────────────────────────────────

def soft_vote_with_label(input_names: list[str], prob_shape: list[int],
                         attributes: list[omle.Attribute], builder: Builder,
                         node_name: str = "y_prob") -> None:
    """SoftVote's averaged probabilities as y_prob, and ArgMax of them as y_pred.

    SoftVote is defined with one output, the probabilities. The label used to
    be a second SoftVote output, which the runtimes computed but the operator
    registry does not define, so the model failed validation. ArgMax gives the
    same label: the first maximum, as np.argmax picks it.
    """
    builder.add_node(omle.Node(
        name=node_name, domain="omle.core", op="SoftVote",
        inputs=[omle.NodeInput(name=n) for n in input_names],
        outputs=[omle.NodeOutput(name="y_prob", role=omle.OutputRole.PROBABILITY,
                                 type=omle.TensorType(dtype=omle.DataType.FLOAT64,
                                                      shape=prob_shape))],
        attributes=attributes,
    ))
    builder.add_node(omle.Node(
        name=builder.unique_name("y_pred_argmax"), domain="omle.core", op="ArgMax",
        inputs=[omle.NodeInput(name="y_prob")],
        outputs=[omle.NodeOutput(name="y_pred", role=omle.OutputRole.PREDICTION,
                                 type=omle.TensorType(dtype=omle.DataType.INT64, shape=[-1]))],
    ))


def _agg_node(op: str, input_names: list[str], outputs: list[omle.NodeOutput],
              attributes: list[omle.Attribute], builder: Builder) -> None:
    builder.add_node(omle.Node(
        name=outputs[0].name,
        domain="omle.core",
        op=op,
        inputs=[omle.NodeInput(name=n) for n in input_names],
        outputs=outputs,
        attributes=attributes,
    ))


def _convert_child_to_dag(
    estimator, input_name, task: TaskType, n_classes: int,
    builder: Builder, name_prefix: str,
) -> list[str]:
    # Lazy imports to avoid circular dependency
    from ._estimators import convert_estimator_to_node
    from ._transformers import convert_transformer

    current = input_name
    final_est = estimator
    try:
        from sklearn.pipeline import Pipeline as _Pipeline
        _is_pipeline = isinstance(estimator, _Pipeline)
    except ImportError:
        _is_pipeline = False
    if _is_pipeline:
        for idx, (step_name, transformer) in enumerate(estimator.steps[:-1]):
            current = convert_transformer(
                transformer, current,
                f"{name_prefix}pre{idx}_{step_name}", builder,
            )
        final_est = estimator.steps[-1][1]

    child_classes: Optional[list] = getattr(final_est, "classes_", None)
    child_n_classes = len(child_classes) if child_classes is not None else n_classes
    return convert_estimator_to_node(
        final_est, current, task, child_n_classes, builder, name_prefix=name_prefix,
    )


def _decision_columns(est, input_name, builder: Builder, prefix: str) -> list:
    """A stacking member's decision_function, one [N] column per value
    (one for a binary member), its Pipeline steps applied first."""
    from sklearn.pipeline import Pipeline

    from ._more import _binary_scores
    from ._transformers import convert_transformer
    current = input_name
    if isinstance(est, Pipeline):
        for idx, (step_name, transformer) in enumerate(est.steps[:-1]):
            current = convert_transformer(transformer, current,
                                          f"{prefix}pre{idx}_{step_name}", builder)
        est = est.steps[-1][1]
    return _binary_scores(est, current, builder, prefix)


def _convert_voting(
    estimator, input_name, task: TaskType, n_classes: int, builder: Builder,
) -> None:
    voting  = getattr(estimator, "voting", "hard")
    raw_w   = getattr(estimator, "weights", None)
    child_pred_names: list[str] = []
    child_prob_names: list[str] = []
    active_weights:   list[float] = []
    # estimators_ holds the fitted estimators of the entries not dropped, in
    # order; the names and weights are those of the entries in estimators.
    fitted = iter(estimator.estimators_)
    named_pairs = [(n, "drop" if e == "drop" or e is None else next(fitted))
                   for n, e in estimator.estimators]
    for i, (est_name, est) in enumerate(named_pairs):
        if isinstance(est, str) and est == "drop":
            continue
        prefix = f"vote{i}_{est_name}_"
        out = _convert_child_to_dag(est, input_name, task, n_classes, builder, prefix)
        child_pred_names.append(out[0])
        if len(out) > 1:
            child_prob_names.append(out[1])
        if raw_w is not None and raw_w[i] is not None:
            active_weights.append(float(raw_w[i]))
    weights_attr = ([omle.Attribute(name="weights", float64s=active_weights)] if active_weights else [])
    if task == TaskType.REGRESSION:
        op = "WeightedAverage" if active_weights else "Average"
        _agg_node(op, child_pred_names,
                  [omle.NodeOutput(name="y_pred", role=omle.OutputRole.PREDICTION,
                                      type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]))],
                  weights_attr, builder)
    elif voting == "soft":
        prob_shape = [-1, 2] if task == TaskType.BINARY else [-1, n_classes]
        soft_vote_with_label(child_prob_names, prob_shape, weights_attr, builder)
    else:
        op = "WeightedMajorityVote" if active_weights else "MajorityVote"
        _agg_node(op, child_pred_names,
                  [omle.NodeOutput(name="y_pred", role=omle.OutputRole.PREDICTION,
                                      type=omle.TensorType(dtype=omle.DataType.INT64, shape=[-1]))],
                  weights_attr, builder)


def _convert_bagging(
    estimator, input_name, task: TaskType, n_classes: int, builder: Builder,
) -> None:
    n_features = estimator.n_features_in_
    all_indices = list(range(n_features))
    child_pred_names: list[str] = []
    child_prob_names: list[str] = []

    for i, (est, feat_indices) in enumerate(
        zip(estimator.estimators_, estimator.estimators_features_, strict=True)
    ):
        prefix = f"bag{i}_"
        feat_list = feat_indices.tolist()
        if feat_list != all_indices:
            slot_name = builder.unique_name(f"{prefix}slots")
            builder.add_node(omle.Node(
                name=slot_name,
                domain="omle.core",
                op="TakeSlots",
                inputs=_node_inputs(input_name),
                outputs=[omle.NodeOutput(name=slot_name,
                                            type=out_type(len(feat_list), omle.DataType.FLOAT32))],
                attributes=[omle.Attribute(name="indices", ints=feat_list)],
            ))
            child_input = slot_name
        else:
            child_input = input_name
        child_classes = getattr(est, "classes_", None)
        child_n = len(child_classes) if child_classes is not None else n_classes
        out = _convert_child_to_dag(est, child_input, task, child_n, builder, prefix)
        child_pred_names.append(out[0])
        if len(out) > 1:
            child_prob_names.append(out[1])

    if task == TaskType.REGRESSION:
        _agg_node("Average", child_pred_names,
                  [omle.NodeOutput(name="y_pred", role=omle.OutputRole.PREDICTION,
                                      type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]))],
                  [], builder)
    else:
        prob_shape = [-1, 2] if task == TaskType.BINARY else [-1, n_classes]
        soft_vote_with_label(child_prob_names, prob_shape, [], builder)


def _convert_stacking(
    estimator, input_name, task: TaskType, n_classes: int, builder: Builder,
) -> None:
    from ._estimators import convert_estimator_to_node
    passthrough = getattr(estimator, "passthrough", False)
    raw_stack_methods = getattr(estimator, "stack_method_", None)
    base_outputs: list[str] = []
    # estimators_ is a flat list of fitted estimators; names come from estimators parameter
    # estimators_ and stack_method_ leave out the members set to 'drop'.
    est_names = [n for n, e in estimator.estimators if not (e == "drop" or e is None)]
    named_pairs = list(zip(est_names, estimator.estimators_, strict=True))
    for i, (est_name, est) in enumerate(named_pairs):
        prefix = f"base{i}_{est_name}_"
        # stack_method_ may be a list (new sklearn) or dict keyed by name (old sklearn)
        if isinstance(raw_stack_methods, dict):
            method = raw_stack_methods.get(est_name, "predict_proba")
        elif isinstance(raw_stack_methods, list) and i < len(raw_stack_methods):
            method = raw_stack_methods[i]
        else:
            method = "predict_proba"
        if method == "decision_function":
            # The decision values, after the member's own preprocessing.
            base_outputs += _decision_columns(est, input_name, builder, prefix)
            continue
        out = _convert_child_to_dag(est, input_name, task, n_classes, builder, prefix)
        if method == "predict_proba" and len(out) > 1:
            y_prob = out[1]
            child_classes = getattr(est, "classes_", None)
            try:
                from sklearn.pipeline import Pipeline as _Pipeline
                if isinstance(est, _Pipeline):
                    child_classes = getattr(est.steps[-1][1], "classes_", child_classes)
            except ImportError:
                pass
            if child_classes is not None and len(child_classes) == 2:
                # sklearn takes only column 1 (positive class) for binary base estimators
                col1_name = builder.unique_name(f"{prefix}prob_col1")
                builder.add_node(omle.Node(
                    name=col1_name,
                    domain="omle.core",
                    op="TakeSlots",
                    inputs=[omle.NodeInput(name=y_prob)],
                    outputs=[omle.NodeOutput(name=col1_name, type=out_type(1))],
                    attributes=[omle.Attribute(name="indices", ints=[1])],
                ))
                base_outputs.append(col1_name)
            else:
                base_outputs.append(y_prob)
        else:
            # predict: scikit-learn fits the members on encoded labels, so a
            # classifier's prediction is the class index y_pred holds.
            base_outputs.append(out[0])
    if passthrough:
        # scikit-learn appends X after the members' columns.
        base_outputs += input_name if isinstance(input_name, list) else [input_name]
    meta_input = base_outputs[0] if len(base_outputs) == 1 else base_outputs
    convert_estimator_to_node(estimator.final_estimator_, meta_input, task, n_classes, builder)


def _convert_adaboost(
    estimator, input_name, task: TaskType, n_classes: int, builder: Builder,
) -> None:
    weights = estimator.estimator_weights_.tolist()
    weights_attr = [omle.Attribute(name="weights", float64s=weights)]

    child_pred_names: list[str] = []
    child_prob_names: list[str] = []

    for i, est in enumerate(estimator.estimators_):
        prefix = f"ada{i}_"
        out = _convert_child_to_dag(est, input_name, task, n_classes, builder, prefix)
        child_pred_names.append(out[0])
        if len(out) > 1:
            child_prob_names.append(out[1])

    if task == TaskType.REGRESSION:
        # Weighted median over child predictions
        _agg_node(
            "WeightedMedian",
            child_pred_names,
            [omle.NodeOutput(name="y_pred", role=omle.OutputRole.PREDICTION,
                                type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]))],
            weights_attr,
            builder,
        )
    elif child_pred_names:
        # sklearn 1.6+ always uses SAMME: weighted hard votes + softmax(decision/(K-1)).
        # SAMMEVote takes y_pred from each estimator and applies the SAMME formula.
        # classes, as the registry defines SAMMEVote: the class positions the
        # child estimators predict (the final label mapping turns them into
        # labels). Its length is the class count. The converter used to write
        # its own n_classes instead, which the registry does not define;
        # runtimes still read it in models that lack classes.
        samme_attrs = weights_attr + [
            omle.Attribute(name="classes", tensor=omle.Tensor(
                type=omle.TensorType(dtype=omle.DataType.INT64, shape=[n_classes]),
                int64_data=list(range(n_classes)))),
        ]
        prob_shape = [-1, 2] if task == TaskType.BINARY else [-1, n_classes]
        _agg_node(
            "SAMMEVote",
            child_pred_names,
            # The registry's order: prediction, then probability. The
            # probability came first until 0.6.1; runtimes place them by role.
            [
                omle.NodeOutput(name="y_pred", role=omle.OutputRole.PREDICTION,
                                   type=omle.TensorType(dtype=omle.DataType.INT64, shape=[-1])),
                omle.NodeOutput(name="y_prob", role=omle.OutputRole.PROBABILITY,
                                   type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=prob_shape)),
            ],
            samme_attrs,
            builder,
        )
