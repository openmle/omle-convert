"""sklearn.multiclass → OMLE: OneVsRestClassifier."""
from __future__ import annotations

import omle

from .._common import TaskType
from ._builder import Builder, out_type
from ._ensemble import soft_vote_with_label

_MULTICLASS_CLASSES: frozenset[str] = frozenset({
    "OneVsRestClassifier",
    "OneVsOneClassifier",
})


def _convert_ovr(
    estimator, input_name, task: TaskType, n_classes: int, builder: Builder,
) -> None:
    """Convert OneVsRestClassifier to an OMLE DAG.

    For multiclass: each binary child estimator's positive-class probability
    (column 1 of its (n,2) y_prob) is extracted via ``TakeSlots`` and
    concatenated to form a [batch, n_classes] raw probability tensor, which is
    then normalised and argmax'd by ``SoftVote``.

    For binary OVR (1 estimator): the child's full (n,2) y_prob is passed
    directly to ``SoftVote``, which normalises and argmax's to produce the
    final (n,2) y_prob and y_pred matching sklearn's output.
    """
    from ._estimators import (
        convert_estimator_to_node,  # lazy: avoids circular import
    )

    if not all(hasattr(e, "predict_proba") for e in estimator.estimators_):
        _ovr_decision(estimator, input_name, builder)
        return

    is_binary_ovr = len(estimator.estimators_) == 1
    prob_col_names: list[str] = []
    for k, est in enumerate(estimator.estimators_):
        prefix = f"ovr{k}_"
        child_classes = getattr(est, "classes_", None)
        child_n = len(child_classes) if child_classes is not None else 2
        out = convert_estimator_to_node(
            est, input_name, TaskType.BINARY, child_n, builder, name_prefix=prefix,
        )
        # out[0] = y_pred [batch], out[1] = y_prob [batch, 2]
        if is_binary_ovr:
            # Binary OVR (1 estimator): pass the full (n,2) y_prob directly to
            # SoftVote so it emits a (n,2) normalised output (matches sklearn).
            prob_col_names.append(out[1])
        else:
            # Multiclass OVR: extract positive-class probability (column 1)
            # from each binary estimator to form a (n,1) column per class.
            pos_name = builder.unique_name(f"ovr{k}_prob_pos")
            builder.add_node(omle.Node(
                name=pos_name,
                domain="omle.core",
                op="TakeSlots",
                inputs=[omle.NodeInput(name=out[1])],
                outputs=[omle.NodeOutput(name=pos_name, type=out_type(1))],
                attributes=[omle.Attribute(name="indices", ints=[1])],
            ))
            prob_col_names.append(pos_name)

    # SoftVote row-normalizes the per-class probabilities, and an ArgMax of them
    # gives y_pred. For multiclass OVR, multiple (n,1) column inputs are stacked
    # into (n, n_classes) by the column-stacking mode in op_soft_vote, so no
    # explicit Concat node is needed. normalize_rows=true matches sklearn's L1
    # normalization: Y /= Y.sum(axis=1, keepdims=True). Binary OVR skips this
    # because the single child already emits a fully normalized (n,2) distribution.
    softvote_attrs = ([] if is_binary_ovr else
                      [omle.Attribute(name="normalize_rows", b=True)])
    prob_shape = [-1, 2] if is_binary_ovr else [-1, n_classes]
    soft_vote_with_label(prob_col_names, prob_shape, softvote_attrs, builder,
                         node_name="ovr_vote")


def _ovr_decision(estimator, input_name, builder: Builder) -> None:
    """One-vs-rest over estimators without probabilities (LinearSVC, an SVC
    without Platt parameters), as scikit-learn computes it: no predict_proba;
    decision_function is the estimators' decision values, one column each;
    predict is the one estimator's for two classes, and otherwise the class
    with the largest decision value, a tie going to the smaller class. These
    were averaged as if probabilities, which got most binary labels wrong."""
    from ._estimators import convert_estimator_to_node  # lazy: circular import

    labels, scores = [], []
    for k, est in enumerate(estimator.estimators_):
        out = convert_estimator_to_node(est, input_name, TaskType.BINARY, 2, builder,
                                        name_prefix=f"ovr{k}_")
        if len(out) < 2 or not out[1].endswith("decision_value"):
            raise NotImplementedError(
                f"OneVsRestClassifier over {type(est).__name__}: an estimator without "
                "predict_proba converts only when its decision function does")
        labels.append(out[0])
        scores.append(out[1])

    def node(op, inputs, name, role, dtype, shape):
        builder.add_node(omle.Node(
            name=builder.unique_name(f"ovr_{name}"), domain="omle.core", op=op,
            inputs=[omle.NodeInput(name=n) for n in inputs],
            outputs=[omle.NodeOutput(name=name, role=role,
                                     type=omle.TensorType(dtype=dtype, shape=shape))]))

    if len(scores) == 1:
        node("Identity", scores, "decision_value", omle.OutputRole.SCORE,
             omle.DataType.FLOAT64, [-1])
        node("Identity", labels, "y_pred", omle.OutputRole.PREDICTION,
             omle.DataType.INT64, [-1])
        return
    node("Concat", scores, "decision_value", omle.OutputRole.SCORE,
         omle.DataType.FLOAT64, [-1, len(scores)])
    node("ArgMax", ["decision_value"], "y_pred", omle.OutputRole.PREDICTION,
         omle.DataType.INT64, [-1])


def _convert_multiclass(
    estimator, input_name, task: TaskType, n_classes: int, builder: Builder,
) -> None:
    cls_name = type(estimator).__name__
    if cls_name == "OneVsRestClassifier":
        _convert_ovr(estimator, input_name, task, n_classes, builder)
    else:
        raise NotImplementedError(
            f"{cls_name} is not supported. "
            "Only OneVsRestClassifier is supported from sklearn.multiclass; "
            "OneVsOneClassifier and OutputCodeClassifier require indexed pairwise "
            "voting operations not yet available in the OMLE op set."
        )
