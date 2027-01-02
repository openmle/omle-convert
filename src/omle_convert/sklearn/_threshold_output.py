"""Export a probability cutoff as an extra flag alongside the base classifier outputs."""
import numpy as np

import omle

from .._common import _namespace_version


def split_threshold_pipeline(model):
    from sklearn.model_selection import FixedThresholdClassifier
    from sklearn.pipeline import Pipeline

    policy = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if not isinstance(policy, FixedThresholdClassifier):
        raise ValueError("threshold_output requires a fitted FixedThresholdClassifier as the final step")
    if policy.response_method not in ("auto", "predict_proba") or not hasattr(policy.estimator_, "predict_proba"):
        raise ValueError("threshold_output requires a cutoff on predict_proba")
    if isinstance(model, Pipeline):
        step_name = model.steps[-1][0]
        base = Pipeline([*model.steps[:-1], (step_name, policy.estimator_)])
    else:
        step_name = "threshold_decision"
        base = policy.estimator_
    return base, policy, step_name


def add_threshold_output(graph, policy, step_name, name, class_labels):
    """Bucketize the positive probability: the upper bucket includes equality."""
    taken = {i.name for i in graph.inputs} | {o.name for n in graph.nodes for o in n.outputs}
    if not isinstance(name, str) or not name.strip() or name in taken:
        raise ValueError(f"threshold_output must be a new, nonempty output name, got {name!r}")
    prob = next(o for o in graph.outputs if o.role == omle.OutputRole.PROBABILITY)
    producer = next(o for n in graph.nodes for o in n.outputs if o.name == prob.name)
    labels = [str(c) for c in class_labels]
    if len(labels) != 2 or len(set(labels)) != 2 or not all(labels):
        raise ValueError("threshold_output needs two distinct, nonempty probability field names")
    prob.field_names = list(labels)
    producer.field_names = list(labels)
    positive = policy.classes_[1] if policy.pos_label is None else policy.pos_label
    column = list(policy.classes_).index(positive)
    cutoff = 0.5 if policy.threshold == "auto" else float(policy.threshold)
    if not np.isfinite(cutoff):
        raise ValueError("threshold_output needs a finite cutoff")
    typ = omle.TensorType(dtype=omle.DataType.INT64, shape=[-1])
    role = omle.OutputRole.TRANSFORMED_VALUE
    used_nodes = {n.name for n in graph.nodes}
    node_name = step_name
    i = 1
    while node_name in used_nodes:
        node_name = f"{step_name}_{i}"
        i += 1
    graph.nodes.append(omle.Node(
        name=node_name, domain="omle.feature", op="Bucketizer",
        inputs=[omle.NodeInput(name=omle.NameRef(value=prob.name, field=labels[column]))],
        attributes=[
            omle.Attribute(name="boundaries", tensor=omle.Tensor(
                type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[1]), float64_data=[cutoff])),
            omle.Attribute(name="boundary_offsets", tensor=omle.Tensor(
                type=omle.TensorType(dtype=omle.DataType.INT64, shape=[2]), int64_data=[0, 1])),
        ], outputs=[omle.NodeOutput(name=name, type=typ, role=role)]))
    graph.outputs.append(omle.OutputSpec(name=name, type=typ, role=role,
                                        description=f"1 when P({labels[column]}) >= {cutoff}, otherwise 0"))
    if not any(i.namespace == "omle.feature" for i in graph.operator_imports):
        graph.operator_imports.append(omle.NamespaceImport(namespace="omle.feature", version=_namespace_version("omle.feature")))
    return positive
