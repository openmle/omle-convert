"""sklearn.pipeline → OMLE: Pipeline (as transformer), FeatureUnion."""
from __future__ import annotations

import omle

from ._builder import Builder, out_type


def _pipeline_as_transformer(pipeline, input_name: str, prefix: str, builder: Builder) -> str:
    """Convert a Pipeline used as a transformer (e.g. inside ColumnTransformer or FeatureUnion).

    Every step is converted via *convert_transformer*, the last one too:
    scikit-learn calls its transform here, so a predictor's predict would be
    the wrong output, and a step with no transform converter raises.
    """
    from ._transformers import (
        convert_transformer,  # lazy: avoids circular import
    )

    current = input_name
    for step_name, step in pipeline.steps:
        current = convert_transformer(step, current, f"{prefix}_{step_name}", builder)
    return current


def _scaled(tensor: str, weight: float, base: str, builder: Builder) -> str:
    """tensor * weight, element by element."""
    from omle.ir.expression import Expression
    from omle.ir.types import Scalar
    out = builder.unique_name(base)
    builder.add_node(omle.Node(
        name=out, domain="omle.core", op="Derive",
        inputs=[omle.NodeInput(name=tensor)],
        outputs=[omle.NodeOutput(name=out)],
        attributes=[omle.Attribute(name="expr", expr=Expression.from_apply(
            "omle.functions.mul", Expression.from_ref(tensor),
            Expression.from_literal(Scalar.float(weight))))]))
    return out


def _feature_union(fu, input_name: str, prefix: str, builder: Builder) -> str:
    """Convert FeatureUnion to parallel transformer branches joined by Concat.

    Each non-dropped branch transformer receives the same *input_name*.
    Branch outputs are concatenated column-wise, each multiplied first by its
    ``transformer_weights`` entry when it has one (a Derive), as scikit-learn
    multiplies them.
    """
    from ._transformers import (
        convert_transformer,  # lazy: avoids circular import
    )

    branch_outputs: list[str] = []
    for t_name, transformer in fu.transformer_list:
        if transformer == "drop" or transformer is None:
            continue
        sub_prefix = f"{prefix}_{t_name}"
        out = convert_transformer(transformer, input_name, sub_prefix, builder)
        weight = (fu.transformer_weights or {}).get(t_name)
        if weight is not None and float(weight) != 1.0:
            out = _scaled(out, float(weight), f"{sub_prefix}_weighted", builder)
        branch_outputs.append(out)

    if not branch_outputs:
        return input_name
    if len(branch_outputs) == 1:
        return branch_outputs[0]

    out_name = builder.unique_name(f"{prefix}_concat")
    concat_type = None
    try:
        concat_type = out_type(len(fu.get_feature_names_out()))
    except Exception:
        pass
    builder.add_node(omle.Node(
        name=out_name,
        domain="omle.core",
        op="Concat",
        inputs=[omle.NodeInput(name=n) for n in branch_outputs],
        outputs=[omle.NodeOutput(name=out_name, type=concat_type)],
        attributes=[],
    ))
    return out_name
