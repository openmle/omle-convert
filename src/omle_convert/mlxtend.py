"""mlxtend association rules → OMLE omle.ml/AssociationRules.

mlxtend mines rules (``apriori`` / ``fpgrowth`` / ``fpmax``, then
``association_rules``) but has no model object and no scoring step: the result
is a DataFrame with one row per rule, ``antecedents`` and ``consequents`` as
frozensets of items, and metric columns. The converted model scores a basket
the way Spark's FPGrowthModel does, which is what the AssociationRules operator
specifies: every rule whose antecedent the basket contains contributes its
consequent items the basket lacks, each once, in rule order.

Rule order is the DataFrame's row order, so sorting the rules first (by
confidence, say) decides the order of the recommended items. Items within one
antecedent or consequent are stored sorted, which does not affect the result.
"""
from __future__ import annotations

import numbers
from typing import Optional, Sequence

import omle

__all__ = ["from_mlxtend_rules"]

_METRICS = ("confidence", "lift", "support")


def from_mlxtend_rules(
    rules,
    item_names: Optional[Sequence[str]] = None,
    input_name: str = "items",
    output_name: str = "prediction",
    model_name: str = "",
    version: str = "",
    copyright: str = "",
) -> omle.OMLEModel:
    """Convert an mlxtend ``association_rules`` DataFrame to an OMLE model.

    Parameters
    ----------
    rules:
        The DataFrame ``mlxtend.frequent_patterns.association_rules`` returns.
        Only ``antecedents`` and ``consequents`` are required; ``confidence``,
        ``lift`` and ``support`` are recorded when present.
    item_names:
        Names for integer items. Mining a one-hot DataFrame without
        ``use_colnames=True`` gives column positions as items; pass the column
        names (``TransactionEncoder().columns_``, or ``df.columns``) to map them.
        Not needed when the items are already strings.
    input_name, output_name:
        Names of the model's input (one basket per row: a string matrix padded
        with ``""``) and output (the recommended items, padded with ``""``).

    The model takes a ``str`` array, ``model.predict(np.array(baskets, dtype=object))``
    with each basket padded to the same length with ``""``.
    """
    for col in ("antecedents", "consequents"):
        if col not in getattr(rules, "columns", ()):
            raise ValueError(
                f"from_mlxtend_rules: expected mlxtend association_rules output with an "
                f"{col!r} column")

    def name_of(item):
        if isinstance(item, str):
            if not item:
                raise ValueError("from_mlxtend_rules: an item is the empty string, which "
                                 "the model uses as padding")
            return item
        # numbers.Integral, not int: mlxtend gives column positions as numpy
        # integers in some versions, which are not int subclasses.
        if (item_names is not None and isinstance(item, numbers.Integral)
                and not isinstance(item, bool)):
            return name_of(str(item_names[int(item)]))
        raise TypeError(
            f"from_mlxtend_rules: item {item!r} is not a string. Mine with "
            "use_colnames=True, or pass item_names= to name integer items.")

    antecedents, ante_off, consequents, cons_off = [], [0], [], [0]
    for ante, cons in zip(rules["antecedents"], rules["consequents"], strict=True):
        ante_items = sorted({name_of(i) for i in ante})
        cons_items = sorted({name_of(i) for i in cons})
        if not ante_items or not cons_items:
            raise ValueError("from_mlxtend_rules: a rule has an empty antecedent or consequent")
        antecedents += ante_items
        ante_off.append(len(antecedents))
        consequents += cons_items
        cons_off.append(len(consequents))
    width = max(1, len(set(consequents)))

    attrs = [
        omle.Attribute(name="antecedents", strings=antecedents),
        omle.Attribute(name="antecedent_offsets", ints=ante_off),
        omle.Attribute(name="consequents", strings=consequents),
        omle.Attribute(name="consequent_offsets", ints=cons_off),
    ]
    for metric in _METRICS:
        if metric in rules.columns:
            attrs.append(omle.Attribute(
                name=metric, float64s=[float(v) for v in rules[metric]]))

    string = omle.DataType.STRING
    node = omle.Node(
        name="association_rules", domain="omle.ml", op="AssociationRules",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=output_name, role=omle.OutputRole.PREDICTION,
                                 type=omle.TensorType(dtype=string, shape=[-1, width]))],
        attributes=attrs,
    )
    from ._common import (
        _namespace_version,
        make_metadata,
        propagate_field_names,
    )
    try:
        import mlxtend
        framework_version = getattr(mlxtend, "__version__", "")
    except ImportError:
        framework_version = ""
    return propagate_field_names(omle.OMLEModel(
        metadata=make_metadata("mlxtend", framework_version, model_name or "association_rules",
                               version=version, copyright=copyright),
        operator_imports=[omle.NamespaceImport(namespace="omle.ml", version=_namespace_version("omle.ml"))],
        inputs=[omle.InputSpec(name=input_name, type=omle.TensorType(dtype=string,
                                                                     shape=[-1, -1]))],
        outputs=[omle.OutputSpec(name=output_name, role=omle.OutputRole.PREDICTION,
                                 type=omle.TensorType(dtype=string, shape=[-1, width]))],
        nodes=[node],
    ))
