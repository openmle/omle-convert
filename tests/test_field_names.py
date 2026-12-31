"""propagate_field_names: column names through operators that keep or select columns."""

import omle
from omle_convert._common import propagate_field_names


def _t(*shape):
    return omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1, *shape])


def _node(op, inputs, out, width, names=None, attrs=None, domain="omle.feature"):
    return omle.Node(
        name=f"n_{out}", domain=domain, op=op,
        inputs=[omle.NodeInput(name=i) for i in inputs],
        outputs=[omle.NodeOutput(name=out, type=_t(width) if width else _t(),
                                 field_names=list(names or []))],
        attributes=attrs or [])


def _model(nodes, inputs, outputs=()):
    return propagate_field_names(omle.OMLEModel(
        inputs=inputs, nodes=nodes,
        outputs=[omle.OutputSpec(name=o, type=t) for o, t in outputs]))


def _names(model, out):
    return next(o.field_names for n in model.nodes for o in n.outputs if o.name == out)


X2 = omle.InputSpec(name="x", type=_t(2))
COL = omle.InputSpec(name="c", type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]))


def test_keeps_columns_passes_names_on():
    m = _model([_node("Imputer", ["x"], "imp", 2, ["a", "b"]),
                _node("StandardScaler", ["imp"], "scaled", 2)],
               [X2], [("scaled", _t(2))])
    assert _names(m, "scaled") == ["a", "b"]
    assert m.outputs[0].field_names == ["a", "b"]


def test_unnamed_input_stays_unnamed():
    m = _model([_node("StandardScaler", ["x"], "scaled", 2)], [X2])
    assert _names(m, "scaled") == []


def test_new_columns_stay_unnamed():
    m = _model([_node("Imputer", ["x"], "imp", 2, ["a", "b"]),
                _node("TruncatedSVD", ["imp"], "svd", 2)], [X2])
    assert _names(m, "svd") == []


def test_take_slots_selects_names():
    m = _model([_node("Imputer", ["x"], "imp", 2, ["a", "b"]),
                _node("TakeSlots", ["imp"], "b_only", 1, domain="omle.core",
                      attrs=[omle.Attribute(name="indices", ints=[1])])], [X2])
    assert _names(m, "b_only") == ["b"]


def test_concat_names_unnamed_inputs_after_their_tensor():
    """[N, 2] unnamed beside [N, 3] named: one_0, one_1, then the named ones;
    an [N] column takes its tensor's name."""
    m = _model([_node("StandardScaler", ["x"], "one", 2),
                _node("Imputer", ["x3"], "two", 3, ["p", "q", "r"]),
                _node("Concat", ["one", "two", "c"], "all", 6, domain="omle.core")],
               [X2, omle.InputSpec(name="x3", type=_t(3)), COL])
    assert _names(m, "all") == ["one_0", "one_1", "p", "q", "r", "c"]


def test_concat_of_unnamed_inputs_stays_unnamed():
    m = _model([_node("StandardScaler", ["x"], "one", 2),
                _node("Concat", ["one", "c"], "all", 3, domain="omle.core")],
               [X2, COL])
    assert _names(m, "all") == []


def test_names_must_fit_the_width():
    """A TargetEncoder with K class columns per input keeps no 1:1 columns."""
    m = _model([_node("Imputer", ["x"], "imp", 2, ["a", "b"]),
                _node("OrdinalEncoder", ["imp"], "te", 6)], [X2])
    assert _names(m, "te") == []


def test_existing_names_are_kept():
    m = _model([_node("Imputer", ["x"], "imp", 2, ["a", "b"]),
                _node("StandardScaler", ["imp"], "scaled", 2, ["u", "v"])], [X2])
    assert _names(m, "scaled") == ["u", "v"]


# ── read_columns_by_field: one named column by field, not by TakeSlots ────────

def _imputer_and_readers():
    """Inputs a, b; Imputer "imp" [N, 2] named a_i, b_i; TakeSlots picking b_i
    as "b_i"; a Derive reading it by name in its inputs and expression."""
    col = omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1])
    imp = _node("Imputer", ["a", "b"], "imp", 2, names=["a_i", "b_i"])
    take = omle.Node(name="take_b", domain="omle.core", op="TakeSlots",
                     inputs=[omle.NodeInput(name="imp")],
                     outputs=[omle.NodeOutput(name="b_i", type=col)],
                     attributes=[omle.Attribute(name="indices", ints=[1])])
    derive = omle.Node(name="d", domain="omle.core", op="Derive",
                       inputs=[omle.NodeInput(name="b_i")],
                       outputs=[omle.NodeOutput(name="y", type=col)],
                       attributes=[omle.Attribute(name="expr", expr=omle.Expression.from_apply(
                           "omle.functions.neg", omle.Expression.from_ref("b_i")))])
    return omle.OMLEModel(
        inputs=[omle.InputSpec(name=n, type=col) for n in ("a", "b")],
        nodes=[imp, take, derive], outputs=[omle.OutputSpec(name="y")])


def test_one_named_column_is_read_by_field():
    from omle_convert._common import read_columns_by_field
    model = read_columns_by_field(_imputer_and_readers())
    assert [n.name for n in model.nodes] == ["n_imp", "d"]
    ref = omle.NameRef(value="imp", field="b_i")
    derive = model.nodes[1]
    assert derive.inputs[0].name == ref
    assert derive.attributes[0].expr.apply.arguments[0].ref == ref
    assert omle.validate(model, use_registry=False).is_valid


def test_a_model_output_keeps_its_take_slots():
    from omle_convert._common import read_columns_by_field
    model = _imputer_and_readers()
    model.outputs.append(omle.OutputSpec(name="b_i"))
    assert [n.name for n in read_columns_by_field(model).nodes] == ["n_imp", "take_b", "d"]


def test_a_name_given_to_two_columns_keeps_its_take_slots():
    from omle_convert._common import read_columns_by_field
    model = _imputer_and_readers()
    model.nodes[0].outputs[0].field_names = ["b_i", "b_i"]
    assert [n.name for n in read_columns_by_field(model).nodes] == ["n_imp", "take_b", "d"]


def test_a_composite_input_keeps_its_take_slots():
    from omle_convert._common import read_columns_by_field
    model = _imputer_and_readers()
    derive = model.nodes.pop()
    model.nodes.append(omle.Node(name="stage", inputs=[omle.NodeInput(name="b_i")],
                                 outputs=[omle.NodeOutput(name="y")],
                                 composite=omle.CompositeNode(nodes=[derive])))
    assert [n.name for n in read_columns_by_field(model).nodes] == ["n_imp", "take_b", "stage"]


def test_polynomial_features_name_their_terms_from_the_input():
    """As scikit-learn names them: a, a^2, a b, and 1 for the bias."""
    powers = [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]
    poly = _node("PolynomialFeatures", ["x"], "p", 6, attrs=[omle.Attribute(
        name="powers", tensor=omle.Tensor(type=omle.TensorType(dtype=omle.DataType.INT64, shape=[6, 2]),
                                          int64_data=[v for row in powers for v in row]))])
    model = _model([_node("StandardScaler", ["x"], "s", 2), poly], [X2])
    assert _names(model, "p") == []   # the poly reads x itself here, which is unnamed
    named = omle.InputSpec(name="x", type=_t(2), features=[omle.Feature(name="age", index=0),
                                                           omle.Feature(name="b", index=1)])
    model = _model([_node("StandardScaler", ["x"], "s", 2),
                    _node("PolynomialFeatures", ["s"], "p", 6, attrs=poly.attributes)], [named])
    assert _names(model, "p") == ["1", "age", "b", "age^2", "age b", "b^2"]


def test_placeholder_names_include_polynomial_terms():
    from omle_convert.sklearn._transformers import _placeholder_names
    assert _placeholder_names(["x0", "x1", "x0 x1", "x0^2"])
    assert _placeholder_names(["1", "x0", "x1"])
    assert not _placeholder_names(["age", "age education-num"])
    assert not _placeholder_names(["1"])
