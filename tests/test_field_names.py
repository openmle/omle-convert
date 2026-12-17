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
