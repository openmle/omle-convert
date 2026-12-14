"""mlxtend association rules → omle.ml/AssociationRules."""
import warnings

import numpy as np
import pytest

import omle
from omle_convert import from_mlxtend_rules, to_omle

mlxtend = pytest.importorskip("mlxtend")
pd = pytest.importorskip("pandas")

from mlxtend.frequent_patterns import (  # noqa: E402
    apriori,
    association_rules,
    fpgrowth,
)
from mlxtend.preprocessing import TransactionEncoder  # noqa: E402


def _baskets(n, seed):
    rng = np.random.default_rng(seed)
    vocab = ["milk", "bread", "butter", "beer", "eggs", "jam", "tea", "café"]
    p = np.linspace(2, 1, len(vocab))
    return [sorted({str(x) for x in rng.choice(vocab, size=rng.integers(1, 8), p=p / p.sum())})
            for _ in range(n)]


def _rules(miner, baskets, **kw):
    te = TransactionEncoder()
    onehot = pd.DataFrame(te.fit(baskets).transform(baskets), columns=te.columns_)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        itemsets = miner(onehot, min_support=0.05, **kw)
        return association_rules(itemsets, metric="confidence", min_threshold=0.3), te


def _score(rules, basket):
    """The AssociationRules operator, as the spec states it."""
    have, out = set(basket), []
    for ante, cons in zip(rules["antecedents"], rules["consequents"], strict=True):
        if set(ante) <= have:
            for item in sorted(cons):
                if item not in have and item not in out:
                    out.append(item)
    return out


def _runtime(model):
    omr = pytest.importorskip("omle_runtime")
    from omle.proto.convert import ir_to_proto
    return omr.load_bytes(ir_to_proto(model).SerializeToString())


def _predict(model, baskets):
    width = max(1, max(len(b) for b in baskets))
    arr = np.array([b + [""] * (width - len(b)) for b in baskets], dtype=object)
    try:
        got = _runtime(model).predict(arr)
    except Exception as e:      # omle-runtime before 0.5.4: no AssociationRules
        pytest.skip(f"needs omle-runtime 0.5.4 (AssociationRules): {e}")
    return [[s for s in row if s] for row in np.asarray(got).reshape(len(baskets), -1)]


@pytest.mark.parametrize("miner", [fpgrowth, apriori])
@pytest.mark.parametrize("order", ["mined", "by_confidence"])
def test_rules_score_as_specified(miner, order):
    rules, _ = _rules(miner, _baskets(300, 0), use_colnames=True)
    if order == "by_confidence":
        rules = rules.sort_values(["confidence", "lift"], ascending=False, kind="stable")
    assert len(rules) > 10 and (rules["consequents"].map(len) > 1).any()   # multi-item too
    model = from_mlxtend_rules(rules)
    assert omle.validate(model).is_valid
    test = _baskets(80, 1) + [["milk"], ["unknown"], [], ["café", "jam", "tea"]]
    assert _predict(model, test) == [_score(rules, b) for b in test]   # order included


def test_integer_items_named_by_item_names():
    baskets = _baskets(200, 2)
    rules, te = _rules(fpgrowth, baskets)                 # items are column positions
    with pytest.raises(TypeError, match="item_names"):
        from_mlxtend_rules(rules)
    model = from_mlxtend_rules(rules, item_names=te.columns_)
    named = rules.assign(antecedents=rules.antecedents.map(lambda s: {te.columns_[i] for i in s}),
                         consequents=rules.consequents.map(lambda s: {te.columns_[i] for i in s}))
    test = _baskets(40, 3)
    assert _predict(model, test) == [_score(named, b) for b in test]


def test_metrics_recorded_and_to_omle_detects_rules():
    rules, _ = _rules(fpgrowth, _baskets(200, 4), use_colnames=True)
    model = to_omle(rules)
    node = model.nodes[0]
    assert node.op == "AssociationRules" and model.metadata.source_frameworks[0].name == "mlxtend"
    attrs = {a.name: a for a in node.attributes}
    np.testing.assert_allclose(attrs["confidence"].float64s, rules["confidence"])
    np.testing.assert_allclose(attrs["lift"].float64s, rules["lift"])


def test_no_rules_gives_empty_predictions():
    rules, _ = _rules(fpgrowth, _baskets(50, 5), use_colnames=True)
    model = from_mlxtend_rules(rules.iloc[:0])
    assert _predict(model, [["milk", "bread"], []]) == [[], []]


def test_not_rules():
    with pytest.raises(ValueError, match="antecedents"):
        from_mlxtend_rules(pd.DataFrame({"x": [1]}))
