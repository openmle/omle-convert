# mlxtend association rules

`from_mlxtend_rules` converts the rules `mlxtend.frequent_patterns.association_rules` returns into an OMLE model with one `omle.ml/AssociationRules` node. `to_omle` recognises such a DataFrame too.

mlxtend mines rules but has no model object or scoring step. The converted model scores a basket the way Spark's `FPGrowthModel` does, which is what the `AssociationRules` operator specifies: every rule whose antecedent the basket contains contributes the consequent items the basket lacks, each once, in rule order.

```python
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from omle_convert import from_mlxtend_rules

te = TransactionEncoder()
onehot = pd.DataFrame(te.fit(baskets).transform(baskets), columns=te.columns_)
rules = association_rules(fpgrowth(onehot, min_support=0.05, use_colnames=True),
                          metric="confidence", min_threshold=0.3)
rules = rules.sort_values("confidence", ascending=False)   # order of recommendations

model = from_mlxtend_rules(rules)

import omle_runtime as omr
from omle.proto.convert import ir_to_proto
m = omr.load_bytes(ir_to_proto(model).SerializeToString())
m.predict(np.array([["milk", "bread"], ["tea", ""]], dtype=object))
# → one row of recommended items per basket, padded with ""
```

| Aspect | Behaviour |
|---|---|
| Input `items` | one basket per row, a `str` matrix padded with `""`; repeated items count once |
| Output `prediction` | the recommended items, padded with `""` to the number of distinct consequent items |
| Rule order | the DataFrame's row order, which decides the order of a row's recommendations; sort the rules first to rank them |
| Consequents | any number of items, as mlxtend gives them; Spark's always have one |
| Metrics | `confidence`, `lift` and `support` are recorded as attributes when present; scoring does not use them |
| Integer items | mining without `use_colnames=True` gives column positions; pass `item_names=te.columns_` (or the one-hot columns) to name them |
| Not supported | items that are not strings (other than integers with `item_names`); an empty-string item, which is the padding |

Parameters: `item_names`, `input_name` (default `"items"`), `output_name` (default `"prediction"`), `model_name`, `version`, `copyright`.

Needs omle-runtime 0.5.4, the first with the `AssociationRules` operator and string-matrix input in `predict`.

On Spark, score the converted model with omle-spark's `OMLEModel`: it reads an `array<string>` column named after the model's input (`items` by default) and writes the recommendations as an `array<string>` `prediction` column, the padding dropped.
