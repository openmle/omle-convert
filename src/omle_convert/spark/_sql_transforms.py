"""Convert Spark SQLTransformer statements to OMLE Derive nodes.

Uses ``sqlglot`` (pure-Python, zero-JVM dependency) to parse the SQL statement
stored in the ``SQLTransformer`` saved metadata.  Each computed column becomes a
``Derive`` node with an embedded ``Expression`` tree; ``SELECT *`` columns pass
through unchanged via the existing ``col_to_tensor`` mapping.

Supported SQL:
  arithmetic  : +  -  *  /  %  unary -
  comparison  : =  !=  <>  <  <=  >  >=
  boolean     : AND  OR  NOT
  math        : ABS SQRT EXP LN LOG LOG2 LOG10 FLOOR CEIL CEILING ROUND SIGN POW POWER
  string      : CONCAT LOWER UPPER TRIM SUBSTRING SUBSTR
  conditional : IF  CASE WHEN ... THEN ... [ELSE ...] END  COALESCE
  null checks : IS NULL  IS NOT NULL
  type cast   : CAST(x AS type) → pass-through (type widening handled at runtime)

Not supported (raises NotImplementedError):
  aggregates (SUM/COUNT/AVG with GROUP BY), window functions, JOINs, subqueries,
  REGEXP_* functions, array/map functions, custom-base LOG(base, x).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import omle
from omle.ir.expression import Expression
from omle.ir.types import Scalar

if TYPE_CHECKING:
    from ._builder import Builder

try:
    import sqlglot
    import sqlglot.expressions as sge
    _SQLGLOT_AVAILABLE = True
except ImportError:
    sqlglot = None  # type: ignore[assignment]
    sge = None  # type: ignore[assignment]
    _SQLGLOT_AVAILABLE = False


# ── sqlglot binary op type → OMLE function name ────────────────────────────

_BINARY_OP_MAP: dict = {}
_UNARY_FN_MAP:  dict = {}
_MAPS_INITIALIZED = False


def _init_maps() -> None:
    global _BINARY_OP_MAP, _UNARY_FN_MAP, _MAPS_INITIALIZED
    if _MAPS_INITIALIZED:
        return
    _BINARY_OP_MAP = {
        sge.Add: "omle.functions.add",
        sge.Sub: "omle.functions.sub",
        sge.Mul: "omle.functions.mul",
        sge.Div: "omle.functions.div",
        sge.Mod: "omle.functions.mod",
        sge.Pow: "omle.functions.pow",
        sge.EQ:  "omle.functions.equal",
        sge.NEQ: "omle.functions.not_equal",
        sge.LT:  "omle.functions.less_than",
        sge.LTE: "omle.functions.less_or_equal",
        sge.GT:  "omle.functions.greater_than",
        sge.GTE: "omle.functions.greater_or_equal",
        sge.And: "omle.functions.and",
        sge.Or:  "omle.functions.or",
    }
    _UNARY_FN_MAP = {
        sge.Abs:   "omle.functions.abs",
        sge.Sqrt:  "omle.functions.sqrt",
        sge.Exp:   "omle.functions.exp",
        sge.Ln:    "omle.functions.log",
        sge.Floor: "omle.functions.floor",
        sge.Ceil:  "omle.functions.ceil",
        sge.Round: "omle.functions.round",
        sge.Sign:  "omle.functions.sign",
        sge.Lower: "omle.functions.lower",
        sge.Upper: "omle.functions.upper",
        sge.Trim:  "omle.functions.trim",
        sge.Neg:   "omle.functions.neg",
    }
    # Classes sqlglot parses these Spark SQL functions into; looked up by name
    # so an older sqlglot without one of them still imports.
    for cls_name, fn in (
        ("Sin", "sin"), ("Cos", "cos"), ("Tan", "tan"), ("Asin", "asin"),
        ("Acos", "acos"), ("Atan", "atan"), ("Sinh", "sinh"), ("Cosh", "cosh"),
        ("Tanh", "tanh"), ("Rint", "rint"), ("Length", "length"),
        ("IsNan", "is_missing"), ("Negative", "neg"),
    ):
        cls = getattr(sge, cls_name, None)
        if cls is not None:
            _UNARY_FN_MAP[cls] = f"omle.functions.{fn}"
    _MAPS_INITIALIZED = True


# ── Expression-type inference ──────────────────────────────────────────────────

_STRING_NODE_TYPES: set = set()  # sqlglot types that produce string output


def _init_string_types() -> None:
    global _STRING_NODE_TYPES
    if _STRING_NODE_TYPES:
        return
    _STRING_NODE_TYPES = {sge.Lower, sge.Upper, sge.Trim, sge.Concat, sge.Substring}
    if getattr(sge, "Replace", None) is not None:
        _STRING_NODE_TYPES.add(sge.Replace)


def _is_string_producing(node) -> bool:
    """Return True when a SQL expression node always produces a string value."""
    _init_string_types()
    if isinstance(node, (sge.Paren, sge.Cast, sge.TryCast)):
        return _is_string_producing(node.this)
    if type(node) in _STRING_NODE_TYPES:
        return True
    if isinstance(node, sge.Anonymous):
        return (node.name or "").upper() in ("LOWER", "UPPER", "TRIM", "CONCAT", "SUBSTRING", "SUBSTR")
    return False


# ── Anonymous SQL function name → OMLE function name ───────────────────────

_ANON_FN_MAP: dict[str, str] = {
    "ABS":       "omle.functions.abs",
    "SQRT":      "omle.functions.sqrt",
    "EXP":       "omle.functions.exp",
    "FLOOR":     "omle.functions.floor",
    "CEIL":      "omle.functions.ceil",
    "CEILING":   "omle.functions.ceil",
    "ROUND":     "omle.functions.round",
    "SIGN":      "omle.functions.sign",
    "CONCAT":    "omle.functions.concat",
    "LOWER":     "omle.functions.lower",
    "UPPER":     "omle.functions.upper",
    "TRIM":      "omle.functions.trim",
    "SUBSTRING": "omle.functions.substring",
    "SUBSTR":    "omle.functions.substring",
    "IF":        "omle.functions.if",
    "COALESCE":  "omle.functions.coalesce",
    "LOG2":      "omle.functions.log2",
    "LOG10":     "omle.functions.log10",
    "POW":       "omle.functions.pow",
    "POWER":     "omle.functions.pow",
    "MOD":       "omle.functions.mod",
    "LN":        "omle.functions.log",
    "LOG":       "omle.functions.log",
    "EXPM1":     "omle.functions.expm1",
    "LOG1P":     "omle.functions.ln1p",
    "HYPOT":     "omle.functions.hypot",
}


# ── Spark semantics in the spec's terms ───────────────────────────────────────

def _fn(name: str, *args: Expression) -> Expression:
    return Expression.from_apply(f"omle.functions.{name}", *args)


def _num(v) -> Expression:
    return Expression.from_literal(Scalar.int(v) if isinstance(v, int) else Scalar.float(v))


def _spark_if(cond: Expression, then: Expression, else_: Expression) -> Expression:
    """Spark's IF and CASE WHEN take the else branch for a null condition; the
    spec's if gives null there, so the condition is coalesced to false."""
    return _fn("if", _fn("coalesce", cond, _num(0)), then, else_)


def _spark_substring(s: Expression, pos, length) -> Expression:
    """Spark's SUBSTRING(s, pos[, len]) in the spec's 0-based substring.

    Spark counts pos from 1; 0 is taken as 1, and a negative pos counts from
    the end. A start before the first character shortens the length by as
    much (SUBSTRING('abc', -5, 3) is 'a'); a length that ends up <= 0 gives ''.
    Without a length, the rest of the string.
    """
    if length is None:
        length = _fn("length", s)
    if isinstance(pos, int):
        if pos > 0:
            return _fn("substring", s, _num(pos - 1), length)
        if pos == 0:
            return _fn("substring", s, _num(0), length)
        start0 = _fn("add", _fn("length", s), _num(pos))
    else:
        start0 = _fn("if", _fn("greater_than", pos, _num(0)), _fn("sub", pos, _num(1)),
                     _fn("if", _fn("less_than", pos, _num(0)),
                         _fn("add", _fn("length", s), pos), _num(0)))
    return _fn("substring", s, _fn("max", start0, _num(0)),
               _fn("max", _fn("add", length, _fn("min", start0, _num(0))), _num(0)))


def _int_literal(node):
    """The integer a SQL literal (or its negation) is, else None."""
    sign = 1
    if isinstance(node, sge.Neg):
        sign, node = -1, node.this
    if isinstance(node, sge.Literal) and node.is_number:
        try:
            return sign * int(node.this)
        except ValueError:
            return None
    return None


# ── Expression builder ─────────────────────────────────────────────────────────

def _build_expr(node, col_to_tensor: dict) -> Expression:
    """Recursively convert a sqlglot expression node to an OMLE Expression."""
    _init_maps()

    # Transparent wrappers
    if isinstance(node, sge.Paren):
        return _build_expr(node.this, col_to_tensor)

    # Column reference
    if isinstance(node, sge.Column):
        col_name   = node.name
        tensor_name = col_to_tensor.get(col_name, col_name)
        return Expression.from_ref(tensor_name)

    # Literal constant
    if isinstance(node, sge.Literal):
        if node.is_number:
            raw = node.this
            try:
                return Expression.from_literal(Scalar.int(int(raw)))
            except (ValueError, TypeError):
                return Expression.from_literal(Scalar.float(float(raw)))
        return Expression.from_literal(Scalar.string(node.this))

    # CAST / TRY_CAST. Spark truncates toward zero when casting to an integer
    # type (INT(0.5) is 0) and maps non-zero to true for BOOLEAN; other casts
    # pass the value through, the runtime widening types as needed.
    if isinstance(node, (sge.Cast, sge.TryCast)):
        inner = _build_expr(node.this, col_to_tensor)
        target = getattr(getattr(node, "to", None), "this", None)
        target = getattr(target, "name", str(target or "")).upper()
        if target in ("INT", "BIGINT", "SMALLINT", "TINYINT", "LONG", "SHORT", "BYTE"):
            # trunc(x) = sign(x)·floor(|x|): the spec has no trunc function.
            return Expression.from_apply(
                "omle.functions.mul", Expression.from_apply("omle.functions.sign", inner),
                Expression.from_apply("omle.functions.floor",
                                      Expression.from_apply("omle.functions.abs", inner)))
        if target == "BOOLEAN":
            return Expression.from_apply("omle.functions.not_equal", inner,
                                         Expression.from_literal(Scalar.int(0)))
        return inner

    # ROUND(x, d) rounds half away from zero, BROUND(x, d) half to even, at d
    # decimal places (d < 0: tens, hundreds, ...). Done as rnd(x * 10^d) / 10^d.
    # Spark rounds the decimal form of x (BigDecimal), so a value whose binary
    # double sits just under a tie, 1.005 at d = 2 say, rounds down here and up
    # in Spark.
    is_bround = isinstance(node, sge.Anonymous) and (node.name or "").upper() == "BROUND"
    if isinstance(node, sge.Round) or is_bround:
        args = list(node.expressions) if is_bround else [node.this, node.args.get("decimals")]
        fn = "omle.functions.rint" if is_bround else "omle.functions.round"
        inner = _build_expr(args[0], col_to_tensor)
        if len(args) < 2 or args[1] is None:
            return Expression.from_apply(fn, inner)
        d = args[1]
        sign = -1 if isinstance(d, sge.Neg) else 1
        lit = d.this if isinstance(d, sge.Neg) else d
        if not (isinstance(lit, sge.Literal) and lit.is_number):
            raise NotImplementedError(
                f"{'BROUND' if is_bround else 'ROUND'} with a non-literal scale: {node.sql()!r}")
        scale = Expression.from_literal(Scalar.float(10.0 ** (sign * int(lit.this))))
        return Expression.from_apply(
            "omle.functions.div",
            Expression.from_apply(fn, Expression.from_apply("omle.functions.mul", inner, scale)),
            scale)

    # Binary operators (all use .this and .expression)
    if type(node) in _BINARY_OP_MAP:
        fn    = _BINARY_OP_MAP[type(node)]
        left  = _build_expr(node.this,       col_to_tensor)
        right = _build_expr(node.expression, col_to_tensor)
        return Expression.from_apply(fn, left, right)

    # Unary operators / single-arg functions (all use .this)
    if type(node) in _UNARY_FN_MAP:
        fn    = _UNARY_FN_MAP[type(node)]
        inner = _build_expr(node.this, col_to_tensor)
        return Expression.from_apply(fn, inner)

    # LOG(base, value) → log2 / log10 if base is 2 / 10; otherwise unsupported
    if isinstance(node, sge.Log):
        base_node  = node.this
        value_node = node.expression
        if isinstance(base_node, sge.Literal) and base_node.is_number:
            base_int = int(float(base_node.this))
            if base_int == 2:
                return Expression.from_apply("omle.functions.log2", _build_expr(value_node, col_to_tensor))
            if base_int == 10:
                return Expression.from_apply("omle.functions.log10", _build_expr(value_node, col_to_tensor))
        raise NotImplementedError(
            f"LOG with custom base ({base_node.sql()!r}) is not supported in SQLTransformer. "
            "Use LOG2(x) or LOG10(x) for base-2/10, or LN(x) for the natural logarithm."
        )

    # NOT — check for IS NOT NULL special case, otherwise boolean NOT
    if isinstance(node, sge.Not):
        inner = node.this
        # Unwrap Paren if present
        if isinstance(inner, sge.Paren):
            inner = inner.this
        if isinstance(inner, sge.Is) and isinstance(inner.expression, sge.Null):
            return Expression.from_apply(
                "omle.functions.is_not_missing",
                _build_expr(inner.this, col_to_tensor),
            )
        return Expression.from_apply("omle.functions.not", _build_expr(node.this, col_to_tensor))

    # IS NULL
    if isinstance(node, sge.Is) and isinstance(node.expression, sge.Null):
        return Expression.from_apply("omle.functions.is_missing", _build_expr(node.this, col_to_tensor))

    # IF(cond, then, else)
    if isinstance(node, sge.If):
        cond  = _build_expr(node.this,             col_to_tensor)
        then  = _build_expr(node.args["true"],     col_to_tensor)
        else_ = _build_expr(node.args["false"],    col_to_tensor)
        return _spark_if(cond, then, else_)

    # CASE WHEN ... THEN ... [WHEN ...] [ELSE ...] END → nested if chain
    if isinstance(node, sge.Case):
        branches = node.args.get("ifs", [])
        default  = node.args.get("default")
        if not branches:
            raise NotImplementedError("CASE with no WHEN branches cannot be converted")

        def _case_chain(idx: int) -> Expression:
            w    = branches[idx]
            cond = _build_expr(w.this,          col_to_tensor)
            then = _build_expr(w.args["true"],  col_to_tensor)
            if idx + 1 < len(branches):
                else_ = _case_chain(idx + 1)
            elif default is not None:
                else_ = _build_expr(default, col_to_tensor)
            else:
                else_ = Expression.from_literal(Scalar.float(float("nan")))
            return _spark_if(cond, then, else_)

        return _case_chain(0)

    # COALESCE(a, b, ...) — .this is the first arg, .expressions is the rest
    if isinstance(node, sge.Coalesce):
        all_args = [node.this, *node.expressions]
        exprs    = [_build_expr(a, col_to_tensor) for a in all_args]
        return Expression.from_apply("omle.functions.coalesce", *exprs)

    # CONCAT(a, b, ...) — chain binary concat for >2 args
    if isinstance(node, sge.Concat):
        parts = node.expressions
        if not parts:
            raise NotImplementedError("CONCAT with no arguments")
        exprs  = [_build_expr(p, col_to_tensor) for p in parts]
        result = exprs[0]
        for e in exprs[1:]:
            result = Expression.from_apply("omle.functions.concat", result, e)
        return result

    # SUBSTRING(str, start[, length]), Spark's 1-based positions
    if isinstance(node, sge.Substring):
        return _substring_call(node.this, node.args.get("start"), node.args.get("length"),
                               col_to_tensor)

    # GREATEST / LEAST over any number of arguments: a fold of max / min.
    greatest, least = getattr(sge, "Greatest", None), getattr(sge, "Least", None)
    if (greatest and isinstance(node, greatest)) or (least and isinstance(node, least)):
        fn = "omle.functions.max" if greatest and isinstance(node, greatest) else "omle.functions.min"
        exprs = [_build_expr(a, col_to_tensor) for a in [node.this, *node.expressions]]
        result = exprs[0]
        for e in exprs[1:]:
            result = Expression.from_apply(fn, result, e)
        return result

    # x IN (a, b, …): an OR of equalities.
    if isinstance(node, sge.In) and node.expressions:
        x = _build_expr(node.this, col_to_tensor)
        result = None
        for v in node.expressions:
            eq = Expression.from_apply("omle.functions.equal", x, _build_expr(v, col_to_tensor))
            result = eq if result is None else Expression.from_apply("omle.functions.or", result, eq)
        return result

    # REPLACE(str, search, replacement)
    replace = getattr(sge, "Replace", None)
    if replace and isinstance(node, replace):
        return Expression.from_apply(
            "omle.functions.replace", _build_expr(node.this, col_to_tensor),
            _build_expr(node.expression, col_to_tensor),
            _build_expr(node.args["replacement"], col_to_tensor))

    # Anonymous functions (sqlglot falls back to this for any unknown SQL function)
    if isinstance(node, sge.Anonymous):
        fn_upper = (node.name or "").upper()
        if fn_upper == "POSITIVE" and len(node.expressions) == 1:   # identity
            return _build_expr(node.expressions[0], col_to_tensor)
        if fn_upper == "IF" and len(node.expressions) == 3:
            return _spark_if(*[_build_expr(a, col_to_tensor) for a in node.expressions])
        if fn_upper in ("SUBSTRING", "SUBSTR") and len(node.expressions) in (2, 3):
            e = node.expressions
            return _substring_call(e[0], e[1], e[2] if len(e) == 3 else None, col_to_tensor)
        mapped   = _ANON_FN_MAP.get(fn_upper)
        if mapped is None:
            raise NotImplementedError(
                f"Unsupported SQL function in SQLTransformer: {fn_upper!r}"
            )
        args = [_build_expr(a, col_to_tensor) for a in node.expressions]
        return Expression.from_apply(mapped, *args)

    raise NotImplementedError(
        f"Unsupported SQL expression type in SQLTransformer: {type(node).__name__!r} "
        f"({node.sql()!r}) — only row-level arithmetic, comparisons, math functions, "
        "conditionals, and string operations are supported"
    )


def _substring_call(s_node, start, length, col_to_tensor) -> Expression:
    s_expr = _build_expr(s_node, col_to_tensor)
    lit = _int_literal(start) if start is not None else 1
    pos = lit if lit is not None else _build_expr(start, col_to_tensor)
    len_expr = _build_expr(length, col_to_tensor) if length is not None else None
    return _spark_substring(s_expr, pos, len_expr)


def _collect_column_refs(node) -> list[str]:
    """Collect Column names referenced by an expression, in order, without duplicates."""
    seen:   set[str]  = set()
    result: list[str] = []
    for sub in node.walk():
        if isinstance(sub, sge.Column):
            name = sub.name
            if name and name not in seen:
                seen.add(name)
                result.append(name)
    return result


def sql_statement_columns(stmt: str) -> "tuple[list[tuple[str, bool]], list[str]]":
    """The columns a SQLTransformer statement reads, and the ones it creates.

    Returns ``(reads, creates)``: reads lists (column, is_string) in order of
    first use, where is_string says the column is used as text (an argument of
    a string function, or compared with a string literal); creates lists the
    SELECT aliases. A pipeline's input scan needs both: a column the statement
    creates is not a model input, and one it reads but no earlier stage makes
    is.
    """
    if not _SQLGLOT_AVAILABLE:
        return [], []
    _init_maps()
    _init_string_types()
    ast = sqlglot.parse_one(stmt, dialect="spark")
    if not isinstance(ast, sge.Select):
        return [], []
    string_fns = tuple(_STRING_NODE_TYPES) + (sge.Length,)
    reads: dict[str, bool] = {}
    creates: list[str] = []
    for sel in ast.expressions:
        if isinstance(sel, sge.Alias):
            creates.append(sel.alias)
        for col in sel.find_all(sge.Column):
            parent = col.parent
            while isinstance(parent, sge.Paren):
                parent = parent.parent
            text = isinstance(parent, string_fns) or (
                isinstance(parent, (sge.EQ, sge.NEQ, sge.In)) and any(
                    isinstance(x, sge.Literal) and x.is_string for x in parent.find_all(sge.Literal)))
            reads[col.name] = reads.get(col.name, False) or bool(text)
    return list(reads.items()), creates


# ── Public entry point ─────────────────────────────────────────────────────────

def apply_sql_transformer(
    stmt: str,
    col_to_tensor: dict,
    prefix: str,
    builder: "Builder",
) -> dict:
    """Parse a SQLTransformer statement and emit Derive nodes for computed columns.

    Parameters
    ----------
    stmt:
        The SQL statement from the transformer metadata, e.g.
        ``"SELECT *, age + income AS total FROM __THIS__"``.
    col_to_tensor:
        Current mapping from DataFrame column names to OMLE tensor names.
    prefix:
        Node name prefix (e.g. ``"s2_sqltran"``).
    builder:
        The graph builder for adding nodes.

    Returns
    -------
    dict
        Updated col_to_tensor mapping that reflects the SELECT output columns.
        Computed aliases are added; star-selected columns pass through unchanged.
    """
    if not _SQLGLOT_AVAILABLE:
        raise ImportError(
            "sqlglot is required for SQLTransformer support. "
            "Install it with: pip install sqlglot"
        )

    ast = sqlglot.parse_one(stmt, dialect="spark")
    if not isinstance(ast, sge.Select):
        raise ValueError(
            f"SQLTransformer statement must be a SELECT query, got: {type(ast).__name__!r}"
        )

    new_col_to_tensor = dict(col_to_tensor)
    output_cols: list[str] = []
    has_star = False

    for sel_expr in ast.expressions:
        if isinstance(sel_expr, sge.Star):
            has_star = True
            # Pass through all currently known columns
            for col_name in col_to_tensor:
                if col_name not in output_cols:
                    output_cols.append(col_name)
            continue

        if isinstance(sel_expr, sge.Alias):
            alias_name = sel_expr.alias
            inner = sel_expr.this

            if isinstance(inner, sge.Column):
                # Simple rename / passthrough
                src_tensor = col_to_tensor.get(inner.name, inner.name)
                new_col_to_tensor[alias_name] = src_tensor
                output_cols.append(alias_name)
            else:
                # Computed expression → Derive node
                ir_expr = _build_expr(inner, col_to_tensor)
                col_refs      = _collect_column_refs(inner)
                input_tensors = [col_to_tensor.get(c, c) for c in col_refs]
                node_name = builder.unique_name(f"{prefix}_{alias_name}")
                builder.require_namespace("omle.core")
                out_dtype = (
                    omle.DataType.STRING if _is_string_producing(inner)
                    else omle.DataType.FLOAT64
                )
                out_type = omle.TensorType(dtype=out_dtype, shape=[-1])
                builder.add_node(omle.Node(
                    name=node_name,
                    domain="omle.core",
                    op="Derive",
                    inputs=[omle.NodeInput(name=t) for t in input_tensors],
                    outputs=[omle.NodeOutput(
                        name=alias_name,
                        role=omle.OutputRole.TRANSFORMED_VALUE,
                        type=out_type,
                    )],
                    attributes=[omle.Attribute(name="expr", expr=ir_expr)],
                ))
                new_col_to_tensor[alias_name] = alias_name
                output_cols.append(alias_name)

        elif isinstance(sel_expr, sge.Column):
            # SELECT col (no alias) — pass through unchanged
            col_name = sel_expr.name
            output_cols.append(col_name)

        else:
            raise NotImplementedError(
                f"Bare computed expression in SELECT requires an alias: {sel_expr.sql()!r}. "
                "Use 'expr AS alias_name' form."
            )

    # For non-star queries, restrict the mapping to only the selected columns
    if not has_star:
        new_col_to_tensor = {
            name: new_col_to_tensor[name]
            for name in output_cols
            if name in new_col_to_tensor
        }

    return new_col_to_tensor
