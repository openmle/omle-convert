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

from contextvars import ContextVar
from typing import TYPE_CHECKING

import omle
from omle.ir.expression import Expression
from omle.ir.types import Scalar

from . import _sql_dates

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
    for name in ("RegexpReplace", "RegexpExtract", "SplitPart", "Pad", "Translate", "Initcap",
                 "Left", "Right", "Repeat", "Space", "RegexpSubstr", "Reverse", "Chr",
                 "SubstringIndex"):
        if getattr(sge, name, None) is not None:
            _STRING_NODE_TYPES.add(getattr(sge, name))
    if getattr(sge, "Replace", None) is not None:
        _STRING_NODE_TYPES.add(sge.Replace)


def _is_string_producing(node) -> bool:
    """Return True when a SQL expression node always produces a string value."""
    _init_string_types()
    if isinstance(node, (sge.Cast, sge.TryCast)) and _cast_target(node) not in _STRING_TYPES:
        return False                  # a cast to a number, whatever it casts
    if isinstance(node, (sge.Paren, sge.Cast, sge.TryCast)):
        return _is_string_producing(node.this)
    if isinstance(node, sge.Column) and _STRING_TENSORS.get() and \
            node.name in _STRING_TENSORS.get():
        return True
    if type(node) in _STRING_NODE_TYPES:
        return True
    if isinstance(node, sge.Bracket) and getattr(sge, "RegexpSplit", None) is not None \
            and isinstance(node.this, sge.RegexpSplit):
        return True
    if isinstance(node, sge.Anonymous):
        return (node.name or "").upper() in ("LOWER", "UPPER", "TRIM", "CONCAT", "CONCAT_WS",
                                             "SUBSTRING", "SUBSTR", "BTRIM")
    if getattr(sge, "Elt", None) is not None and isinstance(node, sge.Elt):
        return any(_is_string_producing(e) or _is_string_literal(e) for e in node.expressions)
    if getattr(sge, "ConcatWs", None) is not None and isinstance(node, sge.ConcatWs):
        return True
    return False


# The columns (by name) known to hold strings while a statement is converted:
# string model inputs, and the string columns earlier statements made.
_STRING_TENSORS: "ContextVar[frozenset]" = ContextVar("_STRING_TENSORS", default=frozenset())

_STRING_TYPES = {"STRING", "VARCHAR", "CHAR", "TEXT"}


def _cast_target(node) -> str:
    target = getattr(getattr(node, "to", None), "this", None)
    return getattr(target, "name", str(target or "")).upper()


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


# The spec's null in a float column (CASE without ELSE gives it too).
_NULL = Expression.from_literal(Scalar.float(float("nan")))


def _string_null() -> Expression:
    """A null string: the format has no null literal, and nullif gives one."""
    return _fn("nullif", Expression.from_literal(Scalar.string("")),
               Expression.from_literal(Scalar.string("")))


def _null_in_string_context(node) -> bool:
    """Whether a NULL literal stands beside strings: CASE / IF values, or the
    other arguments of the call it is one of."""
    p = node.parent
    if p is None:
        return False
    if isinstance(p, sge.If) and isinstance(p.parent, sge.Case):
        p = p.parent
    if isinstance(p, sge.Case):
        vals = [w.args.get("true") for w in p.args.get("ifs", [])] + [p.args.get("default")]
    elif isinstance(p, sge.If):
        vals = [p.args.get("true"), p.args.get("false")]
    else:
        vals = list(p.iter_expressions())
    return any(v is not None and v is not node and
               (_is_string_producing(v) or _is_string_literal(v)) for v in vals)


def _spark_number(text: str) -> Expression:
    """A string literal as Spark reads it where a number is compared with it
    (a double): the code points up to U+0020 around it left out, null when it
    is not a number."""
    import re as _re
    t = text.strip("".join(chr(c) for c in range(0x21)))
    if _re.fullmatch(_SPARK_DOUBLE, t):
        return Expression.from_literal(Scalar.float(float(t.rstrip("fFdD"))))
    if _sql_dates.ANSI.get():
        raise NotImplementedError(
            f"a number compared with {text!r}, which is not one: Spark's ANSI mode raises "
            "for every row")
    return _NULL


def _compared_literal(node, other) -> "Expression | None":
    """A string literal compared with a number is that number (Spark casts the
    string); None when the comparison is not one."""
    numeric = _sql_dates.number_type(other) is not None or (
        isinstance(other, sge.Literal) and other.is_number)       # a DECIMAL literal too
    if _is_string_literal(node) and numeric:
        return _spark_number(node.this)
    return None


def _parse(stmt: str):
    """A statement's tree; a raw string (r'\\d+') is the string it spells,
    backslashes included."""
    ast = sqlglot.parse_one(stmt, dialect="spark")
    return ast.transform(lambda n: sge.Literal.string(n.this)
                         if type(n).__name__ == "RawString" else n)


def _bool(v: bool) -> Expression:
    return Expression.from_literal(Scalar.bool(v))


def _is_string_literal(node) -> bool:
    return isinstance(node, sge.Literal) and node.is_string


def _spark_if(cond: Expression, then: Expression, else_: Expression) -> Expression:
    """Spark's IF takes the else branch for a null condition, as case_when
    does (omle.functions 0.3); the spec's if gives null there."""
    return _fn("case_when", cond, then, else_)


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


# ── CAST of a string to a number, as Spark parses it ──────────────────────────

# Spark trims these from a string it casts: code points up to U+0020, and for
# the integer types and BOOLEAN also U+007F (UTF8String.trimAll); a double's
# (Java's Double.parseDouble) only the first.
_TRIM_ALL = "^[\x00- \x7f]+|[\x00- \x7f]+$"
_TRIM = "^[\x00- ]+|[\x00- ]+$"
# CAST to an integer type (ANSI mode off) takes a decimal and truncates it;
# TRY_CAST, and CAST with ANSI mode on, digits only.
_SPARK_INT = r"^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)$"
_SPARK_INT_STRICT = r"^[+-]?[0-9]+$"
# Java's decimal floating-point literal, with its optional f or d suffix.
_SPARK_DOUBLE = r"^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?[fFdD]?$"
_INT_RANGES = {
    "TINYINT": (-2**7, 2**7 - 1), "BYTE": (-2**7, 2**7 - 1),
    "SMALLINT": (-2**15, 2**15 - 1), "SHORT": (-2**15, 2**15 - 1),
    "INT": (-2**31, 2**31 - 1), "INTEGER": (-2**31, 2**31 - 1),
    "BIGINT": (-2**63, 2**63 - 1), "LONG": (-2**63, 2**63 - 1),
}
_SPARK_TRUE = ("t", "true", "y", "yes", "1")
_SPARK_FALSE = ("f", "false", "n", "no", "0")


def _str(v: str) -> Expression:
    return Expression.from_literal(Scalar.string(v))


def _spark_string_cast(s: Expression, target: str, try_cast: bool, node) -> Expression:
    """Spark's CAST (ANSI mode off) or TRY_CAST of the string s to target:
    null where Spark's is null, and where ANSI mode would raise.

    A string Spark reads as NaN is null here, the spec having no NaN apart
    from null; a hexadecimal floating-point string (0x1p3) is null too. A
    BIGINT beyond 2^53 is not exact, the spec's numbers being doubles.
    """
    if target in _INT_RANGES:
        t = _fn("regex_replace", s, _str(_TRIM_ALL), _str(""))
        lo, hi = _INT_RANGES[target]
        v = _fn("cast", t, _str("INT64"))           # parsed, truncated toward zero
        in_range = _fn("and", _fn("greater_or_equal", v, _num(float(lo))),
                       _fn("less_or_equal", v, _num(float(hi))))
        syntax = _SPARK_INT_STRICT if try_cast else _SPARK_INT
        return _fn("if", _fn("regex_matches", t, _str(syntax)),
                   _fn("if", in_range, v, _NULL), _NULL)
    if target in ("DOUBLE", "FLOAT", "REAL"):
        t = _fn("regex_replace", s, _str(_TRIM), _str(""))
        v = _fn("cast", _fn("regex_replace", t, _str("[fFdD]$"), _str("")), _str("FLOAT64"))
        inf = float("inf")
        v = _fn("if", _fn("regex_matches", t, _str(_SPARK_DOUBLE)), v,
                _fn("if", _fn("regex_matches", t, _str(r"(?i)^\+?inf(inity)?$")), _num(inf),
                    _fn("if", _fn("regex_matches", t, _str(r"(?i)^-inf(inity)?$")), _num(-inf),
                        _NULL)))
        return v if target == "DOUBLE" else _fn("cast", v, _str("FLOAT32"))
    if target == "BOOLEAN":
        t = _fn("lower", _fn("regex_replace", s, _str(_TRIM_ALL), _str("")))
        return _fn("if", _fn("in", t, *map(_str, _SPARK_TRUE)), _bool(True),
                   _fn("if", _fn("in", t, *map(_str, _SPARK_FALSE)), _bool(False), _NULL))
    raise NotImplementedError(f"CAST of a string to {target}: {node.sql()!r}")


# ── Spark's string and regular-expression functions (omle.functions 0.3) ────

# Java's . : anything but a line terminator (\n \r U+0085 U+2028 U+2029); the
# dialect's . leaves out \n alone.
_JAVA_DOT = "[^\\n\\r\u0085\u2028\u2029]"
# Java's \v: vertical whitespace; the dialect has no \v.
_JAVA_VERTICAL = "[\\n\u000b\\f\\r\u0085\u2028\u2029]"


def java_pattern(pattern: str) -> str:
    """A Java (Spark) regular expression in the OMLE dialect, or
    NotImplementedError naming what it cannot say.

    Java's . and \v mean more than the dialect's, and are spelled out; its
    leading inline flags map to the dialect's: (?i) case-insensitive, (?U)
    Unicode classes (the dialect's (?u)); Java's (?u) only widens (?i)'s
    folding to Unicode, which the dialect's (?i) already is. What is left must
    be in the dialect (omle's _regex checks it).
    """
    from omle._regex import RegexError, check
    flags, i = "", 0
    import re as _re
    lead = _re.match(r"\(\?([iuU]+)\)", pattern)
    if lead:
        letters = lead.group(1)
        flags = ("i" if "i" in letters else "") + ("u" if "U" in letters else "")
        i = lead.end()
    out, in_class = [], False
    while i < len(pattern):
        c = pattern[i]
        if c == "\\" and i + 1 < len(pattern):
            nxt = pattern[i + 1]
            out.append(_JAVA_VERTICAL if nxt == "v" and not in_class else c + nxt)
            i += 2
            continue
        if in_class:
            if c == "]":
                in_class = False
        elif c == "[":
            in_class = True
            # a ] right after [ or [^ is a member in Java
            j = i + 1 + (pattern[i + 1:i + 2] == "^")
            if pattern[j:j + 1] == "]":
                out.append(pattern[i:j] + "\\]")
                i = j + 1
                continue
        elif c == ".":
            out.append(_JAVA_DOT)
            i += 1
            continue
        out.append(c)
        i += 1
    result = (f"(?{flags})" if flags else "") + "".join(out)
    try:
        check(result)
    except RegexError as e:
        raise NotImplementedError(f"Spark regular expression {pattern!r}: {e}; the OMLE "
                                  "dialect has no counterpart") from e
    return result


def java_replacement(rep: str) -> str:
    """A Java replacement string (Spark's REGEXP_REPLACE) in the dialect's
    form: $n stays; \\x is x, a $ written \\$ becomes $$; ${name} has none."""
    out, i = [], 0
    while i < len(rep):
        c = rep[i]
        if c == "\\" and i + 1 < len(rep):
            out.append("$$" if rep[i + 1] == "$" else rep[i + 1])
            i += 2
        elif c == "$" and rep[i + 1:i + 2] == "{":
            raise NotImplementedError(f"REGEXP_REPLACE with a named group {rep!r}")
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _escape_literal(text: str) -> str:
    """A literal string as a dialect pattern that matches it."""
    return "".join("\\" + c if c in "\\.^$|?*+()[]{}/" else
                   {"\t": "\\t", "\n": "\\n", "\r": "\\r", "\f": "\\f"}.get(c, c) for c in text)


def _like_pattern(pattern: str, escape: str) -> str:
    """A LIKE pattern with another escape character rewritten to \\."""
    out, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        if c == escape and i + 1 < len(pattern):
            out.append("\\" + pattern[i + 1])
            i += 2
            continue
        out.append("\\\\" if c == "\\" else c)
        i += 1
    return "".join(out)


def _literal_str(node):
    return node.this if isinstance(node, sge.Literal) and node.is_string else None


def _string_function(node, col_to_tensor):
    """The omle.functions expression of one of Spark's string and regex
    functions, or None for any other node."""
    def b(n):
        return _build_expr(n, col_to_tensor)

    def pattern_arg(n, what):
        lit = _literal_str(n)
        if lit is None:
            raise NotImplementedError(f"{what} with a pattern that is not a literal: {node.sql()!r}")
        return Expression.from_literal(Scalar.string(java_pattern(lit)))

    g = lambda name: getattr(sge, name, None)  # noqa: E731 - sqlglot versions differ
    if isinstance(node, sge.Trim) and node.args.get("position"):
        pos = str(node.args["position"]).upper()
        return _fn({"LEADING": "ltrim", "TRAILING": "rtrim"}.get(pos, "trim"), b(node.this))
    if g("RegexpLike") and isinstance(node, sge.RegexpLike):
        return _fn("regex_matches", b(node.this), pattern_arg(node.expression, "RLIKE"))
    if g("RegexpReplace") and isinstance(node, sge.RegexpReplace):
        rep = _literal_str(node.args.get("replacement"))
        if rep is None:
            raise NotImplementedError(f"REGEXP_REPLACE with a replacement that is not a literal: "
                                      f"{node.sql()!r}")
        return _fn("regex_replace", b(node.this), pattern_arg(node.expression, "REGEXP_REPLACE"),
                   Expression.from_literal(Scalar.string(java_replacement(rep))))
    if g("RegexpExtract") and isinstance(node, sge.RegexpExtract):
        group = _int_literal(node.args.get("group")) if node.args.get("group") is not None else 1
        if group is None:
            raise NotImplementedError(f"REGEXP_EXTRACT with a group that is not a literal: "
                                      f"{node.sql()!r}")
        return _fn("regex_extract", b(node.this), pattern_arg(node.expression, "REGEXP_EXTRACT"),
                   Expression.from_literal(Scalar.int(group)))
    if isinstance(node, sge.Bracket) and g("RegexpSplit") and isinstance(node.this, sge.RegexpSplit):
        split = node.this
        limit = split.args.get("limit")
        if limit is not None and _int_literal(limit) not in (-1, 0):
            raise NotImplementedError(f"SPLIT with a limit: {node.sql()!r}")
        if len(node.expressions) != 1:
            raise NotImplementedError(f"SPLIT(...)[...] with several indices: {node.sql()!r}")
        one_based = node.args.get("source_offset") == 1     # ELEMENT_AT
        k = _int_literal(node.expressions[0])
        x, p = b(split.this), pattern_arg(split.expression, "SPLIT")
        if k is not None:
            # [i] 0-based, a negative one null; ELEMENT_AT 1-based, a negative
            # one from the end, as regex_split_part's is.
            if one_based:
                if k == 0:
                    raise NotImplementedError("ELEMENT_AT with index 0 raises in Spark")
                k = k - 1 if k > 0 else k
            elif k < 0:
                return Expression.from_literal(Scalar.string(""))
            return _fn("regex_split_part", x, p, _num(k))
        idx = b(node.expressions[0])
        if one_based:
            idx = _fn("if", _fn("greater_than", idx, _num(0)), _fn("sub", idx, _num(1)), idx)
            return _fn("regex_split_part", x, p, idx)
        return _fn("if", _fn("less_than", idx, _num(0)), Expression.from_literal(Scalar.string("")),
                   _fn("regex_split_part", x, p, idx))
    if g("SplitPart") and isinstance(node, sge.SplitPart):
        delim = _literal_str(node.args.get("delimiter"))
        k = _int_literal(node.args.get("part_index"))
        if delim is None or k is None:
            raise NotImplementedError(f"SPLIT_PART needs a literal delimiter and part: "
                                      f"{node.sql()!r}")
        if k == 0:
            raise NotImplementedError("SPLIT_PART with part 0 raises in Spark")
        x = b(node.this)
        if delim == "":       # Spark does not split: the string is part 1 (and -1)
            return x if k in (1, -1) else Expression.from_literal(Scalar.string(""))
        return _fn("regex_split_part", x, Expression.from_literal(Scalar.string(_escape_literal(delim))),
                   _num(k - 1 if k > 0 else k))
    if isinstance(node, (sge.Like, g("ILike") or sge.Like)) and type(node).__name__ in ("Like", "ILike"):
        x, p = b(node.this), b(node.expression)
        if type(node).__name__ == "ILike":
            x, p = _fn("lower", x), _fn("lower", p)
        expr = _fn("like", x, p)
        return _fn("not", expr) if node.args.get("negate") else expr
    if g("Escape") and isinstance(node, sge.Escape) and type(node.this).__name__ in ("Like", "ILike"):
        inner, esc = node.this, _literal_str(node.expression)
        pat = _literal_str(inner.expression)
        if esc is None or pat is None or len(esc) != 1:
            raise NotImplementedError(f"LIKE ... ESCAPE needs a literal pattern and one escape "
                                      f"character: {node.sql()!r}")
        x = b(inner.this)
        p = Expression.from_literal(Scalar.string(_like_pattern(pat, esc)))
        if type(inner).__name__ == "ILike":
            x, p = _fn("lower", x), _fn("lower", p)
        expr = _fn("like", x, p)
        return _fn("not", expr) if inner.args.get("negate") else expr
    if g("Pad") and isinstance(node, sge.Pad):
        fill = node.args.get("fill_pattern")
        return _fn("lpad" if node.args.get("is_left") else "rpad", b(node.this),
                   b(node.expression), b(fill) if fill is not None
                   else Expression.from_literal(Scalar.string(" ")))
    if g("StrPosition") and isinstance(node, sge.StrPosition):
        # INSTR(s, sub) and LOCATE(sub, s[, pos]): 1-based, 0 when not found
        # (and for a pos below 1).
        x, sub = b(node.this), b(node.args["substr"])
        pos = node.args.get("position")
        if pos is None:
            return _fn("add", _fn("find", x, sub, _num(0)), _num(1))
        pe = b(pos)
        return _fn("if", _fn("less_than", pe, _num(1)), _num(0),
                   _fn("add", _fn("find", x, sub, _fn("sub", pe, _num(1))), _num(1)))
    for name, fn in (("StartsWith", "starts_with"), ("EndsWith", "ends_with"),
                     ("Contains", "contains")):
        if g(name) and isinstance(node, g(name)):
            return _fn(fn, b(node.this), b(node.expression))
    if g("Translate") and isinstance(node, sge.Translate):
        return _fn("translate", b(node.this), b(node.args["from_"]), b(node.args["to"]))
    if g("Initcap") and isinstance(node, sge.Initcap):
        delim = node.args.get("expression")
        if delim is not None and _literal_str(delim) not in (None, " "):
            raise NotImplementedError(f"INITCAP with other delimiters: {node.sql()!r}")
        return _fn("initcap", b(node.this))
    return None


# ── Expression builder ─────────────────────────────────────────────────────────

def _zero_divisor(dividend: Expression, divisor: Expression) -> Expression:
    """Where Spark's ANSI mode raises "division by zero": a zero divisor and a
    dividend that is not null (NULL / 0 is null)."""
    return _fn("and", _fn("equal", divisor, _num(0)), _fn("not", _fn("is_missing", dividend)))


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

    # TRUE / FALSE, and NULL: a number's null, or a string's beside strings.
    if isinstance(node, sge.Boolean):
        return _bool(bool(node.this))
    if isinstance(node, sge.Null):
        return _string_null() if _null_in_string_context(node) else _NULL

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
        target = _cast_target(node)
        dated = _sql_dates.cast(node, inner, target, lambda n: _build_expr(n, col_to_tensor))
        is_try = isinstance(node, sge.TryCast) and bool(node.args.get("safe"))  # TRY_CAST
        if dated is not None:
            if not is_try and _sql_dates.kind(node.this) == "S":
                return _sql_dates.ansi_raises(inner, dated, f"CAST to {target}")
            return dated
        text = _is_string_producing(node.this) or _is_string_literal(node.this)
        if target in _STRING_TYPES and text:
            return inner                              # a string already
        if target in _STRING_TYPES and not text:
            # Spark writes a number by its SQL type: a DOUBLE or FLOAT as Java
            # does (1.0, 1.0E7), an integer plainly.
            numeric = _sql_dates.number_type(node.this)
            if numeric in ("double", "float"):
                return _fn("number_to_string", inner, _str(f"java_{numeric}"))
            if numeric == "int":
                return _fn("cast", inner, _str("STRING"))
            raise NotImplementedError(
                f"CAST of a number to a string: {node.sql()!r}. Spark writes it by its SQL "
                "type, which is not known here (a DECIMAL, or a column of no known type): "
                "name its columns' types in column_types (or convert with "
                "from_spark_live(dataset=...)), or if it holds strings, as 'string'")
        if target not in _STRING_TYPES and text:
            # ANSI mode reads integers as TRY_CAST does (digits only), and
            # raises where a CAST gives null.
            cast = _spark_string_cast(inner, target, is_try or _sql_dates.ANSI.get(), node)
            return cast if is_try else _sql_dates.ansi_raises(inner, cast, f"CAST to {target}")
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
        if isinstance(lit, sge.Literal) and lit.is_number:
            scale = Expression.from_literal(Scalar.float(10.0 ** (sign * int(lit.this))))
        else:
            # A constant expression as the scale (Spark allows no column):
            # 10^d, d truncated to an integer as Spark reads an INT scale.
            d_expr = _build_expr(d, col_to_tensor)
            d_int = _fn("mul", _fn("sign", d_expr), _fn("floor", _fn("abs", d_expr)))
            scale = _fn("pow", _num(10.0), d_int)
        return Expression.from_apply(
            "omle.functions.div",
            Expression.from_apply(fn, Expression.from_apply("omle.functions.mul", inner, scale)),
            scale)

    # CEIL(x, d) / FLOOR(x, d): at d decimal places, as ROUND's scale.
    if isinstance(node, (sge.Ceil, sge.Floor)) and node.args.get("decimals") is not None:
        fn = "ceil" if isinstance(node, sge.Ceil) else "floor"
        d = node.args["decimals"]
        inner = _build_expr(node.this, col_to_tensor)
        sign = -1 if isinstance(d, sge.Neg) else 1
        lit = d.this if isinstance(d, sge.Neg) else d
        if isinstance(lit, sge.Literal) and lit.is_number:
            scale = _num(10.0 ** (sign * int(lit.this)))
        else:
            d_expr = _build_expr(d, col_to_tensor)
            scale = _fn("pow", _num(10.0),
                        _fn("mul", _fn("sign", d_expr), _fn("floor", _fn("abs", d_expr))))
        return _fn("div", _fn(fn, _fn("mul", inner, scale)), scale)

    _init_maps()
    dated = _sql_dates.date_function(node, lambda n: _build_expr(n, col_to_tensor),
                                     _BINARY_OP_MAP)
    if dated is not None:
        return dated
    string_fn = _string_function(node, col_to_tensor)
    if string_fn is not None:
        return string_fn

    # Binary operators (all use .this and .expression)
    if type(node) in _BINARY_OP_MAP:
        fn    = _BINARY_OP_MAP[type(node)]
        comparison = isinstance(node, (sge.EQ, sge.NEQ, sge.LT, sge.LTE, sge.GT, sge.GTE))
        left  = (comparison and _compared_literal(node.this, node.expression)) or \
            _build_expr(node.this, col_to_tensor)
        right = (comparison and _compared_literal(node.expression, node.this)) or \
            _build_expr(node.expression, col_to_tensor)
        result = Expression.from_apply(fn, left, right)
        if _sql_dates.ANSI.get() and isinstance(node, (sge.Div, sge.Mod)):
            # ANSI mode raises on a zero divisor, where it is otherwise null
            # (a null dividend is still null).
            return _fn("error_if", _zero_divisor(left, right),
                       _str("division by zero (Spark's ANSI mode raises)"), result)
        return result

    # Unary operators / single-arg functions (all use .this)
    if type(node) in _UNARY_FN_MAP:
        fn    = _UNARY_FN_MAP[type(node)]
        inner = _build_expr(node.this, col_to_tensor)
        return Expression.from_apply(fn, inner)

    # LOG(base, x): Spark's ln(x) / ln(base) (StrictMath), also for bases 2
    # and 10, and null where either is <= 0. (LOG(x) alone is ln, above.)
    if isinstance(node, sge.Log) and node.expression is not None:
        base = _build_expr(node.this, col_to_tensor)
        value = _build_expr(node.expression, col_to_tensor)
        # Base 1: ln(x) / 0, which Spark's double division makes +-inf (NaN
        # for x = 1); the spec's div gives null there, so it is spelled out.
        ln_x = _fn("log", value)
        quotient = _fn("if", _fn("equal", base, _num(1)),
                       _fn("mul", _fn("sign", ln_x), _num(float("inf"))),
                       _fn("div", ln_x, _fn("log", base)))
        return _fn("if", _fn("or", _fn("less_or_equal", base, _num(0)),
                             _fn("less_or_equal", value, _num(0))),
                   _NULL, quotient)
    if isinstance(node, sge.Log):
        return _fn("log", _build_expr(node.this, col_to_tensor))

    # a <=> b: true when both are null, false when one is, else a = b.
    equal_null = getattr(sge, "EqualNull", None)
    if isinstance(node, sge.NullSafeEQ) or (equal_null and isinstance(node, equal_null)):
        left = _compared_literal(node.this, node.expression) or \
            _build_expr(node.this, col_to_tensor)
        right = _compared_literal(node.expression, node.this) or \
            _build_expr(node.expression, col_to_tensor)
        return _fn("if", _fn("is_missing", left), _fn("is_missing", right),
                   _fn("if", _fn("is_missing", right), _bool(False), _fn("equal", left, right)))

    # NVL2(a, b, c): c where a is null, else b.
    nvl2 = getattr(sge, "Nvl2", None)
    if nvl2 and isinstance(node, nvl2):
        return _fn("if", _fn("is_missing", _build_expr(node.this, col_to_tensor)),
                   _build_expr(node.args["false"], col_to_tensor),
                   _build_expr(node.args["true"], col_to_tensor))

    # NULLIF(a, b): null where a = b, else a. Numeric only: the spec's null in
    # a float column is NaN, and a string column has no null literal.
    nullif = getattr(sge, "Nullif", None)
    if nullif and isinstance(node, nullif):
        if _is_string_producing(node.this) or _is_string_literal(node.this):
            raise NotImplementedError(f"NULLIF of strings: {node.sql()!r}")
        return _fn("nullif", _build_expr(node.this, col_to_tensor),
                   _build_expr(node.expression, col_to_tensor))

    # CONCAT_WS(sep, a, b, ...): the non-null arguments joined by sep; nulls
    # are skipped, all null is ''. Each part is sep + a, the first sep cut off.
    concat_ws = getattr(sge, "ConcatWs", None)
    if concat_ws and isinstance(node, concat_ws):
        sep_node, *parts = node.expressions
        if not (isinstance(sep_node, sge.Literal) and sep_node.is_string):
            raise NotImplementedError(f"CONCAT_WS with a non-literal separator: {node.sql()!r}")
        sep = Expression.from_literal(Scalar.string(sep_node.this))
        joined = None
        for part in parts:
            x = _build_expr(part, col_to_tensor)
            piece = _fn("if", _fn("is_missing", x), Expression.from_literal(Scalar.string("")),
                        _fn("concat", sep, x))
            joined = piece if joined is None else _fn("concat", joined, piece)
        if joined is None:
            return Expression.from_literal(Scalar.string(""))
        return _fn("substring", joined, _num(len(sep_node.this)), _fn("length", joined))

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

    # CASE WHEN c1 THEN v1 ... [ELSE d] END → case_when(c1, v1, ..., d): a null
    # condition is not true, as in Spark. Without ELSE the default is null.
    if isinstance(node, sge.Case):
        branches = node.args.get("ifs", [])
        default  = node.args.get("default")
        if not branches:
            raise NotImplementedError("CASE with no WHEN branches cannot be converted")
        args = []
        for w in branches:
            args += [_build_expr(w.this, col_to_tensor), _build_expr(w.args["true"], col_to_tensor)]
        args.append(_build_expr(default, col_to_tensor) if default is not None else _NULL)
        return _fn("case_when", *args)

    # x BETWEEN lo AND hi: x >= lo AND x <= hi, three-valued, as in Spark.
    if isinstance(node, sge.Between):
        return _fn("between", _build_expr(node.this, col_to_tensor),
                   _build_expr(node.args["low"], col_to_tensor),
                   _build_expr(node.args["high"], col_to_tensor))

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

    # GREATEST / LEAST: nulls skipped, null only when every argument is, as in
    # Spark (a fold of max / min gave null for one null argument). The spec's
    # null in a float column is NaN, which Spark ranks above every number: a
    # NaN input is skipped instead (docs/spark.md).
    greatest, least = getattr(sge, "Greatest", None), getattr(sge, "Least", None)
    if (greatest and isinstance(node, greatest)) or (least and isinstance(node, least)):
        exprs = [_build_expr(a, col_to_tensor) for a in [node.this, *node.expressions]]
        return _fn("greatest" if greatest and isinstance(node, greatest) else "least", *exprs)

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

    more = _more_functions(node, col_to_tensor)
    if more is not None:
        return more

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
        result = Expression.from_apply(mapped, *args)
        if fn_upper == "MOD" and len(args) == 2 and _sql_dates.ANSI.get():
            return _fn("error_if", _zero_divisor(args[0], args[1]),
                       _str("division by zero (Spark's ANSI mode raises)"), result)
        return result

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
    ast = _parse(stmt)
    if not isinstance(ast, sge.Select):
        return [], []
    reads: dict[str, bool] = {}
    creates: list[str] = []
    for sel in ast.expressions:
        if isinstance(sel, sge.Alias):
            creates.append(sel.alias)
        for col in sel.find_all(sge.Column):
            child, parent = col, col.parent
            while isinstance(parent, sge.Paren):
                child, parent = parent, parent.parent
            text = _string_argument(parent, child) or (
                isinstance(parent, (sge.EQ, sge.NEQ, sge.In)) and any(
                    isinstance(x, sge.Literal) and x.is_string for x in parent.find_all(sge.Literal)))
            reads[col.name] = reads.get(col.name, False) or bool(text)
    return list(reads.items()), creates


# The arguments each function reads as strings (the others are numbers: a
# SUBSTRING's start, an LPAD's length, a LOCATE's position).
_STRING_ARGUMENTS = {
    "Lower": {"this"}, "Upper": {"this"}, "Trim": {"this"}, "Initcap": {"this"},
    "Length": {"this"}, "Substring": {"this"}, "Concat": {"expressions"},
    "ConcatWs": {"expressions"}, "Replace": {"this", "expression", "replacement"},
    "RegexpReplace": {"this", "expression", "replacement"},
    "RegexpExtract": {"this", "expression"}, "RegexpLike": {"this", "expression"},
    "RegexpSplit": {"this", "expression"}, "Like": {"this", "expression"},
    "ILike": {"this", "expression"}, "SplitPart": {"this", "delimiter"},
    "Pad": {"this", "fill_pattern"}, "StrPosition": {"this", "substr"},
    "StartsWith": {"this", "expression"}, "EndsWith": {"this", "expression"},
    "Contains": {"this", "expression"}, "Translate": {"this", "from_", "to"},
}


def _string_argument(parent, child) -> bool:
    """Whether a function reads its argument *child* as a string."""
    if isinstance(parent, sge.Anonymous):
        name = (parent.name or "").upper()
        if name in ("SUBSTRING", "SUBSTR"):
            return bool(parent.expressions) and parent.expressions[0] is child
        return name in ("LOWER", "UPPER", "TRIM", "CONCAT", "CONCAT_WS")
    if type(parent).__name__ in ("TsOrDsToDate", "StrToUnix") and parent.args.get("format") \
            is not None and child.arg_key == "this" and type(parent).__name__ != "StrToUnix":
        return True                                  # TO_DATE(s, pattern) parses a string
    if type(parent).__name__ == "StrToTime":         # TO_TIMESTAMP(s, pattern)
        return child.arg_key == "this"
    return child.arg_key in _STRING_ARGUMENTS.get(type(parent).__name__, ())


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

    ast = _parse(stmt)
    if not isinstance(ast, sge.Select):
        raise ValueError(
            f"SQLTransformer statement must be a SELECT query, got: {type(ast).__name__!r}"
        )
    known = getattr(builder, "string_tensors", set())
    temporal = getattr(builder, "temporal_tensors", {})
    tokens = [
        (_STRING_TENSORS, _STRING_TENSORS.set(frozenset(
            {c for c, t in col_to_tensor.items() if t in known} |
            {t for t in known if t not in col_to_tensor}))),
        (_sql_dates.TEMPORAL_COLUMNS, _sql_dates.TEMPORAL_COLUMNS.set(
            {**{t: k for t, k in temporal.items() if t not in col_to_tensor},
             **{c: temporal[t] for c, t in col_to_tensor.items() if t in temporal}})),
        (_sql_dates.TIME_ZONE, _sql_dates.TIME_ZONE.set(getattr(builder, "time_zone", None))),
        (_sql_dates.SESSION_ZONE, _sql_dates.SESSION_ZONE.set(
            getattr(builder, "session_zone", None))),
        (_sql_dates.ANSI, _sql_dates.ANSI.set(bool(getattr(builder, "ansi", False)))),
        (_sql_dates.COLUMN_TYPES, _sql_dates.COLUMN_TYPES.set(
            getattr(builder, "column_types", None))),
    ]
    try:
        return _apply_select(ast, col_to_tensor, prefix, builder)
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def _apply_select(ast, col_to_tensor, prefix, builder) -> dict:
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
                _computed_column(inner, alias_name, col_to_tensor, new_col_to_tensor, prefix,
                                 builder)
                output_cols.append(alias_name)

        elif isinstance(sel_expr, sge.Column):
            # SELECT col (no alias) — pass through unchanged
            col_name = sel_expr.name
            output_cols.append(col_name)

        else:
            # A computed expression without an alias: Spark names it, by rules
            # of its own (from_spark_live asks Spark, builder.sql_names).
            name = (getattr(builder, "sql_names", None) or {}).get(sel_expr.sql(dialect="spark"))
            if name is None:
                raise NotImplementedError(
                    f"Computed expression without an alias in SELECT: {sel_expr.sql()!r}. Spark "
                    "names it by rules of its own, which only a running Spark can tell: give it "
                    "an alias ('expr AS name'), or convert the live model with from_spark_live.")
            _computed_column(sel_expr, name, col_to_tensor, new_col_to_tensor, prefix, builder)
            output_cols.append(name)

    # For non-star queries, restrict the mapping to only the selected columns
    if not has_star:
        new_col_to_tensor = {
            name: new_col_to_tensor[name]
            for name in output_cols
            if name in new_col_to_tensor
        }

    return new_col_to_tensor


def _computed_column(inner, alias_name, col_to_tensor, new_col_to_tensor, prefix, builder):
    """A computed SELECT item as a Derive node giving the column alias_name."""
    # Computed expression → Derive node
    ir_expr = _build_expr(inner, col_to_tensor)
    col_refs      = _collect_column_refs(inner)
    input_tensors = [col_to_tensor.get(c, c) for c in col_refs]
    node_name = builder.unique_name(f"{prefix}_{alias_name}")
    builder.require_namespace("omle.core")
    kind = _sql_dates.kind(inner)
    out_dtype = (
        omle.DataType.DATE if kind == "D"
        else omle.DataType.TIMESTAMP if kind == "T"
        else omle.DataType.STRING if _is_string_producing(inner)
        else omle.DataType.FLOAT64
    )
    if kind in ("D", "T") and hasattr(builder, "temporal_tensors"):
        builder.temporal_tensors[alias_name] = kind
    out_type = omle.TensorType(dtype=out_dtype, shape=[-1])
    if out_dtype == omle.DataType.STRING and hasattr(builder, "string_tensors"):
        builder.string_tensors.add(alias_name)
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


# ── More of Spark's functions, in the ones above ───────────────────────────────

# DATE_PART / DATEPART fields, by the function that gives each.
_DATE_PART_FIELDS = {
    **dict.fromkeys(("YEAR", "Y", "YEARS", "YR", "YRS"), "YEAR"),
    **dict.fromkeys(("QUARTER", "QTR"), "QUARTER"),
    **dict.fromkeys(("MONTH", "MON", "MONS", "MONTHS"), "MONTH"),
    **dict.fromkeys(("WEEK", "W", "WEEKS"), "WEEKOFYEAR"),
    **dict.fromkeys(("DAY", "D", "DAYS"), "DAY"),
    **dict.fromkeys(("DAYOFWEEK", "DOW"), "DAYOFWEEK"),
    "DOY": "DAYOFYEAR",
    **dict.fromkeys(("HOUR", "H", "HOURS", "HR", "HRS"), "HOUR"),
    **dict.fromkeys(("MINUTE", "M", "MIN", "MINS", "MINUTES"), "MINUTE"),
}


def _regex_class(chars: str) -> str:
    """chars as a character class of the OMLE regular-expression dialect."""
    return "[" + "".join("\\" + c if c in "]\\^-[" else c for c in chars) + "]"


def _more_functions(node, col_to_tensor) -> "Expression | None":
    """Spark functions written in the format's functions: aliases, try_*
    arithmetic, constants, string and date helpers. None for any other node."""
    import math as _math

    def b(n):
        return _build_expr(n, col_to_tensor)

    def is_(cls_name):
        cls = getattr(sge, cls_name, None)      # sqlglot versions differ
        return cls is not None and isinstance(node, cls)

    name = (node.name or "").upper() if isinstance(node, sge.Anonymous) else ""
    args = list(node.expressions) if isinstance(node, sge.Anonymous) else []

    # Aliases
    if name == "ISNULL" and len(args) == 1:
        return _fn("is_missing", b(args[0]))
    if name == "ISNOTNULL" and len(args) == 1:
        return _fn("is_not_missing", b(args[0]))
    if name == "ZEROIFNULL" and len(args) == 1:
        return _fn("coalesce", b(args[0]), _num(0))
    if name == "NULLIFZERO" and len(args) == 1:
        return _fn("nullif", b(args[0]), _num(0))
    if name == "REGEXP" and len(args) == 2:
        return b(sge.RegexpLike(this=args[0], expression=args[1]))
    if is_("Nanvl"):
        raise NotImplementedError(
            f"NANVL: {node.sql()!r}. Spark gives y for a NaN x and null for a null one; the "
            "format has one value for both, so it cannot tell which to give")

    # Arithmetic: x DIV y truncates toward zero, null for a zero divisor;
    # PMOD is never negative for a positive divisor; the try_ forms never
    # raise (ANSI mode's errors are the plain operators').
    if is_("IntDiv"):
        x, y = b(node.this), b(node.expression)
        q = _fn("div", x, y)
        result = _fn("mul", _fn("sign", q), _fn("floor", _fn("abs", q)))
        if _sql_dates.ANSI.get():
            return _fn("error_if", _zero_divisor(x, y),
                       _str("division by zero (Spark's ANSI mode raises)"), result)
        return result
    if name == "PMOD" and len(args) == 2:
        a, n = b(args[0]), b(args[1])
        r = _fn("mod", a, n)
        return _fn("if", _fn("less_than", r, _num(0)), _fn("mod", _fn("add", r, n), n), r)
    for cls_name, fn in (("SafeAdd", "add"), ("SafeSubtract", "sub"), ("SafeMultiply", "mul"),
                         ("SafeDivide", "div")):
        if is_(cls_name):
            return _fn(fn, b(node.this), b(node.expression))
    if name == "TRY_MOD" and len(args) == 2:
        return _fn("mod", b(args[0]), b(args[1]))

    # Constants and angle conversions (Java's Math.toDegrees / toRadians)
    if is_("Pi"):
        return _num(_math.pi)
    if name == "E" and not args:
        return _num(_math.e)
    # COT, SEC, CSC: 1 / tan, 1 / cos, 1 / sin, as Spark computes them.
    for cls_name, fn in (("Cot", "tan"), ("Sec", "cos"), ("Csc", "sin")):
        if is_(cls_name):
            return _fn("div", _num(1.0), _fn(fn, b(node.this)))
    if is_("Degrees"):
        return _fn("mul", b(node.this), _num(57.29577951308232))
    if is_("Radians"):
        return _fn("mul", b(node.this), _num(0.017453292519943295))

    # WIDTH_BUCKET(v, min, max, n): Spark's bucket of v among n equal ones;
    # 0 below them, n + 1 above, null for n <= 0 or min = max.
    if is_("WidthBucket"):
        v, lo, hi = b(node.this), b(node.args["min_value"]), b(node.args["max_value"])
        n = b(node.args["num_buckets"])
        up = _fn("add", _fn("floor", _fn("div", _fn("mul", n, _fn("sub", v, lo)),
                                          _fn("sub", hi, lo))), _num(1))
        down = _fn("add", _fn("floor", _fn("div", _fn("mul", n, _fn("sub", lo, v)),
                                            _fn("sub", lo, hi))), _num(1))
        n1 = _fn("add", n, _num(1))
        return _fn("case_when",
                   _fn("or", _fn("less_or_equal", n, _num(0)), _fn("equal", lo, hi)), _NULL,
                   _fn("less_than", lo, hi),
                   _fn("case_when", _fn("less_than", v, lo), _num(0),
                       _fn("greater_or_equal", v, hi), n1, up),
                   _fn("case_when", _fn("greater_than", v, lo), _num(0),
                       _fn("less_or_equal", v, hi), n1, down))

    # omle.functions 0.3's math. Spark's ASINH, ACOSH and ATANH are formulas
    # (StrictMath's log of x + sqrt(x^2 +- 1), and half the difference of two
    # log1p), which lose digits where the library functions do not: written
    # as Spark computes them, they agree with it.
    if is_("Atan2"):
        return _fn("atan2", b(node.this), b(node.expression))
    if is_("Cbrt"):
        return _fn("cbrt", b(node.this))
    if is_("Asinh"):
        x = b(node.this)
        formula = _fn("log", _fn("add", x, _fn("sqrt", _fn("add", _fn("mul", x, x), _num(1.0)))))
        return _fn("case_when", _fn("equal", x, _num(float("-inf"))), x, formula)
    if is_("Acosh"):
        x = b(node.this)
        return _fn("log", _fn("add", x, _fn("sqrt", _fn("sub", _fn("mul", x, x), _num(1.0)))))
    if is_("Atanh"):
        x = b(node.this)
        return _fn("mul", _num(0.5), _fn("sub", _fn("ln1p", x), _fn("ln1p", _fn("neg", x))))

    # omle.functions 0.3's strings, with Spark's conventions.
    if is_("Reverse"):
        return _fn("reverse", b(node.this))
    if is_("Ascii"):
        return _fn("ascii", b(node.this))
    if is_("Chr"):
        # Spark: '' for n < 0, else the character n mod 256.
        if len(node.expressions) != 1:
            raise NotImplementedError(f"CHR of several arguments: {node.sql()!r}")
        n = b(node.expressions[0])
        return _fn("case_when", _fn("less_than", n, _num(0)), _str(""),
                   _fn("chr", _fn("mod", n, _num(256))))
    if is_("SubstringIndex"):
        return _fn("substring_index", b(node.this), b(node.args["delimiter"]),
                   b(node.args["count"]))
    if is_("Levenshtein"):
        distance = _fn("levenshtein", b(node.this), b(node.expression))
        threshold = node.args.get("ins_cost")        # sqlglot's name for Spark's threshold
        if threshold is None:
            return distance
        return _fn("case_when", _fn("greater_than", distance, b(threshold)), _num(-1), distance)
    if is_("RegexpCount") or is_("RegexpInstr"):
        extra = [k for k, v in node.args.items() if v is not None and k not in ("this", "expression")]
        if extra:
            raise NotImplementedError(f"{node.sql()!r}: only the two-argument form converts")
        pat = _literal_str(node.expression)
        if pat is None:
            raise NotImplementedError(f"{node.sql()!r}: the pattern is not a literal")
        pattern = Expression.from_literal(Scalar.string(java_pattern(pat)))
        if is_("RegexpCount"):
            return _fn("regex_count", b(node.this), pattern)
        return _fn("add", _fn("regex_find", b(node.this), pattern), _num(1))   # 1-based, 0: none
    if name == "OCTET_LENGTH" and len(args) == 1:
        return _fn("octet_length", b(args[0]))
    if is_("BitLength"):
        return _fn("mul", _fn("octet_length", b(node.this)), _num(8))

    # Strings
    if is_("Left"):
        return _substring_call(node.this, sge.Literal.number(1), node.expression, col_to_tensor)
    if is_("Right"):
        n = node.expression
        sub = _substring_call(node.this, sge.Neg(this=n.copy()), None, col_to_tensor)
        return _fn("case_when", _fn("is_missing", b(node.this)), _string_null(),
                   _fn("less_or_equal", b(n), _num(0)), _str(""), sub)
    if is_("Repeat"):
        s_ = b(node.this)
        return _fn("rpad", _str(""), _fn("mul", _fn("length", s_), b(node.args["times"])), s_)
    if is_("Space"):
        return _fn("rpad", _str(""), b(node.this), _str(" "))
    if name == "BTRIM" and len(args) in (1, 2):
        if len(args) == 1:
            return _fn("trim", b(args[0]))
        chars = _literal_str(args[1])
        if chars is None:
            raise NotImplementedError(f"BTRIM with characters that are not a literal: {node.sql()!r}")
        if not chars:
            return b(args[0])
        cls = _regex_class(chars)
        return _fn("regex_replace", b(args[0]), _str(f"^{cls}+|{cls}+$"), _str(""))
    if is_("Elt"):
        k = b(node.this)
        parts = []
        for i, e in enumerate(node.expressions, start=1):
            parts += [_fn("equal", k, _num(i)), b(e)]
        return _fn("case_when", *parts, _string_null() if _is_string_producing(node) else _NULL)
    if is_("RegexpSubstr"):
        s_ = node.this
        found = b(sge.RegexpLike(this=s_.copy(), expression=node.expression.copy()))
        first = b(sge.RegexpExtract(this=s_.copy(), expression=node.expression.copy(),
                                    group=sge.Literal.number(0)))
        return _fn("case_when", found, first, _string_null())

    # Dates: DATE_PART's fields, and a date's number of days (its value).
    if name in ("DATE_PART", "DATEPART") and len(args) == 2:
        field = (_literal_str(args[0]) or "").upper()
        fn = _DATE_PART_FIELDS.get(field)
        if fn is None:
            raise NotImplementedError(f"{name} of the field {field!r}: {node.sql()!r}")
        call = sqlglot.parse_one(f"SELECT {fn}(__omle_arg__)", read="spark").expressions[0]
        call = call.transform(lambda n: args[1].copy()
                              if isinstance(n, sge.Column) and n.name == "__omle_arg__" else n)
        return b(call)
    if is_("UnixDate"):
        return b(node.this)
    return None
