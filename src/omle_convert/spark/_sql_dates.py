"""Spark SQL's date and time functions in omle.functions' (0.3): YEAR …
SECOND, DATE_ADD, ADD_MONTHS, DATEDIFF, MONTHS_BETWEEN, LAST_DAY, TRUNC,
DATE_TRUNC, MAKE_DATE, TO_DATE, TO_TIMESTAMP, the casts to and from DATE and
TIMESTAMP, UNIX_TIMESTAMP, UNIX_SECONDS, TIMESTAMP_SECONDS, and a date
compared with a string or moved by a number of days.

A DATE is days since 1970-01-01 and a TIMESTAMP milliseconds since the epoch
(Spark's microseconds are rounded down to a millisecond). Spark reads a
timestamp as a calendar date and time in its session time zone, which a saved
pipeline does not record: a function that does so needs the zone, UTC or a
fixed offset, given to the converter; a named zone with daylight saving is
refused.
"""

from __future__ import annotations

import re
from contextvars import ContextVar
from typing import Callable, Optional

try:
    import sqlglot.expressions as sge
except ImportError:  # sqlglot is needed for SQLTransformer alone
    sge = None
from omle.ir.expression import Expression
from omle.ir.types import Scalar

# Column name -> 'D' (a date column) or 'T' (a timestamp column) while a
# statement is converted; and the time zone the converter was given.
TEMPORAL_COLUMNS: "ContextVar[Optional[dict]]" = ContextVar("TEMPORAL_COLUMNS", default=None)
TIME_ZONE: "ContextVar[Optional[str]]" = ContextVar("TIME_ZONE", default=None)
# Input columns' Spark SQL types (simpleString), where known: a number's type
# decides how CAST(x AS STRING) writes it.
COLUMN_TYPES: "ContextVar[Optional[dict]]" = ContextVar("COLUMN_TYPES", default=None)

# Whether Spark's ANSI mode is on (spark.sql.ansi.enabled): a malformed cast
# or a division by zero raises, where ANSI mode off gives null.
ANSI: "ContextVar[bool]" = ContextVar("ANSI", default=False)

# The zone Spark's session had, when it was one the spec cannot read (named),
# for the error message.
SESSION_ZONE: "ContextVar[Optional[str]]" = ContextVar("SESSION_ZONE", default=None)

_UTC_NAMES = {"UTC", "ETC/UTC", "GMT", "ETC/GMT", "Z", "UCT", "ETC/UCT", "ZULU",
              "UNIVERSAL", "ETC/UNIVERSAL", "GREENWICH", "ETC/GREENWICH"}
_OFFSET = re.compile(r"(?:GMT|UTC|UT)?([+-])(\d{1,2})(?::?(\d\d))?")


def spec_zone(zone: Optional[str]) -> Optional[str]:
    """A Spark time zone in the spec's terms: "UTC" or "+HH:MM", or None for
    one it cannot read (a region, with daylight saving)."""
    if zone is None:
        return None
    z = zone.strip()
    if z.upper() in _UTC_NAMES:
        return "UTC"
    m = _OFFSET.fullmatch(z)
    if not m:
        return None
    h, mi = int(m.group(2)), int(m.group(3) or 0)
    if mi > 59 or h * 60 + mi > 18 * 60:
        return None
    return "UTC" if h == mi == 0 else f"{m.group(1)}{h:02d}:{mi:02d}"


def ansi_raises(source: Expression, result: Expression, what: str) -> Expression:
    """result, or under ANSI mode a row error where a source that is not null
    gives null (Spark raises there, ANSI mode off gives null)."""
    if not ANSI.get():
        return result
    return _fn("error_if",
               _fn("and", _fn("is_missing", result), _fn("not", _fn("is_missing", source))),
               _str(f"{what}: the value cannot be read (Spark's ANSI mode raises)"), result)


def _zone(what: str) -> Expression:
    zone = TIME_ZONE.get()
    if zone is None:
        session = SESSION_ZONE.get()
        told = (f"Spark's session time zone is {session!r}, a zone with daylight saving, which "
                "the spec cannot read" if session else
                "a saved pipeline does not record Spark's session time zone")
        raise NotImplementedError(
            f"{what} reads a timestamp in Spark's session time zone, and {told}: pass "
            "time_zone='UTC' or a fixed offset such as time_zone='+08:00' to the converter, "
            "if timestamps are read in it where the model runs")
    return _str(zone)


def _fn(name: str, *args: Expression) -> Expression:
    return Expression.from_apply(f"omle.functions.{name}", *args)


def _str(v: str) -> Expression:
    return Expression.from_literal(Scalar.string(v))


def _num(v) -> Expression:
    return Expression.from_literal(Scalar.int(v) if isinstance(v, int) else Scalar.float(v))


_NULL = Expression.from_literal(Scalar.float(float("nan")))


def _literal_str(node) -> Optional[str]:
    return node.this if isinstance(node, sge.Literal) and node.is_string else None


def spark_pattern(node) -> str:
    """A Spark date pattern sqlglot holds in its strftime form, back in Spark's
    (Java's) letters, and checked against the spec's date pattern dialect."""
    from sqlglot.dialects.spark import Spark
    from sqlglot.time import format_time

    from omle._datetime import DateArgumentError, pattern_tokens
    raw = _literal_str(node)
    if raw is None:
        raise NotImplementedError("a date pattern that is not a literal")
    pattern = format_time(raw, Spark.INVERSE_TIME_MAPPING, Spark.INVERSE_TIME_TRIE)
    if "%" in pattern:
        raise NotImplementedError(f"the date pattern {pattern!r}: a '%' in it")
    try:
        pattern_tokens(pattern)
    except DateArgumentError as e:
        raise NotImplementedError(f"the date pattern {pattern!r} is outside the spec's dialect "
                                  f"({e})") from e
    return pattern


_INT_TYPES = ("tinyint", "smallint", "int", "bigint", "byte", "short", "long", "integer")


def number_type(node) -> Optional[str]:
    """A number's Spark SQL type, as CAST(x AS STRING) writes it: "double",
    "float" or "int"; None when it cannot be told (a DECIMAL, a column of no
    known type, a function this does not follow)."""
    if isinstance(node, (sge.Paren, sge.Neg)):
        return number_type(node.this)
    if isinstance(node, sge.Column):
        t = (COLUMN_TYPES.get() or {}).get(node.name, "")
        return "double" if t == "double" else "float" if t == "float" else \
            "int" if t in _INT_TYPES else None
    if isinstance(node, sge.Literal) and not node.is_string:
        return "int" if str(node.this).lstrip("-").isdigit() else None   # 1.5 is a DECIMAL
    if isinstance(node, (sge.Cast, sge.TryCast)):
        t = _target(node)
        return "double" if t == "DOUBLE" else "float" if t in ("FLOAT", "REAL") else \
            "int" if t.lower() in _INT_TYPES else None
    if isinstance(node, sge.Div) or isinstance(node, (sge.Sqrt, sge.Exp, sge.Ln, sge.Log,
                                                          sge.Pow)):
        return "double"
    if isinstance(node, (sge.Add, sge.Sub, sge.Mul, sge.Mod)):
        a, b = number_type(node.this), number_type(node.expression)
        if a is None or b is None:
            return None
        return "double" if "double" in (a, b) else "float" if "float" in (a, b) else "int"
    if isinstance(node, sge.Abs):
        return number_type(node.this)
    return None


def _has_offset(pattern: str) -> bool:
    from omle._datetime import pattern_tokens
    return any(letter == "X" for letter, _ in pattern_tokens(pattern))


_DATE_RESULTS = ("TsOrDsToDate", "TsOrDsAdd", "AddMonths", "LastDay", "DateTrunc", "DateFromParts",
                 "NextDay")
_TIMESTAMP_RESULTS = ("StrToTime", "TimestampTrunc", "TimestampFromParts")


def kind(node) -> Optional[str]:
    """'D' for a date, 'T' for a timestamp, 'S' for a string, None for a
    number (or what cannot be told)."""
    from ._sql_transforms import _is_string_producing
    if isinstance(node, sge.Paren):
        return kind(node.this)
    if isinstance(node, sge.Column):
        k = (TEMPORAL_COLUMNS.get() or {}).get(node.name)
        if k:
            return k
        return "S" if _is_string_producing(node) else None
    name = type(node).__name__
    if name in _DATE_RESULTS:
        return "D"
    if name in _TIMESTAMP_RESULTS:
        return "T"
    if isinstance(node, (sge.Cast, sge.TryCast)):
        t = _target(node)
        if t == "DATE":
            return "D"
        if t in ("TIMESTAMP", "TIMESTAMPTZ", "TIMESTAMPLTZ"):
            return "T"
    if isinstance(node, sge.Anonymous):
        n = (node.name or "").upper()
        if n == "MAKE_DATE":
            return "D"
        if n in ("TIMESTAMP_SECONDS", "TIMESTAMP_MILLIS", "TIMESTAMP_MICROS", "MAKE_TIMESTAMP",
                 "MAKE_TIMESTAMP_LTZ"):
            return "T"
    if isinstance(node, (sge.Add, sge.Sub)) and kind(node.this) == "D":
        return "D"
    if isinstance(node, sge.Literal) and node.is_string:
        return "S"
    return "S" if _is_string_producing(node) else None


def _target(node) -> str:
    t = getattr(getattr(node, "to", None), "this", None)
    return getattr(t, "name", str(t or "")).upper()


def _untyped(node, what):
    return NotImplementedError(
        f"{what} of {node.sql()!r}, whose type is not known: a saved pipeline does not record "
        "its input columns' types. Pass column_types={'<column>': 'date'} (or 'timestamp', "
        "'string') to from_spark, or convert with from_spark_live(dataset=...)")


class _Dates:
    def __init__(self, build: Callable):
        self.b = build

    def date(self, node, what: str) -> Expression:
        """node as a date, as Spark casts it."""
        if type(node).__name__ == "TsOrDsToDate":
            return self.to_date(node)
        k = kind(node)
        if k == "D":
            return self.b(node)
        if k == "T":
            return _fn("to_date", self.b(node), _zone(what))
        if k == "S":
            return _fn("parse_date", self.b(node))
        raise _untyped(node, what)

    def timestamp(self, node, what: str) -> Expression:
        """node as a timestamp, as Spark casts it."""
        k = kind(node)
        if k == "T":
            return self.b(node)
        if k == "D":
            return _fn("to_timestamp", self.b(node), _zone(what))
        if k == "S":
            return _fn("parse_timestamp", self.b(node), _str(""), _zone(what))
        raise _untyped(node, what)

    def to_date(self, node) -> Expression:
        """TO_DATE(x[, pattern]) (sqlglot's TsOrDsToDate)."""
        fmt = node.args.get("format")
        if fmt is None:
            return self.date(node.this, "TO_DATE")
        pattern = spark_pattern(fmt)
        x = self.b(node.this)
        if "X" in pattern.replace("'X'", ""):
            # An offset in the text: Spark reads the instant, then its date in
            # the session's zone.
            z = _zone("TO_DATE with an offset in its pattern")
            return _fn("to_date", _fn("parse_timestamp", x, _str(pattern), z), z)
        return ansi_raises(x, _fn("parse_date", x, _str(pattern)), "TO_DATE")


_PARTS = {"Year": "year", "Quarter": "quarter", "Month": "month", "Day": "day",
          "DayOfMonth": "day", "DayOfYear": "day_of_year", "WeekOfYear": "week_of_year"}
_TIME_PARTS = {"Hour": "hour", "Minute": "minute", "Second": "second"}
_TRUNC_UNITS = {"YEAR": "year", "YYYY": "year", "YY": "year", "QUARTER": "quarter",
                "MONTH": "month", "MM": "month", "MON": "month", "WEEK": "week"}
_TS_TRUNC_UNITS = {**_TRUNC_UNITS, "DAY": "day", "DD": "day", "HOUR": "hour",
                   "MINUTE": "minute", "SECOND": "second"}
_COMPARISONS = ("EQ", "NEQ", "LT", "LTE", "GT", "GTE")


def date_function(node, build: Callable, binary_ops: dict) -> Optional[Expression]:
    """The omle.functions expression of one of Spark's date functions, or
    None for any other node."""
    d = _Dates(build)
    b = build
    name = type(node).__name__
    if name in _PARTS:
        return _fn(_PARTS[name], d.date(node.this, name.upper()))
    if name == "DayOfWeek":                           # Spark: 1 (Sunday) to 7
        return _fn("add", _fn("mod", _fn("day_of_week", d.date(node.this, "DAYOFWEEK")),
                              _num(7)), _num(1))
    if name in _TIME_PARTS:
        what = name.upper()
        return _fn(_TIME_PARTS[name], d.timestamp(node.this, what), _zone(what))
    if name == "TsOrDsToDate":
        return d.to_date(node)
    if name == "TsOrDsAdd":
        unit = str(node.args.get("unit") or "DAY").upper()
        if unit != "DAY":
            raise NotImplementedError(f"DATE_ADD in {unit}: {node.sql()!r}")
        return _fn("date_add", d.date(node.this, "DATE_ADD"), b(node.expression))
    if name == "AddMonths":
        return _fn("add_months", d.date(node.this, "ADD_MONTHS"), b(node.expression))
    if name == "DateDiff":
        if node.args.get("unit") is not None and str(node.args["unit"]).upper() != "DAY":
            raise NotImplementedError(f"DATEDIFF in a unit: {node.sql()!r}")
        return _fn("date_diff", d.date(node.this, "DATEDIFF"),
                   d.date(node.expression, "DATEDIFF"))
    if name == "MonthsBetween":
        args, zone = [], False
        for side in (node.this, node.expression):
            k = kind(side)
            if k == "S":
                args.append(_fn("parse_timestamp", b(side), _str(""), _zone("MONTHS_BETWEEN")))
                zone = True
            elif k in ("D", "T"):
                args.append(b(side))
                zone = zone or k == "T"
            else:
                raise _untyped(side, "MONTHS_BETWEEN")
        m = _fn("months_between", *args, *([_zone("MONTHS_BETWEEN")] if zone else []))
        off = node.args.get("roundoff")
        if isinstance(off, sge.Boolean) and not off.this:
            return m
        # Spark rounds to 8 decimal places, half up.
        return _fn("div", _fn("round", _fn("mul", m, _num(1e8))), _num(1e8))
    if name == "LastDay":
        return _fn("last_day", d.date(node.this, "LAST_DAY"))
    if name == "DateTrunc":                           # TRUNC(date, unit): a date
        unit = _TRUNC_UNITS.get((_literal_str(node.args.get("unit")) or "").upper())
        if unit is None:
            if _literal_str(node.args.get("unit")) is None:
                raise NotImplementedError(f"TRUNC with a unit that is not a literal: "
                                          f"{node.sql()!r}")
            return _NULL                              # Spark: null for another unit
        return _fn("date_trunc", d.date(node.this, "TRUNC"), _str(unit))
    if name == "TimestampTrunc":                      # DATE_TRUNC(unit, ts)
        raw = str(node.args.get("unit") or "").upper()
        unit = _TS_TRUNC_UNITS.get(raw)
        if unit is None:
            raise NotImplementedError(f"DATE_TRUNC to {raw}: {node.sql()!r}")
        return _fn("date_trunc", d.timestamp(node.this, "DATE_TRUNC"), _str(unit),
                   _zone("DATE_TRUNC"))
    if name == "StrToTime":                           # TO_TIMESTAMP(s, pattern)
        x = b(node.this)
        return ansi_raises(x, _fn("parse_timestamp", x, _str(spark_pattern(node.args["format"])),
                                  _zone("TO_TIMESTAMP")), "TO_TIMESTAMP")
    if name == "TimeToStr":                           # DATE_FORMAT(x, pattern)
        x = node.this
        if type(x).__name__ == "TimeStrToTime":       # sqlglot's wrap, for any x
            x = x.this
        pattern = spark_pattern(node.args["format"])
        k = kind(x)
        if k == "D":
            args = [_zone("DATE_FORMAT with an offset")] if _has_offset(pattern) else []
            return _fn("format_date", b(x), _str(pattern), *args)
        return _fn("format_date", d.timestamp(x, "DATE_FORMAT"), _str(pattern),
                   _zone("DATE_FORMAT"))
    if name == "UnixToStr":                           # FROM_UNIXTIME(seconds[, pattern])
        pattern = spark_pattern(node.args["format"]) if node.args.get("format") is not None \
            else "yyyy-MM-dd HH:mm:ss"
        seconds = _fn("cast", b(node.this), _str("INT64"))   # Spark takes whole seconds
        return _fn("format_date", _fn("from_unix_seconds", seconds), _str(pattern),
                   _zone("FROM_UNIXTIME"))
    if name == "StrToUnix":                           # UNIX_TIMESTAMP(x[, pattern])
        if node.this is None:
            raise NotImplementedError("UNIX_TIMESTAMP() is the time the row is scored")
        k = kind(node.this)
        if k == "S":
            fmt = node.args.get("format")
            pattern = spark_pattern(fmt) if fmt is not None else "yyyy-MM-dd HH:mm:ss"
            ts = _fn("parse_timestamp", b(node.this), _str(pattern), _zone("UNIX_TIMESTAMP"))
        else:
            ts = d.timestamp(node.this, "UNIX_TIMESTAMP")
        # Spark divides microseconds by 10^6, toward zero (UNIX_SECONDS and a
        # cast to BIGINT round down).
        return _fn("cast", _fn("unix_seconds", ts), _str("INT64"))
    if name == "UnixSeconds":
        return _fn("floor", _fn("unix_seconds", d.timestamp(node.this, "UNIX_SECONDS")))
    # A timestamp is its number of milliseconds (the format's resolution: finer
    # digits of Spark's microseconds are not kept).
    if name == "UnixMillis":
        return d.timestamp(node.this, "UNIX_MILLIS")
    if name == "UnixMicros":
        return _fn("mul", d.timestamp(node.this, "UNIX_MICROS"), _num(1000))
    if name == "TimestampFromParts":
        return _make_timestamp(node, [node.args.get(k) for k in
                                      ("year", "month", "day", "hour", "min", "sec")],
                               node.args.get("zone"), d, b)
    if name == "NextDay":
        return _next_day(node, d.date(node.this, "NEXT_DAY"), node.expression)
    if isinstance(node, sge.Anonymous):
        n = (node.name or "").upper()
        args = list(node.expressions)
        if n == "MAKE_DATE" and len(args) == 3:
            return _fn("make_date", *map(b, args))
        if n == "WEEKDAY" and len(args) == 1:         # Spark: 0 (Monday) to 6
            return _fn("sub", _fn("day_of_week", d.date(args[0], "WEEKDAY")), _num(1))
        if n == "TIMESTAMP_SECONDS" and len(args) == 1:
            return _fn("from_unix_seconds", b(args[0]))
        if n == "TIMESTAMP_MILLIS" and len(args) == 1:
            return _fn("from_unix_seconds", _fn("div", b(args[0]), _num(1000.0)))
        if n == "TIMESTAMP_MICROS" and len(args) == 1:
            # Down to milliseconds, the format's resolution, then seconds.
            return _fn("from_unix_seconds",
                       _fn("div", _fn("floor", _fn("div", b(args[0]), _num(1000.0))),
                           _num(1000.0)))
        if n in ("MAKE_TIMESTAMP", "MAKE_TIMESTAMP_LTZ") and len(args) in (6, 7):
            return _make_timestamp(node, args[:6], args[6] if len(args) == 7 else None, d, b)
        if n in ("DATE_PART", "DATEPART") and len(args) == 2 and \
                (_literal_str(args[0]) or "").upper() in ("SECOND", "S", "SEC", "SECONDS", "SECS"):
            # The second with its fraction: Spark's DECIMAL(8, 6).
            ts = d.timestamp(args[1], "DATE_PART")
            whole = _fn("second", ts, _zone("DATE_PART"))
            ms = _fn("mod", ts, _num(1000))
            ms = _fn("if", _fn("less_than", ms, _num(0)), _fn("add", ms, _num(1000)), ms)
            return _fn("add", whole, _fn("div", ms, _num(1000.0)))
        if n in ("CURRENT_DATE", "CURRENT_TIMESTAMP", "NOW", "UNIX_TIMESTAMP"):
            raise NotImplementedError(f"{n}() is the time the row is scored")
        return None
    if isinstance(node, (sge.CurrentDate, sge.CurrentTimestamp)):
        raise NotImplementedError(f"{node.sql()} is the time the row is scored")
    # A date moved by a number of days: d + n, d - n.
    if isinstance(node, (sge.Add, sge.Sub)) and kind(node.this) == "D":
        if kind(node.expression) in ("D", "T"):
            raise NotImplementedError(f"the interval between two dates: {node.sql()!r}")
        n = b(node.expression)
        return _fn("date_add", b(node.this), n if isinstance(node, sge.Add) else
                   _fn("sub", _num(0), n))
    # A date or timestamp compared with a string: the string cast, as Spark does.
    if name in _COMPARISONS:
        kl, kr = kind(node.this), kind(node.expression)
        if {kl, kr} in ({"D", "S"}, {"T", "S"}):
            cast = d.date if "D" in (kl, kr) else d.timestamp
            left = cast(node.this, node.sql()) if kl == "S" else b(node.this)
            right = cast(node.expression, node.sql()) if kr == "S" else b(node.expression)
            return Expression.from_apply(binary_ops[type(node)], left, right)
    return None


def cast(node, inner: Expression, target: str, build: Callable) -> Optional[Expression]:
    """CAST to or from DATE and TIMESTAMP, or None for another cast."""
    d = _Dates(build)
    k = kind(node.this)
    if target == "DATE":
        if k is None:
            raise NotImplementedError(f"CAST of a number to DATE: {node.sql()!r}")
        return d.date(node.this, "CAST to DATE")
    if target in ("TIMESTAMP", "TIMESTAMPTZ", "TIMESTAMPLTZ"):
        if k is None:                                 # seconds since the epoch
            return _fn("from_unix_seconds", inner)
        return d.timestamp(node.this, "CAST to TIMESTAMP")
    if k in ("D", "T"):
        if target in ("STRING", "VARCHAR", "CHAR", "TEXT"):
            if k == "D":
                return _fn("format_date", inner, _str("yyyy-MM-dd"))
            # Spark: yyyy-MM-dd HH:mm:ss, and the fraction without its trailing
            # zeros (none when it is zero).
            text = _fn("format_date", inner, _str("yyyy-MM-dd HH:mm:ss.SSS"),
                       _zone("CAST of a timestamp to STRING"))
            return _fn("regex_replace", text, _str(r"\.?0+$"), _str(""))
        if k == "D":
            raise NotImplementedError(f"CAST of a date to a number: {node.sql()!r}")
        seconds = _fn("unix_seconds", inner)
        if target in ("DOUBLE", "FLOAT", "REAL"):
            return seconds if target == "DOUBLE" else _fn("cast", seconds, _str("FLOAT32"))
        if target in ("BIGINT", "LONG", "INT", "INTEGER", "SMALLINT", "SHORT", "TINYINT", "BYTE"):
            return _fn("floor", seconds)
        raise NotImplementedError(f"CAST of a timestamp to {target}: {node.sql()!r}")
    return None


def _make_timestamp(node, parts, zone_node, d, b) -> Expression:
    """MAKE_TIMESTAMP(y, mo, d, h, mi, s): that local time in the session's
    zone; null for a field out of range (ANSI mode raises). A second of 60 is
    the next minute's 0, as in Spark."""
    if zone_node is not None:
        raise NotImplementedError(f"MAKE_TIMESTAMP with a time zone: {node.sql()!r}")
    if any(p is None for p in parts):
        raise NotImplementedError(f"MAKE_TIMESTAMP needs six fields: {node.sql()!r}")
    y, mo, dd, h, mi, sec = map(b, parts)
    midnight = _fn("to_timestamp", _fn("make_date", y, mo, dd), _zone("MAKE_TIMESTAMP"))
    seconds = _fn("add", _fn("unix_seconds", midnight),
                  _fn("add", _fn("add", _fn("mul", h, _num(3600)), _fn("mul", mi, _num(60))),
                      sec))
    bad = _fn("or", _fn("or", _fn("or", _fn("less_than", h, _num(0)), _fn("greater_than", h, _num(23))),
                        _fn("or", _fn("less_than", mi, _num(0)), _fn("greater_than", mi, _num(59)))),
              _fn("or", _fn("less_than", sec, _num(0)),
                  _fn("and", _fn("greater_or_equal", sec, _num(60)),
                      _fn("not_equal", sec, _num(60)))))
    null = _num(float("nan"))
    result = _fn("case_when", bad, null, _fn("from_unix_seconds", seconds))
    return ansi_raises(_fn("add", h, _num(0)), result, "MAKE_TIMESTAMP") if ANSI.get() else result


_DAYS = {**dict.fromkeys(("SU", "SUN", "SUNDAY"), 1), **dict.fromkeys(("MO", "MON", "MONDAY"), 2),
         **dict.fromkeys(("TU", "TUE", "TUESDAY"), 3), **dict.fromkeys(("WE", "WED", "WEDNESDAY"), 4),
         **dict.fromkeys(("TH", "THU", "THURSDAY"), 5), **dict.fromkeys(("FR", "FRI", "FRIDAY"), 6),
         **dict.fromkeys(("SA", "SAT", "SATURDAY"), 7)}


def _next_day(node, date: Expression, day_node) -> Expression:
    """NEXT_DAY(d, day): the first date after d that is that day of the week."""
    name = (_literal_str(day_node) or "").upper()
    if _literal_str(day_node) is None:
        raise NotImplementedError(f"NEXT_DAY with a day that is not a literal: {node.sql()!r}")
    target = _DAYS.get(name)
    if target is None:
        if ANSI.get():
            raise NotImplementedError(f"NEXT_DAY of {name!r}, not a day: Spark's ANSI mode raises")
        return _num(float("nan"))
    # Spark's DAYOFWEEK: 1 (Sunday) to 7.
    dow = _fn("add", _fn("mod", _fn("day_of_week", date), _num(7)), _num(1))
    ahead = _fn("add", _fn("mod", _fn("add", _fn("sub", _num(target), dow), _num(6)), _num(7)),
                _num(1))
    return _fn("date_add", date, ahead)
