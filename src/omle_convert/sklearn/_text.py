"""sklearn text transformers → OMLE omle.text operators.

Each vectorizer lowers to the steps scikit-learn runs, in its order:

  CountVectorizer    → RegexTokenizer (lowercase=) → [StopWordsRemover] → [NGram]
                       → CountVectorizer
  TfidfTransformer   → [Derive: 1 + ln tf] → [TfIdfTransformer] → [Normalizer]
  TfidfVectorizer    → (the CountVectorizer chain) → (the TfidfTransformer chain)
  HashingVectorizer  → RegexTokenizer (lowercase=) → [StopWordsRemover] → [NGram]
                       → HashingVectorizer → [Normalizer]

With analyzer="char" or "char_wb" the tokens are [Lowercase] → CharNGram instead
of RegexTokenizer → [StopWordsRemover] → [NGram].

Options with no OMLE equivalent (a callable analyzer, preprocessor or
tokenizer, a callable strip_accents, a word token_pattern with more than one capturing
group, file or filename input) raise NotImplementedError rather than convert to
something that computes different features.
"""
from __future__ import annotations

import re
import warnings

import numpy as np

import omle
from omle_convert._warnings import ConversionWarning

from ._builder import Builder
from ._preprocessing import SKLEARN_ZERO_NORM


def _op_snake(op: str) -> str:
    """Convert an op name like 'RegexTokenizer' to 'regex_tokenizer'."""
    s = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', op)
    return re.sub(r'([a-z\d])([A-Z])', r'\1_\2', s).lower()

_TEXT_TRANSFORMER_CLASSES: frozenset[str] = frozenset({
    "CountVectorizer",
    "TfidfTransformer",
    "TfidfVectorizer",
    "HashingVectorizer",
})


def _text_node(op: str, input_name: str, output_name: str,
               attributes: list[omle.Attribute], builder: Builder,
               prefix: str = "") -> str:
    node_name = builder.unique_node_name(f"{prefix}_{_op_snake(op)}" if prefix else output_name)
    builder.add_node(omle.Node(
        name=node_name,
        domain="omle.text",
        op=op,
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=output_name)],
        attributes=attributes,
    ))
    return output_name


def _check_convertible(t) -> None:
    name = type(t).__name__
    def refuse(why):
        raise NotImplementedError(f"{name}: {why} does not convert to OMLE")
    analyzer = getattr(t, "analyzer", "word")
    if callable(analyzer):
        refuse("a callable analyzer")
    if analyzer not in ("word", "char", "char_wb"):
        refuse(f"analyzer={analyzer!r}")
    if getattr(t, "preprocessor", None) is not None:
        refuse("a custom preprocessor")
    if getattr(t, "tokenizer", None) is not None:
        refuse("a custom tokenizer")
    if getattr(t, "strip_accents", None) not in (None, "unicode", "ascii"):
        refuse(f"strip_accents={t.strip_accents!r}")
    if getattr(t, "input", "content") != "content":
        refuse(f"input={t.input!r}")
    pattern = getattr(t, "token_pattern", None)
    if analyzer == "word" and pattern is not None and re.compile(pattern).groups > 1:
        refuse("a token_pattern with more than one capturing group")
    # A capturing group that matches empty text makes "" a term of scikit-learn's
    # vocabulary; a row of tokens cannot hold an empty one.
    if analyzer == "word" and pattern is not None and re.compile(pattern).groups == 1 and \
            "" in (getattr(t, "vocabulary_", None) or {}):
        refuse("a token_pattern whose capturing group matched empty text (\"\" is in the "
               "vocabulary)")


# (?u), an optional \b, \w repeated with + on the last, an optional \b: the
# patterns the runtime matches with Unicode word characters, as Python does.
_WORD_RUN = re.compile(r"^\(\?u\)(\\b)?(\\w)+\+(\\b)?$")
# A word run in one capturing group: the group's text is the match.
_GROUPED_WORD_RUN = re.compile(r"^\(\?u\)(\\b)?\((\\w)+\+\)(\\b)?$")


def _preprocess(t, input_name: str, prefix: str, builder: Builder) -> tuple[str, bool]:
    """scikit-learn's preprocess: lowercase, then strip_accents (omle.text 0.3
    StripAccents). Returns the text and whether it still needs lowercasing
    (only without strip_accents: the tokenizer then lowercases it itself)."""
    strip = getattr(t, "strip_accents", None)
    lowercase = bool(getattr(t, "lowercase", True))
    if strip is None:
        return input_name, lowercase
    cur = input_name
    if lowercase:
        cur = _text_node("Lowercase", cur, builder.unique_name(f"{input_name}_lower"), [],
                         builder, prefix=prefix)
    cur = _text_node("StripAccents", cur, builder.unique_name(f"{input_name}_unaccented"),
                     [omle.Attribute(name="mode", s=strip)], builder, prefix=prefix)
    return cur, False


def _tokenize(t, input_name: str, prefix: str, builder: Builder) -> str:
    """RegexTokenizer: scikit-learn's preprocess (lowercase, strip_accents) and
    tokenize."""
    _check_convertible(t)
    input_name, lowercase = _preprocess(t, input_name, prefix, builder)
    pattern = getattr(t, "token_pattern", None) or r"(?u)\b\w\w+\b"
    # A Python str pattern is Unicode unless it says (?a); RE2 and the runtime
    # need the (?u) flag to read \w that way.
    if not pattern.startswith("(?u)") and "(?a)" not in pattern:
        pattern = "(?u)" + pattern
    if not (_WORD_RUN.match(pattern) or _GROUPED_WORD_RUN.match(pattern)) and \
            re.search(r"\\[wWbBdDsS]", pattern):
        warnings.warn(
            f"{type(t).__name__}: token_pattern {pattern!r} uses character classes the "
            "runtime evaluates as ASCII; tokens of non-ASCII text can differ from "
            "scikit-learn's", ConversionWarning, stacklevel=4)
    tok_out = builder.unique_name(f"{input_name}_tokens")
    attrs = [omle.Attribute(name="pattern", s=pattern),
             omle.Attribute(name="gaps", b=False),
             omle.Attribute(name="lowercase", b=lowercase)]
    # One capturing group: it, not the match, is the token (omle.text 0.3).
    if re.compile(pattern).groups == 1:
        attrs.append(omle.Attribute(name="group", i=1))
        if type(t).__name__ == "HashingVectorizer":
            warnings.warn(
                f"{type(t).__name__}: a token_pattern with a capturing group: where the group "
                "matches empty text scikit-learn hashes an empty token, which the converted "
                "model leaves out", ConversionWarning, stacklevel=4)
    return _text_node("RegexTokenizer", input_name, tok_out, attrs, builder, prefix=prefix)


def _stop_words(t, tok_name: str, prefix: str, builder: Builder) -> str:
    """StopWordsRemover for the configured stop-word list, compared exactly.

    scikit-learn drops the words of get_stop_words() after tokenizing and
    before forming n-grams. (stop_words_ is something else: the terms max_df,
    min_df and max_features pruned from the vocabulary. They are absent from
    the vocabulary already, and removing them before n-grams would change
    which n-grams form.)
    """
    stop_words = t.get_stop_words()
    if not stop_words:
        return tok_name
    sw_out = builder.unique_name(f"{tok_name}_sw")
    return _text_node("StopWordsRemover", tok_name, sw_out, [
        builder.string_tensor_attr("stop_words", f"{prefix}_stopwords", sorted(stop_words)),
        omle.Attribute(name="case_sensitive", b=True),
    ], builder, prefix=prefix)


def _ngram(t, tok_name: str, prefix: str, builder: Builder) -> str:
    """Emit an NGram node if ngram_range extends beyond unigrams. Output tensor: {tok_name}_ngrams."""
    ngram_min, ngram_max = getattr(t, "ngram_range", (1, 1))
    if ngram_min == 1 and ngram_max == 1:
        return tok_name
    ng_out = builder.unique_name(f"{tok_name}_ngrams")
    attrs = [omle.Attribute(name="n_min", i=ngram_min),
             omle.Attribute(name="n_max", i=ngram_max)]
    return _text_node("NGram", tok_name, ng_out, attrs, builder, prefix=prefix)


def _normalize(t, name: str, prefix: str, builder: Builder) -> str:
    """omle.feature/Normalizer for norm='l1' or 'l2'; nothing for norm=None."""
    norm = getattr(t, "norm", None)
    if norm is None:
        return name
    out = builder.unique_name(f"{name}_norm")
    builder.add_node(omle.Node(
        name=builder.unique_node_name(f"{prefix}_normalizer"), domain="omle.feature",
        op="Normalizer", inputs=[omle.NodeInput(name=name)],
        outputs=[omle.NodeOutput(name=out)],
        attributes=[omle.Attribute(name="norm", s=str(norm)),
                    omle.Attribute(name="zero_threshold", f64=SKLEARN_ZERO_NORM)]))
    return out


def _count_vectorize(t, seq_name: str, prefix: str, builder: Builder) -> str:
    """Emit a CountVectorize node. Output tensor: {seq_name}_count_vec."""
    vocab = sorted(t.vocabulary_, key=t.vocabulary_.get)
    binary = bool(getattr(t, "binary", False))
    out = builder.unique_name(f"{seq_name}_count_vec")
    return _text_node("CountVectorizer", seq_name, out, [
        builder.string_tensor_attr("vocabulary", f"{prefix}_vocab", vocab),
        omle.Attribute(name="binary", b=binary),
        omle.Attribute(name="output_dtype", s="FLOAT64"),
    ], builder, prefix=prefix)


def _tfidf_weight(t, cv_name: str, prefix: str, builder: Builder) -> str:
    """scikit-learn's TfidfTransformer.transform: 1 + ln(tf) when sublinear_tf,
    times idf when use_idf, then the row norm."""
    cur = cv_name
    if getattr(t, "sublinear_tf", False):
        x = omle.Expression.from_ref(cur)
        zero = omle.Expression.from_literal(omle.Scalar.float(0.0))
        expr = omle.Expression.from_apply(
            "omle.functions.if",
            omle.Expression.from_apply("omle.functions.greater_than", x, zero),
            omle.Expression.from_apply(
                "omle.functions.add",
                omle.Expression.from_apply("omle.functions.log", x),
                omle.Expression.from_literal(omle.Scalar.float(1.0))),
            zero)
        out = builder.unique_name(f"{cur}_sublinear")
        builder.add_node(omle.Node(
            name=builder.unique_node_name(f"{prefix}_sublinear_tf"), domain="omle.core",
            op="Derive", inputs=[omle.NodeInput(name=cur)],
            outputs=[omle.NodeOutput(name=out)],
            attributes=[omle.Attribute(name="expr", expr=expr)]))
        cur = out
    if getattr(t, "use_idf", True):
        out = builder.unique_name(f"{cur}_tfidf")
        cur = _text_node("TfIdfTransformer", cur, out, [
            builder.tensor_attr("idf", f"{prefix}_idf", np.asarray(t.idf_)),
        ], builder, prefix=prefix)
    return _normalize(t, cur, prefix, builder)


def _char_ngrams(t, input_name: str, prefix: str, builder: Builder) -> str:
    """analyzer="char" / "char_wb": scikit-learn's preprocess (lowercase) and
    its character n-grams (omle.text CharNGram; a token_pattern and stop words
    take no part, as in scikit-learn)."""
    _check_convertible(t)
    cur, lowercase = _preprocess(t, input_name, prefix, builder)
    if lowercase:
        cur = _text_node("Lowercase", cur, builder.unique_name(f"{input_name}_lower"), [],
                         builder, prefix=prefix)
    n_min, n_max = getattr(t, "ngram_range", (1, 1))
    out = builder.unique_name(f"{input_name}_char_ngrams")
    return _text_node("CharNGram", cur, out, [
        omle.Attribute(name="n_min", i=int(n_min)),
        omle.Attribute(name="n_max", i=int(n_max)),
        omle.Attribute(name="within_words", b=t.analyzer == "char_wb"),
    ], builder, prefix=prefix)


def _tokens(t, input_name: str, prefix: str, builder: Builder) -> str:
    """The analyzer's tokens: words (tokenized, stop words dropped, n-grams)
    or character n-grams."""
    if getattr(t, "analyzer", "word") in ("char", "char_wb"):
        return _char_ngrams(t, input_name, prefix, builder)
    cur = _tokenize(t, input_name, prefix, builder)
    cur = _stop_words(t, cur, prefix, builder)
    return _ngram(t, cur, prefix, builder)


def _count_vectorizer(t, input_name: str, prefix: str, builder: Builder) -> str:
    return _count_vectorize(t, _tokens(t, input_name, prefix, builder), prefix, builder)


def _tfidf_transformer(t, input_name: str, prefix: str, builder: Builder) -> str:
    return _tfidf_weight(t, input_name, prefix, builder)


def _tfidf_vectorizer(t, input_name: str, prefix: str, builder: Builder) -> str:
    cur = _count_vectorizer(t, input_name, prefix, builder)
    return _tfidf_weight(t, cur, prefix, builder)


def _hashing_vectorizer(t, input_name: str, prefix: str, builder: Builder) -> str:
    cur = _tokens(t, input_name, prefix, builder)
    out = builder.unique_name(f"{cur}_hv")
    cur = _text_node("HashingVectorizer", cur, out, [
        omle.Attribute(name="num_features", i=int(t.n_features)),
        omle.Attribute(name="binary", b=bool(t.binary)),
        omle.Attribute(name="alternate_sign", b=bool(t.alternate_sign)),
        # sklearn.utils.murmurhash3_32 with seed 0; column abs(h) % n_features.
        omle.Attribute(name="hash_function", s="murmurhash3"),
        omle.Attribute(name="seed", i=0),
        omle.Attribute(name="index_rule", s="abs_mod"),
        omle.Attribute(name="output_dtype", s="FLOAT64"),
    ], builder, prefix=prefix)
    return _normalize(t, cur, prefix, builder)


_TEXT_DISPATCH = {
    "CountVectorizer":   _count_vectorizer,
    "TfidfTransformer":  _tfidf_transformer,
    "TfidfVectorizer":   _tfidf_vectorizer,
    "HashingVectorizer": _hashing_vectorizer,
}
