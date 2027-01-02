"""What a conversion reports about a model it could not convert faithfully."""
from __future__ import annotations


class ConversionWarning(UserWarning):
    """The converted model leaves out, or may compute differently, something
    the source model does: a pipeline stage or output not converted, or a
    setting the runtimes evaluate another way.

    ``to_omle(..., strict=True)`` and ``export_omle(..., strict=True)`` raise
    it as an error instead, so a production export cannot lose part of the
    model unnoticed.
    """


class ConversionError(ValueError):
    """The converted model does not reproduce the source model: omle-runtime,
    running the model's own verification cases (the source model's outputs on
    the sample the caller gave), found an output that differs."""
