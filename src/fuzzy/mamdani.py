"""Explicit generic Mamdani output inference and centroid defuzzification.

This module does not select undocumented paper/FIS settings. Callers must name
the implication, aggregation, defuzzification method, and output grid.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Set
from dataclasses import dataclass
from numbers import Real

from src.fuzzy.membership import trapmf, trimf


@dataclass(frozen=True)
class MamdaniResult:
    """Crisp centroid and immutable sampled aggregate-membership diagnostics."""

    crisp_value: float
    area: float
    grid: tuple[float, ...]
    aggregated_membership: tuple[float, ...]


def _number(value, label, *, lower=None, upper=None):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite real number (bool and strings are rejected)".format(label))
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("{} must be a finite real number".format(label)) from exc
    if not math.isfinite(value):
        raise ValueError("{} must be finite".format(label))
    if lower is not None and value < lower or upper is not None and value > upper:
        raise ValueError("{} must be in [{}, {}]".format(label, lower, upper))
    return value


def _ordered_items(values, label):
    if isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError("{} must be an ordered iterable".format(label))
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError("{} must be an ordered iterable".format(label)) from exc


def _validate_spec(spec, term):
    if not isinstance(spec, Mapping) or set(spec) != {"kind", "parameters"}:
        raise ValueError("membership spec for {!r} must contain kind and parameters".format(term))
    kind = spec["kind"]
    params = spec["parameters"]
    if kind not in ("trimf", "trapmf"):
        raise ValueError("unsupported membership kind for {!r}".format(term))
    params = _ordered_items(params, "parameters for {!r}".format(term))
    expected = 3 if kind == "trimf" else 4
    if len(params) != expected:
        raise ValueError("{} requires {} parameters".format(term, expected))
    # Validate once at a finite point; the primitive validates all breakpoints.
    fn = trimf if kind == "trimf" else trapmf
    try:
        fn(params[0], *params)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid membership parameters for {!r}".format(term)) from exc
    return kind, params


def mamdani_output(term_confidences, output_memberships, grid, *,
                   implication_operator, aggregation_operator,
                   defuzzification):
    """Evaluate clipped/scaled terms on an explicit grid and centroid-defuzzify.

    `output_memberships` is an ordered iterable of `(term, spec)` pairs where
    each spec is `{kind: 'trimf'|'trapmf', parameters: [...]}`. Confidence keys
    must match these terms exactly. Composite trapezoidal quadrature is applied
    over each adjacent grid interval, inclusive of both supplied endpoints;
    on nonuniform grids each interval uses its own width. The same piecewise
    linear sampled curve defines both area and first moment. The first moment
    is centered at the first grid point to avoid absolute-coordinate products;
    spatial normalization is only used if a finite grid difference overflows.
    The reported `area` can be `inf` if the true area exceeds float range, while
    the centroid remains computed from normalized ratios when representable.
    """
    if implication_operator not in ("min", "product"):
        raise ValueError("implication_operator must be explicitly 'min' or 'product'")
    if aggregation_operator != "max":
        raise ValueError("aggregation_operator must be explicitly 'max'")
    if defuzzification != "centroid":
        raise ValueError("defuzzification must be explicitly 'centroid'")
    if not isinstance(term_confidences, Mapping):
        raise ValueError("term_confidences must be a mapping")
    entries = _ordered_items(output_memberships, "output_memberships")
    if not entries:
        raise ValueError("output_memberships must not be empty")
    terms = []
    specs = {}
    for entry in entries:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError("each output membership must be a (term, spec) pair")
        term, spec = entry
        if not isinstance(term, str) or not term or term in specs:
            raise ValueError("output terms must be unique non-empty strings")
        terms.append(term)
        specs[term] = _validate_spec(spec, term)
    confidence_keys = tuple(term_confidences.keys())
    if any(not isinstance(key, str) for key in confidence_keys):
        raise ValueError("confidence keys must be strings matching output terms")
    if set(confidence_keys) != set(terms):
        missing = [term for term in terms if term not in term_confidences]
        extra = [repr(key) for key in confidence_keys if key not in specs]
        raise ValueError("confidence terms must match output terms exactly (missing={}, extra={})".format(missing, extra))
    confidences = {term: _number(term_confidences[term], "confidence for {!r}".format(term), lower=0, upper=1)
                   for term in terms}
    xs_raw = _ordered_items(grid, "grid")
    if len(xs_raw) < 2:
        raise ValueError("grid must contain at least two points")
    xs = tuple(_number(x, "grid point") for x in xs_raw)
    if any(a >= b for a, b in zip(xs, xs[1:])):
        raise ValueError("grid must be strictly increasing without duplicates")

    aggregate = []
    for x in xs:
        memberships = []
        for term in terms:
            kind, params = specs[term]
            degree = (trimf if kind == "trimf" else trapmf)(x, *params)
            confidence = confidences[term]
            memberships.append(min(confidence, degree) if implication_operator == "min"
                                else confidence * degree)
        aggregate.append(max(memberships))
    # Keep narrow intervals at large offsets in their original coordinates;
    # normalize spatial coordinates only if a direct interval subtraction
    # overflows. The first moment is centered on the first grid point, avoiding
    # the unstable absolute x*mu products.
    widths = tuple(right - left for left, right in zip(xs, xs[1:]))
    direct_offsets = tuple(x - xs[0] for x in xs)
    total_span = xs[-1] - xs[0]
    scaled = (not all(math.isfinite(width) for width in widths)
              or not math.isfinite(total_span)
              or not all(math.isfinite(offset) for offset in direct_offsets))
    if scaled:
        scale = max(abs(x) for x in xs)
        if scale == 0.0:
            raise ValueError("grid has no representable spatial scale")
        coords = tuple(x / scale for x in xs)
        coordinate_scale = scale
    else:
        coords = xs
        coordinate_scale = 1.0
    origin = coords[0]
    offsets = tuple(x - origin for x in coords)
    offset_scale = max(abs(offset) for offset in offsets)
    if offset_scale == 0.0 or not math.isfinite(offset_scale):
        raise ValueError("grid has no finite nonzero span")
    normalized_offsets = tuple(offset / offset_scale for offset in offsets)
    areas = []
    centered_moments = []
    for left, right, u_left, u_right, mu_left, mu_right in zip(
        coords, coords[1:], normalized_offsets, normalized_offsets[1:], aggregate, aggregate[1:]
    ):
        width = (right - left) / offset_scale
        areas.append((mu_left + mu_right) * width / 2.0)
        centered_moments.append((u_left * mu_left + u_right * mu_right) * width / 2.0)
    try:
        normalized_area = math.fsum(areas)
        centered_moment = math.fsum(centered_moments)
    except OverflowError as exc:
        raise ValueError("aggregate integration overflowed") from exc
    if not math.isfinite(normalized_area) or normalized_area <= 0.0:
        raise ValueError("aggregated membership has zero or non-finite area")
    area = (normalized_area * offset_scale) * coordinate_scale
    normalized_centroid = origin + offset_scale * (centered_moment / normalized_area)
    crisp = normalized_centroid * coordinate_scale if scaled else normalized_centroid
    if not math.isfinite(crisp):
        raise ValueError("centroid is non-finite")
    return MamdaniResult(crisp, area, xs, tuple(aggregate))
