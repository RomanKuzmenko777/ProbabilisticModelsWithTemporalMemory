"""Scalar triangular and trapezoidal fuzzy membership primitives."""

from __future__ import annotations

import math
from numbers import Real


def _validate_x(x: float) -> float:
    value = _as_finite_real(x, "x")
    return value


def _as_finite_real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite real number (bool and strings are not accepted)".format(name))
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("{} must be a finite real number".format(name)) from exc
    if not math.isfinite(value):
        raise ValueError("{} must be a finite real number".format(name))
    return value


def _validate_parameters(*parameters: float) -> tuple[float, ...]:
    values = tuple(_as_finite_real(value, "membership parameter") for value in parameters)
    if any(left > right for left, right in zip(values, values[1:])):
        raise ValueError("membership parameters must be nondecreasing")
    return values


def _fraction(x: float, lower: float, upper: float) -> float:
    """Compute (x-lower)/(upper-lower) without overflowing finite endpoints."""
    numerator = x - lower
    denominator = upper - lower
    if math.isfinite(numerator) and math.isfinite(denominator) and denominator != 0.0:
        ratio = numerator / denominator
        if math.isfinite(ratio):
            return min(1.0, max(0.0, ratio))
    scale = max(abs(x), abs(lower), abs(upper))
    ratio = (x / scale - lower / scale) / (upper / scale - lower / scale)
    return min(1.0, max(0.0, ratio))


def _fraction_from_right(x: float, lower: float, upper: float) -> float:
    """Compute (upper-x)/(upper-lower) without overflowing finite endpoints."""
    numerator = upper - x
    denominator = upper - lower
    if math.isfinite(numerator) and math.isfinite(denominator) and denominator != 0.0:
        ratio = numerator / denominator
        if math.isfinite(ratio):
            return min(1.0, max(0.0, ratio))
    scale = max(abs(x), abs(lower), abs(upper))
    ratio = (upper / scale - x / scale) / (upper / scale - lower / scale)
    return min(1.0, max(0.0, ratio))


def trimf(x: float, a: float, b: float, c: float) -> float:
    """Evaluate triangular membership with ordered parameters a <= b <= c.

    Repeated endpoints are allowed and form vertical shoulders. If a == b == c,
    membership is 1 exactly at that point and 0 elsewhere.
    """
    x = _validate_x(x)
    a, b, c = _validate_parameters(a, b, c)
    if x < a or x > c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return _fraction(x, a, b)
    return _fraction_from_right(x, b, c)


def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """Evaluate trapezoidal membership with ordered parameters a <= b <= c <= d.

    Repeated endpoints are allowed and form vertical shoulders. For a == d,
    membership is 1 exactly at the single point and 0 elsewhere.
    """
    x = _validate_x(x)
    a, b, c, d = _validate_parameters(a, b, c, d)
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return _fraction(x, a, b)
    return _fraction_from_right(x, c, d)
