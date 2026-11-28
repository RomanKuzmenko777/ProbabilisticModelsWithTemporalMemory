"""Faithful Python port of the pinned VirtualActuator C# source profile.

RNG draws are injectable. Seeded execution uses Python random.Random and is
deterministic within Python, but is not System.Random stream parity.
"""

from __future__ import annotations

import math
import json
import random
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from numbers import Integral, Real
from pathlib import Path
from collections.abc import Mapping, Set

from src.source_audit import ROOT, audit_source_materials

N1 = 2
N2 = 3
ACTUATOR_COUNT = 1
DEFAULT_BUBBLES = 10


def _ordered_items(values, label):
    if isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError("{} must be an ordered iterable (unordered collections are rejected)".format(label))
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError("{} must be an ordered iterable".format(label)) from exc


def _finite_cf(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("cf must be a finite real number in [-1, 1]")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("cf must be a finite real number in [-1, 1]") from exc
    if not math.isfinite(numeric) or numeric < -1.0 or numeric > 1.0:
        raise ValueError("cf must be finite and in [-1, 1]")
    return numeric


def csharp_cf_to_probability(cf):
    """The actual Roulette.cs piecewise p(cf), not the R07 linear mapping."""
    value = _finite_cf(cf)
    k_cf, k_p = -0.75, 0.25
    if -1.0 <= value <= k_cf:
        return 0.0
    if k_cf < value < 0.0:
        return (k_p / abs(k_cf)) * (abs(k_cf) + value)
    return k_p + (1.0 - k_p) * value


def _draw_value(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("random draw must be a finite real in [0, 1)")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("random draw must be a finite real in [0, 1)") from exc
    if not math.isfinite(value) or not 0.0 <= value < 1.0:
        raise ValueError("random draw must be finite and in [0, 1)")
    return value


def csharp_roulette_select(cf, draw):
    """Return +1 iff the supplied draw is <= source p(cf), otherwise -1."""
    probability = csharp_cf_to_probability(cf)
    return 1 if _draw_value(draw) <= probability else -1


class PythonSeededDraws:
    """Explicit-seed Python MT19937 policy; deliberately not C# RNG parity."""

    def __init__(self, seed):
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("seed must be an integer (bool rejected)")
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

    def next_draw(self):
        return self._rng.random()


class ScriptedDraws:
    """Finite deterministic source for exact source-semantic traces."""

    def __init__(self, draws):
        self._draws = iter(_ordered_items(draws, "draws"))
        self.consumed = 0

    def next_draw(self):
        try:
            value = next(self._draws)
        except StopIteration as exc:
            raise ValueError("scripted random draws exhausted") from exc
        self.consumed += 1
        return _draw_value(value)


class ElementaryActuator:
    """Source-state port with call-entry threshold checks and source reset quirks."""

    def __init__(self):
        self.state = "PE"
        self.Ip = 0
        self.Ia = 0

    def process_input(self, alpha):
        if isinstance(alpha, bool) or not isinstance(alpha, Integral):
            raise ValueError("alpha must be an integer sign input, matching C# ProcessInput(int)")
        alpha = int(alpha)
        if self.state == "PE":
            if alpha > 0:
                self.Ip = 0
                self.Ia = 0
                self.state = "P"
        elif self.state == "P":
            if self.Ip == N1:
                self.Ip = 0
                self.Ia = N2
                self.state = "A"
            elif alpha < 0 and self.Ip >= 0:
                self.Ip -= 1
            elif alpha > 0 and self.Ip >= 0:
                self.Ip += 1
            elif self.Ip < 0:
                self.Ip = 0
                self.Ia = 0
                self.state = "PE"
        elif self.state == "A":
            if self.Ia < 0:
                self.Ip = 0
                self.Ia = 0
                self.state = "PE"
            elif alpha < 0 and self.Ia >= 0:
                self.Ia -= 1
            elif alpha > 0 and self.Ia >= 0:
                self.Ia = N2
        else:
            raise RuntimeError("unknown source actuator state")
        return self.state


@dataclass(frozen=True)
class StateCount:
    PE: int = 0
    P: int = 0
    A: int = 0


@dataclass(frozen=True)
class BubbleResult:
    PE: int
    P: int
    A: int
    per_row_totals: tuple


@dataclass(frozen=True)
class ExecutionResult:
    PE: int
    P: int
    A: int
    per_row_totals: tuple
    bubble_count: int


class SuppliedVirtualActuator:
    """Faithful wrapper/bubble behavior for the pinned C# VirtualActuator source."""

    def __init__(self, cf_list, draws):
        if draws is None or not callable(getattr(draws, "next_draw", None)):
            raise ValueError("an explicit draw source is required")
        self.cf_list = tuple(_finite_cf(value) for value in _ordered_items(cf_list, "cf_list"))
        self.draws = draws

    @classmethod
    def repeated_cf(cls, amount_cf, cf, draws):
        if isinstance(amount_cf, bool) or not isinstance(amount_cf, Integral) or amount_cf < 0:
            raise ValueError("amount_cf must be a nonnegative integer")
        return cls([cf] * int(amount_cf), draws)

    @classmethod
    def from_amount_cf_pairs(cls, items, draws):
        expanded = []
        for index, item in enumerate(_ordered_items(items, "items")):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("items[{}] must be (amount, cf)".format(index))
            amount, cf = item
            if isinstance(amount, bool) or not isinstance(amount, Integral) or amount < 0:
                raise ValueError("items[{}].amount must be a nonnegative integer".format(index))
            expanded.extend([cf] * int(amount))
        return cls(expanded, draws)

    def bubble_computation(self):
        actuators = [ElementaryActuator() for _ in range(ACTUATOR_COUNT)]
        rows = []
        totals = StateCount()
        for cf in self.cf_list:
            row_states = []
            for actuator in actuators:
                draw = _draw_value(self.draws.next_draw())
                alpha = csharp_roulette_select(cf, draw)
                actuator.process_input(alpha)
                row_states.append(actuator.state)
            totals = StateCount(row_states.count("PE"), row_states.count("P"), row_states.count("A"))
            rows.append(totals)
        return BubbleResult(totals.PE, totals.P, totals.A, tuple(rows))

    def execute(self, bubble_amount=DEFAULT_BUBBLES):
        if isinstance(bubble_amount, bool) or not isinstance(bubble_amount, Integral) or bubble_amount < 0:
            raise ValueError("bubble_amount must be a nonnegative integer")
        final_totals = StateCount()
        per_row = []
        for _ in range(int(bubble_amount)):
            bubble = self.bubble_computation()
            final_totals = StateCount(final_totals.PE + bubble.PE,
                                      final_totals.P + bubble.P, final_totals.A + bubble.A)
            if not per_row:
                per_row = [StateCount(row.PE, row.P, row.A) for row in bubble.per_row_totals]
            else:
                if len(per_row) != len(bubble.per_row_totals):
                    raise RuntimeError("source bubbles produced inconsistent row count")
                per_row = [StateCount(a.PE + b.PE, a.P + b.P, a.A + b.A)
                           for a, b in zip(per_row, bubble.per_row_totals)]
        return ExecutionResult(final_totals.PE, final_totals.P, final_totals.A,
                               tuple(per_row), int(bubble_amount))


def _decimal(value, label):
    if isinstance(value, bool):
        raise ValueError("{} must be a finite decimal".format(label))
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError("{} must be a finite decimal".format(label)) from exc
    if not number.is_finite():
        raise ValueError("{} must be finite".format(label))
    return number


def convert_mu_to_confidence_array(values):
    """Source Converter.cs formula ``CF=2*mu-1`` for every supplied value."""
    return tuple(Decimal(2) * _decimal(value, "mu") - Decimal(1) for value in _ordered_items(values, "mu values"))


def convert_confidence_to_mu(values):
    """Source Converter.cs formula ``mu=(CF+1)/2`` for every supplied value."""
    return tuple((_decimal(value, "cf") + Decimal(1)) / Decimal(2) for value in _ordered_items(values, "cf values"))


def multiple_cf_to_one_value(values):
    """Port source same/opposite sign formula, left fold, final-only clamp."""
    numbers = tuple(_decimal(value, "cf") for value in _ordered_items(values, "CF values"))
    if not numbers:
        raise ValueError("CF values must contain at least one value")
    if any(value < -1 or value > 1 for value in numbers):
        raise ValueError("source CF aggregation inputs must lie in [-1, 1]")
    result = numbers[0]
    for current in numbers[1:]:
        if (result > 0 and current > 0) or (result < 0 and current < 0):
            result = result + current
        else:
            denominator = Decimal(1) - min(abs(result), abs(current))
            if denominator == 0:
                raise ValueError("source C# CF combination divides by zero for this pair")
            result = (result + current) / denominator
    return max(Decimal(-1), min(Decimal(1), result))


def validate_source_actuator_config(config_path=ROOT / "config" / "source_derived_profiles.json"):
    try:
        with Path(config_path).open("r", encoding="utf-8") as stream:
            config = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError("cannot read source-derived profile config") from exc
    if not isinstance(config, dict) or set(config) != {"schema", "fis_profile", "virtual_actuator_profile"}:
        raise ValueError("source-derived profile config has invalid schema")
    if config["schema"] != "source-derived-profiles-v1":
        raise ValueError("unsupported source-derived profile schema")
    if not isinstance(config["fis_profile"], dict):
        raise ValueError("FIS profile config must be an object")
    profile = config["virtual_actuator_profile"]
    if not isinstance(profile, dict):
        raise ValueError("virtual actuator profile config must be an object")
    if set(profile) != {"name", "repository_url", "repository_commit", "manifest", "rng_policy", "validation_seed", "actuator_count", "default_bubbles"}:
        raise ValueError("virtual actuator profile config has missing/extra fields")
    manifest, _ = audit_source_materials()
    if (profile["name"] != "supplied_virtualactuator_csharp_2c749366"
            or profile["repository_url"] != manifest["repository"]["url"]
            or profile["repository_commit"] != manifest["repository"]["commit"]
            or profile["manifest"] != "source_materials/manifest.json"
            or profile["actuator_count"] != ACTUATOR_COUNT
            or profile["default_bubbles"] != DEFAULT_BUBBLES
            or profile["rng_policy"] != "python_random.Random_with_explicit_seed; not_CSharp_System.Random_parity"):
        raise ValueError("virtual actuator config differs from pinned source profile contract")
    if isinstance(profile["validation_seed"], bool) or not isinstance(profile["validation_seed"], int):
        raise ValueError("validation_seed must be an explicit integer")
    return profile
