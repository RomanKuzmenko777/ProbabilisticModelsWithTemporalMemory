"""Executable profile for the manifest-pinned user-supplied FIS v14 file."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real
from pathlib import Path
from collections.abc import Mapping
from types import MappingProxyType

from src.fuzzy.mamdani import mamdani_output
from src.fuzzy.membership import trapmf, trimf
from src.source_audit import ROOT, audit_source_materials

CONFIG_PATH = ROOT / "config" / "source_derived_profiles.json"


@dataclass(frozen=True)
class UniversePolicy:
    """Explicit inclusive output universe and deterministic quadrature policy."""

    lower: Real
    upper: Real
    step: Real
    max_points: int

    def grid_for(self, declared_range):
        lower = _finite(self.lower, "grid lower")
        upper = _finite(self.upper, "grid upper")
        step = _finite(self.step, "grid step")
        if type(self.max_points) is not int or self.max_points < 2:
            raise ValueError("max_points must be an integer >= 2")
        if step <= 0 or upper <= lower:
            raise ValueError("universe must have increasing endpoints and positive step")
        domain = tuple(Fraction(str(_finite(value, "declared output endpoint"))) for value in declared_range)
        if len(domain) != 2 or Fraction(str(lower)) != domain[0] or Fraction(str(upper)) != domain[1]:
            raise ValueError("explicit output universe endpoints must equal the FIS output domain")
        span = Fraction(str(upper)) - Fraction(str(lower))
        ratio = span / Fraction(str(step))
        if ratio.denominator != 1:
            raise ValueError("output universe span must be an exact integer multiple of grid step")
        count = ratio.numerator
        if count + 1 > self.max_points:
            raise ValueError("output universe exceeds max_points")
        return tuple(float(Fraction(str(lower)) + index * Fraction(str(step))) for index in range(count + 1))


@dataclass(frozen=True)
class SourceFISResult:
    """Immutable diagnostics for one source-derived FIS evaluation."""

    input_values: tuple
    rule_firings: tuple
    term_confidences: tuple
    crisp_output: float
    area: float
    grid: tuple
    aggregated_membership: tuple


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite real number".format(label))
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("{} must be a finite real number".format(label)) from exc
    if not math.isfinite(value):
        raise ValueError("{} must be finite".format(label))
    return value


def _policy_from_config(value):
    if not isinstance(value, dict) or set(value) != {
        "lower", "upper", "step", "max_points", "endpoints", "integration", "matlab_bit_exact"
    }:
        raise ValueError("FIS grid_policy has missing/extra fields")
    if value["endpoints"] != "inclusive" or value["integration"] != "composite_trapezoid_on_sampled_piecewise_linear_aggregate":
        raise ValueError("unsupported FIS grid integration policy")
    if value["matlab_bit_exact"] is not False:
        raise ValueError("FIS profile must not claim MATLAB bit-exactness")
    return UniversePolicy(value["lower"], value["upper"], value["step"], value["max_points"])


def _freeze(value):
    """Copy parsed source structures into recursively immutable containers."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


class SuppliedFISProfile:
    """Mamdani execution over the exact parsed FIS associated with the pinned manifest."""

    def __init__(self, parsed, profile_config):
        if not isinstance(profile_config, Mapping) or profile_config.get("name") != "supplied_fis_v14_mamdani":
            raise ValueError("supplied FIS profile name differs from the stable source-derived identifier")
        self.name = profile_config["name"]
        frozen = _freeze(parsed)
        if not isinstance(frozen, Mapping) or set(frozen) != {"system", "inputs", "outputs", "rules"}:
            raise ValueError("parsed FIS has invalid schema")
        self._parsed = frozen
        self.system = frozen["system"]
        self.inputs = frozen["inputs"]
        self.outputs = frozen["outputs"]
        self.rules = frozen["rules"]
        self.grid_policy = _policy_from_config(profile_config.get("grid_policy"))
        self.output_range = tuple(self.outputs[0]["range"])
        self.output_memberships = tuple(
            (mf["name"], MappingProxyType({"kind": mf["type"], "parameters": tuple(mf["parameters"])}))
            for mf in self.outputs[0]["memberships"]
        )
        self._validate_declared_methods()
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name, value):
        if getattr(self, "_locked", False):
            raise AttributeError("SuppliedFISProfile is immutable after construction")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if getattr(self, "_locked", False):
            raise AttributeError("SuppliedFISProfile is immutable after construction")
        object.__delattr__(self, name)

    def _validate_declared_methods(self):
        expected = {"Type": "mamdani", "AndMethod": "min", "OrMethod": "max",
                    "ImpMethod": "min", "AggMethod": "max", "DefuzzMethod": "centroid"}
        for key, value in expected.items():
            if self.system[key] != value:
                raise ValueError("unsupported supplied FIS method {}={!r}".format(key, self.system[key]))
        for rule in self.rules:
            if rule["connection"] not in ("AND", "OR"):
                raise ValueError("FIS rule {} has invalid connective".format(rule["index"]))
            if not math.isfinite(rule["weight"]) or not 0 <= rule["weight"] <= 1:
                raise ValueError("FIS rule {} has invalid weight".format(rule["index"]))

    def evaluate(self, input_values):
        if not hasattr(input_values, "keys"):
            raise ValueError("input_values must map exact FIS input variable names to values")
        names = tuple(variable["name"] for variable in self.inputs)
        if set(input_values.keys()) != set(names):
            raise ValueError("input variable names must match the parsed FIS inputs exactly")
        values = {}
        degrees = {}
        for variable in self.inputs:
            name = variable["name"]
            x = _finite(input_values[name], "input {}".format(name))
            lower, upper = variable["range"]
            if not lower <= x <= upper:
                raise ValueError("input {} must lie in declared range [{}, {}]".format(name, lower, upper))
            values[name] = x
            degrees[name] = {
                mf["name"]: (trimf if mf["type"] == "trimf" else trapmf)(x, *mf["parameters"])
                for mf in variable["memberships"]
            }
        output_terms = tuple(mf["name"] for mf in self.outputs[0]["memberships"])
        strengths = {term: 0.0 for term in output_terms}
        firings = []
        for rule in self.rules:
            antecedent_degrees = []
            for variable, term in zip(self.inputs, rule["antecedents"]):
                if term is not None:
                    antecedent_degrees.append(degrees[variable["name"]][term])
            if not antecedent_degrees:
                raise ValueError("source FIS rule cannot have only don't-care antecedents")
            firing = min(antecedent_degrees) if rule["connection"] == "AND" else max(antecedent_degrees)
            weighted = firing * rule["weight"]
            term = rule["consequent"]
            strengths[term] = max(strengths[term], weighted)
            firings.append((rule["index"], firing, weighted, term))
        grid = self.grid_policy.grid_for(self.output_range)
        output = mamdani_output(
            strengths, self.output_memberships, grid,
            implication_operator=self.system["ImpMethod"],
            aggregation_operator=self.system["AggMethod"],
            defuzzification=self.system["DefuzzMethod"],
        )
        return SourceFISResult(
            tuple((name, values[name]) for name in names), tuple(firings),
            tuple((term, strengths[term]) for term in output_terms), output.crisp_value,
            output.area, output.grid, output.aggregated_membership,
        )


def load_supplied_fis_profile(config_path=CONFIG_PATH):
    """Load and verify both stable profile config and immutable source manifest."""
    try:
        with Path(config_path).open("r", encoding="utf-8") as stream:
            config = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError("cannot read source-derived profile config") from exc
    if not isinstance(config, dict) or set(config) != {"schema", "fis_profile", "virtual_actuator_profile"}:
        raise ValueError("source-derived profile config has invalid schema")
    if config["schema"] != "source-derived-profiles-v1":
        raise ValueError("unsupported source-derived profile schema")
    fis_config = config["fis_profile"]
    if not isinstance(fis_config, dict):
        raise ValueError("FIS profile config must be an object")
    if not isinstance(config["virtual_actuator_profile"], dict):
        raise ValueError("virtual actuator profile config must be an object")
    if set(fis_config) != {"name", "source", "manifest", "fis_sha256", "repository_commit", "grid_policy"}:
        raise ValueError("FIS profile config has missing/extra fields")
    if fis_config["name"] != "supplied_fis_v14_mamdani":
        raise ValueError("FIS profile stable name is invalid")
    manifest, audit = audit_source_materials()
    if fis_config["source"] != manifest["fis"]["path"] or fis_config["manifest"] != "source_materials/manifest.json":
        raise ValueError("FIS profile config source path differs from pinned manifest")
    if fis_config["fis_sha256"] != manifest["fis"]["sha256"] or fis_config["repository_commit"] != manifest["repository"]["commit"]:
        raise ValueError("FIS profile config hashes/commit differ from pinned source manifest")
    return SuppliedFISProfile(audit["fis"], fis_config)
