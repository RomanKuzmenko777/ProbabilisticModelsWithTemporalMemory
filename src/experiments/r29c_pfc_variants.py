"""R29C deterministic PFC variants; readiness-only engineering candidates, not article recovery."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from types import MappingProxyType

from src.experiments.engineered_pfc import EngineeredPFC, EngineeredSnapshot, CONFIG_PATH as BASE_ENGINE_CONFIG
from src.fuzzy.source_fis import load_supplied_fis_profile

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "r29c_pfc_variants.json"
VARIANTS = ("baseline", "coverage_bounded", "persistent_population", "reliability_weighted", "combined")


def _config():
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if type(data) is not dict or set(data) != {"schema", "population_grid", "persistence_grid", "coverage_policy", "coverage_antecedent_floor", "coverage_output_area_floor", "common_signal_limit", "reliability_floor", "reliability_ceiling"}:
        raise ValueError("R29C config schema mismatch")
    if data["schema"] != "r29c-pfc-variants-v1":
        raise ValueError("unsupported R29C config")
    if type(data["population_grid"]) is not list or data["population_grid"] != [32, 64] or any(type(x) is not int for x in data["population_grid"]):
        raise ValueError("population grid must be the pinned exact integer grid")
    if type(data["persistence_grid"]) is not list or data["persistence_grid"] != [0.0, 0.25, 0.5] or any(type(x) is not float for x in data["persistence_grid"]):
        raise ValueError("persistence grid must be the pinned exact float grid")
    if type(data["coverage_policy"]) is not str or data["coverage_policy"] != "clip_to_fis_domains_then_nearest_rule_support_at_antecedent_floor; preserve_component_sign; tie_by_source_rule_index":
        raise ValueError("unsupported coverage repair policy")
    floats = ("coverage_antecedent_floor", "coverage_output_area_floor", "common_signal_limit", "reliability_floor", "reliability_ceiling")
    if any(type(data[k]) is not float or not math.isfinite(data[k]) for k in floats):
        raise ValueError("R29C numeric knobs must be finite exact floats")
    if (data["coverage_antecedent_floor"] != .25 or data["coverage_output_area_floor"] != .1
            or data["common_signal_limit"] != 70.0 or data["reliability_floor"] != 0.0
            or data["reliability_ceiling"] != 1.0):
        raise ValueError("R29C numeric knob is outside its pinned bound")
    return MappingProxyType(data)


@dataclass(frozen=True)
class VariantConfig:
    variant: str = "baseline"
    population: int = 64
    persistence: float = 0.0

    def __post_init__(self):
        if type(self.variant) is not str or self.variant not in VARIANTS:
            raise ValueError("variant is not in the exact R29C allowlist")
        if type(self.population) is not int or self.population not in (32, 64):
            raise ValueError("population must be one of the predeclared exact integers")
        if type(self.persistence) is not float or self.persistence not in (0.0, 0.25, 0.5):
            raise ValueError("persistence must be one of the predeclared exact floats")
        if self.variant in ("baseline", "coverage_bounded", "reliability_weighted") and self.population != 64:
            raise ValueError("single-factor candidate has non-baseline population")
        if self.variant in ("baseline", "coverage_bounded", "reliability_weighted") and self.persistence != 0.0:
            raise ValueError("single-factor candidate has non-baseline persistence")
        if self.variant in ("persistent_population", "combined") and self.persistence == 0.0:
            raise ValueError("population persistence candidate requires a nonzero predeclared persistence")

    @property
    def fingerprint(self):
        raw = json.dumps({"variant": self.variant, "population": self.population, "persistence": self.persistence}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class VariantSnapshot:
    config_fingerprint: str
    core_snapshot: EngineeredSnapshot
    persistence_state: float
    integrity: str
    issuer_token: object = field(repr=False, compare=False)


@dataclass(frozen=True)
class VariantStep:
    diagnostic: object
    coverage_clipped: bool
    coverage_projected: bool
    active_fraction: float
    persistence_state: float
    reliability: float
    collective_signal: float
    projection_distance: float
    projection_rule: int | None
    projection_area: float
    current_evidence_sign: float
    sign_alignment: bool
    transition_suppressed: bool
    reliability_factor: float


class PFCVariantController:
    """Uniform causal adapter. Collective signal is an engineering proxy, not reconstructed FBC."""
    __slots__ = ("_variant", "_population", "_persistence", "_config_fingerprint", "_identity", "_engine", "_persistence_state", "_knobs", "_profile", "_issued_snapshots", "_locked")

    def __init__(self, config=VariantConfig(), *, scripted_draws=None):
        if type(config) is not VariantConfig:
            raise ValueError("config must be exact VariantConfig")
        # Detach from a caller-held object: frozen dataclasses can still be attacked with object.__setattr__.
        config = VariantConfig(config.variant, config.population, config.persistence)
        self._knobs = _deep_freeze(_config())
        self._profile = load_supplied_fis_profile()
        self._variant, self._population, self._persistence = config.variant, config.population, config.persistence
        self._config_fingerprint = config.fingerprint
        self._identity = MappingProxyType({"variant": config.variant, "config_fingerprint": config.fingerprint,
                                           "core": "engineered_pfc_v1", "ablation": self._ablation(config.variant)})
        core_config = (ROOT / "config" / "r29c_engineered_pfc_population32.json"
                       if config.variant in ("persistent_population", "combined") and config.population == 32
                       else BASE_ENGINE_CONFIG)
        self._engine = EngineeredPFC(core_config, scripted_draws=scripted_draws)
        self._persistence_state = 0.0
        self._issued_snapshots = {}
        self._locked = True

    def __setattr__(self, name, value):
        if getattr(self, "_locked", False):
            raise AttributeError("variant controller configuration/identity is immutable")
        object.__setattr__(self, name, value)

    @property
    def config(self): return VariantConfig(self._variant, self._population, self._persistence)

    @property
    def identity(self): return self._identity

    @staticmethod
    def _ablation(name):
        return {"baseline": (), "coverage_bounded": ("coverage_bounded",),
                "persistent_population": ("persistent_population",),
                "reliability_weighted": ("reliability_weighted",),
                "combined": ("coverage_bounded", "persistent_population", "reliability_weighted")}[name]

    def reset(self, seed=None):
        self._engine.reset(seed)
        object.__setattr__(self, "_persistence_state", 0.0)

    def snapshot(self):
        core = self._engine.snapshot()
        fp = self._config_fingerprint
        state = self._persistence_state
        token = object()
        seal = _snapshot_seal(fp, core, state, token)
        snap = VariantSnapshot(fp, core, state, seal, token)
        self._issued_snapshots[id(token)] = (token, seal)
        return snap

    def restore(self, snapshot):
        if type(snapshot) is not VariantSnapshot or type(snapshot.config_fingerprint) is not str or snapshot.config_fingerprint != self._config_fingerprint:
            raise ValueError("snapshot identity differs from variant configuration")
        if set(vars(snapshot)) != {"config_fingerprint", "core_snapshot", "persistence_state", "integrity", "issuer_token"}:
            raise ValueError("snapshot has unknown or shadow attributes")
        token = snapshot.issuer_token
        issued = self._issued_snapshots.get(id(token)) if type(token) is object else None
        if issued is None or issued[0] is not token:
            raise ValueError("snapshot was not issued by this controller")
        if type(snapshot.core_snapshot) is not EngineeredSnapshot:
            raise ValueError("snapshot core payload type invalid")
        if type(snapshot.persistence_state) is not float or not math.isfinite(snapshot.persistence_state) or not -1 <= snapshot.persistence_state <= 1:
            raise ValueError("snapshot persistence state invalid")
        try:
            expected_seal = _snapshot_seal(snapshot.config_fingerprint, snapshot.core_snapshot, snapshot.persistence_state, token)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("snapshot core payload is malformed") from exc
        if (type(snapshot.integrity) is not str or snapshot.integrity != expected_seal
                or issued[1] != expected_seal):
            raise ValueError("snapshot integrity mismatch")
        # Engine restore validates every core field atomically before adapter state changes.
        self._engine.restore(snapshot.core_snapshot)
        object.__setattr__(self, "_persistence_state", snapshot.persistence_state)

    def step(self, input_values):
        variant = self._variant
        profile = self._profile
        values, clipped = _validate_inputs(input_values, profile, allow_out_of_range=variant in ("coverage_bounded", "combined"))
        projected = False
        distance = 0.0
        projection_rule = None
        projection_area = 0.0
        # Evaluate once before the engine can draw/mutate; only a valid numeric, exact-schema input
        # with zero Mamdani area is eligible for geometric coverage repair.
        try:
            evidence = profile.evaluate(values)
        except ValueError as exc:
            if variant not in ("coverage_bounded", "combined") or str(exc) != "aggregated membership has zero or non-finite area":
                raise
            evidence = None
        projection_area = evidence.area if evidence is not None else 0.0
        if variant in ("coverage_bounded", "combined") and (evidence is None or evidence.area <= 0):
            values, distance, projection_rule, projection_area = _nearest_rule_projection(values, profile, self._knobs)
            projected = True
            evidence = profile.evaluate(values)
            if not math.isfinite(evidence.area) or evidence.area < self._knobs["coverage_output_area_floor"]:
                raise ValueError("coverage projection failed to produce finite fuzzy evidence")
        diag = self._engine.step(values)
        chosen = next(row for row in diag.term_banks if row.term == diag.selected_term)
        active = chosen.A_fraction
        reliability = min(1.0, max(0.0, diag.reliability))
        if variant in ("persistent_population", "combined"):
            # Signed bounded leaky state: informative evidence may change its sign; no-evidence
            # intervals only decay the prior state and cannot inherit the current fallback sign.
            persistence = self._persistence
            sign_now = 1.0 if diag.selected_group == "POS" else -1.0 if diag.selected_group == "NEG" else 0.0
            evidence_now = sign_now * active if sign_now != 0.0 and active > 0.0 and reliability > 0.0 else 0.0
            prior = self._persistence_state
            next_state = (persistence * prior if evidence_now == 0.0
                          else persistence * prior + (1.0-persistence) * evidence_now)
            object.__setattr__(self, "_persistence_state", min(1.0, max(-1.0, next_state)))
        else:
            object.__setattr__(self, "_persistence_state", 0.0)
        selected_sign = 1.0 if diag.selected_group == "POS" else -1.0 if diag.selected_group == "NEG" else 0.0
        current_sign = selected_sign if active > 0.0 and reliability > 0.0 else 0.0
        state_sign = 1.0 if self._persistence_state > 0 else -1.0 if self._persistence_state < 0 else 0.0
        sign_alignment = current_sign != 0.0 and state_sign == current_sign
        transition_suppressed = (variant in ("persistent_population", "combined")
                                 and current_sign != 0.0 and not sign_alignment)
        reliability_factor = 1.0
        if variant in ("reliability_weighted", "combined"):
            # Monotone attenuation in [floor, ceiling], never sign-changing or amplifying.
            floor, ceiling = self._knobs["reliability_floor"], self._knobs["reliability_ceiling"]
            reliability_factor = floor + (ceiling-floor) * reliability
        if variant in ("persistent_population", "combined"):
            # Suppress stale-sign actuation during a transition; combined composes attenuation.
            strength = abs(self._persistence_state) * (reliability_factor if variant == "combined" else 1.0)
            sign = current_sign if sign_alignment else 0.0
        else:
            strength = diag.confidence * (reliability_factor if variant == "reliability_weighted" else 1.0)
            sign = current_sign
        signal = min(self._knobs["common_signal_limit"], max(-self._knobs["common_signal_limit"], sign * self._knobs["common_signal_limit"] * strength))
        return VariantStep(diag, clipped, projected, active, self._persistence_state,
                           reliability, signal, distance, projection_rule, projection_area,
                           current_sign, sign_alignment, transition_suppressed, reliability_factor)


def build_controller(config=VariantConfig(), *, scripted_draws=None):
    return PFCVariantController(config, scripted_draws=scripted_draws)


def _snapshot_seal(config_fp, core, persistence_state, issuer_token=None):
    # This digest is not the authority: restore also compares against the issuing instance's ledger.
    payload = (config_fp, core.profile, core.term_order, core.population_per_term, core.seed,
               core.step_index, core.draw_count, core.banks, core.rng_state,
               id(core.instance_token), id(core.stream_token), core.integrity, persistence_state,
               id(issuer_token) if issuer_token is not None else None)
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def _validate_inputs(input_values, profile, *, allow_out_of_range):
    if not hasattr(input_values, "keys"):
        raise ValueError("input_values must map exact FIS input variable names to values")
    variables = tuple(profile.inputs)
    names = tuple(row["name"] for row in variables)
    if set(input_values.keys()) != set(names):
        raise ValueError("input variable names must match the parsed FIS inputs exactly")
    values = {}
    clipped = False
    for row in variables:
        name = row["name"]
        raw = input_values[name]
        if isinstance(raw, bool) or not isinstance(raw, Real):
            raise ValueError("input {} must be a finite real number".format(name))
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("input {} must be a finite real number".format(name)) from exc
        if not math.isfinite(value):
            raise ValueError("input {} must be finite".format(name))
        lo, hi = row["range"]
        if not allow_out_of_range and not lo <= value <= hi:
            raise ValueError("input {} must lie in declared range [{}, {}]".format(name, lo, hi))
        if allow_out_of_range:
            bounded = min(hi, max(lo, value))
            clipped |= bounded != value
            value = bounded
        values[name] = value
    return values, clipped


def _mf_support(mf, lower, upper, membership_floor):
    params = tuple(float(v) for v in mf["parameters"])
    if mf["type"] == "trimf":
        a,b,c = params
        lo, hi = a+membership_floor*(b-a), c-membership_floor*(c-b)
    else:
        a,b,c,d = params
        lo, hi = a+membership_floor*(b-a), d-membership_floor*(d-c)
    return max(lower, lo), min(upper, hi)


def _nearest_rule_projection(values, profile, knobs):
    variables = tuple(profile.inputs)
    names = tuple(row["name"] for row in variables)
    mf_by_name = [{mf["name"]: mf for mf in row["memberships"]} for row in variables]
    domain = {row["name"]: row["range"] for row in variables}
    origin = tuple(values[name] for name in names)
    candidates = []
    for rule in profile.rules:
        constraints = []
        for index, term in enumerate(rule["antecedents"]):
            if term is None:
                constraints.append(None)
            else:
                name = names[index]
                lo, hi = domain[name]
                support = _mf_support(mf_by_name[index][term], lo, hi, knobs["coverage_antecedent_floor"])
                if support[0] >= support[1]:
                    constraints.append(None)
                else:
                    constraints.append(support)
        if rule["connection"] == "OR":
            # Each one-antecedent projection is considered independently; deterministic rule/index tie-break follows.
            variants = []
            for index, span in enumerate(constraints):
                if span is None: continue
                row = list(origin); row[index] = min(span[1], max(span[0], row[index])); variants.append(tuple(row))
        else:
            row = list(origin)
            for index, span in enumerate(constraints):
                if span is not None:
                    row[index] = min(span[1], max(span[0], row[index]))
            variants = [tuple(row)]
        for point in variants:
            projected = dict(zip(names, point))
            # Preserve the side of zero for directional components whenever a rule permits it.
            if any((origin[i] > 0 and point[i] < 0) or (origin[i] < 0 and point[i] > 0)
                   for i in range(len(names))):
                continue
            try:
                result = profile.evaluate(projected)
            except ValueError as exc:
                if str(exc) != "aggregated membership has zero or non-finite area":
                    raise
                continue
            if (result.area < knobs["coverage_output_area_floor"]
                    or not any(rule_id == rule["index"] and weighted >= knobs["coverage_antecedent_floor"] * rule["weight"]
                               for rule_id, _, weighted, _ in result.rule_firings)):
                continue
            distance = math.sqrt(sum(((point[i]-origin[i])/(domain[names[i]][1]-domain[names[i]][0]))**2 for i in range(len(names))))
            candidates.append((distance, rule["index"], point, projected, result.area))
    if not candidates:
        raise ValueError("no finite rule-supported projection exists within bounded FIS domains")
    distance, rule_index, _, projected, area = min(candidates, key=lambda item: (item[0], item[1], item[2]))
    return projected, float(distance), int(rule_index), float(area)


def _deep_freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _deep_freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_deep_freeze(item) for item in value)
    return value
