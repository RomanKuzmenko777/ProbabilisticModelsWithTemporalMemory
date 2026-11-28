"""R24 neutral engineering plant and common-fairness controller adapters."""

from __future__ import annotations

import json
import hashlib
import hmac
import math
import random
import secrets
from collections.abc import Mapping, Set
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType

from src.experiments.engineered_pfc import EngineeredPFC, ScriptedEngineDraws
from src.fuzzy.mamdani import mamdani_output
from src.fuzzy.source_fis import CONFIG_PATH as SOURCE_PROFILE_CONFIG, load_supplied_fis_profile
from src.source_audit import ROOT, audit_source_materials
from src.stochastic.source_virtual_actuator import csharp_cf_to_probability, csharp_roulette_select

CONFIG_PATH = ROOT / "config" / "r24_simulation.json"
TERMS = ("nHigh", "None", "pHigh", "nMedium", "pMedium", "nLow", "pLow")


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("{} must be a finite real number".format(label))
    try:
        value = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("{} must be a finite real number".format(label)) from exc
    if not math.isfinite(value):
        raise ValueError("{} must be finite".format(label))
    return value


def _seed_value(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("seed must be a nonnegative integer")
    return int(value)


def _ordered(values, label):
    if isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError("{} must be an ordered iterable".format(label))
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError("{} must be an ordered iterable".format(label)) from exc


def load_r24_config(path=CONFIG_PATH):
    if Path(path).resolve() == CONFIG_PATH.resolve():
        return _load_default_r24_config()
    return _load_r24_config_uncached(path)


@lru_cache(maxsize=1)
def _load_default_r24_config():
    return _load_r24_config_uncached(CONFIG_PATH)


def _load_r24_config_uncached(path):
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError("cannot read R24 simulation config") from exc
    fields = {"schema", "name", "profile_class", "provenance", "plant", "input_mapping",
              "conditioner", "representatives", "baselines", "engineering_rationale"}
    if not isinstance(data, dict) or set(data) != fields:
        raise ValueError("R24 config has missing/extra top-level fields")
    if data["schema"] != "r24-engineering-simulation-v1" or data["name"] != "r24_normalized_longitudinal_core":
        raise ValueError("unsupported R24 simulation profile")
    if data["profile_class"] != "engineering_normalized_not_author_robot":
        raise ValueError("R24 plant must be labeled as normalized engineering")
    expected_subfields = {
        "plant": {"dt_seconds", "speed_units", "acceleration_units", "speed_min", "speed_max", "acceleration_min", "acceleration_max", "command_min", "command_max", "slope_min_degrees", "slope_max_degrees", "disturbance_min", "disturbance_max", "command_acceleration_gain", "acceleration_time_constant_seconds", "linear_drag_per_second", "gravity_like_acceleration", "initial_speed", "initial_acceleration", "integration_order", "equation"},
        "input_mapping": {"fis_speed", "fis_angle", "fis_acceleration", "policy"},
        "conditioner": {"command_min", "command_max", "rate_limit_per_second", "zero_area_policy", "initial_previous_command"},
        "representatives": {"policy", "term_order"},
        "baselines": {"max_mu_tie_order", "memoryless_population", "memoryless_seed", "memoryless_draw_order", "memoryless_selection", "pid"},
    }
    for section, keys in expected_subfields.items():
        if not isinstance(data[section], dict) or set(data[section]) != keys:
            raise ValueError("R24 {} config has wrong schema".format(section))
    if not isinstance(data["baselines"]["pid"], dict):
        raise ValueError("R24 PID config must be an object")
    if set(data["baselines"]["pid"]) != {"default_gains", "future_tuning_protocol", "derivative", "anti_windup", "integral_initial"}:
        raise ValueError("R24 PID config has wrong schema")
    if not isinstance(data["baselines"]["pid"]["default_gains"], dict):
        raise ValueError("R24 PID default_gains must be an object")
    if set(data["baselines"]["pid"]["default_gains"]) != {"kp", "ki", "kd"}:
        raise ValueError("R24 PID gains have wrong schema")
    provenance = data["provenance"]
    if not isinstance(provenance, dict) or set(provenance) != {"fis_profile", "fis_source", "fis_sha256", "source_manifest", "actuator_commit", "engineered_controller"}:
        raise ValueError("R24 provenance has wrong schema")
    manifest, _ = audit_source_materials()
    if provenance != {"fis_profile": "supplied_fis_v14_mamdani", "fis_source": manifest["fis"]["path"],
                      "fis_sha256": manifest["fis"]["sha256"], "source_manifest": "source_materials/manifest.json",
                      "actuator_commit": manifest["repository"]["commit"], "engineered_controller": "engineered_pfc_v1"}:
        raise ValueError("R24 source profile links differ from pinned materials")
    plant = data["plant"]
    if plant["speed_units"] != "normalized_speed_units_per_second" or plant["acceleration_units"] != "normalized_speed_units_per_second_squared":
        raise ValueError("R24 normalized plant unit labels differ from the pinned contract")
    for name in ("dt_seconds", "speed_min", "speed_max", "acceleration_min", "acceleration_max", "command_min", "command_max", "slope_min_degrees", "slope_max_degrees", "disturbance_min", "disturbance_max", "command_acceleration_gain", "acceleration_time_constant_seconds", "linear_drag_per_second", "gravity_like_acceleration", "initial_speed", "initial_acceleration"):
        _finite(plant[name], "plant." + name)
    if plant["dt_seconds"] <= 0 or plant["acceleration_time_constant_seconds"] <= 0:
        raise ValueError("R24 dt and acceleration time constant must be positive")
    for low_key, high_key in (("speed_min", "speed_max"), ("acceleration_min", "acceleration_max"),
                              ("command_min", "command_max"), ("slope_min_degrees", "slope_max_degrees"),
                              ("disturbance_min", "disturbance_max")):
        if plant[low_key] >= plant[high_key]:
            raise ValueError("R24 plant domain {} must increase".format(low_key))
    if not plant["speed_min"] <= plant["initial_speed"] <= plant["speed_max"] or not plant["acceleration_min"] <= plant["initial_acceleration"] <= plant["acceleration_max"]:
        raise ValueError("R24 plant initial state outside configured domain")
    if plant["integration_order"] != "semi_implicit_euler: compute_and_clip_a_next_then_compute_and_clip_v_next":
        raise ValueError("unsupported R24 integration order")
    if plant["equation"] != "a_next=clip(a+dt*((gain*u/85-a)/tau-drag*v-gravity*sin(radians(angle))+disturbance),a_min,a_max); v_next=clip(v+dt*a_next,v_min,v_max)":
        raise ValueError("R24 equation differs from supported plant law")
    condition = data["conditioner"]
    for name in ("command_min", "command_max", "rate_limit_per_second", "initial_previous_command"):
        _finite(condition[name], "conditioner." + name)
    if condition["zero_area_policy"] != "hold_previous_conditioned_command":
        raise ValueError("R24 common conditioner zero-area policy unsupported")
    if data["input_mapping"] != {
        "fis_speed": "reference_speed-current_speed", "fis_angle": "current_scenario_slope_degrees",
        "fis_acceleration": "current_plant_acceleration",
        "policy": "reject outside supplied FIS domains; use only current state and current exogenous ScenarioPoint, never future trajectory values",
    }:
        raise ValueError("R24 causal input mapping differs from supported contract")
    if not isinstance(data["representatives"]["term_order"], list) or tuple(data["representatives"]["term_order"]) != TERMS:
        raise ValueError("R24 representative term order differs from supplied FIS")
    if data["representatives"]["policy"] != "single-term R22 Mamdani centroid on the same inclusive configured universe using the parsed supplied FIS output memberships; no hand-selected singleton values":
        raise ValueError("R24 representative policy unsupported")
    b = data["baselines"]
    if b["max_mu_tie_order"] != "supplied FIS output term order" or b["memoryless_population"] != 64 or type(b["memoryless_population"]) is not int:
        raise ValueError("R24 baseline tie order/population invalid")
    if type(b["memoryless_seed"]) is not int or b["memoryless_seed"] != 20260302 or b["memoryless_draw_order"] != "term order then actuator index; one draw per term/member every proposal":
        raise ValueError("R24 memoryless stochastic contract invalid")
    if b["memoryless_selection"] != "highest same-step positive fraction, first term on tie; if all zero choose first max-mu term":
        raise ValueError("R24 memoryless selection policy invalid")
    pid = b["pid"]
    if (pid["future_tuning_protocol"] != "NOT_STARTED"
            or pid["derivative"] != "on_measurement, negative current-speed difference over dt (no setpoint kick)"
            or pid["anti_windup"] != "conditional integration: hold integral only when saturated command and error drive farther into saturation"):
        raise ValueError("R24 PID policy differs from declared contract")
    gains = {key: _finite(pid["default_gains"][key], "PID gain") for key in ("kp", "ki", "kd")}
    if gains != {"kp": 0.0, "ki": 0.0, "kd": 0.0}:
        raise ValueError("R24 PID defaults must remain the declared neutral zero gains until tuning is authorized")
    _finite(pid["integral_initial"], "PID integral_initial")
    if plant["linear_drag_per_second"] < 0 or plant["gravity_like_acceleration"] <= 0 or plant["command_acceleration_gain"] <= 0:
        raise ValueError("R24 plant drag/gravity/command gain invalid")
    if type(data["conditioner"]["rate_limit_per_second"]) not in (int, float) or data["conditioner"]["rate_limit_per_second"] <= 0:
        raise ValueError("R24 conditioner rate limit must be positive")
    if (data["conditioner"]["command_min"] != plant["command_min"]
            or data["conditioner"]["command_max"] != plant["command_max"]):
        raise ValueError("R24 plant and common conditioner command domains must match")
    if (data["conditioner"]["command_min"] >= data["conditioner"]["command_max"]
            or not data["conditioner"]["command_min"] <= data["conditioner"]["initial_previous_command"] <= data["conditioner"]["command_max"]):
        raise ValueError("R24 conditioner initial command/domain invalid")
    fis = _default_fis_profile()
    ranges = {item["name"]: tuple(item["range"]) for item in fis.inputs}
    expected_ranges = {"Speed": (-85.0, 85.0), "Angle": (-45.0, 45.0), "Acceleration": (-120.0, 120.0)}
    if ranges != expected_ranges or tuple(fis.output_range) != (plant["command_min"], plant["command_max"]):
        raise ValueError("R24 plant/input domains differ from the manifest-pinned supplied FIS")
    return _freeze(data)


@lru_cache(maxsize=1)
def _default_fis_profile():
    return load_supplied_fis_profile()


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class PlantState:
    speed: float
    acceleration: float


@dataclass(frozen=True)
class ScenarioPoint:
    reference_speed: float
    slope_degrees: float = 0.0
    disturbance: float = 0.0

    def validate(self, config):
        plant = config["plant"]
        reference = _finite(self.reference_speed, "reference_speed")
        slope = _finite(self.slope_degrees, "slope_degrees")
        disturbance = _finite(self.disturbance, "disturbance")
        if not plant["speed_min"] <= reference <= plant["speed_max"]:
            raise ValueError("reference_speed outside plant range")
        if not plant["slope_min_degrees"] <= slope <= plant["slope_max_degrees"]:
            raise ValueError("slope_degrees outside FIS/plant range")
        if not plant["disturbance_min"] <= disturbance <= plant["disturbance_max"]:
            raise ValueError("disturbance outside configured range")
        return reference, slope, disturbance


@dataclass(frozen=True)
class ScenarioTrajectory:
    points: tuple

    def __post_init__(self):
        points = _ordered(self.points, "scenario trajectory")
        if any(not isinstance(point, ScenarioPoint) for point in points):
            raise ValueError("scenario trajectory points must be ScenarioPoint values")
        object.__setattr__(self, "points", points)


@dataclass(frozen=True)
class PlantStep:
    before: PlantState
    after: PlantState
    command: float
    slope_degrees: float
    disturbance: float
    acceleration_derivative: float


class NormalizedLongitudinalPlant:
    """Engineering-only semi-implicit longitudinal plant with atomic transitions."""

    def __init__(self, config_path=CONFIG_PATH):
        config = load_r24_config(config_path)
        self._config = config
        self._spec = config["plant"]
        self._state = PlantState(float(self._spec["initial_speed"]), float(self._spec["initial_acceleration"]))
        self._locked = True

    def __setattr__(self, name, value):
        if getattr(self, "_locked", False):
            raise AttributeError("plant parameters are immutable; use reset/step")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if getattr(self, "_locked", False):
            raise AttributeError("plant parameters are immutable; use reset/step")
        object.__delattr__(self, name)

    @property
    def state(self):
        return self._state

    def reset(self, speed=None, acceleration=None):
        if speed is None:
            speed = self._spec["initial_speed"]
        if acceleration is None:
            acceleration = self._spec["initial_acceleration"]
        speed, acceleration = _finite(speed, "speed"), _finite(acceleration, "acceleration")
        if not self._spec["speed_min"] <= speed <= self._spec["speed_max"]:
            raise ValueError("speed outside plant domain")
        if not self._spec["acceleration_min"] <= acceleration <= self._spec["acceleration_max"]:
            raise ValueError("acceleration outside plant domain")
        new_state = PlantState(speed, acceleration)
        object.__setattr__(self, "_state", new_state)
        return new_state

    def snapshot(self):
        return self._state

    def restore(self, state):
        if not isinstance(state, PlantState):
            raise ValueError("plant snapshot must be PlantState")
        speed, acceleration = _finite(state.speed, "snapshot.speed"), _finite(state.acceleration, "snapshot.acceleration")
        if not self._spec["speed_min"] <= speed <= self._spec["speed_max"] or not self._spec["acceleration_min"] <= acceleration <= self._spec["acceleration_max"]:
            raise ValueError("plant snapshot outside domain")
        object.__setattr__(self, "_state", PlantState(speed, acceleration))

    def step(self, command, scenario):
        command = _finite(command, "command")
        if not isinstance(scenario, ScenarioPoint):
            raise ValueError("plant step requires one current ScenarioPoint")
        _, slope, disturbance = scenario.validate(self._config)
        p = self._spec
        if not p["command_min"] <= command <= p["command_max"]:
            raise ValueError("command outside plant domain")
        before = self._state
        # Transparent semi-implicit update: acceleration first, then speed from a_next.
        derivative = ((p["command_acceleration_gain"] * command / 85.0 - before.acceleration)
                      / p["acceleration_time_constant_seconds"]
                      - p["linear_drag_per_second"] * before.speed
                      - p["gravity_like_acceleration"] * math.sin(math.radians(slope))
                      + disturbance)
        a_unclipped = before.acceleration + p["dt_seconds"] * derivative
        if not math.isfinite(derivative) or not math.isfinite(a_unclipped):
            raise ValueError("plant transition produced non-finite state")
        a_next = min(p["acceleration_max"], max(p["acceleration_min"], a_unclipped))
        v_unclipped = before.speed + p["dt_seconds"] * a_next
        if not math.isfinite(v_unclipped):
            raise ValueError("plant transition produced non-finite state")
        v_next = min(p["speed_max"], max(p["speed_min"], v_unclipped))
        after = PlantState(v_next, a_next)
        diagnostic = PlantStep(before, after, command, slope, disturbance, derivative)
        object.__setattr__(self, "_state", after)
        return diagnostic


@dataclass(frozen=True)
class ControllerInput:
    state: PlantState
    scenario: ScenarioPoint


@dataclass(frozen=True)
class ControllerProposal:
    raw_command: object
    zero_area: bool
    selected_term: object = None
    diagnostics: tuple = ()


@dataclass(frozen=True)
class ConditionedCommand:
    raw_command: object
    command: float
    zero_area_fallback: bool
    saturated: bool
    rate_limited: bool
    previous_command: float


@dataclass(frozen=True)
class ConditionedStep:
    controller: str
    proposal: ControllerProposal
    conditioned: ConditionedCommand


class CommonOutputConditioner:
    def __init__(self, config_path=CONFIG_PATH, *, config=None):
        self._config = load_r24_config(config_path) if config is None else config
        self._spec = self._config["conditioner"]
        self._previous = float(self._spec["initial_previous_command"])

    @property
    def previous_command(self):
        return self._previous

    def reset(self):
        self._previous = float(self._spec["initial_previous_command"])

    def snapshot(self):
        return self._previous

    def restore(self, snapshot):
        value = _finite(snapshot, "conditioner snapshot")
        if not self._spec["command_min"] <= value <= self._spec["command_max"]:
            raise ValueError("conditioner snapshot outside command domain")
        self._previous = value

    def condition(self, proposal, dt):
        if not isinstance(proposal, ControllerProposal):
            raise ValueError("common conditioner requires ControllerProposal")
        dt = _finite(dt, "dt")
        if dt <= 0:
            raise ValueError("conditioner dt must be positive")
        previous = self._previous
        fallback = proposal.zero_area or proposal.raw_command is None
        if fallback:
            raw = previous
            saturated = False
        else:
            raw = _finite(proposal.raw_command, "raw controller command")
            clamped = min(self._spec["command_max"], max(self._spec["command_min"], raw))
            saturated = clamped != raw
            raw = clamped
        max_delta = self._spec["rate_limit_per_second"] * dt
        command = min(previous + max_delta, max(previous - max_delta, raw))
        rate_limited = command != raw
        if not math.isfinite(command):
            raise ValueError("conditioner produced a non-finite command")
        result = ConditionedCommand(proposal.raw_command, command, fallback, saturated, rate_limited, previous)
        self._previous = command
        return result


def map_controller_input(state, scenario, fis_profile=None, config_path=CONFIG_PATH, config=None):
    config = load_r24_config(config_path) if config is None else config
    if not isinstance(state, PlantState) or not isinstance(scenario, ScenarioPoint):
        raise ValueError("controller input requires current PlantState and ScenarioPoint")
    reference, slope, _ = scenario.validate(config)
    speed = _finite(state.speed, "state.speed")
    acceleration = _finite(state.acceleration, "state.acceleration")
    if not config["plant"]["speed_min"] <= speed <= config["plant"]["speed_max"]:
        raise ValueError("controller state speed outside plant domain")
    if not config["plant"]["acceleration_min"] <= acceleration <= config["plant"]["acceleration_max"]:
        raise ValueError("controller state acceleration outside plant domain")
    inputs = {"Speed": reference - speed, "Angle": slope, "Acceleration": acceleration}
    profile = fis_profile if fis_profile is not None else _default_fis_profile()
    for variable in profile.inputs:
        if variable["name"] not in inputs:
            raise ValueError("input adapter has no mapping for FIS input {!r}".format(variable["name"]))
        low, high = variable["range"]
        if not low <= inputs[variable["name"]] <= high:
            raise ValueError("mapped {} outside supplied FIS domain".format(variable["name"]))
    return MappingProxyType(inputs)


class ControllerAdapter:
    name = "abstract"

    def __init__(self, config_path=CONFIG_PATH):
        self.config = load_r24_config(config_path)
        self.fis = _default_fis_profile()
        self.representatives = derive_term_representatives(self.fis)

    def _input(self, state, scenario):
        return map_controller_input(state, scenario, self.fis, config=self.config)

    def reset(self):
        return None

    def snapshot(self):
        return ()

    def restore(self, snapshot):
        if snapshot != ():
            raise ValueError("stateless controller snapshot must be empty tuple")


class SuppliedMamdaniController(ControllerAdapter):
    name = "supplied_mamdani_crisp"

    def propose(self, state, scenario):
        inputs = self._input(state, scenario)
        try:
            result = self.fis.evaluate(inputs)
        except ValueError as exc:
            if "zero or non-finite area" in str(exc):
                return ControllerProposal(None, True, None, (("zero_area", True),))
            raise
        return ControllerProposal(result.crisp_output, False, None,
                                  (("term_confidences", result.term_confidences), ("rule_firings", result.rule_firings)))


class MaxMuTermController(ControllerAdapter):
    name = "deterministic_max_mu_term"

    def propose(self, state, scenario):
        inputs = self._input(state, scenario)
        try:
            result = self.fis.evaluate(inputs)
        except ValueError as exc:
            if "zero or non-finite area" in str(exc):
                return ControllerProposal(None, True)
            raise
        scores = dict(result.term_confidences)
        selected = next(term for term in TERMS if scores[term] == max(scores.values()))
        return ControllerProposal(self.representatives[selected], False, selected,
                                  (("mu", scores[selected]), ("tie_order", TERMS)))


class MemorylessPopulationController(ControllerAdapter):
    name = "memoryless_stochastic_population"

    def __init__(self, config_path=CONFIG_PATH, *, scripted_draws=None, seed=None):
        super().__init__(config_path)
        spec = self.config["baselines"]
        if scripted_draws is not None:
            self._script = ScriptedEngineDraws(scripted_draws)
        else:
            self._script = None
        self._seed = int(spec["memoryless_seed"] if seed is None else _seed_value(seed))
        self._rng = random.Random(self._seed)
        self._draw_count = 0
        self._snapshot_token = object()
        self._snapshot_secret = secrets.token_bytes(32)

    def propose(self, state, scenario):
        inputs = self._input(state, scenario)
        try:
            result = self.fis.evaluate(inputs)
        except ValueError as exc:
            if "zero or non-finite area" in str(exc):
                return ControllerProposal(None, True)
            raise
        mus = dict(result.term_confidences)
        positive_counts = {}
        start = self._draw_count
        m = self.config["baselines"]["memoryless_population"]
        if self._script is not None and self._script.remaining < len(TERMS) * m:
            raise ValueError("memoryless scripted draws exhausted before proposal; no draw counter change")
        for term in TERMS:
            cf = 2 * mus[term] - 1
            for _ in range(m):
                draw = self._script.next_draw() if self._script is not None else self._rng.random()
                if csharp_roulette_select(cf, draw) > 0:
                    positive_counts[term] = positive_counts.get(term, 0) + 1
            positive_counts.setdefault(term, 0)
        # Draw accounting increments only after the complete proposal succeeds.
        consumed = len(TERMS) * m
        self._draw_count += consumed
        scores = {term: positive_counts[term] / m for term in TERMS}
        maximum = max(scores.values())
        if maximum == 0:
            selected = next(term for term in TERMS if mus[term] == max(mus.values()))
            basis = "no_positive_fraction_max_mu_fallback"
        else:
            selected = next(term for term in TERMS if scores[term] == maximum)
            basis = "same_step_positive_fraction"
        return ControllerProposal(self.representatives[selected], False, selected,
                                  (("draws_before", start), ("draws_consumed", consumed),
                                   ("draws_after", self._draw_count), ("positive_counts", tuple((t, positive_counts[t]) for t in TERMS)),
                                   ("selection_basis", basis), ("mu", mus[selected])))

    @property
    def draws_consumed(self):
        return self._draw_count

    def snapshot(self):
        state = self._script.snapshot() if self._script is not None else self._rng.getstate()
        policy = "scripted" if self._script is not None else "python_random"
        payload = (self.name, self._seed, self._draw_count, policy, state)
        tag = hmac.new(self._snapshot_secret, repr(payload).encode("utf-8"), hashlib.sha256).hexdigest()
        return (self.name, self._snapshot_token, self._seed, self._draw_count, policy, state, tag)

    def restore(self, snapshot):
        if (not isinstance(snapshot, tuple) or len(snapshot) != 7 or snapshot[0] != self.name
                or snapshot[1] is not self._snapshot_token or type(snapshot[2]) is not int or snapshot[2] != self._seed):
            raise ValueError("invalid memoryless controller snapshot")
        if type(snapshot[3]) is not int or snapshot[3] < 0:
            raise ValueError("memoryless controller snapshot draw count invalid")
        if snapshot[3] % (len(TERMS) * self.config["baselines"]["memoryless_population"]):
            raise ValueError("memoryless controller snapshot draw count is not a whole proposal count")
        if self._script is not None and snapshot[4] == "scripted":
            if type(snapshot[5]) is not int or snapshot[5] != snapshot[3]:
                raise ValueError("memoryless scripted snapshot position invalid")
            if snapshot[5] > self._script.snapshot() + self._script.remaining:
                raise ValueError("memoryless scripted snapshot exceeds configured stream")
        payload = (self.name, self._seed, snapshot[3], snapshot[4], snapshot[5])
        expected_tag = hmac.new(self._snapshot_secret, repr(payload).encode("utf-8"), hashlib.sha256).hexdigest()
        if not isinstance(snapshot[6], str) or not hmac.compare_digest(snapshot[6], expected_tag):
            raise ValueError("memoryless controller snapshot integrity check failed")
        if self._script is not None and snapshot[4] == "scripted":
            self._script.restore(snapshot[5])
        elif self._script is None and snapshot[4] == "python_random":
            probe = random.Random()
            try:
                probe.setstate(snapshot[5])
            except (TypeError, ValueError) as exc:
                raise ValueError("memoryless RNG snapshot state invalid") from exc
            self._rng.setstate(snapshot[5])
        else:
            raise ValueError("memoryless controller snapshot RNG policy differs")
        self._draw_count = snapshot[3]

    def reset(self, seed=None):
        if seed is not None:
            self._seed = _seed_value(seed)
        self._draw_count = 0
        if self._script is not None:
            self._script.reset()
        else:
            self._rng.seed(self._seed)


class EngineeredPFCController(ControllerAdapter):
    name = "engineered_pfc_v1_adapter"

    def __init__(self, config_path=CONFIG_PATH, *, seed=None, scripted_draws=None):
        super().__init__(config_path)
        self.engine = EngineeredPFC(scripted_draws=scripted_draws)
        if seed is not None:
            self.engine.reset(seed=_seed_value(seed))

    def propose(self, state, scenario):
        inputs = self._input(state, scenario)
        try:
            result = self.engine.step(inputs)
        except ValueError as exc:
            if "zero or non-finite area" in str(exc):
                return ControllerProposal(None, True)
            raise
        return ControllerProposal(self.representatives[result.selected_term], False, result.selected_term,
                                  (("selected_group", result.selected_group), ("confidence", result.confidence),
                                   ("reliability", result.reliability), ("draws_consumed", result.draws_consumed),
                                   ("startup_selection_override", result.startup_selection_override)))

    def snapshot(self):
        return self.engine.snapshot()

    @property
    def draws_consumed(self):
        return self.engine._draw_count

    def restore(self, snapshot):
        self.engine.restore(snapshot)

    def reset(self, seed=None):
        self.engine.reset(seed=seed)


class PIDController(ControllerAdapter):
    name = "conventional_pid_interface"

    def __init__(self, gains=None, config_path=CONFIG_PATH):
        super().__init__(config_path)
        configured = self.config["baselines"]["pid"]["default_gains"]
        gains = configured if gains is None else gains
        if not isinstance(gains, Mapping) or set(gains) != {"kp", "ki", "kd"}:
            raise ValueError("PID gains require exact kp/ki/kd mapping")
        self.gains = MappingProxyType({key: _finite(gains[key], "PID " + key) for key in ("kp", "ki", "kd")})
        if any(value < 0 for value in self.gains.values()):
            raise ValueError("PID gains must be nonnegative")
        self.integral = float(self.config["baselines"]["pid"]["integral_initial"])
        self.previous_speed = None
        self.steps = 0

    def propose(self, state, scenario):
        if not isinstance(state, PlantState) or not isinstance(scenario, ScenarioPoint):
            raise ValueError("PID requires current PlantState and ScenarioPoint")
        reference, _, _ = scenario.validate(self.config)
        speed = _finite(state.speed, "state.speed")
        acceleration = _finite(state.acceleration, "state.acceleration")
        plant = self.config["plant"]
        if not plant["speed_min"] <= speed <= plant["speed_max"]:
            raise ValueError("PID state speed outside plant domain")
        if not plant["acceleration_min"] <= acceleration <= plant["acceleration_max"]:
            raise ValueError("PID state acceleration outside plant domain")
        dt = self.config["plant"]["dt_seconds"]
        error = reference - speed
        derivative = 0.0 if self.previous_speed is None else -(speed - self.previous_speed) / dt
        candidate_integral = self.integral + error * dt
        kp, ki, kd = (self.gains[k] for k in ("kp", "ki", "kd"))
        raw_candidate = kp * error + ki * candidate_integral + kd * derivative
        low, high = self.config["conditioner"]["command_min"], self.config["conditioner"]["command_max"]
        saturated_high = raw_candidate > high and error > 0
        saturated_low = raw_candidate < low and error < 0
        if saturated_high or saturated_low:
            chosen_integral = self.integral
            raw = kp * error + ki * chosen_integral + kd * derivative
            integral_held = True
        else:
            chosen_integral = candidate_integral
            raw = raw_candidate
            integral_held = False
        if not math.isfinite(raw):
            raise ValueError("PID produced non-finite command")
        self.integral = chosen_integral
        self.previous_speed = speed
        self.steps += 1
        return ControllerProposal(raw, False, None,
                                  (("error", error), ("derivative_on_measurement", derivative),
                                   ("integral", self.integral), ("integral_held_by_anti_windup", integral_held),
                                   ("gains", tuple(self.gains.items())),
                                   ("future_tuning_protocol", "NOT_STARTED")))

    def snapshot(self):
        return ("pid", tuple(self.gains.items()), self.integral, self.previous_speed, self.steps)

    def restore(self, snapshot):
        if not isinstance(snapshot, tuple) or len(snapshot) != 5 or snapshot[0] != "pid" or snapshot[1] != tuple(self.gains.items()):
            raise ValueError("PID snapshot schema/gains mismatch")
        integral = _finite(snapshot[2], "PID snapshot integral")
        speed = None if snapshot[3] is None else _finite(snapshot[3], "PID snapshot previous_speed")
        if type(snapshot[4]) is not int or snapshot[4] < 0:
            raise ValueError("PID snapshot step index invalid")
        self.integral, self.previous_speed, self.steps = integral, speed, snapshot[4]

    def reset(self):
        self.integral = float(self.config["baselines"]["pid"]["integral_initial"])
        self.previous_speed = None
        self.steps = 0


def derive_term_representatives(fis_profile=None):
    if fis_profile is None:
        return _default_representatives()
    profile = fis_profile
    return _derive_representatives(profile)


@lru_cache(maxsize=1)
def _default_representatives():
    return _derive_representatives(_default_fis_profile())


def _derive_representatives(profile):
    grid = profile.grid_policy.grid_for(profile.output_range)
    representatives = {}
    for term, _ in profile.output_memberships:
        strengths = {name: float(name == term) for name in TERMS}
        result = mamdani_output(strengths, profile.output_memberships, grid,
                                implication_operator=profile.system["ImpMethod"],
                                aggregation_operator=profile.system["AggMethod"],
                                defuzzification=profile.system["DefuzzMethod"])
        if not math.isfinite(result.crisp_value) or not profile.output_range[0] <= result.crisp_value <= profile.output_range[1]:
            raise ValueError("single-term representative is invalid/outside output range")
        representatives[term] = result.crisp_value
    return MappingProxyType(representatives)


@dataclass(frozen=True)
class ConditionedControllerSnapshot:
    controller: object
    conditioner: object


class ConditionedController:
    """One controller plus the identical shared conditioner contract."""

    def __init__(self, controller, config_path=None):
        if not callable(getattr(controller, "propose", None)):
            raise ValueError("controller must implement propose")
        if not hasattr(controller, "config"):
            raise ValueError("controller must expose its validated R24 config")
        config = controller.config if config_path is None else load_r24_config(config_path)
        if config != controller.config:
            raise ValueError("conditioner config must exactly match the controller's validated R24 config")
        self.controller = controller
        self.conditioner = CommonOutputConditioner(config=config)

    def step(self, state, scenario):
        proposal = self.controller.propose(state, scenario)
        command = self.conditioner.condition(proposal, self.controller.config["plant"]["dt_seconds"])
        return ConditionedStep(self.controller.name, proposal, command)

    def snapshot(self):
        return ConditionedControllerSnapshot(self.controller.snapshot(), self.conditioner.snapshot())

    def restore(self, snapshot):
        if not isinstance(snapshot, ConditionedControllerSnapshot):
            raise ValueError("invalid conditioned controller snapshot")
        before = self.snapshot()
        try:
            self.conditioner.restore(snapshot.conditioner)
            self.controller.restore(snapshot.controller)
        except Exception as exc:
            try:
                self.conditioner.restore(before.conditioner)
                self.controller.restore(before.controller)
            except Exception as rollback_exc:
                raise RuntimeError("conditioned restore failed and rollback could not be completed") from rollback_exc
            raise ValueError("invalid conditioned controller snapshot; composite state was unchanged") from exc

    def reset(self):
        self.controller.reset()
        self.conditioner.reset()
