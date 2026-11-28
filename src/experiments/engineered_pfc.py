"""R23 engineering integration of the supplied FIS and source-semantic actuators.

Population, startup selection override, evidence-selection, and RNG stream policy are engineering
choices. This is neither a source-confirmed PFC implementation nor a plant.
"""

from __future__ import annotations

import json
import hashlib
import math
import random
from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType

from src.fuzzy.source_fis import load_supplied_fis_profile
from src.source_audit import ROOT, audit_source_materials
from src.stochastic.source_virtual_actuator import ElementaryActuator, csharp_cf_to_probability, csharp_roulette_select

CONFIG_PATH = ROOT / "config" / "engineered_pfc_v1.json"
EXPECTED_TERMS = ("nHigh", "None", "pHigh", "nMedium", "pMedium", "nLow", "pLow")
EXPECTED_FIELDS = {
    "schema", "name", "profile_class", "provenance", "population_per_term", "seed", "rng_policy",
    "startup_selection_override_steps", "update_policy", "aggregation_policy", "evidence_transform", "selection_policy",
    "confidence_policy", "reliability_policy", "zero_area_policy", "reset_policy", "snapshot_policy",
}


def _ordered(values, label):
    if isinstance(values, (str, bytes, Mapping, Set)):
        raise ValueError("{} must be an ordered iterable".format(label))
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError("{} must be an ordered iterable".format(label)) from exc


def _select_term(terms, mu, active_scores, *, startup_override):
    """Stable engineering selector, factored for an independent tie/fallback oracle."""
    if startup_override:
        maximum = max(mu.values())
        return next(term for term in terms if mu[term] == maximum), "startup_fis_mu_override"
    maximum_active = max(active_scores.values())
    if maximum_active > 0:
        return next(term for term in terms if active_scores[term] == maximum_active), "active_fraction"
    maximum_mu = max(mu.values())
    return next(term for term in terms if mu[term] == maximum_mu), "no_active_fis_mu_fallback"


def _group_for_term(term):
    if term in ("pHigh", "pMedium", "pLow"):
        return "POS"
    if term in ("nHigh", "nMedium", "nLow"):
        return "NEG"
    if term == "None":
        return "STOP"
    raise ValueError("unknown FIS output term for POS/NEG/STOP grouping")


def _validate_config(path=CONFIG_PATH):
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError("cannot read engineered PFC config") from exc
    if not isinstance(data, dict) or set(data) != EXPECTED_FIELDS:
        raise ValueError("engineered PFC config has missing/extra fields")
    if data["schema"] != "engineered-pfc-config-v1" or data["name"] != "engineered_pfc_v1":
        raise ValueError("unsupported engineered PFC profile identifier")
    if data["profile_class"] != "engineering_choice_not_source_claim":
        raise ValueError("engineered PFC must identify engineering choices explicitly")
    prov = data["provenance"]
    prov_fields = {"fis_profile", "fis_source", "fis_sha256", "source_manifest", "actuator_repository", "actuator_commit"}
    if not isinstance(prov, dict) or set(prov) != prov_fields:
        raise ValueError("engineered PFC provenance has missing/extra fields")
    manifest, _ = audit_source_materials()
    expected_prov = {
        "fis_profile": "supplied_fis_v14_mamdani", "fis_source": manifest["fis"]["path"],
        "fis_sha256": manifest["fis"]["sha256"], "source_manifest": "source_materials/manifest.json",
        "actuator_repository": manifest["repository"]["url"], "actuator_commit": manifest["repository"]["commit"],
    }
    if prov != expected_prov:
        raise ValueError("engineered PFC source links differ from pinned manifests")
    if type(data["population_per_term"]) is not int or data["population_per_term"] < 1:
        raise ValueError("population_per_term must be a positive integer")
    if (type(data["seed"]) is not int or type(data["startup_selection_override_steps"]) is not int
            or data["startup_selection_override_steps"] < 0):
        raise ValueError("seed and nonnegative startup_selection_override_steps must be explicit integers")
    exact_text = {
        "rng_policy": "python_random.Random explicit seed; term order then actuator index; no System.Random parity",
        "update_policy": "every actuator in every output-term bank receives exactly one source-semantic roulette-selected sign per valid FIS step",
        "aggregation_policy": "mu per output term is max of FIS weighted rule firings for that consequent, in FIS output MF order",
        "evidence_transform": "cf=2*mu-1; source Roulette piecewise map; select +1 iff draw<=p",
        "selection_policy": "during the first startup_selection_override_steps choose first max-mu term while all actuator banks still update; this is an engineering selection override, not physical actuator warmup completion or proof of activation latency; afterwards choose first max A/M term if any bank has A>0; if no active actuators choose first max-mu term; ties preserve FIS output MF order",
        "confidence_policy": "selected bank active fraction A/M when active-fraction selection applies; otherwise selected term mu",
        "reliability_policy": "selected bank non-PE fraction (P+A)/M after update",
        "zero_area_policy": "reject before any random draw; no bank state changes",
        "reset_policy": "reset(seed optional) restores every actuator to PE and resets the current Python seeded stream or scripted stream to its beginning; each reset opens a distinct restorable stream identity",
        "snapshot_policy": "immutable same-instance token-bound snapshot captures all actuator counters/states, step/draw counts, seed, and RNG state; restore validates issued stream/seed history, exact RNG fingerprint, step-draw relation, unique ordered banks, reachable actuator states, and integrity before atomic mutation; snapshots cannot cross engine instances",
    }
    if any(data[key] != value for key, value in exact_text.items()):
        raise ValueError("engineered PFC policy text differs from supported execution contract")
    return MappingProxyType(dict(data)), MappingProxyType(dict(prov))


@dataclass(frozen=True)
class TermBankDiagnostic:
    term: str
    mu: float
    cf: float
    probability: float
    PE: int
    P: int
    A: int
    PE_fraction: float
    P_fraction: float
    A_fraction: float


@dataclass(frozen=True)
class EngineeredStepDiagnostic:
    profile: str
    seed: int
    step_index: int
    input_values: tuple
    fis_crisp_output: float
    fis_area: float
    rule_firings: tuple
    term_banks: tuple
    selected_term: str
    selected_group: str
    selection_basis: str
    confidence: float
    reliability: float
    startup_selection_override: bool
    draws_before: int
    draws_consumed: int
    draws_after: int


@dataclass(frozen=True)
class EngineeredSnapshot:
    profile: str
    term_order: tuple
    population_per_term: int
    seed: int
    step_index: int
    draw_count: int
    banks: tuple
    rng_state: object
    instance_token: object = field(repr=False, compare=False)
    stream_token: object = field(repr=False, compare=False)
    integrity: str = field(repr=False)


def _snapshot_payload(profile, term_order, population, seed, step_index, draw_count, banks,
                      rng_state, token, stream_token):
    return (profile, term_order, population, seed, step_index, draw_count, banks, rng_state,
            id(token), id(stream_token))


def _snapshot_digest(*payload):
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def _rng_fingerprint(state):
    return hashlib.sha256(repr(state).encode("utf-8")).hexdigest()


class ScriptedEngineDraws:
    """Replayable explicit scripted uniform stream used for semantic tests."""

    def __init__(self, draws):
        values = _ordered(draws, "scripted draws")
        normalized = []
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError("scripted draw {} must be finite in [0,1)".format(index))
            value = float(value)
            if not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError("scripted draw {} must be finite in [0,1)".format(index))
            normalized.append(value)
        self._values = tuple(normalized)
        self._position = 0

    def next_draw(self):
        if self._position >= len(self._values):
            raise ValueError("scripted engine draws exhausted")
        value = self._values[self._position]
        self._position += 1
        return value

    def snapshot(self):
        return self._position

    def restore(self, position):
        if type(position) is not int or not 0 <= position <= len(self._values):
            raise ValueError("scripted draw snapshot position invalid")
        self._position = position

    def reset(self):
        self._position = 0

    @property
    def remaining(self):
        return len(self._values) - self._position


class EngineeredPFC:
    """Persistent per-output-term banks; a separate engineering integration."""

    def __init__(self, config_path=CONFIG_PATH, *, scripted_draws=None):
        config, _ = _validate_config(config_path)
        fis = load_supplied_fis_profile()
        terms = tuple(mf["name"] for mf in fis.outputs[0]["memberships"])
        if terms != EXPECTED_TERMS:
            raise ValueError("supplied FIS output term order differs from engineered profile contract")
        if scripted_draws is not None and not isinstance(scripted_draws, ScriptedEngineDraws):
            raise ValueError("scripted_draws must be ScriptedEngineDraws")
        object.__setattr__(self, "_locked", False)
        self.name = config["name"]
        self._config = config
        self._fis = fis
        self._terms = terms
        self._population = config["population_per_term"]
        self._seed = config["seed"]
        self._stream_token = object()
        self._known_streams = []
        self._step_index = 0
        self._draw_count = 0
        self._instance_token = object()
        self._scripted = (ScriptedEngineDraws(scripted_draws._values)
                          if scripted_draws is not None else None)
        self._rng = random.Random(self._seed) if scripted_draws is None else None
        self._banks = {term: [ElementaryActuator() for _ in range(self._population)] for term in terms}
        self._register_stream()
        object.__setattr__(self, "_locked", True)

    def _rng_state(self):
        return ("scripted", self._scripted.snapshot()) if self._scripted is not None else ("python_random", self._rng.getstate())

    def _register_stream(self):
        state = self._rng_state()
        self._known_streams.append({"token": self._stream_token, "seed": self._seed,
                                    "state_fingerprints": [_rng_fingerprint(state)]})

    def __setattr__(self, name, value):
        if getattr(self, "_locked", False):
            raise AttributeError("EngineeredPFC attributes are immutable; use reset/restore")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        if getattr(self, "_locked", False):
            raise AttributeError("EngineeredPFC attributes are immutable; use reset/restore")
        object.__delattr__(self, name)

    @property
    def term_order(self):
        return self._terms

    @property
    def population_per_term(self):
        return self._population

    def _next_draw(self):
        value = self._scripted.next_draw() if self._scripted is not None else self._rng.random()
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)) or not 0 <= float(value) < 1:
            raise ValueError("draw source returned a non-finite value outside [0,1)")
        object.__setattr__(self, "_draw_count", self._draw_count + 1)
        return float(value)

    def step(self, input_values):
        # FIS validation/inference occurs before any RNG draw or bank mutation.
        fis_result = self._fis.evaluate(input_values)
        mu = dict(fis_result.term_confidences)
        if tuple(mu) != self._terms or any(not math.isfinite(value) or not 0 <= value <= 1 for value in mu.values()):
            raise ValueError("FIS returned malformed output-term evidence")
        cf = {term: 2.0 * mu[term] - 1.0 for term in self._terms}
        probability = {term: csharp_cf_to_probability(cf[term]) for term in self._terms}
        expected_draws = len(self._terms) * self._population
        if self._scripted is not None and self._scripted.remaining < expected_draws:
            raise ValueError("scripted engine draws exhausted before step; no state or draw changes made")
        before = self._draw_count
        counts = {}
        for term in self._terms:
            bank = self._banks[term]
            for actuator in bank:
                alpha = csharp_roulette_select(cf[term], self._next_draw())
                actuator.process_input(alpha)
            counts[term] = (sum(a.state == "PE" for a in bank),
                            sum(a.state == "P" for a in bank),
                            sum(a.state == "A" for a in bank))
            if sum(counts[term]) != self._population:
                raise RuntimeError("actuator bank population invariant failed")
        index = self._step_index
        startup_override = index < self._config["startup_selection_override_steps"]
        active_scores = {term: counts[term][2] / self._population for term in self._terms}
        selected, basis = _select_term(self._terms, mu, active_scores, startup_override=startup_override)
        pe, p, active = counts[selected]
        selected_score = active_scores[selected]
        confidence = selected_score if basis == "active_fraction" else mu[selected]
        reliability = (p + active) / self._population
        selected_group = _group_for_term(selected)
        term_rows = tuple(TermBankDiagnostic(term, mu[term], cf[term], probability[term], *counts[term],
                                             counts[term][0] / self._population,
                                             counts[term][1] / self._population,
                                             counts[term][2] / self._population)
                          for term in self._terms)
        object.__setattr__(self, "_step_index", self._step_index + 1)
        stream_record = next(item for item in self._known_streams if item["token"] is self._stream_token)
        del stream_record["state_fingerprints"][self._step_index:]
        stream_record["state_fingerprints"].append(_rng_fingerprint(self._rng_state()))
        consumed = self._draw_count - before
        if consumed != len(self._terms) * self._population:
            raise RuntimeError("fixed draw-order/count invariant failed")
        return EngineeredStepDiagnostic(
            self.name, self._seed, index, tuple(fis_result.input_values), fis_result.crisp_output, fis_result.area,
            tuple(fis_result.rule_firings), term_rows, selected, selected_group,
            basis, confidence, reliability, startup_override, before, consumed, self._draw_count)

    def snapshot(self):
        banks = tuple((term, tuple((act.state, act.Ip, act.Ia) for act in self._banks[term])) for term in self._terms)
        rng_state = self._rng_state()
        payload = _snapshot_payload(self.name, self._terms, self._population, self._seed,
                                    self._step_index, self._draw_count, banks, rng_state,
                                    self._instance_token, self._stream_token)
        return EngineeredSnapshot(self.name, self._terms, self._population, self._seed,
                                  self._step_index, self._draw_count, banks, rng_state,
                                  self._instance_token, self._stream_token, _snapshot_digest(*payload))

    def restore(self, snapshot):
        if not isinstance(snapshot, EngineeredSnapshot) or snapshot.profile != self.name or snapshot.term_order != self._terms or snapshot.population_per_term != self._population:
            raise ValueError("snapshot belongs to a different engineered PFC profile")
        if snapshot.instance_token is not self._instance_token:
            raise ValueError("snapshot belongs to a different EngineeredPFC instance/stream")
        stream_record = next((item for item in self._known_streams if item["token"] is snapshot.stream_token), None)
        if stream_record is None or stream_record["seed"] != snapshot.seed:
            raise ValueError("snapshot seed does not match an issued RNG stream for this instance")
        if (type(snapshot.step_index) is not int or snapshot.step_index < 0
                or type(snapshot.draw_count) is not int or snapshot.draw_count < 0
                or isinstance(snapshot.seed, bool) or not isinstance(snapshot.seed, Integral)):
            raise ValueError("snapshot counters/seed are invalid")
        if snapshot.draw_count != snapshot.step_index * len(self._terms) * self._population:
            raise ValueError("snapshot draw_count is inconsistent with completed steps")
        if not isinstance(snapshot.banks, tuple) or len(snapshot.banks) != len(self._terms):
            raise ValueError("snapshot bank dimensions are invalid")
        if not isinstance(snapshot.rng_state, tuple) or len(snapshot.rng_state) != 2:
            raise ValueError("snapshot RNG state/tag schema is invalid")
        rng_tag, rng_payload = snapshot.rng_state
        if self._scripted is None and rng_tag == "python_random":
            try:
                random.Random().setstate(rng_payload)
            except (TypeError, ValueError) as exc:
                raise ValueError("snapshot Python RNG state is invalid") from exc
        elif self._scripted is not None and rng_tag == "scripted":
            if type(rng_payload) is not int or not 0 <= rng_payload <= len(self._scripted._values):
                raise ValueError("snapshot scripted RNG position is invalid")
        else:
            raise ValueError("snapshot RNG policy differs from engine")
        if (snapshot.step_index >= len(stream_record["state_fingerprints"])
                or stream_record["state_fingerprints"][snapshot.step_index] != _rng_fingerprint(snapshot.rng_state)):
            raise ValueError("snapshot RNG state/seed does not match the issued stream history")
        candidate = {}
        for bank_index, bank_record in enumerate(snapshot.banks):
            if not isinstance(bank_record, tuple) or len(bank_record) != 2:
                raise ValueError("snapshot bank record {} must be a (term, actuators) tuple".format(bank_index))
            term, rows = bank_record
            if not isinstance(term, str):
                raise ValueError("snapshot bank record {} term must be a string".format(bank_index))
            if term not in self._terms or term in candidate:
                raise ValueError("snapshot bank terms must be unique and known")
            if not isinstance(rows, tuple) or len(rows) != self._population:
                raise ValueError("snapshot bank dimensions are invalid")
            actuators = []
            for actuator_index, actuator_record in enumerate(rows):
                if not isinstance(actuator_record, tuple) or len(actuator_record) != 3:
                    raise ValueError("snapshot bank {!r} actuator {} must be a (state, Ip, Ia) tuple".format(term, actuator_index))
                state, ip, ia = actuator_record
                if state not in ("PE", "P", "A") or type(ip) is not int or type(ia) is not int:
                    raise ValueError("snapshot bank {!r} actuator {} state/counters are invalid".format(term, actuator_index))
                reachable = ((state == "PE" and ip == 0 and ia == 0)
                             or (state == "P" and ia == 0 and ip in (-1, 0, 1, 2))
                             or (state == "A" and ip == 0 and ia in (-1, 0, 1, 2, 3)))
                if not reachable:
                    raise ValueError("snapshot bank {!r} actuator {} state is unreachable under source transitions".format(term, actuator_index))
                actuator = ElementaryActuator()
                actuator.state, actuator.Ip, actuator.Ia = state, ip, ia
                actuators.append(actuator)
            candidate[term] = actuators
        if tuple(candidate) != self._terms:
            raise ValueError("snapshot bank order differs from profile term order")
        payload = _snapshot_payload(snapshot.profile, snapshot.term_order, snapshot.population_per_term,
                                    snapshot.seed, snapshot.step_index, snapshot.draw_count, snapshot.banks,
                                    snapshot.rng_state, snapshot.instance_token, snapshot.stream_token)
        if snapshot.integrity != _snapshot_digest(*payload):
            raise ValueError("snapshot integrity check failed")
        # All structural, semantic, RNG, and integrity checks precede mutation.
        if rng_tag == "python_random":
            self._rng.setstate(rng_payload)
        else:
            self._scripted.restore(rng_payload)
        object.__setattr__(self, "_banks", candidate)
        object.__setattr__(self, "_seed", int(snapshot.seed))
        object.__setattr__(self, "_stream_token", snapshot.stream_token)
        object.__setattr__(self, "_step_index", snapshot.step_index)
        object.__setattr__(self, "_draw_count", snapshot.draw_count)

    def reset(self, seed=None):
        if seed is None:
            seed = self._config["seed"]
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("reset seed must be an integer")
        object.__setattr__(self, "_seed", int(seed))
        stream_token = object()
        object.__setattr__(self, "_stream_token", stream_token)
        object.__setattr__(self, "_banks", {
            term: [ElementaryActuator() for _ in range(self._population)] for term in self._terms
        })
        object.__setattr__(self, "_step_index", 0)
        object.__setattr__(self, "_draw_count", 0)
        if self._scripted is not None:
            self._scripted.reset()
        else:
            self._rng.seed(self._seed)
        self._register_stream()
