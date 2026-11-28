"""Frozen calibration/independent-confirmation runner for the 49-rule candidate.

This is deliberately separate from the historical controllers and experiments.
Only the post-play correction is scaled; the common feedforward and conditioner
remain unchanged. Run with ``--stage calibration`` first. Confirmation is guarded
by a frozen calibration-selection manifest.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.experiments import r29f_fast_search as fast
from src.experiments import tank_49rule_candidate as base
from src.fuzzy.source_fis import SourceFISResult, _finite as _fis_finite
from src.fuzzy.membership import trapmf, trimf
from src.simulation.r24_core import CommonOutputConditioner, ControllerProposal

ROOT = base.ROOT
CONFIG_PATH = ROOT / "config" / "tank_49rule_two_stage_20261013.json"
OUTPUT_DIR = ROOT / "results" / "tank_49rule_two_stage_20261013"
METHODS = ("full_dynamic", "stationary_banks_same_play", "tsk_scale_0.8")
GAMMAS = (0.25, 0.5, 1.0)
MAX_WORKERS = 4
_WORKER_PROFILE = None
_WORKER_CONFIG = None
_WORKER_PROVENANCE = None


class _MemoizedProfile:
    """Exact fixed-output-MF evaluation plus exact-input memoization.

    The output membership values are immutable samples on the profile's own
    grid. Rule evaluation and Mamdani integration retain the source operation
    order; this removes repeated output-MF function calls without approximation.
    """
    def __init__(self, profile, capacity=4096):
        self._profile = profile
        if (profile.system["ImpMethod"] != "min" or profile.system["AggMethod"] != "max"
                or profile.system["DefuzzMethod"] != "centroid"):
            raise ValueError("fixed-grid evaluator only supports the candidate's unchanged Mamdani methods")
        self._capacity = int(capacity)
        self._values = {}
        self._output_terms = tuple(mf["name"] for mf in profile.outputs[0]["memberships"])
        self._grid = profile.grid_policy.grid_for(profile.output_range)
        self._sampled_output_mfs = {}
        for term, spec in profile.output_memberships:
            kind, params = spec["kind"], spec["parameters"]
            fn = trimf if kind == "trimf" else trapmf
            self._sampled_output_mfs[term] = tuple(fn(x, *params) for x in self._grid)

    def __getattr__(self, name):
        return getattr(self._profile, name)

    def evaluate(self, input_values):
        names = tuple(variable["name"] for variable in self._profile.inputs)
        if not hasattr(input_values, "keys") or set(input_values.keys()) != set(names):
            raise ValueError("input variable names must match the parsed FIS inputs exactly")
        normalized = {}
        for variable in self._profile.inputs:
            name = variable["name"]
            value = _fis_finite(input_values[name], "input {}".format(name))
            lower, upper = variable["range"]
            if not lower <= value <= upper:
                raise ValueError("input {} must lie in declared range [{}, {}]".format(name, lower, upper))
            normalized[name] = value
        key = tuple(normalized[name] for name in names)
        if key in self._values:
            return self._values[key]
        result = self._evaluate_fixed_grid(normalized)
        if len(self._values) >= self._capacity:
            self._values.pop(next(iter(self._values)))
        self._values[key] = result
        return result

    def _evaluate_fixed_grid(self, input_values):
        if not hasattr(input_values, "keys"):
            raise ValueError("input_values must map exact FIS input variable names to values")
        names = tuple(variable["name"] for variable in self._profile.inputs)
        if set(input_values.keys()) != set(names):
            raise ValueError("input variable names must match the parsed FIS inputs exactly")
        values = {}
        degrees = {}
        for variable in self._profile.inputs:
            name = variable["name"]
            x = _fis_finite(input_values[name], "input {}".format(name))
            lower, upper = variable["range"]
            if not lower <= x <= upper:
                raise ValueError("input {} must lie in declared range [{}, {}]".format(name, lower, upper))
            values[name] = x
            degrees[name] = {
                mf["name"]: (trimf if mf["type"] == "trimf" else trapmf)(x, *mf["parameters"])
                for mf in variable["memberships"]
            }
        strengths = {term: 0.0 for term in self._output_terms}
        firings = []
        for rule in self._profile.rules:
            antecedent_degrees = []
            for variable, term in zip(self._profile.inputs, rule["antecedents"]):
                if term is not None:
                    antecedent_degrees.append(degrees[variable["name"]][term])
            if not antecedent_degrees:
                raise ValueError("source FIS rule cannot have only don't-care antecedents")
            firing = min(antecedent_degrees) if rule["connection"] == "AND" else max(antecedent_degrees)
            weighted = firing * rule["weight"]
            term = rule["consequent"]
            strengths[term] = max(strengths[term], weighted)
            firings.append((rule["index"], firing, weighted, term))
        aggregate = []
        for index, _ in enumerate(self._grid):
            memberships = []
            for term in self._output_terms:
                degree = self._sampled_output_mfs[term][index]
                confidence = strengths[term]
                memberships.append(min(confidence, degree))
            aggregate.append(max(memberships))
        crisp, area = _integrate_same_as_mamdani(self._grid, aggregate)
        return SourceFISResult(
            tuple((name, values[name]) for name in names), tuple(firings),
            tuple((term, strengths[term]) for term in self._output_terms), crisp,
            area, self._grid, tuple(aggregate))


def _integrate_same_as_mamdani(xs, aggregate):
    """Numerically identical composite-trapezoid centroid path from mamdani_output."""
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
    return crisp, area


class _LongHorizonTank(fast.ScreeningPlant):
    """Original plant step with an observation stream indexed through all 600 ticks."""
    def __init__(self, regime, seed, steps):
        super().__init__("nonlinear_tank", regime, seed)
        self.observation_corruption = fast.sensor_corruption_stream(seed, regime, steps)

    def observe(self):
        error = self.target - self.x
        noise, outlier = self.observation_corruption[self.i]
        observed = max(-1.0, min(1.0, (error + noise + outlier) / 0.65))
        delay = self.regime.get("observation_delay", 0)
        self.obs_history.append(observed)
        if delay and self.i >= delay:
            observed = self.obs_history[-(delay + 1)]
        normalized_rate = max(-1.0, min(1.0, self.v / 0.8))
        return observed, -normalized_rate, normalized_rate


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json_hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_config():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg.get("schema") != "tank-49rule-two-stage-v1":
        raise ValueError("two-stage protocol schema mismatch")
    if tuple(cfg["methods"]) != METHODS:
        raise ValueError("frozen method roster changed")
    if tuple(cfg["calibration"]["gammas"]) != GAMMAS:
        raise ValueError("frozen calibration gamma roster changed")
    return cfg


def _source_paths(cfg):
    return [
        "config/tank_49rule_two_stage_20261013.json",
        "config/tank_49rule_nominal_validation.json",
        "config/source_derived_profiles.json", "config/r24_simulation.json",
        "src/experiments/tank_49rule_two_stage.py",
        "src/experiments/tank_49rule_candidate.py", "src/experiments/tank_completion.py",
        "src/experiments/r29f_fast_search.py", "src/experiments/mean_field_pfc.py",
        "src/experiments/r29c_pfc_variants.py", "src/experiments/wave12_fuzzy.py",
        "src/fuzzy/source_fis.py", "src/fuzzy/mamdani.py", "src/fuzzy/membership.py",
        "src/source_audit.py", "src/simulation/r24_core.py",
        "src/stochastic/source_virtual_actuator.py",
        cfg["source_candidate_path"],
    ]


def _provenance(cfg):
    return {path: _sha256(ROOT / path) for path in _source_paths(cfg)}


def _physical_authority_audit(cfg):
    target = float(cfg["model"]["target"])
    qout = 0.32 * math.sqrt(target)
    amplitudes = sorted(set(float(case["external_flow"])
                            for section in (cfg["calibration"]["cases"],
                                            cfg["confirmation_plan_frozen_before_calibration"]["cases"])
                            for case in section))
    rows = []
    for disturbance in amplitudes:
        inflow_required = qout - disturbance
        ueq = (inflow_required / 0.9) ** 2
        residual = 0.9 * math.sqrt(ueq) - qout + disturbance
        if not 0.0 < ueq < 1.0 or abs(residual) > 1e-12:
            raise ValueError("fixed event flow lacks strict actuator authority at the target")
        rows.append({"external_flow": disturbance, "target_outflow": qout,
                     "equilibrium_normalized_command": ueq, "balance_residual": residual,
                     "strict_actuator_margin": min(ueq, 1.0 - ueq)})
    return {"target": target, "flow_gain": 0.9, "target_outflow": qout,
            "cases": rows, "scope_limit": "Equilibrium authority only; not closed-loop stability or no-overflow proof."}


def _fixed_grid_equivalence_preflight(profile, cfg):
    """Exact FIS-result and short legacy-controller equivalence before full runs."""
    fast_profile = _MemoizedProfile(profile)
    probes = [
        {"Speed": -85.0, "Angle": -45.0, "Acceleration": -120.0},
        {"Speed": 0.0, "Angle": 0.0, "Acceleration": 0.0},
        {"Speed": 85.0, "Angle": 45.0, "Acceleration": 120.0},
        {"Speed": -42.5, "Angle": -10.8, "Acceleration": 28.8},
    ]
    rng = random.Random(2026101398)
    for _ in range(32):
        probes.append({"Speed": rng.uniform(-85.0, 85.0),
                       "Angle": rng.uniform(-45.0, 45.0),
                       "Acceleration": rng.uniform(-120.0, 120.0)})
    for inputs in probes:
        if fast_profile.evaluate(inputs) != profile.evaluate(inputs):
            raise ValueError("fixed output-MF evaluator differs from exact source FIS result")

    old_cfg = json.loads((ROOT / "config" / "tank_49rule_nominal_validation.json").read_text(encoding="utf-8"))
    short_cfg = copy.deepcopy(old_cfg)
    case = cfg["calibration"]["cases"][0]
    plant_spec = short_cfg["plant_and_signal"]
    plant_spec["steps"] = 20
    plant_spec["initial_states"] = [case["initial_state"]]
    plant_spec["plant_command_delay_steps"] = case["control_delay_steps"]
    plant_spec["sensor_noise_std"] = case["sensor_noise_std"]
    plant_spec["random_seed"] = case["seed"]
    plant_spec["disturbance_amplitude"] = 0.0  # the fixed calibration event starts at tick 120
    comparisons = []
    for method in METHODS:
        old = base._closed_loop(profile, method, case["initial_state"], short_cfg)["traces"]
        new = _simulate({"stage": "calibration", "case": case, "method": method, "gamma": 1.0},
                        profile, cfg, "preflight", steps_override=20)["traces"]
        field_map = (("state", "state"), ("latent_state", "latent_state"), ("observations", "observation"),
                     ("upstream_correction", "upstream_correction"),
                     ("post_play_correction", "post_play_correction"),
                     ("feedforward_command", "target_command"), ("conditioned_command", "conditioned_command"),
                     ("normalized_command", "normalized_command"), ("delayed_command", "delayed_command"),
                     ("inflow", "inflow"), ("outflow", "outflow"), ("requested_inputs", "requested_inputs"),
                     ("effective_inputs", "effective_inputs"), ("projection_applied", "projection_applied"))
        max_difference = 0.0
        for old_name, new_name in field_map:
            for old_row, new_row in zip(old[old_name], new[new_name]):
                if isinstance(old_row, dict):
                    if old_row != new_row:
                        raise ValueError("fixed-grid input projection differs for {}".format(method))
                elif isinstance(old_row, (list, tuple)):
                    max_difference = max(max_difference, max(abs(float(a)-float(b)) for a, b in zip(old_row, new_row)))
                else:
                    max_difference = max(max_difference, abs(float(old_row)-float(new_row)))
        if max_difference != 0.0:
            raise ValueError("fixed-grid runner differs from legacy 20-step path for {}: {}".format(method, max_difference))
        comparisons.append({"method": method, "steps": 20, "max_abs_difference": max_difference})
    return {"fixed_output_mf_result_exact": True, "golden_input_count": len(probes),
            "legacy_prefix_comparisons": comparisons,
            "scope": "Exact equality on declared FIS inputs and 20-step calibration-case prefixes; no approximation or changed controller state update."}


def _case_roster(cfg, stage, selected=None):
    case_section = "calibration" if stage == "calibration" else "confirmation_plan_frozen_before_calibration"
    cases = cfg[case_section]["cases"]
    jobs = []
    if stage == "calibration":
        for case in cases:
            for method in METHODS:
                for gamma in GAMMAS:
                    jobs.append({"stage": stage, "case": case, "method": method, "gamma": gamma})
    else:
        if selected is None:
            raise ValueError("confirmation roster requires frozen selected gains")
        if set(selected) != set(METHODS):
            raise ValueError("selection manifest does not contain all methods")
        for case in cases:
            for method in METHODS:
                jobs.append({"stage": stage, "case": case, "method": method, "gamma": selected[method]})
    return jobs


def _job_key(job):
    case = job["case"]
    return (job["stage"], case["case_id"], job["method"], float(job["gamma"]))


def _regime(cfg, case):
    model = cfg["model"]
    return {"reference_target": model["target"], "observation_delay": model["error_delay_steps"],
            "wave5_delay_steps": case["control_delay_steps"],
            "wave5_disturbance_amplitude": case["external_flow"],
            "sensor_noise": case["sensor_noise_std"], "sensor_outlier_probability": 0.0,
            "sensor_outlier_magnitude": 0.0, "gain": model["gain"],
            "effectiveness_loss": model["effectiveness_loss"],
            "fault_start": model["external_flow_event_steps"][0],
            "fault_end": model["external_flow_event_steps"][1]}


def _simulate(job, profile, cfg, provenance, steps_override=None):
    with base._isolated_projection_cache():
        return _simulate_isolated(job, profile, cfg, provenance, steps_override)


def _simulate_isolated(job, profile, cfg, provenance, steps_override=None):
    case, method, gamma = job["case"], job["method"], float(job["gamma"])
    model = cfg["model"]
    dt, steps, target = float(model["dt_seconds"]), int(steps_override or model["steps"]), float(model["target"])
    u_ff = float(model["nominal_feedforward_normalized"])
    c_ff = 85.0 * u_ff
    regime = _regime(cfg, case)
    plant = _LongHorizonTank(regime, int(case["seed"]), steps)
    sensor_wave_sha256 = _json_hash(plant.observation_corruption)
    plant.x, plant.v = float(case["initial_state"]), 0.0
    profile = _MemoizedProfile(profile)
    controller, play_enabled = base._fresh_controller(method, profile)
    conditioner = CommonOutputConditioner()
    deadband = base._deadband(profile)
    play_state = 0.0
    traces = {key: [] for key in (
        "state", "latent_state", "observation", "upstream_correction", "post_play_correction",
        "gamma_correction", "target_command", "conditioned_command", "normalized_command",
        "delayed_command", "inflow", "outflow", "projection_applied", "requested_inputs",
        "effective_inputs", "play_branch")}
    latent_outside = 0
    latent_min, latent_max = float("inf"), float("-inf")
    plant_clips = 0
    command_saturations = 0
    conditioned_saturations = 0
    for _ in range(steps):
        observation = tuple(float(v) for v in plant.observe())
        requested_inputs = {"Speed": 85.0 * observation[0], "Angle": 45.0 * observation[1],
                            "Acceleration": 120.0 * observation[2]}
        effective_inputs = fast._wave12_effective_inputs(requested_inputs, profile, controller.coverage_knobs)
        projected = effective_inputs != requested_inputs
        upstream, after_play, play_state, branch = base._method_step(
            controller, method, observation, play_enabled, play_state, deadband)
        correction = gamma * float(after_play)
        unbounded = c_ff + correction
        requested = min(85.0, max(0.0, unbounded))
        command_saturations += int(requested != unbounded)
        conditioned = conditioner.condition(ControllerProposal(requested, False, None, ()), dt)
        conditioned_saturations += int(conditioned.command != requested)
        normalized = min(1.0, max(0.0, conditioned.command / 85.0))
        # Keep the original ScreeningPlant.step as the plant authority. Reconstruct
        # its exact delayed input for diagnostics; L=0 is current-command actuation.
        if case["control_delay_steps"] == 0:
            delayed = normalized
        elif plant.i >= case["control_delay_steps"]:
            delayed = plant.command_delay[plant.i - case["control_delay_steps"]]
        else:
            delayed = 0.0
        active = plant.start <= plant.i < plant.end
        disturbance = float(case["external_flow"]) if active else 0.0
        latent = plant.x + dt * (0.9 * math.sqrt(max(0.0, delayed)) * (1.0 - 0.0)
                                 - 0.32 * math.sqrt(max(0.0, plant.x)) + disturbance)
        latent_min, latent_max = min(latent_min, latent), max(latent_max, latent)
        latent_outside += int(latent < 0.0 or latent > 1.0)
        inflow = 0.9 * math.sqrt(max(0.0, delayed))
        outflow = 0.32 * math.sqrt(max(0.0, plant.x))
        violations_before = plant.violations
        state, _ = plant.step(normalized)
        plant_clips += plant.violations - violations_before
        for name, value in (
            ("state", state), ("latent_state", latent), ("observation", list(observation)),
            ("upstream_correction", upstream), ("post_play_correction", after_play),
            ("gamma_correction", correction), ("target_command", requested),
            ("conditioned_command", conditioned.command), ("normalized_command", normalized),
            ("delayed_command", delayed), ("inflow", inflow), ("outflow", outflow),
            ("projection_applied", projected), ("requested_inputs", requested_inputs),
            ("effective_inputs", effective_inputs), ("play_branch", branch)):
            traces[name].append(value)
    metrics = _metrics(traces, target, dt, plant_clips, latent_outside, latent_min, latent_max,
                       command_saturations, conditioned_saturations)
    return {"stage": job["stage"], "case": case, "method": method, "gamma": gamma,
            "metrics": metrics, "traces": traces, "sensor_wave_sha256": sensor_wave_sha256,
            "status": "ok", "provenance_sha256": provenance}


def _metrics(traces, target, dt, plant_clips, latent_outside, latent_min, latent_max,
             command_saturations, conditioned_saturations):
    states = traces["state"]
    errors = [target - float(x) for x in states]
    commands = [float(x) for x in traces["normalized_command"]]
    tail = states[-100:]
    band = [abs(float(x) - target) <= 0.05 for x in tail]
    event_errors = errors[120:240]
    post_errors = errors[240:]
    recovery_index = None
    for i in range(240, len(states) - 19):
        if all(abs(float(x) - target) <= 0.05 for x in states[i:]):
            recovery_index = i
            break
    numeric = _numeric_values(traces)
    return {
        "finite": len(states) == len(commands) and len(states) > 0 and all(math.isfinite(v) for v in numeric),
        "whole_horizon_true_state_iae": sum(abs(v) for v in errors) * dt,
        "event_true_state_iae": sum(abs(v) for v in event_errors) * dt,
        "post_event_true_state_iae": sum(abs(v) for v in post_errors) * dt,
        "whole_horizon_normalized_command_tv": sum(abs(commands[i] - commands[i-1]) for i in range(1, len(commands))),
        "terminal_abs_error": abs(errors[-1]),
        "tail100_max_abs_error": max(abs(float(x) - target) for x in tail),
        "tail100_in_band_count": sum(band),
        "tail100_state_min": min(tail), "tail100_state_max": max(tail),
        "tail100_state_bias": sum(float(x) - target for x in tail) / len(tail),
        "tail100_target_crossings": sum((tail[i-1]-target)*(tail[i]-target) < 0 for i in range(1, len(tail))),
        "recovered_by_60_seconds": recovery_index is not None,
        "recovery_time_seconds": None if recovery_index is None else (recovery_index + 1) * dt - 24.0,
        "latent_min": latent_min, "latent_max": latent_max,
        "latent_out_of_range_updates": latent_outside, "plant_clipping_count": plant_clips,
        "command_saturation_count": command_saturations,
        "conditioner_saturation_count": conditioned_saturations,
        "coverage_projection_count": sum(bool(v) for v in traces["projection_applied"]),
    }


def _worker_init(cfg, provenance):
    global _WORKER_PROFILE, _WORKER_CONFIG, _WORKER_PROVENANCE
    _WORKER_PROFILE = base._profile()
    _WORKER_CONFIG = cfg
    _WORKER_PROVENANCE = provenance


def _worker_run(job):
    return _simulate(job, _WORKER_PROFILE, _WORKER_CONFIG, _WORKER_PROVENANCE)


def _validate_row(row, provenance):
    if row.get("status") != "ok" or row.get("provenance_sha256") != provenance:
        raise ValueError("invalid checkpoint status or provenance")
    required = ("state", "latent_state", "observation", "upstream_correction", "post_play_correction",
                "gamma_correction", "target_command", "conditioned_command", "normalized_command",
                "delayed_command", "inflow", "outflow", "projection_applied", "requested_inputs",
                "effective_inputs", "play_branch")
    if any(len(row.get("traces", {}).get(name, [])) != 600 for name in required):
        raise ValueError("checkpoint does not contain all 600-step traces")
    metrics = row.get("metrics", {})
    if not metrics.get("finite"):
        raise ValueError("checkpoint reports nonfinite trace values")
    if not all(math.isfinite(value) for value in _numeric_values(row["traces"])):
        raise ValueError("checkpoint contains a nonfinite trace value")


def _numeric_values(value):
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [number for item in value.values() for number in _numeric_values(item)]
    if isinstance(value, (tuple, list)):
        return [number for item in value for number in _numeric_values(item)]
    return []


def _run_stage(stage, cfg, selected=None, selection_evidence=None):
    jobs = _case_roster(cfg, stage, selected)
    provenance = _provenance(cfg)
    prov_hash = _json_hash(provenance)
    stage_dir = OUTPUT_DIR / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = stage_dir / "protocol_frozen.json"
    checkpoint_path = stage_dir / "raw_traces.jsonl"
    report_path = stage_dir / "report.json"
    frozen = {"config": cfg, "stage": stage, "roster": jobs,
              "provenance": provenance, "provenance_sha256": prov_hash,
              "physical_authority_audit": _physical_authority_audit(cfg),
              "fixed_grid_equivalence_preflight": _fixed_grid_equivalence_preflight(base._profile(), cfg),
              "selection": selected, "selection_evidence": selection_evidence,
              "python": platform.python_version(), "workers": MAX_WORKERS}
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        if old != frozen:
            raise RuntimeError("frozen stage protocol/source/roster differs; refusing resume")
    else:
        if any(stage_dir.iterdir()):
            raise RuntimeError("nonempty stage directory without frozen matching protocol")
        protocol_path.write_text(json.dumps(frozen, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    by_key = {}
    roster_by_key = {_job_key(job): job for job in jobs}
    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    raise ValueError("empty checkpoint row at line {}".format(line_number))
                row = json.loads(line)
                _validate_row(row, prov_hash)
                case = row["case"]
                key = (stage, case["case_id"], row["method"], float(row["gamma"]))
                expected = roster_by_key.get(key)
                if key in by_key or expected is None or case != expected["case"]:
                    raise ValueError("duplicate or out-of-roster checkpoint row {}".format(key))
                by_key[key] = row
    missing = [job for job in jobs if _job_key(job) not in by_key]
    if report_path.exists() and missing:
        raise RuntimeError("completed stage report has an incomplete checkpoint; refusing to continue")
    if missing:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=_worker_init,
                                 initargs=(cfg, prov_hash)) as pool:
            for row in pool.map(_worker_run, missing, chunksize=1):
                _validate_row(row, prov_hash)
                key = (stage, row["case"]["case_id"], row["method"], float(row["gamma"]))
                if key in by_key:
                    raise ValueError("duplicate generated checkpoint row")
                with checkpoint_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                by_key[key] = row
                print("{} checkpoint {}/{}: {} {} gamma={}".format(
                    stage, len(by_key), len(jobs), row["case"]["case_id"], row["method"], row["gamma"]), flush=True)
    rows = [by_key[_job_key(job)] for job in jobs]
    report = _stage_report(stage, cfg, rows, prov_hash, selected)
    if report_path.exists():
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        if saved != report:
            raise RuntimeError("completed stage report differs from validated checkpoint")
    else:
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return rows, report


def _stage_report(stage, cfg, rows, provenance_hash, selected=None):
    waves_by_case = {}
    for row in rows:
        waves_by_case.setdefault(row["case"]["case_id"], set()).add(row.get("sensor_wave_sha256"))
    if any(len(waves) != 1 or None in waves for waves in waves_by_case.values()):
        raise ValueError("common-random-number sensor stream differs across methods within a case")
    by_method = {}
    for method in METHODS:
        group = [row for row in rows if row["method"] == method]
        if not group:
            continue
        by_method[method] = {
            "run_count": len(group),
            "median_whole_horizon_true_state_iae": _median([r["metrics"]["whole_horizon_true_state_iae"] for r in group]),
            "median_whole_horizon_normalized_command_tv": _median([r["metrics"]["whole_horizon_normalized_command_tv"] for r in group]),
            "median_event_true_state_iae": _median([r["metrics"]["event_true_state_iae"] for r in group]),
            "median_post_event_true_state_iae": _median([r["metrics"]["post_event_true_state_iae"] for r in group]),
            "recovered_count": sum(r["metrics"]["recovered_by_60_seconds"] for r in group),
            "right_censored_count": sum(not r["metrics"]["recovered_by_60_seconds"] for r in group),
            "recovery_times_seconds_by_case": [{"case_id": r["case"]["case_id"],
                                                "time": r["metrics"]["recovery_time_seconds"],
                                                "right_censored": not r["metrics"]["recovered_by_60_seconds"]}
                                               for r in group],
            "tail100_all_in_band_count": sum(r["metrics"]["tail100_in_band_count"] == 100 for r in group),
            "latent_out_of_range_update_total": sum(r["metrics"]["latent_out_of_range_updates"] for r in group),
            "plant_clipping_total": sum(r["metrics"]["plant_clipping_count"] for r in group),
            "command_saturation_total": sum(r["metrics"]["command_saturation_count"] for r in group),
            "conditioner_saturation_total": sum(r["metrics"]["conditioner_saturation_count"] for r in group),
            "coverage_projection_total": sum(r["metrics"]["coverage_projection_count"] for r in group),
        }
    return {"schema": "tank-49rule-two-stage-stage-report-v1", "stage": stage,
            "provenance_sha256": provenance_hash, "run_count": len(rows),
            "physical_authority_audit": _physical_authority_audit(cfg),
            "selected_gammas": selected,
            "per_method_summary": by_method,
            "runs": [{k: v for k, v in row.items() if k != "traces"} for row in rows]}


def _calibration_selection(rows, cfg):
    selection = {}
    details = {}
    no_admissible = []
    for method in METHODS:
        candidates = []
        for gamma in GAMMAS:
            subset = [r for r in rows if r["method"] == method and float(r["gamma"]) == gamma]
            expected_cases = {case["case_id"] for case in cfg["calibration"]["cases"]}
            observed_cases = {r.get("case", {}).get("case_id") for r in subset}
            admissible = (len(subset) == 3 and observed_cases == expected_cases and all(
                r["metrics"]["finite"] and r["metrics"]["latent_out_of_range_updates"] == 0
                and r["metrics"]["tail100_in_band_count"] == 100 for r in subset))
            med_iae = _median([r["metrics"]["whole_horizon_true_state_iae"] for r in subset]) if subset else None
            med_tv = _median([r["metrics"]["whole_horizon_normalized_command_tv"] for r in subset]) if subset else None
            details[(method, gamma)] = {"admissible": admissible, "median_iae": med_iae, "median_tv": med_tv}
            if admissible:
                candidates.append((med_iae, med_tv, gamma))
        if not candidates:
            no_admissible.append(method)
        else:
            selection[method] = min(candidates)[2]
    return selection, details, no_admissible


def _median(values):
    values = sorted(float(v) for v in values)
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid-1] + values[mid]) / 2.0


def _bootstrap_median_ci(values, seed, replicates=10000):
    rng = random.Random(seed)
    n = len(values)
    estimates = sorted(_median([values[rng.randrange(n)] for _ in range(n)]) for _ in range(replicates))
    return [_percentile(estimates, 0.025), _percentile(estimates, 0.975)]


def _calibration_files_sha256():
    stage_dir = OUTPUT_DIR / "calibration"
    return {name: _sha256(stage_dir / name) for name in
            ("raw_traces.jsonl", "report.json", "protocol_frozen.json")}


def _percentile(sorted_values, p):
    position = (len(sorted_values) - 1) * p
    lo = int(math.floor(position)); hi = int(math.ceil(position))
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (position - lo)


def _paired_effects(confirm_rows, cfg):
    by_case = {(r["case"]["case_id"], r["method"]): r for r in confirm_rows}
    comparisons = []
    for reference in ("stationary_banks_same_play", "tsk_scale_0.8"):
        iae_delta, tv_reduction, iae_relative, tv_relative = [], [], [], []
        case_results = []
        for case in cfg["confirmation_plan_frozen_before_calibration"]["cases"]:
            full = by_case[(case["case_id"], "full_dynamic")]["metrics"]
            ref = by_case[(case["case_id"], reference)]["metrics"]
            d_iae = full["whole_horizon_true_state_iae"] - ref["whole_horizon_true_state_iae"]
            d_tv = ref["whole_horizon_normalized_command_tv"] - full["whole_horizon_normalized_command_tv"]
            r_iae = d_iae / ref["whole_horizon_true_state_iae"] if ref["whole_horizon_true_state_iae"] else None
            r_tv = d_tv / ref["whole_horizon_normalized_command_tv"] if ref["whole_horizon_normalized_command_tv"] else None
            iae_delta.append(d_iae); tv_reduction.append(d_tv)
            event_delta = full["event_true_state_iae"] - ref["event_true_state_iae"]
            post_delta = full["post_event_true_state_iae"] - ref["post_event_true_state_iae"]
            both_recovered = full["recovered_by_60_seconds"] and ref["recovered_by_60_seconds"]
            if r_iae is not None: iae_relative.append(r_iae)
            if r_tv is not None: tv_relative.append(r_tv)
            case_results.append({"case_id": case["case_id"], "iae_change_full_minus_reference": d_iae,
                                 "tv_reduction_reference_minus_full": d_tv,
                                 "iae_relative_change": r_iae, "tv_relative_reduction": r_tv})
            case_results[-1].update({"event_iae_change_full_minus_reference": event_delta,
                                     "post_event_iae_change_full_minus_reference": post_delta,
                                     "full_recovery_time_seconds": full["recovery_time_seconds"],
                                     "reference_recovery_time_seconds": ref["recovery_time_seconds"],
                                     "both_recovered_by_60": both_recovered})
        event_deltas = [row["event_iae_change_full_minus_reference"] for row in case_results]
        post_deltas = [row["post_event_iae_change_full_minus_reference"] for row in case_results]
        complete_recovery_deltas = [row["full_recovery_time_seconds"] - row["reference_recovery_time_seconds"]
                                    for row in case_results if row["both_recovered_by_60"]]
        seed = int(cfg["metrics"]["paired_bootstrap"]["seed"])
        comparisons.append({"reference": reference, "paired_case_results": case_results,
                            "median_iae_change": _median(iae_delta),
                            "median_iae_change_ci95": _bootstrap_median_ci(iae_delta, seed),
                            "median_event_iae_change_full_minus_reference": _median(event_deltas),
                            "median_event_iae_change_ci95": _bootstrap_median_ci(event_deltas, seed + 4),
                            "median_post_event_iae_change_full_minus_reference": _median(post_deltas),
                            "median_post_event_iae_change_ci95": _bootstrap_median_ci(post_deltas, seed + 5),
                            "median_tv_reduction": _median(tv_reduction),
                            "median_tv_reduction_ci95": _bootstrap_median_ci(tv_reduction, seed + 1),
                            "median_relative_iae_change": _median(iae_relative) if len(iae_relative) == len(case_results) else None,
                            "median_relative_iae_change_ci95": _bootstrap_median_ci(iae_relative, seed + 2) if len(iae_relative) == len(case_results) else None,
                            "relative_iae_valid_pair_count": len(iae_relative),
                            "median_relative_tv_reduction": _median(tv_relative) if len(tv_relative) == len(case_results) else None,
                            "median_relative_tv_reduction_ci95": _bootstrap_median_ci(tv_relative, seed + 3) if len(tv_relative) == len(case_results) else None,
                            "relative_tv_valid_pair_count": len(tv_relative),
                            "recovery_pair_status_counts": {
                                "both_recovered": sum(row["both_recovered_by_60"] for row in case_results),
                                "full_recovered_reference_censored": sum(row["full_recovery_time_seconds"] is not None and row["reference_recovery_time_seconds"] is None for row in case_results),
                                "full_censored_reference_recovered": sum(row["full_recovery_time_seconds"] is None and row["reference_recovery_time_seconds"] is not None for row in case_results),
                                "both_censored": sum(row["full_recovery_time_seconds"] is None and row["reference_recovery_time_seconds"] is None for row in case_results)},
                            "median_full_minus_reference_recovery_time_both_recovered_only": _median(complete_recovery_deltas),
                            "complete_recovery_pair_count_for_descriptive_time_difference": len(complete_recovery_deltas)})
    primary = comparisons[0]
    full_rows = [r for r in confirm_rows if r["method"] == "full_dynamic"]
    def joint_for(comparison):
        relative_tv_ci = comparison["median_relative_tv_reduction_ci95"]
        return (comparison["median_iae_change_ci95"][1] < 0.0
                and relative_tv_ci is not None and relative_tv_ci[0] > 0.0
                and all(r["metrics"]["latent_out_of_range_updates"] == 0 for r in full_rows)
                and all(r["metrics"]["recovered_by_60_seconds"] for r in full_rows)
                and all(r["metrics"]["tail100_in_band_count"] == 100 for r in full_rows))
    joint = joint_for(primary)
    return {"paired_comparisons": comparisons, "full_vs_stationary_joint_advantage_confirmed": joint,
            "full_vs_tsk_joint_advantage_confirmed_secondary": joint_for(comparisons[1]),
            "full_confirmation_gate": {"zero_latent_clips_all_12": all(
                r["metrics"]["latent_out_of_range_updates"] == 0 for r in full_rows),
                "all_12_recovered_by_60": all(r["metrics"]["recovered_by_60_seconds"] for r in full_rows),
                "all_12_tail100_in_band": all(r["metrics"]["tail100_in_band_count"] == 100 for r in full_rows)}}


def _selection_manifest(cfg, rows, selection, details, provenance, calibration_files_sha256=None):
    return {"schema": "tank-49rule-two-stage-selection-v1", "config_sha256": _sha256(CONFIG_PATH),
            "provenance": provenance, "provenance_sha256": _json_hash(provenance),
            "calibration_files_sha256": (_calibration_files_sha256() if calibration_files_sha256 is None
                                         else calibration_files_sha256),
            "physical_authority_audit": _physical_authority_audit(cfg),
            "calibration_run_count": len(rows), "selected_gammas": selection,
            "selection_details": [{"method": method, "gamma": gamma, **details[(method, gamma)]}
                                  for method in METHODS for gamma in GAMMAS],
            "calibration_rows": [{k: v for k, v in row.items() if k != "traces"} for row in rows],
            "rule": cfg["calibration"]["selection"]}


def _validate_selection_values(selected):
    if not isinstance(selected, dict) or set(selected) != set(METHODS):
        raise ValueError("selection manifest must contain exactly the frozen method roster")
    if any(float(selected[method]) not in GAMMAS for method in METHODS):
        raise ValueError("selection manifest includes a gamma outside the frozen grid")
    return True


def _verify_selection_decision(cfg, manifest, calibration_rows, provenance, calibration_file_hashes):
    selected, details, failures = _calibration_selection(calibration_rows, cfg)
    if failures:
        raise ValueError("calibration admissibility failure blocks confirmation")
    expected = _selection_manifest(cfg, calibration_rows, selected, details, provenance,
                                   calibration_file_hashes)
    if manifest != expected:
        raise ValueError("selection manifest differs from recomputed calibration outcomes/rule")
    _validate_selection_values(manifest.get("selected_gammas"))
    return selected


def run(stage):
    cfg = load_config()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_DIR / "selection_manifest.json"
    provenance = _provenance(cfg)
    if stage == "calibration":
        if manifest_path.exists():
            raise RuntimeError("selection manifest already exists; refusing to repeat or replace calibration")
        rows, stage_report = _run_stage("calibration", cfg)
        selected, details, no_admissible = _calibration_selection(rows, cfg)
        if no_admissible:
            failure = {"schema": "tank-49rule-two-stage-calibration-stop-v1",
                       "reason": "one or more methods have no admissible calibration gamma; confirmation was not run",
                       "methods_without_admissible_gamma": no_admissible,
                       "selection_details": [{"method": method, "gamma": gamma, **details[(method, gamma)]}
                                             for method in METHODS for gamma in GAMMAS],
                       "calibration_report": stage_report}
            failure_path = OUTPUT_DIR / "calibration_gate_failure.json"
            if failure_path.exists():
                if json.loads(failure_path.read_text(encoding="utf-8")) != failure:
                    raise RuntimeError("existing calibration failure report differs from validated rows")
            else:
                failure_path.write_text(json.dumps(failure, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
            return failure
        manifest = _selection_manifest(cfg, rows, selected, details, provenance)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return manifest
    if stage != "confirmation":
        raise ValueError("stage must be calibration or confirmation")
    if not manifest_path.exists():
        raise RuntimeError("confirmation is blocked until calibration selection is frozen")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("config_sha256") != _sha256(CONFIG_PATH) or manifest.get("provenance") != provenance:
        raise RuntimeError("selection/config/source hash mismatch; confirmation blocked")
    if manifest.get("calibration_files_sha256") != _calibration_files_sha256():
        raise RuntimeError("calibration checkpoint/report/protocol changed after selection; confirmation blocked")
    cal_report = json.loads((OUTPUT_DIR / "calibration" / "report.json").read_text(encoding="utf-8"))
    cal_protocol = json.loads((OUTPUT_DIR / "calibration" / "protocol_frozen.json").read_text(encoding="utf-8"))
    if cal_protocol.get("provenance") != provenance or cal_report.get("provenance_sha256") != _json_hash(provenance):
        raise RuntimeError("calibration source provenance differs from current frozen source")
    calibration_rows = []
    checkpoint = OUTPUT_DIR / "calibration" / "raw_traces.jsonl"
    with checkpoint.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError("empty calibration checkpoint line {}".format(line_no))
            row = json.loads(line)
            _validate_row(row, _json_hash(provenance))
            calibration_rows.append(row)
    expected_roster = _case_roster(cfg, "calibration")
    expected_keys = {_job_key(job) for job in expected_roster}
    observed_keys = [("calibration", row["case"]["case_id"], row["method"], float(row["gamma"]))
                     for row in calibration_rows]
    if len(observed_keys) != len(expected_keys) or set(observed_keys) != expected_keys:
        raise RuntimeError("calibration raw checkpoint does not exactly match the frozen 27-run roster")
    recomputed_report = _stage_report("calibration", cfg, calibration_rows, _json_hash(provenance))
    if cal_report != recomputed_report:
        raise RuntimeError("calibration report does not match the validated raw checkpoint")
    selected = manifest.get("selected_gammas")
    try:
        verified_selected = _verify_selection_decision(cfg, manifest, calibration_rows,
                                                       provenance, _calibration_files_sha256())
    except (TypeError, ValueError) as exc:
        raise RuntimeError("selection manifest/calibration recomputation failed; confirmation blocked") from exc
    if selected != verified_selected:
        raise RuntimeError("selection manifest gains differ from recomputed selection")
    selection_evidence = {"selection_manifest_sha256": _sha256(manifest_path),
                          "calibration_files_sha256": manifest["calibration_files_sha256"]}
    rows, stage_report = _run_stage("confirmation", cfg, selected, selection_evidence)
    comparison = _paired_effects(rows, cfg)
    report = {"schema": "tank-49rule-two-stage-final-report-v1", "calibration_selection": manifest,
              "confirmation_report": stage_report, "confirmatory_comparison": comparison,
              "physical_authority_audit": _physical_authority_audit(cfg),
              "interpretation_limits": [
                  "Gamma was selected only on the three fixed calibration cases; confirmation cases were predeclared and not used for selection.",
                  "The calibration and confirmation results are bounded experiments, not a universal robustness claim.",
                  "A null recovery time means recovery was not observed by 60 seconds; it is right-censored, not dropped.",
                  "Gamma scales the existing post-play correction only; it is not a pure bank-kernel gain."]}
    final_path = OUTPUT_DIR / "final_report.json"
    if final_path.exists():
        raise RuntimeError("final report exists; refusing overwrite")
    final_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("calibration", "confirmation"), required=True)
    args = parser.parse_args()
    run(args.stage)


if __name__ == "__main__":
    main()
