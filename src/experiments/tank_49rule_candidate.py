"""Bounded nominal diagnostics for the separate 49-rule reservoir candidate.

This module deliberately reuses the unchanged controller and plant implementations.
It injects one immutable candidate FIS instance into each fresh controller; it does
not alter the source FIS, controller factories, or historical experiment outputs.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
from pathlib import Path
from functools import lru_cache
from contextlib import contextmanager
from collections.abc import Mapping

from src.experiments import mean_field_pfc as mf
from src.experiments import r29f_fast_search as fast
from src.experiments import tank_completion as completion
from src.fuzzy.source_fis import SuppliedFISProfile
from src.source_audit import parse_fis
from src.simulation.r24_core import CommonOutputConditioner, ControllerProposal
from src.experiments.wave12_fuzzy import _bounded_fou, _km_centroid, _rule_degrees

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "tank_49rule_nominal_validation.json"
OUTPUT_DIR = ROOT / "results" / "tank_49rule_candidate_nominal_20261012"
METHODS = (
    "full_dynamic", "stationary_banks_same_play", "it2_bare",
    "it2_same_play", "type1_mamdani", "tsk_scale_0.8",
)
SEMANTIC_TERMS = ("nHigh", "nMedium", "nLow", "None", "pLow", "pMedium", "pHigh")
TERM_INDEX = {name: index - 3 for index, name in enumerate(SEMANTIC_TERMS)}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _semantic_rows():
    return [
        {"i_error": e, "i_level_rate": r, "i_output": max(-3, min(3, e - r))}
        for e in range(-3, 4) for r in range(-3, 4)
    ]


def _rules_sha256():
    payload = json.dumps(_semantic_rows(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_config():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if config.get("schema") != "tank-49rule-nominal-validation-v1":
        raise ValueError("49-rule nominal validation config schema mismatch")
    if tuple(row["id"] for row in config["methods"]) != METHODS:
        raise ValueError("frozen method roster differs from runner")
    if config["candidate"].get("rules_sha256") != _rules_sha256():
        raise ValueError("frozen semantic rule table hash mismatch")
    if config["candidate"].get("fis_sha256") != _sha256(ROOT / config["candidate"]["fis_path"]):
        raise ValueError("candidate FIS hash mismatch")
    parent = ROOT / config["candidate"]["parent_fis_path"]
    if config["candidate"].get("parent_fis_sha256") != _sha256(parent):
        raise ValueError("parent FIS hash mismatch")
    return config


def _profile():
    cfg = load_config()
    candidate = ROOT / cfg["candidate"]["fis_path"]
    parsed = parse_fis(candidate.read_text(encoding="utf-8"))
    base = json.loads((ROOT / "config" / "source_derived_profiles.json").read_text(encoding="utf-8"))
    profile = SuppliedFISProfile(parsed, base["fis_profile"])
    _validate_candidate(parsed, cfg)
    return profile


def _validate_candidate(parsed, cfg=None):
    cfg = load_config() if cfg is None else cfg
    if len(parsed["rules"]) != 49:
        raise ValueError("candidate must contain exactly 49 rules")
    seen = set()
    for rule in parsed["rules"]:
        e_name, angle, r_name = rule["antecedents"]
        if angle is not None:
            raise ValueError("candidate Angle antecedents must all be wildcard")
        e, r = TERM_INDEX[e_name], TERM_INDEX[r_name]
        pair = (e, r)
        expected_output = SEMANTIC_TERMS[max(-3, min(3, e-r)) + 3]
        if pair in seen or rule["consequent"] != expected_output:
            raise ValueError("candidate semantic 49-pair rule mapping is invalid")
        seen.add(pair)
    if len(seen) != 49:
        raise ValueError("candidate semantic table does not cover all 49 pairs")
    source = parse_fis((ROOT / cfg["candidate"]["parent_fis_path"]).read_text(encoding="utf-8"))
    for key in ("inputs", "outputs"):
        if parsed[key] != source[key]:
            raise ValueError("candidate changed original {} membership definitions/order".format(key))
    return True


def _fresh_controller(method, profile=None):
    profile = _profile() if profile is None else profile
    if method == "full_dynamic":
        controller = fast.MeanFieldAlpha75PlayPFCController()
        _inject_mean_field(controller, profile)
        _inject_profile(controller.mean_field, profile)
        return controller, True
    if method == "stationary_banks_same_play":
        controller = completion.StationaryReadinessController()
        _inject_mean_field(controller.base, profile)
        _inject_profile(controller.base.mean_field, profile)
        _inject_mean_field(controller, profile)
        return controller, True
    if method in ("it2_bare", "it2_same_play"):
        controller = fast.Wave12FuzzyController(fast.WAVE12_IT2_IDS[0])
        _inject_profile(controller, profile)
        return controller, method == "it2_same_play"
    if method == "type1_mamdani":
        controller = fast.Comparator("mamdani")
        _inject_profile(controller, profile)
        return controller, False
    if method == "tsk_scale_0.8":
        controller = fast.Wave12FuzzyController("wave12:tsk:scale0.8")
        _inject_profile(controller, profile)
        controller.tsk_singletons = fast.tsk_singleton_representatives(profile)
        return controller, False
    raise ValueError("unknown 49-rule diagnostic method: {}".format(method))


@contextmanager
def _isolated_projection_cache():
    """Keep this candidate's input projections from contaminating other profiles."""
    previous = fast._COVERAGE_PROJECTION_CACHE
    fast._COVERAGE_PROJECTION_CACHE = {}
    try:
        yield
    finally:
        fast._COVERAGE_PROJECTION_CACHE = previous


def _inject_profile(controller, profile):
    controller.profile = profile
    controller.coverage_knobs = fast.r29c._config()


def _inject_mean_field(controller, profile):
    _inject_profile(controller, profile)
    controller.terms = tuple(mf["name"] for mf in profile.outputs[0]["memberships"])
    controller.centroids = fast.tsk_singleton_representatives(profile)
    controller.output_range = tuple(float(x) for x in profile.output_range)
    if hasattr(controller, "base"):
        _inject_profile(controller.base, profile)
        controller.base.terms = controller.terms
        controller.base.centroids = controller.centroids
        controller.base.output_range = controller.output_range


def _deadband(profile):
    value = fast.wave22_alpha_cut_deadband(profile)["deadband"]
    if not math.isclose(value, 1.5, abs_tol=1e-12):
        raise ValueError("candidate output None term no longer implies the frozen 1.5 deadband")
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _profile_fingerprints(profile):
    payload = json.dumps(_plain(profile._parsed), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    profile_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    playing = ("full_dynamic", "stationary_banks_same_play", "it2_same_play")
    result = {}
    for method in METHODS:
        result[method] = {
            "execution_identity": "candidate_49_rule_fis",
            "profile_sha256": profile_hash,
            "system_name": profile.system["Name"],
            "fou_width": 0.05 if method.startswith("it2_") else None,
            "tsk_output_scale": 0.8 if method == "tsk_scale_0.8" else None,
            "play_alpha": 0.75 if method in playing else None,
            "play_deadband": 1.5 if method in playing else None,
            "temporal_banks": method == "full_dynamic",
            "stationary_banks": method == "stationary_banks_same_play",
        }
    return result


def _coverage_and_angle_probes(profile):
    probes = []
    with _isolated_projection_cache():
        for error, rate in ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0), (0.0, 0.0)):
            requested = {"Speed": 85.0*error, "Angle": -45.0*rate, "Acceleration": 120.0*rate}
            try:
                effective = fast._wave12_effective_inputs(requested, profile, fast.r29c._config())
                result = profile.evaluate(effective)
                probes.append({"e": error, "r": rate, "requested_inputs": requested,
                               "effective_inputs": effective, "projection_applied": effective != requested,
                               "crisp_output": result.crisp_output, "status": "evaluated"})
            except Exception as exc:
                probes.append({"e": error, "r": rate, "requested_inputs": requested,
                               "effective_inputs": None, "projection_applied": None,
                               "crisp_output": None, "status": "error", "error": str(exc)})
        angle_evaluations = []
        for angle in (-45.0, 0.0, 45.0):
            try:
                crisp = profile.evaluate({"Speed": 0.0, "Angle": angle, "Acceleration": 0.0}).crisp_output
                angle_evaluations.append({"Angle": angle, "crisp_output": crisp})
            except Exception as exc:
                angle_evaluations.append({"Angle": angle, "error": str(exc)})
    outputs = [row.get("crisp_output") for row in angle_evaluations]
    invariant = len(outputs) == 3 and all(x is not None for x in outputs) and max(outputs)-min(outputs) <= 1e-12
    return {"bounded_manifold_endpoint_probes": probes,
            "raw_fis_angle_wildcard_probe": {"same_speed_acceleration": {"Speed": 0.0, "Acceleration": 0.0},
                                               "evaluations": angle_evaluations, "invariant_to_angle": invariant}}


def _normalize_observation(obs):
    # Existing plant reports (e, -r, r); Angle is mapped by existing controllers
    # to 45*(-r), which is the required candidate input -45*r.
    return tuple(float(value) for value in obs)


@lru_cache(maxsize=4)
def _cached_output_fou(profile_identity, width):
    # Profile lifetime is held by the run; intervals only depend on its immutable
    # output memberships/grid and the fixed FOU width.
    profile = _PROFILE_BY_ID[profile_identity]
    grid = profile.grid_policy.grid_for(profile.output_range)
    memberships = {mf["name"]: mf for mf in profile.outputs[0]["memberships"]}
    intervals = {name: tuple(_bounded_fou(mf, y, width) for y in grid)
                 for name, mf in memberships.items()}
    return grid, intervals


_PROFILE_BY_ID = {}


def _candidate_it2_mamdani(inputs, profile, width=0.05):
    """Exact IT2 inference with cached output-MF FOU arrays for the frozen candidate.

    The original implementation recomputes the same 7 output-MF FOU values once
    per rule at each grid point. This runner-only implementation computes each
    immutable MF/grid/width interval once, preserving the original reductions.
    """
    width = float(width)
    firings = _rule_degrees(profile, inputs, width)
    _PROFILE_BY_ID[id(profile)] = profile
    grid, output_intervals = _cached_output_fou(id(profile), width)
    lower, upper = [], []
    for index in range(len(grid)):
        low_terms, high_terms = [], []
        for fired in firings:
            mu_l, mu_u = output_intervals[fired["consequent"]][index]
            fire_l, fire_u = fired["firing_interval"]
            low_terms.append(min(fire_l, mu_l))
            high_terms.append(min(fire_u, mu_u))
        lower.append(max(low_terms, default=0.0))
        upper.append(max(high_terms, default=0.0))
    yl, it_l = _km_centroid(grid, lower, upper, "left")
    yr, it_r = _km_centroid(grid, lower, upper, "right")
    lo, hi = profile.output_range
    output = max(lo, min(hi, (yl + yr) * 0.5))
    diagnostic = {"method": "interval_type2_mamdani", "fou_width": width,
                  "fou_definition": "symmetric horizontal footprint: mu_lower=min_delta mu(x+delta), mu_upper=max_delta mu(x+delta), delta in [-width*MF_support_span,+width*MF_support_span]",
                  "rule_firing_intervals": [(x["index"], *x["firing_interval"]) for x in firings],
                  "left_centroid": yl, "right_centroid": yr, "km_iterations": (it_l, it_r),
                  "output_range": tuple(profile.output_range)}
    return output, diagnostic, tuple(lower), tuple(upper)


def _method_controller_command(controller, method, obs):
    if method not in ("it2_bare", "it2_same_play"):
        return float(controller.command(obs))
    e, de, accel = obs
    requested = {"Speed": 85.0 * e, "Angle": 45.0 * de, "Acceleration": 120.0 * accel}
    effective = fast._wave12_effective_inputs(requested, controller.profile, controller.coverage_knobs)
    output, diagnostic, _, _ = _candidate_it2_mamdani(effective, controller.profile, controller.fou_width)
    diagnostic["coverage_projection"] = {"applied": effective != requested,
                                         "requested_inputs": requested,
                                         "effective_inputs": effective}
    controller.diagnostics = diagnostic
    return float(output)


def _method_step(controller, method, obs, play, play_state, deadband):
    returned = _method_controller_command(controller, method, obs)
    if method == "full_dynamic":
        upstream = float(controller.diagnostics.get("readiness_target_command", returned))
        post_play = returned
        next_play_state = float(controller.play_state)
        branch = controller.diagnostics.get("hysteresis_branch")
    elif play:
        upstream = returned
        _, post_play, branch = fast.wave20_play_step(upstream, play_state, deadband, (-85.0, 85.0))
        next_play_state = post_play
    else:
        upstream, post_play, next_play_state, branch = returned, returned, play_state, "none"
    return upstream, post_play, next_play_state, branch


def _closed_loop(profile, method, initial_state, cfg):
    with _isolated_projection_cache():
        return _closed_loop_isolated(profile, method, initial_state, cfg)


def _closed_loop_isolated(profile, method, initial_state, cfg):
    plant_spec = cfg["plant_and_signal"]
    regime = {
        "reference_target": plant_spec["target"],
        "observation_delay": plant_spec["observation_error_delay_steps"],
        "wave5_delay_steps": plant_spec["plant_command_delay_steps"],
        "wave5_disturbance_amplitude": plant_spec["disturbance_amplitude"],
        "sensor_noise": plant_spec["sensor_noise_std"],
        "sensor_outlier_probability": plant_spec["sensor_outlier_probability"],
        "sensor_outlier_magnitude": plant_spec["sensor_outlier_magnitude"],
        "gain": plant_spec["gain"], "effectiveness_loss": plant_spec["effectiveness_loss"],
        "fault_start": 0, "fault_end": 0,
    }
    plant = fast.ScreeningPlant("nonlinear_tank", regime, plant_spec["random_seed"])
    plant.x, plant.v = float(initial_state), 0.0
    controller, play = _fresh_controller(method, profile)
    conditioner = CommonOutputConditioner()
    deadband = _deadband(profile)
    play_state = 0.0
    traces = {key: [] for key in ("observations", "requested_inputs", "effective_inputs", "projection_applied",
                                  "upstream_correction", "post_play_correction", "feedforward_command",
                                  "conditioned_command", "normalized_command", "delayed_command",
                                  "inflow", "outflow", "latent_state", "state", "play_branch")}
    latent_outside = 0
    latent_min, latent_max = float("inf"), float("-inf")
    for step in range(plant_spec["steps"]):
        obs = _normalize_observation(plant.observe())
        e, negative_rate, rate = obs
        requested = {"Speed": 85.0 * e, "Angle": 45.0 * negative_rate, "Acceleration": 120.0 * rate}
        effective = fast._wave12_effective_inputs(requested, profile, controller.coverage_knobs)
        upstream, post_play, play_state, branch = _method_step(controller, method, obs, play, play_state, deadband)
        ff = cfg["nominal_feedforward"]["normalized_command"]
        feedforward = min(85.0, max(0.0, post_play + 85.0 * ff))
        conditioned = conditioner.condition(ControllerProposal(feedforward, False, None, ()), plant_spec["dt_seconds"])
        normalized = min(1.0, max(0.0, conditioned.command / 85.0))
        delayed = plant.command_delay[step - plant_spec["plant_command_delay_steps"]] if step >= plant_spec["plant_command_delay_steps"] else 0.0
        latent = plant.x + plant_spec["dt_seconds"] * (
            0.9 * math.sqrt(max(0.0, delayed)) - 0.32 * math.sqrt(max(0.0, plant.x)))
        latent_min, latent_max = min(latent_min, latent), max(latent_max, latent)
        latent_outside += int(latent < 0.0 or latent > 1.0)
        inflow = 0.9 * math.sqrt(max(0.0, delayed))
        outflow = 0.32 * math.sqrt(max(0.0, plant.x))
        state, _ = plant.step(normalized)
        traces["observations"].append(list(obs))
        traces["requested_inputs"].append(requested)
        traces["effective_inputs"].append(effective)
        traces["projection_applied"].append(effective != requested)
        traces["upstream_correction"].append(upstream)
        traces["post_play_correction"].append(post_play)
        traces["feedforward_command"].append(feedforward)
        traces["conditioned_command"].append(conditioned.command)
        traces["normalized_command"].append(normalized)
        traces["delayed_command"].append(delayed)
        traces["inflow"].append(inflow)
        traces["outflow"].append(outflow)
        traces["latent_state"].append(latent)
        traces["state"].append(state)
        traces["play_branch"].append(branch)
    target = plant.target
    states = traces["state"]
    metrics = {
        "total_iae": sum(abs(target - value) for value in states) * plant_spec["dt_seconds"],
        "terminal_error": abs(target - states[-1]),
        "last_100_max_abs_error": max(abs(target - value) for value in states[-100:]),
        "final_100_in_band_count": sum(abs(target - value) <= 0.05 for value in states[-100:]),
        "latent_min": latent_min,
        "latent_max": latent_max,
        "latent_out_of_range_updates": latent_outside,
        "boundary_touch_count": sum(value in (0.0, 1.0) for value in states),
        "plant_clipping_count": plant.violations,
        "projection_count": sum(traces["projection_applied"]),
    }
    return {"initial_state": float(initial_state), "method": method, "metrics": metrics, "traces": traces}


def _equilibrium_oracle(profile, cfg):
    with _isolated_projection_cache():
        return _equilibrium_oracle_isolated(profile, cfg)


def _equilibrium_oracle_isolated(profile, cfg):
    p = cfg["plant_and_signal"]
    u_ff = float(cfg["nominal_feedforward"]["normalized_command"])
    regime = {"reference_target": p["target"], "observation_delay": p["observation_error_delay_steps"],
              "wave5_delay_steps": p["plant_command_delay_steps"], "wave5_disturbance_amplitude": 0.0,
              "sensor_noise": 0.0, "sensor_outlier_probability": 0.0,
              "sensor_outlier_magnitude": 0.0, "gain": 1.0, "effectiveness_loss": 0.0,
              "fault_start": 0, "fault_end": 0}
    plant = fast.ScreeningPlant("nonlinear_tank", regime, 0)
    plant.x, plant.v = p["target"], 0.0
    plant.i = p["plant_command_delay_steps"]
    plant.command_delay = [u_ff] * p["plant_command_delay_steps"]
    plant.obs_history = [0.0] * (p["observation_error_delay_steps"] + 1)
    controller, play = _fresh_controller("full_dynamic", profile)
    conditioner = CommonOutputConditioner()
    conditioner.restore(85.0 * u_ff)
    obs = _normalize_observation(plant.observe())
    upstream, post_play, _, branch = _method_step(controller, "full_dynamic", obs, play, 0.0, _deadband(profile))
    command = min(85.0, max(0.0, post_play + 85.0 * u_ff))
    conditioned = conditioner.condition(ControllerProposal(command, False, None, ()), p["dt_seconds"])
    delayed = plant.command_delay[plant.i - p["plant_command_delay_steps"]]
    inflow = 0.9 * math.sqrt(delayed)
    outflow = 0.32 * math.sqrt(plant.x)
    next_state, _ = plant.step(conditioned.command / 85.0)
    return {"target": p["target"], "feedforward_normalized": u_ff, "conditioner_initial": 85.0*u_ff,
            "delay_steps": p["plant_command_delay_steps"], "controller_upstream_correction": upstream,
            "controller_post_play_correction": post_play, "play_branch": branch,
            "conditioned_command": conditioned.command, "delayed_command": delayed,
            "inflow": inflow, "outflow": outflow, "flow_residual": inflow-outflow,
            "next_state": next_state, "state_residual": next_state-p["target"],
            "history_definition": "exact target observation history, constant u_ff delay queue, conditioner initialized to 85*u_ff; time index set to L so the unchanged plant delay startup gate is past"}


def _operator_histories(profile, cfg):
    with _isolated_projection_cache():
        return _operator_histories_isolated(profile, cfg)


def _operator_histories_isolated(profile, cfg):
    diagnostics = {}
    probes = [("cold", []), ("positive_approach", [(0.5, 0.2)] * 10),
              ("negative_approach", [(-0.5, -0.2)] * 10)]
    for method in METHODS:
        entries = {}
        for name, history in probes:
            controller, play = _fresh_controller(method, profile)
            play_state = 0.0
            for e, rate in history:
                _, _, play_state, _ = _method_step(controller, method, (e, -rate, rate), play, play_state, _deadband(profile))
            probe = _method_step(controller, method, (0.0, 0.0, 0.0), play, play_state, _deadband(profile))
            upstream, post_play, _, branch = probe
            entries[name] = {"upstream_correction": upstream, "post_play_correction": post_play,
                             "nominal_command": min(85.0, max(0.0, post_play + 85.0*cfg["nominal_feedforward"]["normalized_command"])),
                             "branch": branch, "history_steps": len(history)}
        diagnostics[method] = entries
    return diagnostics


def _advancement_gate(runs, cfg):
    target = cfg["plant_and_signal"]["target"]
    tol = cfg["advancement_gate_frozen_before_results"]["final_band_half_width"]
    full = [row for row in runs if row["method"] == "full_dynamic"]
    return {
        "finite_all_recorded_values": all(math.isfinite(v) for row in full for series in row["traces"].values()
                                           for v in _numeric_values(series)),
        "latent_out_of_range_updates_zero_both_starts": all(row["metrics"]["latent_out_of_range_updates"] == 0 for row in full),
        "final_100_states_all_within_target_band_both_starts": all(
            all(abs(target-v) <= tol for v in row["traces"]["state"][-100:]) for row in full),
        "full_method_initial_conditions": [row["initial_state"] for row in full],
    }


def _numeric_values(value):
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [v for item in value.values() for v in _numeric_values(item)]
    if isinstance(value, (list, tuple)):
        return [v for item in value for v in _numeric_values(item)]
    return []


def _provenance(cfg):
    paths = [
        "config/tank_49rule_nominal_validation.json",
        "src/experiments/tank_49rule_candidate.py",
        cfg["candidate"]["fis_path"], cfg["candidate"]["parent_fis_path"],
        "config/source_derived_profiles.json", "config/r24_simulation.json",
        "src/experiments/r29f_fast_search.py", "src/experiments/tank_completion.py",
        "src/experiments/mean_field_pfc.py", "src/experiments/r29c_pfc_variants.py",
        "src/experiments/wave12_fuzzy.py", "src/fuzzy/source_fis.py", "src/fuzzy/mamdani.py",
        "src/fuzzy/membership.py", "src/source_audit.py", "src/simulation/r24_core.py",
        "src/stochastic/source_virtual_actuator.py",
    ]
    return {path: _sha256(ROOT / path) for path in paths}


def run():
    cfg = load_config()
    profile = _profile()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if any(OUTPUT_DIR.iterdir()):
        raise RuntimeError("result directory is nonempty; refusing duplicate append or checkpoint overwrite")
    provenance = _provenance(cfg)
    (OUTPUT_DIR / "protocol_frozen.json").write_text(
        json.dumps({"config": cfg, "provenance_sha256": provenance,
                    "rules_sha256": _rules_sha256(), "runtime": platform.python_version()},
                   indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    run_rows = []
    for initial in cfg["plant_and_signal"]["initial_states"]:
        for method in METHODS:
            row = _closed_loop(profile, method, initial, cfg)
            row["provenance_sha256"] = provenance
            run_rows.append(row)
            # Per-run checkpoint remains independent from runtime and report code.
            with (OUTPUT_DIR / "raw_traces.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            print("completed {}/12: {} x0={}".format(len(run_rows), method, initial), flush=True)
    report = {
        "schema": "tank-49rule-nominal-report-v1",
        "study_scope": cfg["scope"],
        "protocol_sha256": _sha256(CONFIG_PATH),
        "candidate_fis_sha256": _sha256(ROOT / cfg["candidate"]["fis_path"]),
        "semantic_rule_table_sha256": _rules_sha256(),
        "provenance_sha256": provenance,
        "runtime": {"python": platform.python_version()},
        "candidate": {"id": cfg["candidate"]["id"], "rule_count": 49,
                      "feedforward_normalized": cfg["nominal_feedforward"]["normalized_command"],
                      "feedforward_controller_units": 85.0*cfg["nominal_feedforward"]["normalized_command"],
                      "input_projection_policy": "unchanged shared coverage projection; projection use is recorded per step"},
        "execution_profile_fingerprints": _profile_fingerprints(profile),
        "profile_executor": "unchanged immutable SuppliedFISProfile Mamdani evaluator instantiated with the separate candidate FIS",
        "coverage_and_angle_probes": _coverage_and_angle_probes(profile),
        "nominal_equilibrium_oracle": _equilibrium_oracle(profile, cfg),
        "operator_center_history_diagnostics": _operator_histories(profile, cfg),
        "runs": [{key: value for key, value in row.items() if key != "traces"} for row in run_rows],
        "advancement_gate": _advancement_gate(run_rows, cfg),
        "advancement_gate_passed": all(_advancement_gate(run_rows, cfg).values()),
        "interpretation_limits": [
            "These 12 nominal trajectories are bounded diagnostics, not a stability proof.",
            "Cold x0=target runs start with the original zero command queue and therefore do not begin at the feedforward equilibrium.",
            "The exact equilibrium oracle is separate and initializes its delay history and conditioner explicitly.",
            "Warm operator probes show path-dependent state/play; they do not establish arbitrary-history stabilization.",
            "The exact feedforward equilibrium oracle uses the cold zero play history; a different play history may produce a different held command.",
            "No noisy/disturbed series, tuning, or parameter selection was performed.",
        ],
    }
    (OUTPUT_DIR / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps({"output_dir": str(OUTPUT_DIR), "runs": len(result["runs"]),
                      "advancement_gate_passed": result["advancement_gate_passed"]}, sort_keys=True))
