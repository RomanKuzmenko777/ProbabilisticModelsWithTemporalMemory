"""Three-case parallel steady-bank PFC output-channel diagnostic.

This standalone runner keeps the original dynamic source-bank controller intact,
computes a steady-bank command from the same current memberships, blends the two
targets, and applies one shared play operator and downstream control path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from contextlib import contextmanager
from pathlib import Path

# Some restricted Windows runtimes deny GetFinalPathNameByHandle for readable
# workspace files. Limit fallback to PermissionError and restore immediately.
_ORIGINAL_RESOLVE = Path.resolve


def _resolve_fallback(path, *args, **kwargs):
    try:
        return _ORIGINAL_RESOLVE(path, *args, **kwargs)
    except PermissionError:
        return path.absolute()


Path.resolve = _resolve_fallback
try:
    from src.experiments import mean_field_pfc as mf
    from src.experiments import r29f_fast_search as fast
    from src.experiments import tank_49rule_candidate as candidate
    from src.experiments import tank_49rule_two_stage as legacy
    from src.experiments import tank_completion as completion
    from src.stochastic.source_virtual_actuator import csharp_cf_to_probability
    from src.simulation.r24_core import CommonOutputConditioner, ControllerProposal
finally:
    Path.resolve = _ORIGINAL_RESOLVE


ROOT = Path(__file__).absolute().parents[2]
CONFIG_PATH = ROOT / "config" / "tank_parallel_steady_channel_20261013.json"
OUTPUT_DIR = ROOT / "results" / "tank_parallel_steady_channel_20261013"
PROTOCOL_PATH = OUTPUT_DIR / "protocol_frozen.json"
RAW_PATH = OUTPUT_DIR / "raw_traces.jsonl"
REPORT_PATH = OUTPUT_DIR / "report.json"
CSV_PATH = OUTPUT_DIR / "comparison.csv"
ARMS = ("full_dynamic_v1", "stationary_banks_same_play", "parallel_steady_beta_0.25")
MASS_TOL = 1e-12


@contextmanager
def _safe_path_resolution():
    previous = Path.resolve
    Path.resolve = _resolve_fallback
    try:
        yield
    finally:
        Path.resolve = previous


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False).encode("utf-8")).hexdigest()


def _load_config():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg.get("schema") != "tank-parallel-steady-channel-v1":
        raise ValueError("parallel steady channel config schema mismatch")
    if cfg.get("arms") != ["parallel_steady_beta_0.25"] or len(cfg.get("cases", [])) != 3:
        raise ValueError("parallel steady channel roster changed")
    if int(cfg["model"]["steps"]) != 600 or float(cfg["model"]["dt_seconds"]) != 0.1:
        raise ValueError("parallel steady channel horizon/dt changed")
    if float(cfg["model"]["blend_beta"]) != 0.25:
        raise ValueError("parallel steady channel beta differs from frozen value")
    return cfg


def _source_map(cfg):
    hashes = {}
    for relative in cfg["provenance_paths"]:
        path = ROOT / relative
        if not path.is_file():
            raise ValueError("missing provenance input: {}".format(relative))
        hashes[relative] = _sha256(path)
    return hashes


def _roster(cfg):
    return [{"case": case, "arm": "parallel_steady_beta_0.25"} for case in cfg["cases"]]


def _plan_payload(cfg):
    sources = _source_map(cfg)
    return {"schema": "tank-parallel-steady-channel-protocol-v1", "config": cfg,
            "config_sha256": _sha256(CONFIG_PATH), "roster": _roster(cfg),
            "provenance": sources, "provenance_sha256": _canonical_sha(sources),
            "python": platform.python_version(), "run_count": 3,
            "checkpoint_policy": "One unique ok row per CAL case; provenance and full-length traces validated before resume."}


def freeze_protocol():
    cfg = _load_config()
    payload = _plan_payload(cfg)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if PROTOCOL_PATH.exists():
        if json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")) != payload:
            raise RuntimeError("existing parallel-channel protocol differs; refusing overwrite")
    else:
        if any(OUTPUT_DIR.iterdir()):
            raise RuntimeError("nonempty parallel-channel output directory without frozen protocol")
        (OUTPUT_DIR / "config_frozen.json").write_text(
            json.dumps(cfg, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        PROTOCOL_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                 encoding="utf-8")
    return payload


def _validate_protocol(cfg):
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError("parallel-channel protocol has not been frozen")
    frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if frozen != _plan_payload(cfg):
        raise RuntimeError("parallel-channel protocol/config/source hashes changed after freeze")
    return frozen


def _fresh_dynamic_controller(profile):
    with _safe_path_resolution():
        controller = fast.MeanFieldReadinessGatedPFCController()
    candidate._inject_mean_field(controller, profile)
    candidate._inject_profile(controller.mean_field, profile)
    return controller


def _load_profile():
    with _safe_path_resolution():
        return legacy._MemoizedProfile(candidate._profile())


def _steady_channel(controller, confidences):
    """Compute the stationary readiness target using only the already-fired mu vector."""
    if tuple(name for name, _ in confidences) != tuple(controller.terms):
        raise ValueError("same-input stationary channel term order mismatch")
    masses, occupancies, probabilities = {}, {}, {}
    for term, mu in confidences:
        p_plus = csharp_cf_to_probability(2.0 * float(mu) - 1.0)
        mass = completion._stationary_bank(p_plus)
        masses[term] = mass
        probabilities[term] = p_plus
        occupancies[term] = mf.occupancy(mass)
        if min(mass.values()) < -1e-12 or abs(sum(mass.values()) - 1.0) > 1e-10:
            raise ValueError("stationary bank mass invariant failed")
    aggregate = fast.wave17_all_bank_aggregate(occupancies, controller.centroids, controller.terms)
    gate = fast.wave18_readiness_gate(aggregate["readiness_heuristic"],
                                      aggregate["weighted_centroid"], controller.output_range)
    residuals = {}
    for term in controller.terms:
        p_plus = probabilities[term]
        transition = mf.TRANSITIONS
        advanced = {state: 0.0 for state in mf.MICROSTATES}
        for state, mass in masses[term].items():
            minus, plus = transition[state]
            advanced[minus] += mass * (1.0 - p_plus)
            advanced[plus] += mass * p_plus
        residuals[term] = max(abs(advanced[state] - masses[term][state])
                              for state in mf.MICROSTATES)
    return float(gate["command"]), masses, probabilities, residuals, occupancies


def _blend_targets(q_dynamic, q_steady, beta=0.25):
    beta = float(beta)
    if not 0.0 <= beta <= 1.0:
        raise ValueError("blend beta must lie in [0,1]")
    return (1.0 - beta) * float(q_dynamic) + beta * float(q_steady)


def _parallel_targets(controller, observation, beta=0.25):
    """Advance original dynamic controller once and derive the fast target from its mu."""
    q_dynamic = float(controller.command(observation))
    evidence = controller.mean_field.diagnostics["term_evidence"]
    confidences = tuple((term, float(evidence[term]["mu"])) for term in controller.terms)
    q_steady, masses, probabilities, residuals, occupancies = _steady_channel(controller, confidences)
    return {"q_dynamic": q_dynamic, "q_steady": q_steady,
            "q_blended": _blend_targets(q_dynamic, q_steady, beta),
            "confidences": confidences, "stationary_masses": masses,
            "stationary_probabilities": probabilities, "stationary_residuals": residuals,
            "stationary_occupancies": occupancies}


def _apply_shared_play(q_blended, play_state, deadband):
    """The blend has exactly one downstream alpha-play update."""
    _, post, branch = fast.wave20_play_step(q_blended, play_state, deadband, (-85.0, 85.0))
    return float(post), branch


def _run_case(case, cfg, profile, provenance_sha256):
    model = cfg["model"]
    regime = legacy._regime({"model": {
        "target": model["target"], "error_delay_steps": model["error_delay_steps"],
        "gain": model["gain"], "effectiveness_loss": model["effectiveness_loss"],
        "external_flow_event_steps": model["external_flow_event_steps"]}}, case)
    plant = legacy._LongHorizonTank(regime, int(case["seed"]), 600)
    sensor_wave_sha256 = legacy._json_hash(plant.observation_corruption)
    plant.x, plant.v = float(case["initial_state"]), 0.0
    controller = _fresh_dynamic_controller(profile)
    with _safe_path_resolution():
        conditioner = CommonOutputConditioner()
    deadband = candidate._deadband(profile)
    play_state = 0.0
    beta = float(model["blend_beta"])
    gamma = float(model["correction_gain"])
    u_ff = float(model["nominal_feedforward_normalized"])
    dt, target = float(model["dt_seconds"]), float(model["target"])
    trace_names = ("state latent_state observation q_dynamic q_steady q_blended post_play_correction"
                   " gamma_correction target_command conditioned_command normalized_command delayed_command"
                   " inflow outflow play_branch requested_inputs effective_inputs projection_applied"
                   " term_confidences dynamic_step_index dynamic_bank_mass stationary_bank_mass stationary_residuals").split()
    traces = {name: [] for name in trace_names}
    plant_clips = command_saturations = conditioned_saturations = latent_outside = 0
    latent_min, latent_max = float("inf"), float("-inf")
    max_dyn_mass_error = max_steady_residual = 0.0
    min_dyn_mass = 0.0
    for _ in range(600):
        observation = tuple(float(x) for x in plant.observe())
        requested_inputs = {"Speed": 85.0 * observation[0], "Angle": 45.0 * observation[1],
                            "Acceleration": 120.0 * observation[2]}
        channels = _parallel_targets(controller, observation, beta)
        q_dynamic = channels["q_dynamic"]
        dynamic_step_index = int(controller.mean_field.step_index)
        if dynamic_step_index != plant.i + 1:
            raise ValueError("dynamic source bank must advance exactly once per physical step")
        diagnostics = controller.mean_field.diagnostics
        projection = diagnostics.get("coverage_projection", {})
        effective_inputs = projection.get("effective_inputs", requested_inputs)
        q_steady = channels["q_steady"]
        q_blended = channels["q_blended"]
        confidences = channels["confidences"]
        steady_masses = channels["stationary_masses"]
        steady_residuals = channels["stationary_residuals"]
        post, branch = _apply_shared_play(q_blended, play_state, deadband)
        play_state = float(post)
        gamma_correction = gamma * post
        unbounded = 85.0 * u_ff + gamma_correction
        requested = min(85.0, max(0.0, unbounded))
        command_saturations += int(requested != unbounded)
        conditioned = conditioner.condition(ControllerProposal(requested, False, None, ()), dt)
        conditioned_saturations += int(conditioned.command != requested)
        normalized = min(1.0, max(0.0, conditioned.command / 85.0))
        delay = int(case["control_delay_steps"])
        delayed = (normalized if delay == 0 else
                   plant.command_delay[plant.i - delay] if plant.i >= delay else 0.0)
        disturbance = float(case["external_flow"]) if 120 <= plant.i < 240 else 0.0
        latent = plant.x + dt * (0.9 * math.sqrt(max(0.0, delayed))
                                 - 0.32 * math.sqrt(max(0.0, plant.x)) + disturbance)
        latent_min, latent_max = min(latent_min, latent), max(latent_max, latent)
        latent_outside += int(latent < 0.0 or latent > 1.0)
        inflow = 0.9 * math.sqrt(max(0.0, delayed))
        outflow = 0.32 * math.sqrt(max(0.0, plant.x))
        before_clips = plant.violations
        state, _ = plant.step(normalized)
        plant_clips += plant.violations - before_clips
        dyn_masses = controller.mean_field.mass
        min_dyn_mass = min(min_dyn_mass, min(min(float(v) for v in row.values()) for row in dyn_masses.values()))
        dyn_errors = [abs(sum(float(v) for v in row.values()) - 1.0) for row in dyn_masses.values()]
        max_dyn_mass_error = max(max_dyn_mass_error, max(dyn_errors, default=0.0))
        if min_dyn_mass < -MASS_TOL or max_dyn_mass_error > MASS_TOL:
            raise ValueError("dynamic bank mass invariant failed during physical-step update")
        max_steady_residual = max(max_steady_residual, max(steady_residuals.values(), default=0.0))
        values = {
            "state": state, "latent_state": latent, "observation": list(observation),
            "q_dynamic": q_dynamic, "q_steady": q_steady, "q_blended": q_blended,
            "post_play_correction": post, "gamma_correction": gamma_correction,
            "target_command": requested, "conditioned_command": conditioned.command,
            "normalized_command": normalized, "delayed_command": delayed,
            "inflow": inflow, "outflow": outflow, "play_branch": branch,
            "requested_inputs": requested_inputs, "effective_inputs": effective_inputs,
            "projection_applied": effective_inputs != requested_inputs,
            "term_confidences": [mu for _, mu in confidences],
            "dynamic_step_index": dynamic_step_index,
            "dynamic_bank_mass": [[float(dyn_masses[term][state_name]) for state_name in mf.MICROSTATES]
                                  for term in controller.terms],
            "stationary_bank_mass": [[float(steady_masses[term][state_name]) for state_name in mf.MICROSTATES]
                                     for term in controller.terms],
            "stationary_residuals": [steady_residuals[term] for term in controller.terms],
        }
        for name in trace_names:
            traces[name].append(values[name])
    metrics = legacy._metrics(traces, target, dt, plant_clips, latent_outside, latent_min, latent_max,
                              command_saturations, conditioned_saturations)
    preplay_request = [(85.0 * u_ff + gamma * value) / 85.0 for value in traces["q_blended"]]
    metrics["pre_play_normalized_request_tv"] = sum(abs(preplay_request[i] - preplay_request[i - 1])
                                                    for i in range(1, 600))
    metrics["dynamic_bank_minimum_mass"] = min_dyn_mass
    metrics["dynamic_bank_max_mass_sum_error"] = max_dyn_mass_error
    metrics["stationary_bank_max_residual"] = max_steady_residual
    metrics["max_true_absolute_level_error"] = max(abs(float(x) - target) for x in traces["state"])
    return {"case": case, "arm": "parallel_steady_beta_0.25", "gamma": gamma, "beta": beta,
            "traces": traces, "metrics": metrics, "status": "ok",
            "sensor_wave_sha256": sensor_wave_sha256, "provenance_sha256": provenance_sha256}


def _baseline_rows(cfg):
    raw_path = ROOT / cfg["baseline_input"]["raw_path"]
    expected_cases = {case["case_id"]: case for case in cfg["cases"]}
    wanted = {"full_dynamic", "stationary_banks_same_play"}
    frozen_baseline_protocol = json.loads((ROOT / cfg["baseline_input"]["protocol_path"]).read_text(encoding="utf-8"))
    baseline_provenance = frozen_baseline_protocol.get("provenance_sha256")
    if not baseline_provenance or not isinstance(frozen_baseline_protocol.get("provenance"), dict):
        raise ValueError("saved calibration protocol lacks its provenance ledger")
    rows = {}
    with raw_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if row.get("status") != "ok" or float(row.get("gamma", -1.0)) != 0.25:
                continue
            if row.get("provenance_sha256") != baseline_provenance:
                raise ValueError("saved calibration row provenance differs from frozen calibration ledger")
            if row.get("method") not in wanted:
                continue
            case = row.get("case", {})
            case_id = case.get("case_id")
            if row.get("stage") != "calibration" or case_id not in expected_cases or case != expected_cases[case_id]:
                raise ValueError("saved calibration case descriptor differs at line {}".format(line_number))
            key = (case_id, row["method"])
            if key in rows:
                raise ValueError("duplicate saved baseline row {}".format(key))
            if any(not isinstance(row.get("traces", {}).get(name), list)
                   or len(row["traces"][name]) != 600
                   for name in ("state", "normalized_command", "upstream_correction")):
                raise ValueError("saved baseline row is missing full-length traces")
            if not row.get("metrics", {}).get("finite"):
                raise ValueError("saved baseline row is not finite")
            rows[key] = row
    expected = {(case_id, method) for case_id in expected_cases for method in wanted}
    if set(rows) != expected:
        raise ValueError("saved full/stationary calibration baseline roster is incomplete")
    return rows


def _row_comparison(case_id, method, row, source="new"):
    metrics = row["metrics"]
    if source == "saved":
        traces = row["traces"]
        u_ff, gamma = 0.08217283950617285, 0.25
        q_trace = traces["upstream_correction"]
        preplay_tv = sum(abs(((85 * u_ff + gamma * float(q_trace[i])) / 85)
                             - ((85 * u_ff + gamma * float(q_trace[i - 1])) / 85)) for i in range(1, 600))
    else:
        preplay_tv = metrics["pre_play_normalized_request_tv"]
    return {"case_id": case_id, "method": method, "source": source,
            "whole_horizon_true_state_iae": metrics["whole_horizon_true_state_iae"],
            "event_true_state_iae": metrics["event_true_state_iae"],
            "pre_play_normalized_request_tv": preplay_tv,
            "whole_horizon_normalized_command_tv": metrics["whole_horizon_normalized_command_tv"],
            "tail100_in_band_count": metrics["tail100_in_band_count"],
            "finite": metrics["finite"], "latent_out_of_range_updates": metrics["latent_out_of_range_updates"]}


def _validate_rows(rows, protocol):
    expected = {(entry["case"]["case_id"], entry["arm"]) for entry in protocol["roster"]}
    seen = set()
    for row in rows:
        key = (row.get("case", {}).get("case_id"), row.get("arm"))
        if key not in expected or key in seen or row.get("status") != "ok":
            raise ValueError("duplicate, failed, or out-of-roster parallel channel row")
        if row.get("provenance_sha256") != protocol["provenance_sha256"]:
            raise ValueError("parallel channel row provenance mismatch")
        traces = row.get("traces", {})
        required = ("state", "latent_state", "observation", "q_dynamic", "q_steady", "q_blended",
                    "post_play_correction", "normalized_command", "dynamic_step_index", "dynamic_bank_mass",
                    "stationary_bank_mass", "stationary_residuals")
        if any(not isinstance(traces.get(name), list) or len(traces[name]) != 600 for name in required):
            raise ValueError("parallel channel row must retain each required 600-step trace")
        if not row.get("metrics", {}).get("finite"):
            raise ValueError("parallel channel row contains non-finite metrics")
        seen.add(key)
    return seen


def _summarize(new_rows, baseline, cfg):
    by_case = {row["case"]["case_id"]: row for row in new_rows}
    comparisons = []
    gates = {}
    same_gamma_pairs = []
    for case in cfg["cases"]:
        cid = case["case_id"]
        full = baseline[(cid, "full_dynamic")]
        stationary = baseline[(cid, "stationary_banks_same_play")]
        new = by_case[cid]
        comparisons.extend([
            _row_comparison(cid, "full_dynamic_v1", full, "saved"),
            _row_comparison(cid, "stationary_banks_same_play", stationary, "saved"),
            _row_comparison(cid, "parallel_steady_beta_0.25", new, "new"),
        ])
        ref_m, new_m = full["metrics"], new["metrics"]
        iae_reduction = ((ref_m["whole_horizon_true_state_iae"] - new_m["whole_horizon_true_state_iae"])
                         / ref_m["whole_horizon_true_state_iae"] if ref_m["whole_horizon_true_state_iae"] else None)
        tv_increase = ((new_m["whole_horizon_normalized_command_tv"] - ref_m["whole_horizon_normalized_command_tv"])
                       / ref_m["whole_horizon_normalized_command_tv"]
                       if ref_m["whole_horizon_normalized_command_tv"] else None)
        admissible = (new_m["finite"] and new_m["latent_out_of_range_updates"] == 0
                      and new_m["tail100_in_band_count"] == 100)
        gates[cid] = {"admissible": admissible, "iae_reduction_vs_saved_v1": iae_reduction,
                      "final_tv_relative_increase_vs_saved_v1": tv_increase,
                      "passes_frozen_screen": (admissible and iae_reduction is not None
                                                and iae_reduction >= 0.10 and tv_increase is not None
                                                and tv_increase <= 0.10)}
        stat_m = stationary["metrics"]
        same_gamma_pairs.append({"case_id": cid,
            "new_iae_minus_saved_stationary_iae": new_m["whole_horizon_true_state_iae"] - stat_m["whole_horizon_true_state_iae"],
            "new_tv_minus_saved_stationary_tv": new_m["whole_horizon_normalized_command_tv"] - stat_m["whole_horizon_normalized_command_tv"]})
    all_pass = all(gates[c["case_id"]]["passes_frozen_screen"] for c in cfg["cases"])
    return {"nine_row_comparison_table": comparisons, "per_case_screening": gates,
            "all_three_cases_pass": all_pass,
            "small_domain_recommendation": all_pass,
            "paired_descriptive_vs_stationary_same_gamma": same_gamma_pairs,
            "interpretation_limit": "Three calibration cases only; the blended channel is a distinct architecture, and this diagnostic is not independent confirmation."}


def run():
    cfg = _load_config()
    protocol = _validate_protocol(cfg)
    if REPORT_PATH.exists():
        raise RuntimeError("parallel channel report already exists; refusing overwrite")
    baseline = _baseline_rows(cfg)
    existing = []
    if RAW_PATH.exists():
        with RAW_PATH.open("r", encoding="utf-8") as stream:
            existing = [json.loads(line) for line in stream if line.strip()]
        _validate_rows(existing, protocol)
    by_key = {(row["case"]["case_id"], row["arm"]): row for row in existing}
    profile = _load_profile()
    for entry in protocol["roster"]:
        key = (entry["case"]["case_id"], entry["arm"])
        if key in by_key:
            continue
        if entry["arm"] != "parallel_steady_beta_0.25":
            raise ValueError("only the separate parallel-channel arm is newly simulated")
        row = _run_case(entry["case"], cfg, profile, protocol["provenance_sha256"])
        _validate_rows([row], protocol)
        with RAW_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        by_key[key] = row
    if _source_map(cfg) != protocol["provenance"]:
        raise RuntimeError("a frozen source/baseline input changed during the diagnostic")
    new_rows = [by_key[(case["case_id"], "parallel_steady_beta_0.25")] for case in cfg["cases"]]
    if len(new_rows) != 3:
        raise ValueError("parallel channel diagnostic requires exactly three new rows")
    report = {"schema": "tank-parallel-steady-channel-report-v1",
              "protocol_sha256": _sha256(PROTOCOL_PATH),
              "config_sha256": protocol["config_sha256"],
              "provenance_sha256": protocol["provenance_sha256"],
              "baseline_input_hashes": {path: protocol["provenance"][path]
                                        for path in cfg["baseline_input"].values()
                                        if path in protocol["provenance"]},
              "unchanged_source_hashes_before_and_after": protocol["provenance"],
              "summary": _summarize(new_rows, baseline, cfg),
              "new_run_metrics": [{"case_id": row["case"]["case_id"], "metrics": row["metrics"]}
                                  for row in new_rows],
              "scope": ["Three CAL cases only.",
                        "Six saved calibration baseline rows plus three new blended-channel rows; no new baseline runs.",
                        "Dynamic source banks advance once every physical step; steady output is computed from the same current term memberships.",
                        "One shared play update, one conditioner update, and one plant update per physical step.",
                        "No confirmation outcomes, tuning, or source controller/FIS/plant edits."]}
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["summary"]["nine_row_comparison_table"][0]))
        writer.writeheader()
        writer.writerows(report["summary"]["nine_row_comparison_table"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true", help="freeze protocol/provenance without simulation")
    group.add_argument("--run", action="store_true", help="execute exactly the three frozen new rows")
    args = parser.parse_args(argv)
    freeze_protocol() if args.freeze else run()


if __name__ == "__main__":
    main()
