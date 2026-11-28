"""Bounded sign-conditioned blend over the existing parallel steady channel."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path

# Restricted Windows Python may reject GetFinalPathNameByHandle for readable
# workspace files. Reuse the proven narrow PermissionError-only fallback.
_ORIGINAL_RESOLVE = Path.resolve


def _resolve_fallback(path, *args, **kwargs):
    try:
        return _ORIGINAL_RESOLVE(path, *args, **kwargs)
    except PermissionError:
        return path.absolute()


Path.resolve = _resolve_fallback
try:
    from src.experiments import tank_parallel_steady_channel as fixed
    from src.experiments import tank_49rule_two_stage as legacy
    from src.experiments import r29f_fast_search as fast
    from src.experiments import mean_field_pfc as mf
    from src.simulation.r24_core import CommonOutputConditioner, ControllerProposal
finally:
    Path.resolve = _ORIGINAL_RESOLVE


ROOT = Path(__file__).absolute().parents[2]
CONFIG_PATH = ROOT / "config" / "tank_conditional_steady_channel_20261013.json"
OUTPUT_DIR = ROOT / "results" / "tank_conditional_steady_channel_20261013"
PROTOCOL_PATH = OUTPUT_DIR / "protocol_frozen.json"
RAW_PATH = OUTPUT_DIR / "raw_traces.jsonl"
REPORT_PATH = OUTPUT_DIR / "report.json"
CSV_PATH = OUTPUT_DIR / "comparison.csv"
ARM = "conditional_steady_beta_0.25"
MASS_TOL = 1e-12


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False).encode("utf-8")).hexdigest()


def _load_config():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg.get("schema") != "tank-conditional-steady-channel-v1":
        raise ValueError("conditional channel config schema mismatch")
    if cfg.get("arms") != [ARM] or len(cfg.get("cases", [])) != 3:
        raise ValueError("conditional channel execution roster changed")
    if int(cfg["model"]["steps"]) != 600 or float(cfg["model"]["dt_seconds"]) != 0.1:
        raise ValueError("conditional channel horizon/dt changed")
    if float(cfg["model"]["maximum_blend_beta"]) != 0.25:
        raise ValueError("conditional channel maximum beta changed")
    return cfg


def _source_map(cfg):
    result = {}
    for relative in cfg["provenance_paths"]:
        path = ROOT / relative
        if not path.is_file():
            raise ValueError("missing conditional-channel provenance input {}".format(relative))
        result[relative] = _sha256(path)
    return result


def _roster(cfg):
    return [{"case": case, "arm": ARM} for case in cfg["cases"]]


def _plan_payload(cfg):
    sources = _source_map(cfg)
    return {"schema": "tank-conditional-steady-channel-protocol-v1", "config": cfg,
            "config_sha256": _sha256(CONFIG_PATH), "roster": _roster(cfg),
            "provenance": sources, "provenance_sha256": _canonical_sha(sources),
            "python": platform.python_version(), "run_count": 3,
            "checkpoint_policy": "Exactly one unique ok row per CAL case; source/baseline hashes and 600-step traces validated before resume."}


def freeze_protocol():
    cfg = _load_config()
    payload = _plan_payload(cfg)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if PROTOCOL_PATH.exists():
        if json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")) != payload:
            raise RuntimeError("conditional-channel protocol differs; refusing overwrite")
    else:
        if any(OUTPUT_DIR.iterdir()):
            raise RuntimeError("nonempty conditional-channel output directory without frozen protocol")
        (OUTPUT_DIR / "config_frozen.json").write_text(
            json.dumps(cfg, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        PROTOCOL_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                 encoding="utf-8")
    return payload


def _validate_protocol(cfg):
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError("conditional-channel protocol has not been frozen")
    frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if frozen != _plan_payload(cfg):
        raise RuntimeError("conditional-channel protocol/config/source hashes changed after freeze")
    return frozen


def _select_beta(observed_error, q_dynamic, q_steady, beta_max=0.25):
    """Strict frozen selector; no true-state inputs, deadband, or tolerance."""
    if float(beta_max) != 0.25:
        raise ValueError("conditional selector beta_max is frozen at 0.25")
    product = float(observed_error) * (float(q_steady) - float(q_dynamic))
    beta = 0.25 if product > 0.0 else 0.0
    return beta, product


def _assert_physical_clock(dynamic_step_index, plant_index):
    if int(dynamic_step_index) != int(plant_index):
        raise ValueError("dynamic bank and plant physical-step clocks diverged")


def _validate_baselines(cfg):
    case_map = {row["case_id"]: row for row in cfg["cases"]}
    old_protocol = json.loads((ROOT / cfg["baseline_inputs"]["v1_protocol_path"]).read_text(encoding="utf-8"))
    fixed_protocol = json.loads((ROOT / cfg["baseline_inputs"]["fixed_protocol_path"]).read_text(encoding="utf-8"))
    old_hash = old_protocol.get("provenance_sha256")
    fixed_hash = fixed_protocol.get("provenance_sha256")
    if not old_hash or not fixed_hash:
        raise ValueError("baseline protocol lacks provenance digest")
    rows = {}
    for kind, path_key, method, expected_hash in (
            ("v1", "v1_raw_path", "full_dynamic", old_hash),
            ("fixed", "fixed_raw_path", "parallel_steady_beta_0.25", fixed_hash)):
        path = ROOT / cfg["baseline_inputs"][path_key]
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                row = json.loads(line)
                if kind == "v1":
                    keep = row.get("stage") == "calibration" and row.get("method") == method and float(row.get("gamma", -1)) == 0.25
                else:
                    keep = row.get("arm") == method and float(row.get("gamma", -1)) == 0.25
                if not keep:
                    continue
                case = row.get("case", {})
                cid = case.get("case_id")
                if row.get("status") != "ok" or row.get("provenance_sha256") != expected_hash:
                    raise ValueError("saved {} baseline has invalid status/provenance at line {}".format(kind, line_number))
                if cid not in case_map or case != case_map[cid]:
                    raise ValueError("saved {} baseline case descriptor mismatch".format(kind))
                key = (kind, cid)
                if key in rows:
                    raise ValueError("duplicate saved baseline row {}".format(key))
                traces = row.get("traces", {})
                trace_names = ("state", "normalized_command", "observation") if kind == "v1" else (
                    "state", "normalized_command", "observation", "q_dynamic", "q_steady", "q_blended",
                    "dynamic_step_index")
                if any(not isinstance(traces.get(name), list) or len(traces[name]) != 600 for name in trace_names):
                    raise ValueError("saved {} baseline lacks required 600-step traces".format(kind))
                if not row.get("metrics", {}).get("finite"):
                    raise ValueError("saved baseline metrics are not finite")
                rows[key] = row
    expected = {(kind, cid) for kind in ("v1", "fixed") for cid in case_map}
    if set(rows) != expected:
        raise ValueError("saved six-row baseline roster incomplete")
    for cid in case_map:
        if rows[("v1", cid)]["sensor_wave_sha256"] != rows[("fixed", cid)]["sensor_wave_sha256"]:
            raise ValueError("saved v1 and fixed baseline sensor innovations differ")
    return rows, {"v1_protocol_provenance_sha256": old_hash,
                  "fixed_protocol_provenance_sha256": fixed_hash}


def _run_case(case, cfg, profile, provenance_sha256):
    model = cfg["model"]
    regime = legacy._regime({"model": {
        "target": model["target"], "error_delay_steps": model["error_delay_steps"],
        "gain": model["gain"], "effectiveness_loss": model["effectiveness_loss"],
        "external_flow_event_steps": model["external_flow_event_steps"]}}, case)
    plant = legacy._LongHorizonTank(regime, int(case["seed"]), 600)
    sensor_wave_sha256 = legacy._json_hash(plant.observation_corruption)
    plant.x, plant.v = float(case["initial_state"]), 0.0
    controller = fixed._fresh_dynamic_controller(profile)
    with fixed._safe_path_resolution():
        conditioner = CommonOutputConditioner()
    deadband = fixed.candidate._deadband(profile)
    play_state = 0.0
    gamma, u_ff = float(model["correction_gain"]), float(model["nominal_feedforward_normalized"])
    beta_max, target, dt = float(model["maximum_blend_beta"]), float(model["target"]), float(model["dt_seconds"])
    trace_names = ("state latent_state observation observed_error selection_product selected_beta active_fast_step"
                   " q_dynamic q_steady q_blended post_play_correction gamma_correction target_command"
                   " conditioned_command normalized_command delayed_command inflow outflow play_branch"
                   " requested_inputs effective_inputs projection_applied term_confidences dynamic_step_index"
                   " dynamic_bank_mass stationary_bank_mass stationary_residuals").split()
    traces = {name: [] for name in trace_names}
    command_saturations = conditioner_saturations = plant_clips = latent_outside = 0
    latent_min, latent_max = float("inf"), float("-inf")
    dynamic_min_mass, dynamic_max_mass_error, stationary_max_residual = 0.0, 0.0, 0.0
    for _ in range(600):
        observation = tuple(float(v) for v in plant.observe())
        channels = fixed._parallel_targets(controller, observation, beta=0.0)
        q_dynamic, q_steady = channels["q_dynamic"], channels["q_steady"]
        observed_error = float(observation[0])
        beta, selection_product = _select_beta(observed_error, q_dynamic, q_steady, beta_max)
        q_blended = fixed._blend_targets(q_dynamic, q_steady, beta)
        post, branch = fixed._apply_shared_play(q_blended, play_state, deadband)
        play_state = float(post)
        gamma_correction = gamma * post
        unbounded = 85.0 * u_ff + gamma_correction
        requested = min(85.0, max(0.0, unbounded))
        command_saturations += int(requested != unbounded)
        conditioned = conditioner.condition(ControllerProposal(requested, False, None, ()), dt)
        conditioner_saturations += int(conditioned.command != requested)
        normalized = min(1.0, max(0.0, conditioned.command / 85.0))
        delay = int(case["control_delay_steps"])
        delayed = normalized if delay == 0 else (plant.command_delay[plant.i - delay]
                                                if plant.i >= delay else 0.0)
        disturbance = float(case["external_flow"]) if 120 <= plant.i < 240 else 0.0
        latent = plant.x + dt * (0.9 * math.sqrt(max(0.0, delayed))
                                 - 0.32 * math.sqrt(max(0.0, plant.x)) + disturbance)
        latent_min, latent_max = min(latent_min, latent), max(latent_max, latent)
        latent_outside += int(latent < 0.0 or latent > 1.0)
        inflow, outflow = 0.9 * math.sqrt(max(0.0, delayed)), 0.32 * math.sqrt(max(0.0, plant.x))
        before = plant.violations
        state, _ = plant.step(normalized)
        plant_clips += plant.violations - before
        dynamic_masses = controller.mean_field.mass
        minimum_mass = min(float(x) for bank in dynamic_masses.values() for x in bank.values())
        mass_error = max(abs(sum(float(x) for x in bank.values()) - 1.0)
                         for bank in dynamic_masses.values())
        dynamic_min_mass = min(dynamic_min_mass, minimum_mass)
        dynamic_max_mass_error = max(dynamic_max_mass_error, mass_error)
        if dynamic_min_mass < -MASS_TOL or dynamic_max_mass_error > MASS_TOL:
            raise ValueError("dynamic bank mass invariant failed during conditional update")
        step_index = int(controller.mean_field.step_index)
        _assert_physical_clock(step_index, plant.i)
        stationary_masses = channels["stationary_masses"]
        stationary_residuals = channels["stationary_residuals"]
        stationary_max_residual = max(stationary_max_residual, max(stationary_residuals.values(), default=0.0))
        requested_inputs = {"Speed": 85.0 * observation[0], "Angle": 45.0 * observation[1],
                            "Acceleration": 120.0 * observation[2]}
        effective_inputs = controller.diagnostics.get("coverage_projection", {}).get("effective_inputs", requested_inputs)
        values = {
            "state": state, "latent_state": latent, "observation": list(observation),
            "observed_error": observed_error, "selection_product": selection_product,
            "selected_beta": beta, "active_fast_step": beta > 0.0,
            "q_dynamic": q_dynamic, "q_steady": q_steady, "q_blended": q_blended,
            "post_play_correction": post, "gamma_correction": gamma_correction,
            "target_command": requested, "conditioned_command": conditioned.command,
            "normalized_command": normalized, "delayed_command": delayed,
            "inflow": inflow, "outflow": outflow, "play_branch": branch,
            "requested_inputs": requested_inputs, "effective_inputs": effective_inputs,
            "projection_applied": requested_inputs != effective_inputs,
            "term_confidences": [mu for _, mu in channels["confidences"]],
            "dynamic_step_index": step_index,
            "dynamic_bank_mass": [[float(dynamic_masses[t][s]) for s in mf.MICROSTATES]
                                  for t in controller.terms],
            "stationary_bank_mass": [[float(stationary_masses[t][s]) for s in mf.MICROSTATES]
                                     for t in controller.terms],
            "stationary_residuals": [stationary_residuals[t] for t in controller.terms],
        }
        for name in trace_names:
            traces[name].append(values[name])
    metrics = legacy._metrics(traces, target, dt, plant_clips, latent_outside, latent_min, latent_max,
                              command_saturations, conditioner_saturations)
    request = [(85.0 * u_ff + gamma * q) / 85.0 for q in traces["q_blended"]]
    metrics["pre_play_normalized_request_tv"] = sum(abs(request[i] - request[i - 1]) for i in range(1, 600))
    metrics["active_fast_steps"] = sum(bool(value) for value in traces["active_fast_step"])
    metrics["active_fast_step_percent"] = metrics["active_fast_steps"] / 600.0 * 100.0
    metrics["dynamic_bank_minimum_mass"] = dynamic_min_mass
    metrics["dynamic_bank_max_mass_sum_error"] = dynamic_max_mass_error
    metrics["stationary_bank_max_residual"] = stationary_max_residual
    return {"case": case, "arm": ARM, "gamma": gamma, "beta_max": beta_max,
            "traces": traces, "metrics": metrics, "status": "ok",
            "sensor_wave_sha256": sensor_wave_sha256, "provenance_sha256": provenance_sha256}


def _comparison_row(cid, method, row, source):
    metrics = row["metrics"]
    traces = row["traces"]
    if source == "saved_v1":
        q = traces["upstream_correction"]
    else:
        q = traces["q_blended"]
    u_ff = 0.08217283950617285
    preplay_tv = sum(abs((85.0*u_ff + 0.25*float(q[i]))/85.0
                         - (85.0*u_ff + 0.25*float(q[i-1]))/85.0) for i in range(1, 600))
    active_steps = (0 if source == "saved_v1" else
                    600 if source == "saved_fixed" else metrics["active_fast_steps"])
    return {"case_id": cid, "method": method, "source": source,
            "whole_horizon_true_state_iae": metrics["whole_horizon_true_state_iae"],
            "event_true_state_iae": metrics["event_true_state_iae"],
            "pre_play_normalized_request_tv": preplay_tv,
            "whole_horizon_normalized_command_tv": metrics["whole_horizon_normalized_command_tv"],
            "tail100_in_band_count": metrics["tail100_in_band_count"], "finite": metrics["finite"],
            "latent_out_of_range_updates": metrics["latent_out_of_range_updates"],
            "active_fast_steps": active_steps, "active_fast_step_percent": active_steps / 600.0 * 100.0}


def _validate_rows(rows, protocol):
    expected = {(entry["case"]["case_id"], entry["arm"]) for entry in protocol["roster"]}
    seen = set()
    required = ("state", "latent_state", "observation", "observed_error", "selection_product", "selected_beta",
                "active_fast_step", "q_dynamic", "q_steady", "q_blended", "post_play_correction",
                "normalized_command", "dynamic_step_index", "dynamic_bank_mass", "stationary_bank_mass",
                "stationary_residuals")
    for row in rows:
        key = (row.get("case", {}).get("case_id"), row.get("arm"))
        if key not in expected or key in seen or row.get("status") != "ok":
            raise ValueError("duplicate, failed, or out-of-roster conditional-channel row")
        if row.get("provenance_sha256") != protocol["provenance_sha256"]:
            raise ValueError("conditional-channel checkpoint provenance mismatch")
        traces = row.get("traces", {})
        if any(not isinstance(traces.get(name), list) or len(traces[name]) != 600 for name in required):
            raise ValueError("conditional-channel checkpoint missing a 600-step trace")
        if not row.get("metrics", {}).get("finite"):
            raise ValueError("conditional-channel checkpoint contains non-finite metrics")
        for i in range(600):
            observed_e = float(traces["observed_error"][i])
            qd, qs = float(traces["q_dynamic"][i]), float(traces["q_steady"][i])
            beta, product = _select_beta(observed_e, qd, qs)
            if traces["selection_product"][i] != product or traces["selected_beta"][i] != beta:
                raise ValueError("conditional selector trace does not follow strict sign rule")
            expected_blend = fixed._blend_targets(qd, qs, beta)
            if traces["q_blended"][i] != expected_blend:
                raise ValueError("conditional blend trace is inconsistent")
            if int(traces["dynamic_step_index"][i]) != i + 1:
                raise ValueError("conditional dynamic bank step index advanced incorrectly")
        seen.add(key)
    return seen


def _summarize(new_rows, baselines, cfg):
    new_by_case = {row["case"]["case_id"]: row for row in new_rows}
    table, screens, vs_fixed = [], {}, []
    for case in cfg["cases"]:
        cid = case["case_id"]
        old = baselines[("v1", cid)]
        fixed_row = baselines[("fixed", cid)]
        new = new_by_case[cid]
        table += [_comparison_row(cid, "full_dynamic_v1", old, "saved_v1"),
                  _comparison_row(cid, "parallel_steady_beta_0.25", fixed_row, "saved_fixed"),
                  _comparison_row(cid, ARM, new, "new_conditional")]
        old_m, fixed_m, new_m = old["metrics"], fixed_row["metrics"], new["metrics"]
        reduction = ((old_m["whole_horizon_true_state_iae"] - new_m["whole_horizon_true_state_iae"])
                     / old_m["whole_horizon_true_state_iae"] if old_m["whole_horizon_true_state_iae"] else None)
        tv_increase = ((new_m["whole_horizon_normalized_command_tv"] - old_m["whole_horizon_normalized_command_tv"])
                       / old_m["whole_horizon_normalized_command_tv"]
                       if old_m["whole_horizon_normalized_command_tv"] else None)
        admissible = (new_m["finite"] and new_m["latent_out_of_range_updates"] == 0
                      and new_m["tail100_in_band_count"] == 100)
        screens[cid] = {"admissible": admissible, "iae_reduction_vs_v1": reduction,
                        "final_tv_relative_increase_vs_v1": tv_increase,
                        "passes_frozen_screen": (admissible and reduction is not None and reduction >= 0.10
                                                  and tv_increase is not None and tv_increase <= 0.10)}
        vs_fixed.append({"case_id": cid,
                         "conditional_minus_fixed_iae": new_m["whole_horizon_true_state_iae"] - fixed_m["whole_horizon_true_state_iae"],
                         "conditional_minus_fixed_final_tv": new_m["whole_horizon_normalized_command_tv"] - fixed_m["whole_horizon_normalized_command_tv"],
                         "conditional_active_fast_steps": new_m["active_fast_steps"],
                         "fixed_reference_blend_steps": 600})
    all_pass = all(screens[c["case_id"]]["passes_frozen_screen"] for c in cfg["cases"])
    return {"nine_row_comparison_table": table, "per_case_screening_vs_v1": screens,
            "all_three_cases_pass": all_pass, "small_domain_recommendation": all_pass,
            "paired_descriptive_vs_fixed_parallel": vs_fixed,
            "interpretation_limit": "Three calibration cases only; selector observes delayed/noisy normalized error, and the comparison is not independent confirmation."}


def run():
    cfg = _load_config()
    protocol = _validate_protocol(cfg)
    if REPORT_PATH.exists():
        raise RuntimeError("conditional-channel report exists; refusing overwrite")
    baselines, baseline_protocols = _validate_baselines(cfg)
    existing = []
    if RAW_PATH.exists():
        with RAW_PATH.open("r", encoding="utf-8") as stream:
            existing = [json.loads(line) for line in stream if line.strip()]
        _validate_rows(existing, protocol)
    by_key = {(row["case"]["case_id"], row["arm"]): row for row in existing}
    profile = fixed._load_profile()
    for entry in protocol["roster"]:
        key = (entry["case"]["case_id"], entry["arm"])
        if key in by_key:
            continue
        row = _run_case(entry["case"], cfg, profile, protocol["provenance_sha256"])
        _validate_rows([row], protocol)
        with RAW_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        by_key[key] = row
    new_rows = [by_key[(case["case_id"], ARM)] for case in cfg["cases"]]
    current_sources = _source_map(cfg)
    if current_sources != protocol["provenance"]:
        raise RuntimeError("source or baseline files changed during conditional diagnostic")
    report = {"schema": "tank-conditional-steady-channel-report-v1",
              "protocol_sha256": _sha256(PROTOCOL_PATH),
              "config_sha256": protocol["config_sha256"],
              "provenance_sha256": protocol["provenance_sha256"],
              "baseline_protocol_provenance": baseline_protocols,
              "unchanged_source_and_baseline_hashes_before_and_after": current_sources,
              "summary": _summarize(new_rows, baselines, cfg),
              "new_run_metrics": [{"case_id": row["case"]["case_id"], "metrics": row["metrics"]}
                                  for row in new_rows],
              "scope": ["Exactly three new CAL cases with the frozen conditional beta rule.",
                        "Three saved v1 and three saved fixed-parallel baseline rows; no baseline reruns.",
                        "Selector uses only observed error and the same-step channel target difference.",
                        "Dynamic banks advance once per physical step even when selected beta is zero.",
                        "One shared play and downstream conditioner/plant update per physical step.",
                        "No confirmation outcomes, tuning, or old controller/FIS/plant edits."]}
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["summary"]["nine_row_comparison_table"][0]))
        writer.writeheader()
        writer.writerows(report["summary"]["nine_row_comparison_table"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    freeze_protocol() if args.freeze else run()


if __name__ == "__main__":
    main()
