"""Two-arm bounded CAL diagnostic for a strict reset of saved play memory.

Runs only after a frozen six-row protocol is reviewed. Saved baseline rows are
read-only; this module never edits an existing controller or model source.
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

_ORIGINAL_RESOLVE = Path.resolve


def _resolve_fallback(path, *args, **kwargs):
    try:
        return _ORIGINAL_RESOLVE(path, *args, **kwargs)
    except PermissionError:
        return path.absolute()


@contextmanager
def _safe_path_resolution():
    previous = Path.resolve
    Path.resolve = _resolve_fallback
    try:
        yield
    finally:
        Path.resolve = previous


Path.resolve = _resolve_fallback
try:
    from src.experiments import tank_conditional_steady_channel as conditional
    from src.experiments import tank_parallel_steady_channel as fixed
    from src.experiments import tank_49rule_two_stage as legacy
    from src.experiments import tank_49rule_candidate as candidate
    from src.experiments import r29f_fast_search as fast
    from src.experiments import mean_field_pfc as mf
    from src.simulation.r24_core import CommonOutputConditioner, ControllerProposal
finally:
    Path.resolve = _ORIGINAL_RESOLVE


ROOT = Path(__file__).absolute().parents[2]
CONFIG_PATH = ROOT / "config" / "tank_play_reset_20261013.json"
OUTPUT_DIR = ROOT / "results" / "tank_play_reset_20261013"
PROTOCOL_PATH = OUTPUT_DIR / "protocol_frozen.json"
RAW_PATH = OUTPUT_DIR / "raw_traces.jsonl"
REPORT_PATH = OUTPUT_DIR / "report.json"
CSV_PATH = OUTPUT_DIR / "comparison.csv"
ARMS = ("full_dynamic_v1_play_reset", "conditional_steady_beta_0.25_play_reset")
BASELINE_ARMS = {ARMS[0]: "full_dynamic_v1", ARMS[1]: "conditional_steady_beta_0.25"}
STEPS = 600
MASS_TOL = 1e-12


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False).encode("utf-8")).hexdigest()


def _load_config():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg.get("schema") != "tank-play-reset-v1" or cfg.get("arms") != list(ARMS):
        raise ValueError("play-reset config schema or arm roster mismatch")
    if len(cfg.get("cases", [])) != 3 or int(cfg["model"]["steps"]) != STEPS:
        raise ValueError("play-reset requires the frozen three-case, 600-step roster")
    if float(cfg["model"]["correction_gain"]) != 0.25:
        raise ValueError("play-reset correction gain is frozen at .25")
    return cfg


def _source_map(cfg):
    sources = {}
    for relative in cfg["provenance_paths"]:
        path = ROOT / relative
        if not path.is_file():
            raise ValueError("missing frozen play-reset provenance input: {}".format(relative))
        sources[relative] = _sha256(path)
    return sources


def _roster(cfg):
    return [{"case": case, "arm": arm} for case in cfg["cases"] for arm in ARMS]


def _plan_payload(cfg):
    sources = _source_map(cfg)
    return {"schema": "tank-play-reset-protocol-v1", "config": cfg,
            "config_sha256": _sha256(CONFIG_PATH), "roster": _roster(cfg),
            "provenance": sources, "provenance_sha256": _canonical_sha(sources),
            "python": platform.python_version(), "run_count": 6,
            "checkpoint_policy": "Exactly one unique ok 600-step row per case/arm; validate all row traces and frozen source hashes before resume/report."}


def freeze_protocol():
    cfg = _load_config()
    payload = _plan_payload(cfg)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if PROTOCOL_PATH.exists():
        if json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")) != payload:
            # Preserve a pre-data technical draft rather than overwriting it.
            backups = (OUTPUT_DIR / "protocol_pre_run_missing_projection_fields.json",
                       OUTPUT_DIR / "config_pre_run_missing_projection_fields.json")
            if RAW_PATH.exists() or REPORT_PATH.exists() or any(path.exists() for path in backups):
                raise RuntimeError("play-reset protocol differs after data or a prior refreeze; refusing overwrite")
            PROTOCOL_PATH.rename(backups[0])
            frozen_config = OUTPUT_DIR / "config_frozen.json"
            if frozen_config.exists():
                frozen_config.rename(backups[1])
            (OUTPUT_DIR / "config_frozen.json").write_text(
                json.dumps(cfg, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
            PROTOCOL_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                     encoding="utf-8")
        else:
            return payload
    else:
        allowed_pre_run = {"protocol_pre_run_missing_projection_fields.json",
                           "config_pre_run_missing_projection_fields.json",
                           "protocol_pre_run_missing_baseline_argument.json",
                           "config_pre_run_missing_baseline_argument.json"}
        if any(p.name not in allowed_pre_run for p in OUTPUT_DIR.iterdir()):
            raise RuntimeError("nonempty play-reset output directory lacks a frozen protocol")
        (OUTPUT_DIR / "config_frozen.json").write_text(
            json.dumps(cfg, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        PROTOCOL_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                 encoding="utf-8")
    return payload


def _validate_protocol(cfg):
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError("play-reset protocol is not frozen")
    frozen = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if frozen != _plan_payload(cfg):
        raise RuntimeError("play-reset configuration/source hashes changed after freeze")
    return frozen


def _reset_previous_play(observed_error, previous_play, q_before_play):
    """Strict requested reset guard; returns (memory actually used, reset flag)."""
    e, old, q = float(observed_error), float(previous_play), float(q_before_play)
    reset = e * old < 0.0 and e * q >= 0.0
    return (0.0 if reset else old), reset


def _apply_play(q, previous_play, observed_error, width):
    used, reset = _reset_previous_play(observed_error, previous_play, q)
    _, post, branch = fast.wave20_play_step(float(q), used, width, (-85.0, 85.0))
    return float(post), branch, used, reset


def _conditioned_target_request(u_ff, correction):
    """Original arithmetic order: add in controller units, then clip [0,85]."""
    raw = 85.0 * float(u_ff) + float(correction)
    target = min(85.0, max(0.0, raw))
    return raw, raw / 85.0, target


def _validate_baselines(cfg, protocol=None):
    inputs = cfg["baseline_inputs"]
    case_map = {case["case_id"]: case for case in cfg["cases"]}
    protocols = {}
    for kind in ("v1", "conditional"):
        protocol_path = ROOT / inputs[kind + "_protocol_path"]
        baseline_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        digest = baseline_protocol.get("provenance_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("saved {} protocol lacks provenance digest".format(kind))
        protocols[kind] = digest
    rows = {}
    for kind in ("v1", "conditional"):
        raw_path = ROOT / inputs[kind + "_raw_path"]
        with raw_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                keep = ((row.get("stage") == "calibration" and row.get("method") == "full_dynamic"
                         and float(row.get("gamma", -1)) == 0.25) if kind == "v1" else
                        row.get("arm") == "conditional_steady_beta_0.25" and float(row.get("gamma", -1)) == 0.25)
                if not keep:
                    continue
                case = row.get("case", {})
                cid = case.get("case_id")
                key = (kind, cid)
                if row.get("status") != "ok" or row.get("provenance_sha256") != protocols[kind]:
                    raise ValueError("saved {} baseline row status/provenance mismatch at line {}".format(kind, line_number))
                if cid not in case_map or case != case_map[cid] or key in rows:
                    raise ValueError("saved {} baseline case descriptor/uniqueness mismatch: {}".format(kind, key))
                traces = row.get("traces", {})
                names = ("state", "latent_state", "observation", "upstream_correction", "post_play_correction",
                         "normalized_command", "delayed_command") if kind == "v1" else (
                         "state", "latent_state", "observation", "observed_error", "q_dynamic", "q_steady",
                         "q_blended", "post_play_correction", "normalized_command", "delayed_command",
                         "selected_beta", "dynamic_step_index", "dynamic_bank_mass")
                if any(not isinstance(traces.get(name), list) or len(traces[name]) != STEPS for name in names):
                    raise ValueError("saved {} baseline row lacks required 600-step trace".format(key))
                if not row.get("metrics", {}).get("finite"):
                    raise ValueError("saved {} baseline row has nonfinite metrics".format(key))
                rows[key] = row
    if set(rows) != {(kind, case_id) for kind in ("v1", "conditional") for case_id in case_map}:
        raise ValueError("requires exactly six authentic saved no-reset baseline rows")
    for cid in case_map:
        if rows[("v1", cid)]["sensor_wave_sha256"] != rows[("conditional", cid)]["sensor_wave_sha256"]:
            raise ValueError("paired saved baseline sensor streams differ for {}".format(cid))
    return rows, protocols


def _run_case(case, arm, cfg, profile, provenance_sha256):
    model = cfg["model"]
    regime_cfg = {"model": {"target": model["target"], "error_delay_steps": model["error_delay_steps"],
                             "gain": model["gain"], "effectiveness_loss": model["effectiveness_loss"],
                             "external_flow_event_steps": model["external_flow_event_steps"]}}
    regime = legacy._regime(regime_cfg, case)
    plant = legacy._LongHorizonTank(regime, int(case["seed"]), STEPS)
    sensor_hash = legacy._json_hash(plant.observation_corruption)
    plant.x, plant.v = float(case["initial_state"]), 0.0
    controller = fixed._fresh_dynamic_controller(profile)
    with _safe_path_resolution():
        conditioner = CommonOutputConditioner()
    deadband = candidate._deadband(profile)
    play_state = 0.0
    gamma = float(model["correction_gain"])
    u_ff = float(model["nominal_feedforward_normalized"])
    dt, target = float(model["dt_seconds"]), float(model["target"])
    conditional_arm = arm == ARMS[1]
    trace_names = ("state latent_state observation observed_error previous_play_state reset_guard_product"
                   " reset_command_product reset_applied previous_play_used q_before_play q_dynamic q_steady"
                   " q_blended selection_product selected_beta post_play_correction play_branch"
                   " gamma_correction unbounded_normalized_request target_command conditioned_command"
                   " normalized_command delayed_command inflow outflow dynamic_step_index dynamic_bank_mass"
                   " stationary_bank_mass requested_inputs effective_inputs projection_applied term_confidences").split()
    traces = {name: [] for name in trace_names}
    reset_count = latent_outside = plant_clips = command_saturations = conditioner_saturations = 0
    latent_min, latent_max = float("inf"), float("-inf")
    dynamic_min_mass, dynamic_max_mass_error = 0.0, 0.0
    stationarity_max_error = 0.0
    for _ in range(STEPS):
        observation = tuple(float(x) for x in plant.observe())
        observed_error = observation[0]
        # Both arms use the original readiness-gated dynamic controller once per tick.
        q_dynamic = float(controller.command(observation))
        confidence = controller.mean_field.diagnostics["term_evidence"]
        requested_inputs = {"Speed": 85.0 * observation[0], "Angle": 45.0 * observation[1],
                            "Acceleration": 120.0 * observation[2]}
        effective_inputs = controller.diagnostics.get("coverage_projection", {}).get("effective_inputs", requested_inputs)
        term_confidences = [float(confidence[term]["mu"]) for term in controller.terms]
        if conditional_arm:
            confidences = tuple((term, float(confidence[term]["mu"])) for term in controller.terms)
            q_steady, steady_masses, _, residuals, _ = fixed._steady_channel(controller, confidences)
            beta, product = conditional._select_beta(observed_error, q_dynamic, q_steady)
            q_before = fixed._blend_targets(q_dynamic, q_steady, beta)
            stationary_mass_trace = [[float(steady_masses[t][s]) for s in mf.MICROSTATES] for t in controller.terms]
            stationarity_max_error = max(stationarity_max_error, max(residuals.values(), default=0.0))
        else:
            q_steady, beta, product = None, 0.0, None
            q_before = q_dynamic
            steady_masses, stationary_mass_trace = None, None
        prior_play = float(play_state)
        reset_product = observed_error * prior_play
        command_product = observed_error * q_before
        # Exactly one play update after the conditional memory reset.
        post, branch, previous_used, reset = _apply_play(q_before, prior_play, observed_error, deadband)
        play_state = float(post)
        reset_count += int(reset)
        correction = gamma * post
        # Preserve the original controller's operation order exactly.
        unbounded_controller_units, unbounded_normalized, requested = _conditioned_target_request(u_ff, correction)
        command_saturations += int(requested != unbounded_controller_units)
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
        before_violations = plant.violations
        state, _ = plant.step(normalized)
        plant_clips += plant.violations - before_violations
        masses = controller.mean_field.mass
        minimum_mass = min(float(x) for bank in masses.values() for x in bank.values())
        mass_error = max(abs(sum(float(x) for x in bank.values()) - 1.0) for bank in masses.values())
        dynamic_min_mass = min(dynamic_min_mass, minimum_mass)
        dynamic_max_mass_error = max(dynamic_max_mass_error, mass_error)
        if dynamic_min_mass < -MASS_TOL or dynamic_max_mass_error > MASS_TOL:
            raise ValueError("dynamic bank mass invariant failed")
        step_index = int(controller.mean_field.step_index)
        if step_index != plant.i:
            raise ValueError("dynamic bank and plant clocks diverged")
        dynamic_mass_trace = [[float(masses[t][s]) for s in mf.MICROSTATES] for t in controller.terms]
        values = {
            "state": state, "latent_state": latent, "observation": list(observation),
            "observed_error": observed_error, "previous_play_state": prior_play,
            "reset_guard_product": reset_product, "reset_command_product": command_product,
            "reset_applied": bool(reset), "previous_play_used": previous_used,
            "q_before_play": q_before, "q_dynamic": q_dynamic, "q_steady": q_steady,
            "q_blended": q_before if conditional_arm else None,
            "selection_product": product, "selected_beta": beta,
            "post_play_correction": post, "play_branch": branch,
            "gamma_correction": correction, "unbounded_normalized_request": unbounded_normalized,
            "target_command": requested, "conditioned_command": conditioned.command,
            "normalized_command": normalized, "delayed_command": delayed,
            "inflow": inflow, "outflow": outflow, "dynamic_step_index": step_index,
            "dynamic_bank_mass": dynamic_mass_trace, "stationary_bank_mass": stationary_mass_trace,
            "requested_inputs": requested_inputs, "effective_inputs": effective_inputs,
            "projection_applied": effective_inputs != requested_inputs,
            "term_confidences": term_confidences,
        }
        for name in trace_names:
            traces[name].append(values[name])

    metrics = legacy._metrics(traces, target, dt, plant_clips, latent_outside, latent_min, latent_max,
                              command_saturations, conditioner_saturations)
    max_final_jump = max(abs(float(traces["normalized_command"][i]) - float(traces["normalized_command"][i - 1]))
                         for i in range(1, STEPS))
    max_post_jump = max(abs(float(traces["post_play_correction"][i]) - float(traces["post_play_correction"][i - 1]))
                        for i in range(1, STEPS))
    req = [float(x) for x in traces["unbounded_normalized_request"]]
    max_request_jump = max(abs(req[i] - req[i - 1]) for i in range(1, STEPS))
    upstream_requests = [(85.0 * u_ff + gamma * float(q)) / 85.0 for q in traces["q_before_play"]]
    preplay_request_tv = sum(abs(upstream_requests[i] - upstream_requests[i - 1])
                             for i in range(1, STEPS))
    applied = [float(x) for x in traces["delayed_command"]]
    max_applied_jump = max(abs(applied[i] - applied[i - 1]) for i in range(1, STEPS))
    metrics.update({
        "reset_count": reset_count,
        "pre_play_normalized_request_tv": preplay_request_tv,
        "maximum_executed_final_normalized_command_step_jump": max_final_jump,
        "maximum_post_play_correction_step_jump_controller_units": max_post_jump,
        "maximum_unbounded_normalized_request_step_jump": max_request_jump,
        "maximum_applied_pump_command_step_jump": max_applied_jump,
        "startup_zero_to_first_final_command_jump_sensitivity": abs(float(traces["normalized_command"][0])),
        "startup_zero_to_first_post_play_jump_controller_units_sensitivity": abs(float(traces["post_play_correction"][0])),
        "terminal_signed_state_bias": float(traces["state"][-1]) - target,
        "dynamic_bank_minimum_mass": dynamic_min_mass,
        "dynamic_bank_max_mass_sum_error": dynamic_max_mass_error,
        "stationary_bank_max_residual": stationarity_max_error if conditional_arm else None,
        "finite": bool(metrics["finite"] and all(math.isfinite(float(x)) for x in req)),
    })
    return {"case": case, "arm": arm, "gamma": gamma, "metrics": metrics,
            "traces": traces, "status": "ok", "sensor_wave_sha256": sensor_hash,
            "provenance_sha256": provenance_sha256}


def _replay_saved_no_reset(row, kind):
    traces = row["traces"]
    q = traces["upstream_correction"] if kind == "v1" else traces["q_blended"]
    e = [float(obs[0]) for obs in traces["observation"]]
    state, posts, branches = 0.0, [], []
    profile = fixed._load_profile()
    width = candidate._deadband(profile)
    for qi, ei in zip(q, e):
        _, post, branch = fast.wave20_play_step(float(qi), state, width, (-85.0, 85.0))
        posts.append(post)
        branches.append(branch)
        state = post
    if posts != [float(x) for x in traces["post_play_correction"]]:
        raise ValueError("saved {} baseline play trace cannot be replayed exactly".format(kind))
    if "play_branch" in traces and branches != traces["play_branch"]:
        raise ValueError("saved {} baseline play branches differ on replay".format(kind))
    return True


def _validate_rows(rows, protocol):
    expected = {(x["case"]["case_id"], x["arm"]) for x in protocol["roster"]}
    seen = set()
    required = ("state", "latent_state", "observation", "observed_error", "previous_play_state",
                "reset_guard_product", "reset_command_product", "reset_applied", "previous_play_used",
                "q_before_play", "post_play_correction", "normalized_command", "delayed_command",
                "dynamic_step_index", "dynamic_bank_mass", "requested_inputs", "effective_inputs",
                "projection_applied", "term_confidences")
    for row in rows:
        key = (row.get("case", {}).get("case_id"), row.get("arm"))
        if key not in expected or key in seen or row.get("status") != "ok":
            raise ValueError("failed, duplicate, or out-of-roster reset checkpoint")
        if row.get("provenance_sha256") != protocol["provenance_sha256"]:
            raise ValueError("reset checkpoint provenance mismatch")
        if row.get("case") != next(x["case"] for x in protocol["roster"] if x["case"]["case_id"] == key[0]):
            raise ValueError("reset checkpoint case descriptor mismatch")
        traces = row.get("traces", {})
        if any(not isinstance(traces.get(name), list) or len(traces[name]) != STEPS for name in required):
            raise ValueError("reset checkpoint missing 600-step trace")
        if not row.get("metrics", {}).get("finite"):
            raise ValueError("reset checkpoint metrics are nonfinite")
        arm_cond = key[1] == ARMS[1]
        for k in range(STEPS):
            e, old, q = (float(traces[n][k]) for n in ("observed_error", "previous_play_state", "q_before_play"))
            used, reset = _reset_previous_play(e, old, q)
            if bool(traces["reset_applied"][k]) != reset or float(traces["previous_play_used"][k]) != used:
                raise ValueError("saved reset trace violates the strict guard")
            if int(traces["dynamic_step_index"][k]) != k + 1:
                raise ValueError("dynamic banks did not advance once per physical step")
            if arm_cond:
                qd, qs = float(traces["q_dynamic"][k]), float(traces["q_steady"][k])
                beta, product = conditional._select_beta(e, qd, qs)
                if float(traces["selection_product"][k]) != product or float(traces["selected_beta"][k]) != beta:
                    raise ValueError("conditional selector changed from its frozen rule")
        seen.add(key)
    return seen


def _metrics_from_baseline(row, kind, cfg):
    traces, source_metrics = row["traces"], row["metrics"]
    commands = [float(x) for x in traces["normalized_command"]]
    posts = [float(x) for x in traces["post_play_correction"]]
    model = cfg["model"]
    u_ff, gamma = float(model["nominal_feedforward_normalized"]), float(model["correction_gain"])
    req = [(85.0 * u_ff + gamma * float(q)) / 85.0 for q in traces["post_play_correction"]]
    q_pre = traces["upstream_correction"] if kind == "v1" else traces["q_blended"]
    preplay_req = [(85.0 * u_ff + gamma * float(q)) / 85.0 for q in q_pre]
    preplay_tv = sum(abs(preplay_req[i] - preplay_req[i - 1]) for i in range(1, STEPS))
    pump = [float(x) for x in traces["delayed_command"]]
    jumps = lambda xs: max(abs(xs[i] - xs[i - 1]) for i in range(1, len(xs)))
    result = dict(source_metrics)
    result.update({"reset_count": 0, "pre_play_normalized_request_tv": preplay_tv,
        "maximum_executed_final_normalized_command_step_jump": jumps(commands),
        "maximum_post_play_correction_step_jump_controller_units": jumps(posts),
        "maximum_unbounded_normalized_request_step_jump": jumps(req),
        "maximum_applied_pump_command_step_jump": jumps(pump),
        "startup_zero_to_first_final_command_jump_sensitivity": abs(commands[0]),
        "startup_zero_to_first_post_play_jump_controller_units_sensitivity": abs(posts[0]),
        "terminal_signed_state_bias": float(traces["state"][-1]) - 0.65})
    return result


def _table_row(case_id, arm, row, kind, cfg):
    traces = row["traces"]
    metrics = row["metrics"] if kind == "new" else _metrics_from_baseline(row, kind, cfg)
    return {"case_id": case_id, "arm": arm, "source": kind,
            "whole_horizon_true_state_iae": metrics["whole_horizon_true_state_iae"],
            "event_true_state_iae": metrics["event_true_state_iae"],
            "post_event_true_state_iae": metrics["post_event_true_state_iae"],
            "pre_play_normalized_request_tv": metrics["pre_play_normalized_request_tv"],
            "whole_horizon_normalized_command_tv": metrics["whole_horizon_normalized_command_tv"],
            "maximum_executed_final_normalized_command_step_jump": metrics["maximum_executed_final_normalized_command_step_jump"],
            "maximum_post_play_correction_step_jump_controller_units": metrics["maximum_post_play_correction_step_jump_controller_units"],
            "maximum_unbounded_normalized_request_step_jump": metrics["maximum_unbounded_normalized_request_step_jump"],
            "maximum_applied_pump_command_step_jump": metrics["maximum_applied_pump_command_step_jump"],
            "terminal_signed_state_bias": metrics["terminal_signed_state_bias"],
            "tail100_mean_signed_state_bias": metrics["tail100_state_bias"],
            "tail100_in_band_count": metrics["tail100_in_band_count"],
            "latent_out_of_range_updates": metrics["latent_out_of_range_updates"],
            "plant_clipping_count": metrics["plant_clipping_count"],
            "command_saturation_count": metrics["command_saturation_count"],
            "conditioner_saturation_count": metrics["conditioner_saturation_count"],
            "reset_count": metrics["reset_count"], "finite": metrics["finite"],
            "startup_zero_to_first_final_jump_sensitivity": metrics["startup_zero_to_first_final_command_jump_sensitivity"],
            "startup_zero_to_first_postplay_jump_sensitivity": metrics["startup_zero_to_first_post_play_jump_controller_units_sensitivity"]}


def _summarize(new_rows, baselines, cfg):
    new = {(row["case"]["case_id"], row["arm"]): row for row in new_rows}
    table, cases, contrasts = [], {}, []
    for case in cfg["cases"]:
        cid = case["case_id"]
        v1, cond = baselines[("v1", cid)], baselines[("conditional", cid)]
        r_v1, r_cond = new[(cid, ARMS[0])], new[(cid, ARMS[1])]
        rows = [
            _table_row(cid, "full_dynamic_v1_no_reset", v1, "v1", cfg),
            _table_row(cid, "conditional_beta_0.25_no_reset", cond, "conditional", cfg),
            _table_row(cid, ARMS[0], r_v1, "new", cfg),
            _table_row(cid, ARMS[1], r_cond, "new", cfg),
        ]
        table.extend(rows)
        def effect(a, b, field):
            return float(a["metrics"][field]) - float(b["metrics"][field])
        d_v1_iae = effect(r_v1, v1, "whole_horizon_true_state_iae")
        d_cond_iae = effect(r_cond, cond, "whole_horizon_true_state_iae")
        d_v1_tv = effect(r_v1, v1, "whole_horizon_normalized_command_tv")
        d_cond_tv = effect(r_cond, cond, "whole_horizon_normalized_command_tv")
        old_v1_iae, new_cond_iae = v1["metrics"]["whole_horizon_true_state_iae"], r_cond["metrics"]["whole_horizon_true_state_iae"]
        old_v1_tv, new_cond_tv = v1["metrics"]["whole_horizon_normalized_command_tv"], r_cond["metrics"]["whole_horizon_normalized_command_tv"]
        reduction = (old_v1_iae - new_cond_iae) / old_v1_iae if old_v1_iae else None
        tv_increase = (new_cond_tv - old_v1_tv) / old_v1_tv if old_v1_tv else None
        admissible = (r_cond["metrics"]["finite"] and r_cond["metrics"]["latent_out_of_range_updates"] == 0
                      and r_cond["metrics"]["tail100_in_band_count"] == 100)
        cases[cid] = {"admissible": admissible, "iae_reduction_vs_v1_no_reset": reduction,
                      "final_tv_relative_increase_vs_v1_no_reset": tv_increase,
                      "passes_frozen_screen": bool(admissible and reduction is not None and reduction >= 0.10
                                                   and tv_increase is not None and tv_increase <= 0.10),
                      "reset_counts": {ARMS[0]: r_v1["metrics"]["reset_count"], ARMS[1]: r_cond["metrics"]["reset_count"]}}
        contrasts.append({"case_id": cid,
            "v1_reset_minus_v1_no_reset_iae": d_v1_iae,
            "conditional_reset_minus_conditional_no_reset_iae": d_cond_iae,
            "v1_reset_minus_v1_no_reset_final_tv": d_v1_tv,
            "conditional_reset_minus_conditional_no_reset_final_tv": d_cond_tv,
            "conditional_reset_minus_v1_reset_iae": effect(r_cond, r_v1, "whole_horizon_true_state_iae"),
            "conditional_reset_minus_v1_reset_final_tv": effect(r_cond, r_v1, "whole_horizon_normalized_command_tv"),
            "descriptive_difference_in_differences_iae": d_cond_iae - d_v1_iae,
            "descriptive_difference_in_differences_final_tv": d_cond_tv - d_v1_tv})
    return {"twelve_row_comparison_table": table, "per_case_conditional_reset_screen_vs_v1_no_reset": cases,
            "all_three_conditional_reset_cases_pass": all(cases[c["case_id"]]["passes_frozen_screen"] for c in cfg["cases"]),
            "paired_reset_and_arm_contrasts": contrasts,
            "interpretation_limit": "Three calibration trajectories with shared sensor innovations but divergent states/observations; reset effects and difference-in-differences are descriptive, not isolated causal effects."}


def run():
    cfg = _load_config()
    protocol = _validate_protocol(cfg)
    if REPORT_PATH.exists():
        raise RuntimeError("play-reset report exists; refusing overwrite")
    baselines, baseline_protocols = _validate_baselines(cfg, protocol)
    for cid in (case["case_id"] for case in cfg["cases"]):
        _replay_saved_no_reset(baselines[("v1", cid)], "v1")
        _replay_saved_no_reset(baselines[("conditional", cid)], "conditional")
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
        with legacy.base._isolated_projection_cache():
            row = _run_case(entry["case"], entry["arm"], cfg, profile, protocol["provenance_sha256"])
        _validate_rows([row], protocol)
        with RAW_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        by_key[key] = row
    new_rows = [by_key[(case["case_id"], arm)] for case in cfg["cases"] for arm in ARMS]
    current_sources = _source_map(cfg)
    if current_sources != protocol["provenance"]:
        raise RuntimeError("play-reset source or baseline files changed during the run")
    report = {"schema": "tank-play-reset-report-v1", "protocol_sha256": _sha256(PROTOCOL_PATH),
              "config_sha256": protocol["config_sha256"], "provenance_sha256": protocol["provenance_sha256"],
              "baseline_protocol_provenance": baseline_protocols,
              "unchanged_source_and_baseline_hashes_before_and_after": current_sources,
              "summary": _summarize(new_rows, baselines, cfg),
              "new_run_metrics": [{"case_id": row["case"]["case_id"], "arm": row["arm"], "metrics": row["metrics"]}
                                  for row in new_rows],
              "scope": ["Exactly six new 600-step CAL trajectories; six saved no-reset baselines are reused.",
                        "Reset acts only on the previous play memory immediately before one existing play call.",
                        "Dynamic banks advance once every physical step in both arms; reset does not reset bank state.",
                        "No confirmation data, tuning, or changes to prior controller/plant/results files."]}
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["summary"]["twelve_row_comparison_table"][0]))
        writer.writeheader()
        writer.writerows(report["summary"]["twelve_row_comparison_table"])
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
