"""Five-arm, paired Wave23 reservoir completion audit.

This is explicitly exploratory and post-review because the Wave23 cases and
controller family have already been inspected. It reruns every arm and stores
complete traces; it makes no confirmatory or stabilization claim.
"""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import random
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from functools import lru_cache

from src.experiments import mean_field_pfc as mf
from src.experiments import r29f_fast_search as fast
from src.simulation.r24_core import CommonOutputConditioner, ControllerProposal
from src.simulation import r24_core
from src.stochastic.source_virtual_actuator import csharp_cf_to_probability

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "tank_completion.json"
OUTPUT_DIR = ROOT / "results" / "tank_completion_20261011"
ARM_IDS = ("full", "banks_no_play", "banks_stationary_same_play", "it2", "it2_same_play")
METRICS = ("legacy_command_tv", "total_iae", "event_iae", "violations", "chatter")


def load_config():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg.get("schema") != "tank-completion-v1":
        raise ValueError("tank-completion config schema mismatch")
    return cfg


def source_fingerprint():
    # Fingerprint computation lineage while leaving bootstrap/report-only edits out.
    source_objects = (
        fast.ScreeningPlant, fast.MeanFieldReadinessGatedPFCController.command,
        fast.MeanFieldAlpha75PlayPFCController.command, fast.Wave12FuzzyController.command,
        fast.wave22_alpha_cut_deadband, fast.wave20_play_step, mf.propagate_mass,
        r24_core.CommonOutputConditioner.condition, StationaryReadinessController.command,
        _stationary_bank, _run_case_arm,
    )
    payload = {
        "config": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
        "sources": [inspect.getsource(obj) for obj in source_objects],
        "microstates": mf.MICROSTATES,
        "transitions": sorted((str(state), tuple(map(str, dests))) for state, dests in mf.TRANSITIONS.items()),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=512)
def _stationary_bank(p_plus: float) -> dict:
    """Solve pi P = pi with a normalization row; validate the unique solution."""
    states = mf.MICROSTATES
    index = {state: i for i, state in enumerate(states)}
    transition = np.zeros((len(states), len(states)), dtype=float)
    for state, (minus, plus) in mf.TRANSITIONS.items():
        transition[index[state], index[minus]] += 1.0 - p_plus
        transition[index[state], index[plus]] += p_plus
    system = transition.T - np.eye(len(states))
    rhs = np.zeros(len(states), dtype=float)
    system[-1, :] = 1.0
    rhs[-1] = 1.0
    stationary = np.linalg.solve(system, rhs)
    if np.min(stationary) < -1e-10 or not math.isclose(float(stationary.sum()), 1.0, abs_tol=1e-10):
        raise RuntimeError("stationary source-bank distribution is invalid")
    stationary = np.maximum(stationary, 0.0)
    stationary /= stationary.sum()
    residual = float(np.max(np.abs(stationary @ transition - stationary)))
    if residual > 1e-9:
        raise RuntimeError("stationary source-bank residual exceeds tolerance")
    return {state: float(stationary[i]) for i, state in enumerate(states)}


class StationaryReadinessController:
    """Current-input stationary banks with unchanged Wave17/18 aggregation."""
    def __init__(self):
        self.base = fast.MeanFieldReadinessGatedPFCController()
        self.profile = self.base.profile
        self.coverage_knobs = self.base.coverage_knobs
        self.terms = self.base.terms
        self.centroids = self.base.centroids
        self.output_range = self.base.output_range
        self.diagnostics = {}
        self.last_stationary = {}

    def reset(self):
        self.base.mean_field.reset()
        self.base.mean_field.diagnostics = {}
        self.base.diagnostics = {}
        self.diagnostics = {}
        self.last_stationary = {}

    def command(self, obs):
        e, de, accel = obs
        requested = {"Speed": 85 * e, "Angle": 45 * de, "Acceleration": 120 * accel}
        _, fis_result, projection = fast._wave17_effective_evaluate(requested, self.profile, self.coverage_knobs)
        confidences = dict(fis_result.term_confidences)
        rows = {}
        self.last_stationary = {}
        for term in self.terms:
            p_plus = csharp_cf_to_probability(2.0 * confidences[term] - 1.0)
            mass = _stationary_bank(p_plus)
            self.last_stationary[term] = mass
            rows[term] = mf.occupancy(mass)
        aggregate = fast.wave17_all_bank_aggregate(rows, self.centroids, self.terms)
        gated = fast.wave18_readiness_gate(aggregate["readiness_heuristic"], aggregate["weighted_centroid"], self.output_range)
        self.diagnostics = {
            "method": "stationary_source_bank_mean_field_readiness_gate",
            "occupancy": rows,
            "stationary_mass": {term: {"mass": sum(mass.values()), "p_plus": csharp_cf_to_probability(2.0 * confidences[term] - 1.0)} for term, mass in self.last_stationary.items()},
            "readiness_raw": aggregate["readiness_heuristic"],
            "weighted_centroid": aggregate["weighted_centroid"],
            "raw_command": gated["raw_command"],
            "command": gated["command"],
            "coverage_projection": projection,
            "random_draws": 0,
        }
        return gated["command"]


def _controller(arm):
    if arm == "full":
        return fast.MeanFieldAlpha75PlayPFCController(), True
    if arm == "banks_no_play":
        return fast.MeanFieldReadinessGatedPFCController(), False
    if arm == "banks_stationary_same_play":
        return StationaryReadinessController(), True
    if arm in ("it2", "it2_same_play"):
        return fast.Wave12FuzzyController(fast.WAVE12_IT2_IDS[0]), arm == "it2_same_play"
    raise ValueError(f"unknown arm {arm}")


def _legacy_tv_window(commands):
    return commands[19:70] or commands


def _tv(values):
    return sum(abs(b - a) for a, b in zip(values, values[1:]))


def _chatter(values):
    deltas = [b - a for a, b in zip(values, values[1:])]
    return sum(1 for a, b in zip(deltas, deltas[1:]) if abs(a) > 1e-9 and abs(b) > 1e-9 and a * b < 0)


def _trace_metrics(commands, states, target, violations, fault_start, fault_end, dt):
    errors = fast._true_state_errors(target, states)
    window = _legacy_tv_window(commands)
    event_errors = errors[fault_start:min(fault_end, len(errors))] or errors
    return {
        "legacy_command_tv": _tv(window),
        "total_iae": sum(errors) * dt,
        "event_iae": sum(event_errors) * dt,
        "violations": int(violations),
        "chatter": _chatter(window),
    }


def _play_trace(targets, deadband, output_range):
    state = 0.0
    outputs = []
    for target in targets:
        _, state, _ = fast.wave20_play_step(target, state, deadband, output_range)
        outputs.append(state)
    return outputs


def commanded_pump_flow(normalized_command):
    return 0.9 * math.sqrt(max(0.0, float(normalized_command)))


def physical_authority_audit(disturbance, target=0.65):
    return {
        "disturbance": float(disturbance),
        "max_outflow_global": 0.32,
        "max_outflow_at_target": 0.32 * math.sqrt(float(target)),
        "impossible_even_at_full_state": float(disturbance) > 0.32,
        "impossible_at_target": float(disturbance) > 0.32 * math.sqrt(float(target)),
        "negative_command_pump_flow": commanded_pump_flow(-1.0),
    }


def _run_case_arm(case, arm):
    plant = fast.ScreeningPlant(case.domain, case.parameters, case.seed)
    ctrl, apply_play = _controller(arm)
    conditioner = CommonOutputConditioner()
    deadband = fast.wave22_alpha_cut_deadband(fast.load_supplied_fis_profile())["deadband"]
    play_state = 0.0
    arrays = {k: [] for k in ("observations", "upstream_commands", "post_play_commands", "conditioned_commands", "plant_effective_flows", "pump_inflows", "states", "outflows")}
    for step in range(fast.HORIZON):
        obs = plant.observe()
        controller_output = float(ctrl.command(obs))
        upstream = float(ctrl.diagnostics.get("readiness_target_command", controller_output)) if arm == "full" else controller_output
        post_play = controller_output if arm == "full" else upstream
        if apply_play and arm != "full":
            _, post_play, branch = fast.wave20_play_step(upstream, play_state, deadband, (-85.0, 85.0))
            play_state = post_play
        elif arm == "full":
            branch = ctrl.diagnostics.get("hysteresis_branch")
        else:
            branch = "none"
        conditioned = conditioner.condition(ControllerProposal(post_play, False, None, ()), fast.DT)
        normalized = max(-1.0, min(1.0, conditioned.command / 85.0))
        active = plant.start <= step < plant.end
        loss = case.parameters.get("effectiveness_loss", 0.0) if active else 0.0
        gain = case.parameters.get("gain", 1.0) if active else 1.0
        command_delay = case.parameters.get("wave5_delay_steps")
        delayed_normalized = (plant.command_delay[step - command_delay]
                              if command_delay is not None and step >= command_delay else 0.0
                              if command_delay is not None else normalized)
        flow = gain * commanded_pump_flow(delayed_normalized) * (1.0 - loss)
        outflow = 0.32 * math.sqrt(max(0.0, plant.x))
        state, _ = plant.step(normalized)
        arrays["observations"].append(list(obs))
        arrays["upstream_commands"].append(upstream)
        arrays["post_play_commands"].append(post_play)
        arrays["conditioned_commands"].append(conditioned.command)
        arrays["plant_effective_flows"].append(flow)
        arrays["pump_inflows"].append(commanded_pump_flow(normalized))
        arrays["states"].append(state)
        arrays["outflows"].append(outflow)
        if step == 0:
            arrays["play_branches"] = [branch]
        else:
            arrays["play_branches"].append(branch)
    commands = [u / 85.0 for u in arrays["conditioned_commands"]]
    errors = [abs(plant.target - state) for state in arrays["states"]]
    primary_metrics = _trace_metrics(commands, arrays["states"], plant.target, plant.violations, plant.start, plant.end, fast.DT)
    return {
        "protocol_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
        "source_fingerprint": source_fingerprint(),
        "case_seed": case.seed,
        "arm": arm,
        "domain": case.domain,
        "regime": case.regime,
        "disturbance_amplitude": case.disturbance_amplitude,
        "delay_steps": case.delay_steps,
        "status": "ok",
        "metrics": {
            **primary_metrics,
            "full_horizon_command_tv": _tv(commands),
            "commanded_pump_flow_tv": _tv([commanded_pump_flow(u) for u in commands]),
            "plant_effective_flow_tv": _tv(arrays["plant_effective_flows"]),
        },
        "trace": arrays,
    }


def _paired_bootstrap(values, seed, n=10000):
    values = [float(x) for x in values]
    if not values:
        raise ValueError("bootstrap requires paired observations")
    rng = random.Random(seed)
    estimates = [statistics.median(values[rng.randrange(len(values))] for _ in values) for _ in range(n)]
    estimates.sort()
    return {"median": statistics.median(values), "ci95": [estimates[int(.025 * n)], estimates[min(n - 1, int(.975 * n))]], "n": len(values)}


def summarize(rows, bootstrap_resamples=None):
    by = {(row["case_seed"], row["arm"]): row for row in rows}
    seeds = sorted({row["case_seed"] for row in rows})
    if len(by) != 5 * len(seeds) or set(arm for _, arm in by) != set(ARM_IDS):
        raise ValueError("summary requires a complete paired five-arm roster")
    cfg = load_config()
    bootstrap_seed = cfg["bootstrap"]["seed"]
    bootstrap_resamples = cfg["bootstrap"]["resamples"] if bootstrap_resamples is None else bootstrap_resamples
    comparisons = {}
    pairs = {
        "full_vs_it2_same_play": ("full", "it2_same_play"),
        "pfc_play_increment": ("full", "banks_no_play"),
        "it2_play_increment": ("it2_same_play", "it2"),
        "full_vs_banks_stationary_same_play": ("full", "banks_stationary_same_play"),
        "banks_stationary_same_play_vs_no_play": ("banks_stationary_same_play", "banks_no_play"),
    }
    for name, (left, right) in pairs.items():
        comparisons[name] = {}
        for metric in METRICS:
            differences = [by[(seed, left)]["metrics"][metric] - by[(seed, right)]["metrics"][metric] for seed in seeds]
            comparisons[name][metric] = _paired_bootstrap(differences, bootstrap_seed, bootstrap_resamples)
    interactions = {}
    for metric in METRICS:
        differences = [
            (by[(seed, "full")]["metrics"][metric] - by[(seed, "banks_no_play")]["metrics"][metric])
            - (by[(seed, "it2_same_play")]["metrics"][metric] - by[(seed, "it2")]["metrics"][metric])
            for seed in seeds
        ]
        interactions[metric] = _paired_bootstrap(differences, bootstrap_seed, bootstrap_resamples)
    relative = {}
    for name, reference_arm in (("full_vs_it2_same_play", "it2_same_play"),
                                ("full_vs_banks_stationary_same_play", "banks_stationary_same_play")):
        per_case = []
        for seed in seeds:
            candidate = by[(seed, "full")]["metrics"]
            reference = by[(seed, reference_arm)]["metrics"]
            tv_reduction = None if reference["legacy_command_tv"] == 0 else (reference["legacy_command_tv"] - candidate["legacy_command_tv"]) / reference["legacy_command_tv"]
            event_degradation = None if reference["event_iae"] == 0 else (candidate["event_iae"] - reference["event_iae"]) / reference["event_iae"]
            total_degradation = None if reference["total_iae"] == 0 else (candidate["total_iae"] - reference["total_iae"]) / reference["total_iae"]
            no_added_violations = candidate["violations"] <= reference["violations"]
            chatter_nonincrease = candidate["chatter"] <= reference["chatter"]
            gate = (tv_reduction is not None and tv_reduction >= .20 and event_degradation is not None and event_degradation <= .10
                    and total_degradation is not None and total_degradation <= .10 and no_added_violations and chatter_nonincrease)
            per_case.append({"seed": seed, "tv_reduction_fraction": tv_reduction,
                             "event_iae_degradation_fraction": event_degradation,
                             "total_iae_degradation_fraction": total_degradation,
                             "no_added_violations": no_added_violations,
                             "chatter_nonincrease": chatter_nonincrease, "joint_gate_pass": gate})
        defined = lambda field: [row[field] for row in per_case if row[field] is not None]
        relative[name] = {
            "reference_arm": reference_arm,
            "descriptive_only_no_confirmatory_claim": True,
            "median_tv_reduction_fraction": statistics.median(defined("tv_reduction_fraction")) if defined("tv_reduction_fraction") else None,
            "bootstrap_tv_reduction_fraction": _paired_bootstrap(defined("tv_reduction_fraction"), bootstrap_seed, bootstrap_resamples) if defined("tv_reduction_fraction") else None,
            "median_event_iae_degradation_fraction": statistics.median(defined("event_iae_degradation_fraction")) if defined("event_iae_degradation_fraction") else None,
            "bootstrap_event_iae_degradation_fraction": _paired_bootstrap(defined("event_iae_degradation_fraction"), bootstrap_seed, bootstrap_resamples) if defined("event_iae_degradation_fraction") else None,
            "median_total_iae_degradation_fraction": statistics.median(defined("total_iae_degradation_fraction")) if defined("total_iae_degradation_fraction") else None,
            "bootstrap_total_iae_degradation_fraction": _paired_bootstrap(defined("total_iae_degradation_fraction"), bootstrap_seed, bootstrap_resamples) if defined("total_iae_degradation_fraction") else None,
            "tv_lower_count": sum(row["tv_reduction_fraction"] is not None and row["tv_reduction_fraction"] > 0 for row in per_case),
            "event_iae_higher_count": sum(row["event_iae_degradation_fraction"] is not None and row["event_iae_degradation_fraction"] > 0 for row in per_case),
            "total_iae_higher_count": sum(row["total_iae_degradation_fraction"] is not None and row["total_iae_degradation_fraction"] > 0 for row in per_case),
            "no_added_violations_count": sum(row["no_added_violations"] for row in per_case),
            "chatter_nonincrease_count": sum(row["chatter_nonincrease"] for row in per_case),
            "unchanged_wave23_joint_gate_pass_count": sum(row["joint_gate_pass"] for row in per_case),
            "cases": per_case,
        }
    arms = {
        arm: {metric: statistics.median(by[(seed, arm)]["metrics"][metric] for seed in seeds)
              for metric in by[(seeds[0], arm)]["metrics"]}
        for arm in ARM_IDS
    }
    return {
        "label": cfg["label"], "case_count": len(seeds), "arm_count": len(ARM_IDS), "row_count": len(rows),
        "arms_median_metrics": arms,
        "paired_comparisons_absolute_differences": comparisons,
        "paired_relative_summaries_descriptive_only": relative,
        "paired_difference_of_differences_absolute_interactions": interactions,
        "claim_scope": "smoothness under the frozen adverse Wave23 tank cases; all 20 disturbance amplitudes exceed the tank's global maximum outflow, so stabilization is physically impossible during every disturbance window",
        "interpretation_limits": [
            "full versus IT2 plus same play compares upstream architectures conditional on common play, not banks alone",
            "stationary-bank arm replaces temporal propagation with each input's stationary source-bank distribution and therefore changes startup/transient memory",
            "paired differences are absolute metric differences; percentages are not additive mechanism decompositions",
        ],
    }


def validate_historical_rows(rows):
    historical_path = ROOT / "results" / "r29f_fast_search" / "wave23_raw.json"
    historical = json.loads(historical_path.read_text(encoding="utf-8"))
    old = {(row["seed"], row["controller_id"]): row for row in historical if row.get("status") == "ok"}
    mappings = {"full": fast.WAVE22_ID, "it2": fast.WAVE12_IT2_IDS[0]}
    checks = []
    for row in rows:
        if row["arm"] not in mappings:
            continue
        previous = old.get((row["case_seed"], mappings[row["arm"]]))
        if previous is None:
            checks.append({"seed": row["case_seed"], "arm": row["arm"], "match": False, "reason": "historical row absent"})
            continue
        pairs = {
            "legacy_command_tv": previous["command_total_variation"],
            "total_iae": previous["total_iae_normalized"],
            "event_iae": previous["event_iae_normalized"],
            "violations": previous["violations"],
            "chatter": previous["command_chatter_count"],
        }
        diffs = {metric: abs(float(row["metrics"][metric]) - float(value)) for metric, value in pairs.items()}
        checks.append({"seed": row["case_seed"], "arm": row["arm"], "match": all(delta <= 1e-12 for delta in diffs.values()), "absolute_differences": diffs})
    return {
        "source": str(historical_path.relative_to(ROOT)), "rows_checked": len(checks), "metric_tolerance": 1e-12,
        "all_match": len(checks) == 2 * 20 and all(check["match"] for check in checks), "checks": checks,
    }


def _write_csv(rows, path):
    fields = ["case_seed", "arm", "domain", "regime", "disturbance_amplitude", "delay_steps", *rows[0]["metrics"].keys()]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{key: row[key] for key in fields[:6]}, **row["metrics"]})


def _validate_checkpoint_row(row, protocol_hash, source_hash, expected_seeds):
    if row.get("protocol_sha256") != protocol_hash or row.get("source_fingerprint") != source_hash:
        raise ValueError("checkpoint row protocol/source fingerprint mismatch")
    if row.get("status") != "ok" or row.get("arm") not in ARM_IDS or row.get("case_seed") not in expected_seeds:
        raise ValueError("checkpoint row has invalid status, arm, or case seed")
    trace = row.get("trace")
    required = ("observations", "upstream_commands", "post_play_commands", "conditioned_commands",
                "plant_effective_flows", "pump_inflows", "states", "outflows", "play_branches")
    if not isinstance(trace, dict) or any(key not in trace or len(trace[key]) != fast.HORIZON for key in required):
        raise ValueError("checkpoint row has missing or malformed trace arrays")
    def numbers(value):
        if isinstance(value, list):
            for item in value:
                yield from numbers(item)
        elif isinstance(value, (int, float)):
            yield float(value)
    for key in required[:-1]:
        if any(not math.isfinite(value) for value in numbers(trace[key])):
            raise ValueError("checkpoint trace contains non-finite values")
    metrics = row.get("metrics", {})
    required_metrics = ("legacy_command_tv", "full_horizon_command_tv", "commanded_pump_flow_tv",
                        "plant_effective_flow_tv", "total_iae", "event_iae", "violations", "chatter")
    if any(metric not in metrics or not math.isfinite(float(metrics[metric])) for metric in required_metrics):
        raise ValueError("checkpoint row contains malformed metrics")


def run():
    cfg = load_config()
    cases = fast.wave23_environment_plan()
    fingerprint_rows = [{"seed": case.seed, "parameters": case.parameters,
                         "delay_steps": case.delay_steps, "disturbance_amplitude": case.disturbance_amplitude}
                        for case in cases]
    fingerprint = hashlib.sha256(json.dumps(fingerprint_rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if [case.seed for case in cases] != cfg["cases"]["seeds"] or fingerprint != cfg["cases"]["source_plan_sha256"]:
        raise ValueError("materialized Wave23 cases differ from frozen tank-completion protocol")
    if sorted({case.delay_steps for case in cases}) != cfg["cases"]["delay_steps"]:
        raise ValueError("Wave23 delay strata differ from frozen tank-completion protocol")
    if sorted({case.disturbance_amplitude for case in cases}) != cfg["cases"]["disturbance_amplitudes_by_delay"]:
        raise ValueError("Wave23 amplitudes differ from frozen tank-completion protocol")
    if any(case.domain != "nonlinear_tank" or case.parameters.get("id") != "disturbance_and_delay"
           or case.regime != "measurement_noise_outliers" for case in cases):
        raise ValueError("unexpected case domain or regime")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = OUTPUT_DIR / "raw_traces.jsonl"
    rows = []
    protocol_hash = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
    source_hash = source_fingerprint()
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                _validate_checkpoint_row(row, protocol_hash, source_hash, set(cfg["cases"]["seeds"]))
                rows.append(row)
    keys = [(row["case_seed"], row["arm"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("checkpoint contains duplicate case-arm rows")
    done = {(row["case_seed"], row["arm"]) for row in rows}
    jobs = [(case, arm) for case in cases for arm in ARM_IDS if (case.seed, arm) not in done]
    with checkpoint.open("a", encoding="utf-8") as stream:
        if jobs:
            with ProcessPoolExecutor(max_workers=min(fast.MAX_WORKERS, 6)) as pool:
                futures = {pool.submit(_run_case_arm, case, arm): (case.seed, arm) for case, arm in jobs}
                for future in as_completed(futures):
                    row = future.result()
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                    stream.flush()
                    rows.append(row)
    expected = {(case.seed, arm) for case in cases for arm in ARM_IDS}
    if {(row["case_seed"], row["arm"]) for row in rows} != expected:
        raise ValueError("checkpoint contains missing or unexpected case-arm rows")
    rows.sort(key=lambda row: (row["case_seed"], ARM_IDS.index(row["arm"])))
    summary = summarize(rows)
    _write_csv(rows, OUTPUT_DIR / "summary.csv")
    historical_check = validate_historical_rows(rows)
    summary["historical_reproducibility_check"] = {key: value for key, value in historical_check.items() if key != "checks"}
    (OUTPUT_DIR / "report.json").write_text(json.dumps({"protocol": cfg, "summary": summary, "historical_reproducibility": historical_check}, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
