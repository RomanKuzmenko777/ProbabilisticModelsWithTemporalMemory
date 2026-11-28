"""Compact exploratory hypothesis search using five explicitly simplified plants.

Screening equations are engineering models, not article reproductions. The harness
writes only summary metrics and deliberately has no sidecars/replay/gates/checkpoints.
"""
from __future__ import annotations
import csv, json, math, random, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from src.experiments.engineered_pfc import EngineeredPFC
from src.experiments.wave12_fuzzy import it2_mamdani, zero_order_tsk, tsk_singleton_representatives
from src.experiments.mean_field_pfc import MeanFieldPFC
from src.experiments import r29c_pfc_variants as r29c
from src.fuzzy.source_fis import load_supplied_fis_profile
from src.simulation.r24_core import CommonOutputConditioner, ControllerProposal
from src.simulation.r24_core import derive_term_representatives

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "r29f_fast_search.json"
POP32 = ROOT / "config" / "r29c_engineered_pfc_population32.json"
DOMAINS = ("robot_drive", "servo_backlash", "thermal_delay", "nonlinear_tank", "redundant_actuators")
SCALES = (.05, .10, .20, .40, .80)
PERSISTENCES = (0.0, .4, .8)
PFC_CONFIGS = tuple((s, p, r) for s in SCALES for p in PERSISTENCES for r in (False, True))
PFC_IDS = tuple("pfc:s{:g}:rho{:g}:rel{}".format(s,p,int(r)) for s,p,r in PFC_CONFIGS)
COMPARATORS = ("pid", "mamdani", "softmax")
BASELINE_ID = "pfc:unscaled:rho0:rel0"
WAVE2_DOMAINS = ("thermal_delay", "nonlinear_tank")
WAVE2_SCALES = (.05, .10, .15, .20, .25)
WAVE2_PERSISTENCES = (.4, .8)
WAVE2_PFC_CONFIGS = tuple((s, p, r) for s in WAVE2_SCALES for p in WAVE2_PERSISTENCES for r in (False, True))
WAVE2_PFC_IDS = tuple("pfc:s{:g}:rho{:g}:rel{}".format(s,p,int(r)) for s,p,r in WAVE2_PFC_CONFIGS)
WAVE2_REFERENCES = COMPARATORS + (BASELINE_ID,)
WAVE3_CASES = (
    {"domain":"nonlinear_tank","regime":"disturbance_and_delay",
     "scales":(.025,.05,.075,.10,.125,.15),"persistences":(.4,.6,.8,.9),"reliability":(False,True)},
    {"domain":"thermal_delay","regime":"degraded_actuation",
     "scales":(.15,.20,.25,.30,.35),"persistences":(.2,.4,.6,.8),"reliability":(False,)},
)
WAVE4_HYPOTHESES = (
    {"domain":"nonlinear_tank","regime":"disturbance_and_delay","controller_id":"pfc:s0.1:rho0.9:rel0","comparator":"pid"},
    {"domain":"nonlinear_tank","regime":"disturbance_and_delay","controller_id":"pfc:s0.1:rho0.8:rel0","comparator":"mamdani"},
    {"domain":"thermal_delay","regime":"degraded_actuation","controller_id":"pfc:s0.25:rho0.8:rel0","comparator":BASELINE_ID},
)
WAVE5_SCALES = (.06,.08,.10,.12,.15)
WAVE5_PERSISTENCES = (.70,.80,.85,.90,.95)
WAVE5_PFC_CONFIGS = tuple((s,p,r) for s in WAVE5_SCALES for p in WAVE5_PERSISTENCES for r in (False,True))
WAVE5_PFC_IDS = tuple("pfc:s{:g}:rho{:g}:rel{}".format(s,p,int(r)) for s,p,r in WAVE5_PFC_CONFIGS)
PID_TUNING_KP=(2,5,10,20,40)
PID_TUNING_KI=(0,.2,1)
PID_TUNING_KD=(0,1,3)
PID_TUNING_CONFIGS=tuple((kp,ki,kd) for kp in PID_TUNING_KP for ki in PID_TUNING_KI for kd in PID_TUNING_KD)
PID_TUNING_IDS=tuple("pid:kp{:g}:ki{:g}:kd{:g}".format(kp,ki,kd) for kp,ki,kd in PID_TUNING_CONFIGS)
WAVE6_CANDIDATES=(
    ("A","pfc:s0.12:rho0.7:rel1",.12,.70,True),
    ("B","pfc:s0.15:rho0.85:rel0",.15,.85,False),
    ("C","pfc:s0.1:rho0.9:rel0",.10,.90,False),
)
WAVE6_REFERENCES=("pid:kp2:ki0:kd3","mamdani","softmax",BASELINE_ID)
WAVE7_CANDIDATES=(
    ("A","pfc:s0.10:rho0.70:rel1",.10,.70,True),
    ("B","pfc:s0.15:rho0.85:rel1",.15,.85,True),
    ("C","pfc:s0.20:rho0.90:rel1",.20,.90,True),
)
WAVE7_REFERENCES=("mamdani","softmax",BASELINE_ID)
WAVE7_PID_TUNING_GAINS=((55,0,5),(85,0,10),(120,0,20),(170,0,30))
WAVE7_PID_TUNING_IDS=tuple("pid:kp{:g}:ki{:g}:kd{:g}".format(*g) for g in WAVE7_PID_TUNING_GAINS)
WAVE8_VARIANTS=(
    {"label":"H1","controller_id":"pfc:hybrid:H1","integral_gain":.04,"integral_limit":2.0,"smoothing_alpha":.40,"rate_limit_per_step":.20},
    {"label":"H2","controller_id":"pfc:hybrid:H2","integral_gain":.08,"integral_limit":2.0,"smoothing_alpha":.55,"rate_limit_per_step":.12},
    {"label":"H3","controller_id":"pfc:hybrid:H3","integral_gain":.12,"integral_limit":1.5,"smoothing_alpha":.65,"rate_limit_per_step":.10},
    {"label":"H4","controller_id":"pfc:hybrid:H4","integral_gain":.08,"integral_limit":3.0,"smoothing_alpha":.35,"rate_limit_per_step":.06},
    {"label":"H5","controller_id":"pfc:hybrid:H5","integral_gain":.12,"integral_limit":3.0,"smoothing_alpha":.50,"rate_limit_per_step":.05},
)
WAVE8_REFERENCES=("pfc:s0.15:rho0.85:rel0","pid:kp2:ki0:kd3","mamdani","softmax",BASELINE_ID)
WAVE9_PFC_CANDIDATES=(
    ("P1","pfc:s0.12:rho0.7:rel1",.12,.70,True),
    ("P2","pfc:s0.15:rho0.85:rel0",.15,.85,False),
    ("P3","pfc:s0.1:rho0.9:rel0",.10,.90,False),
    ("P4","pfc:s0.12:rho0.9:rel0",.12,.90,False),
)
WAVE9_PID_GAINS=((2,0,3),(5,0,3),(10,.2,5),(20,.2,10))
WAVE9_PID_IDS=tuple("pid:kp{:g}:ki{:g}:kd{:g}".format(*g) for g in WAVE9_PID_GAINS)
WAVE9_REFERENCES=("mamdani","softmax",BASELINE_ID)
WAVE10_P1=("P1","pfc:s0.12:rho0.7:rel1",.12,.70,True)
WAVE10_PID_GAINS=((5,0,3),(10,.2,5),(10,0,2),(5,.2,1),(10,.2,0))
WAVE10_PID_IDS=tuple("pid:kp{:g}:ki{:g}:kd{:g}".format(*g) for g in WAVE10_PID_GAINS)
WAVE10_REFERENCES=("mamdani","softmax",BASELINE_ID)
WAVE11_P1_ID="pfc:s0.12:rho0.7:rel1"
WAVE11_PID_ID="pid:kp5:ki0:kd3"
WAVE11_CONTROLLERS=(WAVE11_P1_ID,"mamdani",BASELINE_ID,"softmax",WAVE11_PID_ID)
WAVE11_PRIMARY_REFERENCES=("mamdani",BASELINE_ID)
WAVE11_SECONDARY_REFERENCES=("softmax",WAVE11_PID_ID)
WAVE11_PAIRED_X_LABEL="Per-condition paired TV reduction (%)"
WAVE11_PAIRED_Y_LABEL="Per-condition total IAE degradation (%)"
WAVE12_IT2_WIDTHS=(.05,.15,.30)
WAVE12_TSK_SCALES=(.8,1.0,1.2)
WAVE12_IT2_IDS=tuple("wave12:it2:fou{:g}".format(x) for x in WAVE12_IT2_WIDTHS)
WAVE12_TSK_IDS=tuple("wave12:tsk:scale{:g}".format(x) for x in WAVE12_TSK_SCALES)
WAVE12_CLASSIC_ID="mamdani"
WAVE12_P1_ID=WAVE11_P1_ID
WAVE12_FINAL_IDS=(WAVE12_P1_ID,"wave12:selected_it2","wave12:selected_tsk",WAVE12_CLASSIC_ID)
WAVE12_COMPARATORS=("wave12:selected_it2","wave12:selected_tsk",WAVE12_CLASSIC_ID)
WAVE12_PAIRED_X_LABEL="Per-condition paired TV reduction (%)"
WAVE12_PAIRED_Y_LABEL="Per-condition total IAE degradation (%)"
WAVE13_PFC_CONFIGS=((.12,.70),(.14,.70),(.16,.70),(.12,.60),(.14,.60),(.16,.60))
WAVE13_PFC_IDS=tuple("pfc:s{:g}:rho{:g}:rel1".format(s,rho) for s,rho in WAVE13_PFC_CONFIGS)
WAVE13_TSK_ID="wave12:tsk:scale0.8"
WAVE13_IT2_ID="wave12:it2:fou0.05"
WAVE13_LABEL_X="Per-condition paired TV reduction (%)"
WAVE13_LABEL_Y="Per-condition total IAE degradation (%)"
WAVE14_NEAR_SCALE=.12
WAVE14_NEAR_RHO=.70
WAVE14_FAR_ENTRY=.10
WAVE14_NEAR_EXIT=.05
WAVE14_FAR_CONFIGS=tuple((s,r) for s in (.16,.20,.24) for r in (.30,.50))
WAVE14_PFC_CONFIGS=tuple((WAVE14_NEAR_SCALE,WAVE14_NEAR_RHO,s,r) for s,r in WAVE14_FAR_CONFIGS)
WAVE14_PFC_IDS=tuple("pfc:adaptive:scale{:g}:rho{:g}".format(s,r) for s,r in WAVE14_FAR_CONFIGS)
WAVE14_CANDIDATES=tuple({"controller_id":cid,"near_scale":WAVE14_NEAR_SCALE,"near_rho":WAVE14_NEAR_RHO,
    "high_scale":s,"low_rho":rho,"reliability":True} for cid,(s,rho) in zip(WAVE14_PFC_IDS,WAVE14_FAR_CONFIGS))
WAVE14_TSK_ID=WAVE13_TSK_ID
WAVE14_IT2_ID=WAVE13_IT2_ID
WAVE14_LABEL_X="Per-condition paired TV reduction (%)"
WAVE14_LABEL_Y="Per-condition total IAE degradation (%)"
WAVE15_PLAIN_GAINS=(.8,1.0)
WAVE15_ADAPTIVE_CONFIGS=(
    {"label":"A","g_min":.6,"g_max":1.0,"rho_min":.2,"rho_max":.7},
    {"label":"B","g_min":.7,"g_max":1.1,"rho_min":.2,"rho_max":.7},
    {"label":"C","g_min":.8,"g_max":1.2,"rho_min":.1,"rho_max":.6},
)
WAVE15_CANDIDATES=tuple({"controller_id":"wave15:ewpfc:plain:g{:g}".format(g),"method":"plain","gain":g} for g in WAVE15_PLAIN_GAINS)+tuple(
    {"controller_id":"wave15:ewpfc:adaptive:"+x["label"],"method":"uncertainty_aware",**x} for x in WAVE15_ADAPTIVE_CONFIGS)
WAVE15_CANDIDATE_IDS=tuple(x["controller_id"] for x in WAVE15_CANDIDATES)
WAVE15_TSK_ID="wave12:tsk:scale0.8"
WAVE15_IT2_ID="wave12:it2:fou0.05"
WAVE15_ORIGINAL_PFC_ID="pfc:s0.12:rho0.7:rel1"
WAVE15_FINAL_REFERENCES=(WAVE15_TSK_ID,WAVE15_IT2_ID,WAVE15_ORIGINAL_PFC_ID)
WAVE16_CANDIDATES=tuple(("pfc:meanfield:s{:g}:rho{:g}:rel1".format(s,r),s,r,True)
    for s in (.08,.12,.16,.20) for r in (0.0,.35,.70))
WAVE16_TSK_ID=WAVE15_TSK_ID
WAVE16_IT2_ID=WAVE15_IT2_ID
WAVE16_ORIGINAL_PFC_ID=WAVE15_ORIGINAL_PFC_ID
WAVE16_FINAL_REFERENCES=(WAVE16_TSK_ID,WAVE16_IT2_ID,WAVE16_ORIGINAL_PFC_ID)
WAVE17_ID="pfc:meanfield:allbank:fixed"
WAVE17_TSK_ID=WAVE15_TSK_ID
WAVE17_IT2_ID=WAVE15_IT2_ID
WAVE17_SELECTED_TERM_ID="pfc:meanfield:s0.08:rho0:rel1"
WAVE17_PILOT_TOTAL_FAILURE_SEEDS=(313115,313116,313118,313119,313120)
WAVE17_PILOT_CHATTER_FAILURE_SEEDS=(313101,313104,313105)
WAVE17_PILOT_GUARD_SEEDS=(313102,313106,313110,313114)
WAVE17_PRIMARY_REFERENCES=(WAVE17_TSK_ID,)
WAVE18_ID="pfc:meanfield:readiness_gate:fixed"
WAVE18_TSK_ID=WAVE17_TSK_ID
WAVE18_IT2_ID=WAVE17_IT2_ID
WAVE18_WAVE17_ABLATION_ID=WAVE17_ID
WAVE18_OUTPUT_POLICY="no Wave18-specific smoothing or rate limit; shared common output conditioner retained identically for all controllers"
WAVE18_READINESS_TOLERANCE=1e-12
WAVE19_ID="pfc:meanfield:readiness_gate:rho0.35"
WAVE19_TSK_ID=WAVE18_TSK_ID
WAVE19_IT2_ID=WAVE18_IT2_ID
WAVE19_WAVE18_ABLATION_ID=WAVE18_ID
WAVE19_RHO=0.35
WAVE19_OUTPUT_POLICY="fixed PFC-internal rho=0.35 persistence; no other Wave19-specific smoothing or rate limit; shared CommonOutputConditioner remains downstream and identical for every controller"
WAVE20_ID="pfc:meanfield:linguistic_play_hysteresis:fixed"
WAVE20_TSK_ID=WAVE19_TSK_ID
WAVE20_IT2_ID=WAVE19_IT2_ID
WAVE20_WAVE18_ABLATION_ID=WAVE18_ID
WAVE20_OUTPUT_POLICY="PFC-internal source-derived play hysteresis only; no Wave20-specific rate limit or additional smoothing; shared CommonOutputConditioner remains downstream and identical for every controller"
WAVE21_ID="pfc:meanfield:linguistic_play_hysteresis:alpha0.5"
WAVE21_TSK_ID=WAVE20_TSK_ID
WAVE21_IT2_ID=WAVE20_IT2_ID
WAVE21_WAVE18_ABLATION_ID=WAVE18_ID
WAVE21_OUTPUT_POLICY="PFC-internal play hysteresis with fixed source-derived None-term alpha-cut deadband; no Wave21-specific rate limit or additional smoothing; shared CommonOutputConditioner remains downstream and identical for every controller"
WAVE22_ID="pfc:meanfield:linguistic_play_hysteresis:alpha0.75"
WAVE22_TSK_ID=WAVE21_TSK_ID
WAVE22_IT2_ID=WAVE21_IT2_ID
WAVE22_WAVE18_ABLATION_ID=WAVE18_ID
WAVE22_OUTPUT_POLICY="PFC-internal play hysteresis with fixed development-selected alpha=0.75 None-term alpha-cut deadband; no Wave22-specific rate limit or additional smoothing; shared CommonOutputConditioner remains downstream and identical for every controller"
WAVE23_ID=WAVE22_ID  # exact frozen Wave22 controller identity; Wave23 artifacts use a distinct prefix
WAVE23_IT2_ID=WAVE12_IT2_IDS[0]
WAVE23_TSK_ID=WAVE12_TSK_IDS[0]
WAVE24_ID=WAVE22_ID
WAVE24_IT2_ID=WAVE12_IT2_IDS[0]
WAVE24_TSK_ID=WAVE12_TSK_IDS[0]
WAVE24_DT=.02
WAVE24_STEPS=160
WAVE24_ID=WAVE22_ID
WAVE24_IT2_ID=WAVE12_IT2_IDS[0]
WAVE24_TSK_ID=WAVE12_TSK_IDS[0]
WAVE24_DT=.02
WAVE24_STEPS=160
WAVE15_X_LABEL="Per-condition paired TV reduction (%)"
WAVE15_Y_LABEL="Per-condition total IAE degradation (%)"
WAVE15_OUTPUT_TO_COMMAND_SCALE=1.0
DT, HORIZON = .1, 80
OUTPUT_DIR = ROOT / "results" / "r29f_fast_search"
MAX_WORKERS = min(6, os.cpu_count() or 1)
_COVERAGE_PROJECTION_CACHE = {}

def load_config():
    data=json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if type(data) is not dict or data.get("schema")!="r29f-fast-hypothesis-search-v1":
        raise ValueError("fast-search config schema mismatch")
    return data

@dataclass(frozen=True)
class EnvironmentCase:
    domain: str
    regime: str
    seed: int
    parameters: dict
    delay_steps: int | None = None
    disturbance_amplitude: float | None = None

def environment_plan():
    cfg=load_config()
    return tuple(EnvironmentCase(domain,regime["id"],cfg["seeds"][i*4+j],regime)
        for i,domain in enumerate(DOMAINS) for j,regime in enumerate(cfg["regimes"]))

def wave2_environment_plan():
    cfg=load_config()
    seeds=cfg["wave2"]["seeds"]
    if len(seeds)!=16 or set(seeds).intersection(cfg["seeds"]):
        raise ValueError("Wave2 requires 16 fresh seeds disjoint from Wave1")
    return tuple(EnvironmentCase(domain,regime["id"],seeds[(di*4+ri)*2+si],regime)
        for di,domain in enumerate(WAVE2_DOMAINS)
        for ri,regime in enumerate(cfg["regimes"])
        for si in range(2))

def wave3_environment_plan():
    cfg=load_config(); seeds=cfg["wave3"]["seeds"]
    used=set(cfg["seeds"]+cfg["wave2"]["seeds"])
    if len(seeds)!=8 or len(set(seeds))!=8 or used.intersection(seeds):
        raise ValueError("Wave3 requires 8 new seeds disjoint from Wave1/Wave2")
    regime_map={r["id"]:r for r in cfg["regimes"]}
    return tuple(EnvironmentCase(c["domain"],c["regime"],seeds[ci*4+si],regime_map[c["regime"]])
        for ci,c in enumerate(WAVE3_CASES) for si in range(4))

def wave4_environment_plan():
    cfg=load_config()
    seeds=cfg["wave4"]["tank_seeds"]+cfg["wave4"]["thermal_seeds"]
    used=set(cfg["seeds"]+cfg["wave2"]["seeds"]+cfg["wave3"]["seeds"])
    if len(seeds)!=16 or len(set(seeds))!=16 or used.intersection(seeds):
        raise ValueError("Wave4 requires 16 new seeds disjoint from Wave1/Wave2/Wave3")
    regime_map={r["id"]:r for r in cfg["regimes"]}
    cases=[]
    for hyp,seeds_for_case in ((WAVE4_HYPOTHESES[0],cfg["wave4"]["tank_seeds"]),
                               (WAVE4_HYPOTHESES[2],cfg["wave4"]["thermal_seeds"])):
        for seed in seeds_for_case:
            cases.append(EnvironmentCase(hyp["domain"],hyp["regime"],seed,regime_map[hyp["regime"]]))
    return tuple(cases)

def wave5_environment_plan():
    cfg=load_config(); w5=cfg["wave5"]
    prior=set(cfg["seeds"]+cfg["wave2"]["seeds"]+cfg["wave3"]["seeds"]+
        cfg["wave4"]["tank_seeds"]+cfg["wave4"]["thermal_seeds"])
    seeds=w5["seeds"]
    if len(seeds)!=10 or len(set(seeds))!=10 or prior.intersection(seeds):
        raise ValueError("Wave5 requires 10 fresh seeds disjoint from Wave1-Wave4")
    regime=next(r for r in cfg["regimes"] if r["id"]=="disturbance_and_delay")
    delays=(0,2,4,6,8)
    amplitude_sweep_a=(.10,.30,.50,.70,.90)
    amplitude_sweep_b=(.90,.50,.10,.30,.70)
    specs=[(d,a) for d,a in zip(delays,amplitude_sweep_a)] + [(d,a) for d,a in zip(delays,amplitude_sweep_b)]
    result=[]
    for seed,(delay,amplitude) in zip(seeds,specs):
        params=dict(regime)
        params["plant_delay"]=delay
        params["observation_delay"]=2
        params["wave5_delay_steps"]=delay
        params["wave5_disturbance_amplitude"]=amplitude
        result.append(EnvironmentCase("nonlinear_tank",regime["id"],seed,
            params,delay,amplitude))
    return tuple(result)

def pid_tuning_environment_plan():
    cfg=load_config(); w6=cfg["pid_tuning"]
    prior=set(cfg["seeds"]+cfg["wave2"]["seeds"]+cfg["wave3"]["seeds"]+
        cfg["wave4"]["tank_seeds"]+cfg["wave4"]["thermal_seeds"]+cfg["wave5"]["seeds"])
    seeds=w6["seeds"]
    if len(seeds)!=10 or len(set(seeds))!=10 or prior.intersection(seeds):
        raise ValueError("PID tuning requires 10 fresh seeds disjoint from Waves1-Wave5")
    regime=next(r for r in cfg["regimes"] if r["id"]=="disturbance_and_delay")
    pairs=((0,.10),(2,.30),(4,.50),(6,.70),(8,.90),(0,.90),(2,.50),(4,.10),(6,.30),(8,.70))
    result=[]
    for seed,(delay,amplitude) in zip(seeds,pairs):
        params=dict(regime); params["plant_delay"]=delay; params["observation_delay"]=2
        params["wave5_delay_steps"]=delay; params["wave5_disturbance_amplitude"]=amplitude
        result.append(EnvironmentCase("nonlinear_tank",regime["id"],seed,params,delay,amplitude))
    return tuple(result)

def wave6_environment_plan():
    cfg=load_config(); w6=cfg["wave6"]
    prior=set(cfg["seeds"]+cfg["wave2"]["seeds"]+cfg["wave3"]["seeds"]+
        cfg["wave4"]["tank_seeds"]+cfg["wave4"]["thermal_seeds"]+
        cfg["wave5"]["seeds"]+cfg["pid_tuning"]["seeds"])
    seeds=w6["seeds"]; cells=w6["cases"]
    if len(seeds)!=12 or len(set(seeds))!=12 or prior.intersection(seeds):
        raise ValueError("Wave6 requires 12 fresh seeds disjoint from Waves1-5 and PID tuning")
    if len(cells)!=12 or len({(c["delay_steps"],c["disturbance_amplitude"]) for c in cells})!=12:
        raise ValueError("Wave6 requires 12 unique delay×disturbance cases")
    regime=next(r for r in load_config()["regimes"] if r["id"]=="disturbance_and_delay")
    result=[]
    for seed,cell in zip(seeds,cells):
        params=dict(regime); params["plant_delay"]=cell["delay_steps"]
        params["observation_delay"]=2; params["wave5_delay_steps"]=cell["delay_steps"]
        params["wave5_disturbance_amplitude"]=cell["disturbance_amplitude"]
        result.append(EnvironmentCase("nonlinear_tank","disturbance_and_delay",seed,
            params,cell["delay_steps"],cell["disturbance_amplitude"]))
    return tuple(result)

def _wave7_prior_seeds(cfg):
    return set(cfg["seeds"]+cfg["wave2"]["seeds"]+cfg["wave3"]["seeds"]+
        cfg["wave4"]["tank_seeds"]+cfg["wave4"]["thermal_seeds"]+
        cfg["wave5"]["seeds"]+cfg["pid_tuning"]["seeds"]+cfg["wave6"]["seeds"])

def _wave7_case(seed,cell):
    params=dict(next(r for r in load_config()["regimes"] if r["id"]=="nominal"))
    params.update(cell); params["reference_target"]=.55
    return EnvironmentCase("redundant_actuators","actuator_fault",seed,params)

def wave7_pid_tuning_plan():
    cfg=load_config(); w7=cfg["wave7"]; seeds=w7["pid_tuning_seeds"]
    if len(seeds)!=3 or len(set(seeds))!=3 or _wave7_prior_seeds(cfg).intersection(seeds):
        raise ValueError("Wave7 PID tuning requires 3 fresh, distinct seeds")
    if set(seeds).intersection(w7["seeds"]): raise ValueError("Wave7 PID tuning and evaluation seeds must be disjoint")
    return tuple(_wave7_case(seed,cell) for seed,cell in zip(seeds,w7["pid_tuning_cases"]))

def wave7_environment_plan():
    cfg=load_config(); w7=cfg["wave7"]; seeds=w7["seeds"]
    prior=_wave7_prior_seeds(cfg)|set(w7["pid_tuning_seeds"])
    if len(seeds)!=12 or len(set(seeds))!=12 or prior.intersection(seeds):
        raise ValueError("Wave7 requires 12 fresh evaluation seeds disjoint from previous runs and PID tuning")
    if len(w7["cases"])!=12 or len({tuple(sorted(c.items())) for c in w7["cases"]})!=12:
        raise ValueError("Wave7 requires 12 unique fault conditions")
    return tuple(_wave7_case(seed,cell) for seed,cell in zip(seeds,w7["cases"]))

def wave8_environment_plan():
    cfg=load_config(); w8=cfg["wave8"]
    prior=set(cfg["seeds"]+cfg["wave2"]["seeds"]+cfg["wave3"]["seeds"]+
        cfg["wave4"]["tank_seeds"]+cfg["wave4"]["thermal_seeds"]+
        cfg["wave5"]["seeds"]+cfg["pid_tuning"]["seeds"]+cfg["wave6"]["seeds"]+
        cfg["wave7"]["pid_tuning_seeds"]+cfg["wave7"]["seeds"])
    seeds=w8["seeds"]; cells=w8["cases"]
    if len(seeds)!=12 or len(set(seeds))!=12 or prior.intersection(seeds):
        raise ValueError("Wave8 requires 12 fresh seeds disjoint from Waves1-7")
    if len(cells)!=12 or len({(c["delay_steps"],c["disturbance_amplitude"]) for c in cells})!=12:
        raise ValueError("Wave8 requires 12 unique delay×disturbance conditions")
    regime=next(r for r in cfg["regimes"] if r["id"]=="disturbance_and_delay")
    result=[]
    for seed,cell in zip(seeds,cells):
        params=dict(regime); params["plant_delay"]=cell["delay_steps"]
        params["observation_delay"]=2; params["wave5_delay_steps"]=cell["delay_steps"]
        params["wave5_disturbance_amplitude"]=cell["disturbance_amplitude"]
        result.append(EnvironmentCase("nonlinear_tank","disturbance_and_delay",seed,
            params,cell["delay_steps"],cell["disturbance_amplitude"]))
    return tuple(result)

def _wave9_prior_seeds(cfg):
    return set(cfg["seeds"]+cfg["wave2"]["seeds"]+cfg["wave3"]["seeds"]+
        cfg["wave4"]["tank_seeds"]+cfg["wave4"]["thermal_seeds"]+
        cfg["wave5"]["seeds"]+cfg["pid_tuning"]["seeds"]+cfg["wave6"]["seeds"]+
        cfg["wave7"]["pid_tuning_seeds"]+cfg["wave7"]["seeds"]+cfg["wave8"]["seeds"])

def _wave9_case(seed,condition):
    regime=dict(next(r for r in load_config()["regimes"] if r["id"]=="disturbance_and_delay"))
    regime.update(condition)
    # Preserve the declared condition labels while mapping to the keys the
    # nonlinear-tank simulator actually reads.
    regime["wave5_delay_steps"]=condition["delay_steps"]
    regime["wave5_disturbance_amplitude"]=condition["disturbance_amplitude"]
    return EnvironmentCase("nonlinear_tank","measurement_noise_outliers",seed,regime,
        condition["delay_steps"],condition["disturbance_amplitude"])

def wave9_pid_calibration_plan():
    cfg=load_config(); w9=cfg["wave9"]; seeds=w9["calibration_seeds"]
    if len(seeds)!=6 or len(set(seeds))!=6 or _wave9_prior_seeds(cfg).intersection(seeds):
        raise ValueError("Wave9 PID calibration requires 6 fresh seeds")
    if set(seeds).intersection(w9["seeds"]): raise ValueError("Wave9 calibration and evaluation seeds must be disjoint")
    return tuple(_wave9_case(seed,condition) for seed,condition in zip(seeds,w9["calibration_conditions"]))

def wave9_environment_plan():
    cfg=load_config(); w9=cfg["wave9"]; seeds=w9["seeds"]
    prior=_wave9_prior_seeds(cfg)|set(w9["calibration_seeds"])
    if len(seeds)!=12 or len(set(seeds))!=12 or prior.intersection(seeds):
        raise ValueError("Wave9 requires 12 fresh evaluation seeds disjoint from Waves1-8 and calibration")
    if len(w9["conditions"])!=12:
        raise ValueError("Wave9 requires 12 evaluation noise/outlier conditions")
    return tuple(_wave9_case(seed,condition) for seed,condition in zip(seeds,w9["conditions"]))

def _wave10_prior_seeds(cfg):
    return _wave9_prior_seeds(cfg)|set(cfg["wave9"]["calibration_seeds"])|set(cfg["wave9"]["seeds"])

def _wave10_case(seed,condition):
    return _wave9_case(seed,condition)

def wave10_pid_calibration_plan():
    cfg=load_config(); w10=cfg["wave10"]; seeds=w10["calibration_seeds"]
    if len(seeds)!=4 or len(set(seeds))!=4 or _wave10_prior_seeds(cfg).intersection(seeds):
        raise ValueError("Wave10 PID calibration requires 4 fresh seeds")
    if set(seeds).intersection(w10["seeds"]): raise ValueError("Wave10 calibration and evaluation seeds must be disjoint")
    return tuple(_wave10_case(seed,condition) for seed,condition in zip(seeds,w10["calibration_conditions"]))

def wave10_environment_plan():
    cfg=load_config(); w10=cfg["wave10"]; seeds=w10["seeds"]
    prior=_wave10_prior_seeds(cfg)|set(w10["calibration_seeds"])
    if len(seeds)!=12 or len(set(seeds))!=12 or prior.intersection(seeds):
        raise ValueError("Wave10 requires 12 fresh seeds disjoint from prior waves and calibration")
    if len(w10["conditions"])!=12 or len({(c["delay_steps"],c["disturbance_amplitude"]) for c in w10["conditions"]})!=12:
        raise ValueError("Wave10 requires 12 unique delay/disturbance cells")
    if any(c["delay_steps"]<5 or c["disturbance_amplitude"]<.4 for c in w10["conditions"]):
        raise ValueError("Wave10 conditions must remain inside the preregistered region")
    return tuple(_wave10_case(seed,condition) for seed,condition in zip(seeds,w10["conditions"]))

def wave11_environment_plan():
    cfg=load_config(); w11=cfg["wave11"]; seeds=w11["seeds"]
    prior=_wave10_prior_seeds(cfg)|set(cfg["wave10"]["calibration_seeds"])|set(cfg["wave10"]["seeds"])
    cells=w11["conditions"]
    if len(seeds)!=20 or len(set(seeds))!=20 or prior.intersection(seeds):
        raise ValueError("Wave11 requires 20 fresh, distinct seeds")
    if len(cells)!=20 or len({(c["delay_steps"],c["disturbance_amplitude"],c["sensor_noise"],
        c["sensor_outlier_probability"],c["sensor_outlier_magnitude"]) for c in cells})!=20:
        raise ValueError("Wave11 requires 20 unique conditions")
    prior_cells={(c["delay_steps"],c["disturbance_amplitude"]) for c in cfg["wave10"]["conditions"]}
    if prior_cells.intersection((c["delay_steps"],c["disturbance_amplitude"]) for c in cells):
        raise ValueError("Wave11 delay/disturbance cells must be new versus Wave10")
    if any(not (5<=c["delay_steps"]<=9 and .4<=c["disturbance_amplitude"]<=1.0) for c in cells):
        raise ValueError("Wave11 condition lies outside frozen application region")
    strata=["noise" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else
        "outlier" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if {name:strata.count(name) for name in ("noise","outlier","combined")}!={"noise":6,"outlier":6,"combined":8}:
        raise ValueError("Wave11 requires six noise-only, six outlier-only, and eight combined cells")
    if cfg["wave11"]["controllers"]!=list(WAVE11_CONTROLLERS):
        raise ValueError("Wave11 controller roster is frozen")
    return tuple(_wave9_case(seed,condition) for seed,condition in zip(seeds,cells))

def _wave12_prior_seeds(cfg):
    return (_wave10_prior_seeds(cfg)|set(cfg["wave10"]["calibration_seeds"])|
        set(cfg["wave10"]["seeds"])|set(cfg["wave11"]["seeds"]))

def _wave12_validate_cells(cells, count, label):
    if len(cells)!=count or len({(c["delay_steps"],c["disturbance_amplitude"],c["sensor_noise"],
        c["sensor_outlier_probability"],c["sensor_outlier_magnitude"]) for c in cells})!=count:
        raise ValueError("Wave12 {} requires {} unique conditions".format(label,count))
    if any(not (5<=c["delay_steps"]<=9 and .4<=c["disturbance_amplitude"]<=1.0) for c in cells):
        raise ValueError("Wave12 conditions must remain inside the frozen application region")
    for c in cells:
        if not (c["sensor_noise"]>=0 and 0<=c["sensor_outlier_probability"]<=1 and c["sensor_outlier_magnitude"]>=0):
            raise ValueError("Wave12 sensor-corruption parameter is invalid")
    strata=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else
        "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    expected={"calibration":{"noise_only":2,"outlier_only":2,"combined":2},
        "evaluation":{"noise_only":6,"outlier_only":6,"combined":8}}[label]
    if {key:strata.count(key) for key in expected}!=expected:
        raise ValueError("Wave12 {} sensor-corruption strata are not balanced as specified".format(label))

def wave12_calibration_plan():
    cfg=load_config(); w12=cfg["wave12"]; seeds=w12["calibration_seeds"]; cells=w12["calibration_conditions"]
    if len(seeds)!=6 or len(set(seeds))!=6 or _wave12_prior_seeds(cfg).intersection(seeds):
        raise ValueError("Wave12 calibration requires six new seeds")
    if set(seeds).intersection(w12["seeds"]): raise ValueError("Wave12 calibration and evaluation seeds must be disjoint")
    _wave12_validate_cells(cells,6,"calibration")
    prior_cells={(c["delay_steps"],c["disturbance_amplitude"],c.get("sensor_noise"),
        c.get("sensor_outlier_probability"),c.get("sensor_outlier_magnitude"))
        for w in ("wave9","wave10","wave11") for key in ("conditions","calibration_conditions")
        for c in cfg[w].get(key,[])}
    if prior_cells.intersection((c["delay_steps"],c["disturbance_amplitude"],c["sensor_noise"],
        c["sensor_outlier_probability"],c["sensor_outlier_magnitude"]) for c in cells):
        raise ValueError("Wave12 calibration conditions must be new vs prior waves")
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def wave12_environment_plan():
    cfg=load_config(); w12=cfg["wave12"]; seeds=w12["seeds"]; cells=w12["conditions"]
    prior=_wave12_prior_seeds(cfg)|set(w12["calibration_seeds"])
    if len(seeds)!=20 or len(set(seeds))!=20 or prior.intersection(seeds):
        raise ValueError("Wave12 evaluation requires 20 entirely fresh seeds")
    _wave12_validate_cells(cells,20,"evaluation")
    cal_pairs={(c["delay_steps"],c["disturbance_amplitude"]) for c in w12["calibration_conditions"]}
    if cal_pairs.intersection((c["delay_steps"],c["disturbance_amplitude"]) for c in cells):
        raise ValueError("Wave12 evaluation cells must be disjoint from calibration cells")
    prior_cells={(c["delay_steps"],c["disturbance_amplitude"],c.get("sensor_noise"),
        c.get("sensor_outlier_probability"),c.get("sensor_outlier_magnitude"))
        for w in ("wave9","wave10","wave11") for key in ("conditions","calibration_conditions")
        for c in cfg[w].get(key,[])}
    if prior_cells.intersection((c["delay_steps"],c["disturbance_amplitude"],c["sensor_noise"],
        c["sensor_outlier_probability"],c["sensor_outlier_magnitude"]) for c in cells):
        raise ValueError("Wave12 evaluation conditions must be new vs prior waves")
    if cfg["wave12"]["it2_fou_widths"]!=list(WAVE12_IT2_WIDTHS) or cfg["wave12"]["tsk_output_scales"]!=list(WAVE12_TSK_SCALES):
        raise ValueError("Wave12 calibration grids are frozen")
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def run_wave12_calibration():
    jobs=[]
    for case in wave12_calibration_plan():
        jobs.extend((case,cid,1.0,0.0,False) for cid in WAVE12_IT2_IDS+WAVE12_TSK_IDS)
    if len(jobs)!=36: raise ValueError("Wave12 calibration requires exactly 36 jobs")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return list(pool.map(_safe_simulate_args,jobs))

def _rank_wave12_family(rows, controller_ids, cases):
    indexed={(r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows): raise ValueError("duplicate Wave12 calibration rows")
    ranked=[]
    for cid in controller_ids:
        paired=[indexed[(case.seed,cid)] for case in cases]
        if any(r.get("status")!="ok" for r in paired): continue
        ranked.append({"controller_id":cid,
            "total_violations":sum(r["violations"] for r in paired),
            "median_true_total_iae":_median_defined(r["total_iae_normalized"] for r in paired),
            "median_true_event_iae":_median_defined(r["event_iae_normalized"] for r in paired),
            "median_command_tv":_median_defined(r["command_total_variation"] for r in paired)})
    ranked.sort(key=lambda r:(r["total_violations"],r["median_true_total_iae"],
        r["median_true_event_iae"],r["median_command_tv"],r["controller_id"]))
    if not ranked: raise ValueError("all candidates failed in Wave12 calibration family")
    return ranked

def rank_wave12_calibration(rows):
    if len(rows)!=36 or len({(r["seed"],r["controller_id"]) for r in rows})!=36:
        raise ValueError("Wave12 calibration requires 36 unique rows")
    cases=wave12_calibration_plan()
    if {r["controller_id"] for r in rows}!=set(WAVE12_IT2_IDS+WAVE12_TSK_IDS):
        raise ValueError("Wave12 calibration roster mismatch")
    it2=_rank_wave12_family(rows,WAVE12_IT2_IDS,cases); tsk=_rank_wave12_family(rows,WAVE12_TSK_IDS,cases)
    return {"selection_rule":"separately within IT2 and TSK: violations, median true total IAE, event IAE, TV, ID",
        "selected_it2":it2[0],"ranked_it2":it2,"selected_tsk":tsk[0],"ranked_tsk":tsk}

def run_wave12_final(selected_it2,selected_tsk):
    jobs=[]
    for case in wave12_environment_plan():
        jobs.append((case,WAVE12_P1_ID,.12,.70,True))
        jobs.extend((case,cid,1.0,0.0,False) for cid in (selected_it2,selected_tsk,WAVE12_CLASSIC_ID))
    if len(jobs)!=80: raise ValueError("Wave12 evaluation requires exactly 80 jobs")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]; row=future.result(); results.append((index,row)); case,cid=job[0],job[1]
            print("Wave12 completed {}/80 seed={} delay={} disturbance={} {}".format(
                completed,case.seed,case.delay_steps,case.disturbance_amplitude,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def _wave12_bootstrap(values,seed):
    result=_bootstrap_median_ci(values,resamples=10000,seed=seed)
    return result

def rank_wave12(rows,selected_it2,selected_tsk):
    plan=wave12_environment_plan(); roster=(WAVE12_P1_ID,selected_it2,selected_tsk,WAVE12_CLASSIC_ID)
    observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    expected={(c.domain,c.regime,c.seed,cid) for c in plan for cid in roster}
    errors=[]
    if len(rows)!=80: errors.append("expected 80 rows, got {}".format(len(rows)))
    if len(set(observed))!=len(observed): errors.append("duplicate rows")
    if set(observed)!=expected: errors.append("missing or unexpected evaluation rows")
    failed=[r for r in rows if r.get("status")!="ok"]
    if failed: errors.append("{} failed/non-ok simulation rows".format(len(failed)))
    if errors:
        return {"validation_complete":False,"validation_errors":errors,"row_count":len(rows),
            "primary_claims_supported":{cid:False for cid in (selected_it2,selected_tsk)},
            "comparisons":[{"comparator":cid,"claim_supported":False,"pass_count":None,"bootstrap":None}
                for cid in (selected_it2,selected_tsk,WAVE12_CLASSIC_ID)],"inferential_results_suppressed":True}
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    comparisons=[]; refs=(selected_it2,selected_tsk,WAVE12_CLASSIC_ID)
    for ix,refid in enumerate(refs):
        pairs=[]
        for case in plan:
            cand=indexed[(case.domain,case.regime,case.seed,WAVE12_P1_ID)]
            ref=indexed[(case.domain,case.regime,case.seed,refid)]
            gate=_wave9_pair_gate(cand,ref)
            pairs.append({"seed":case.seed,"delay_steps":case.delay_steps,
                "disturbance_amplitude":case.disturbance_amplitude,"stratum":_wave11_stratum(case),**gate,
                "violation_count_difference":cand["violations"]-ref["violations"],
                "candidate_p95_true_abs_error":cand["p95_true_abs_error_normalized"],
                "reference_p95_true_abs_error":ref["p95_true_abs_error_normalized"]})
        passes=sum(p["tradeoff_pass"] for p in pairs); stats={}
        for j,(key,source) in enumerate((("median_tv_reduction_fraction","tv_reduction_fraction"),
            ("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
            ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),
            ("median_violation_count_difference","violation_count_difference"))):
            stats[key]=_wave12_bootstrap([p[source] for p in pairs],309011+ix+j*100)
        primary=refid in (selected_it2,selected_tsk)
        comparisons.append({"comparator":refid,"primary_claim":primary,"pass_count":passes,"total_cases":20,
            "claim_supported":primary and passes>=15,
            "stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s)
                for s in ("noise_only","outlier_only","combined")},"bootstrap":stats,"pairs":pairs})
    return {"validation_complete":True,"validation_errors":[],"row_count":len(rows),
        "failure_counts":{cid:sum(indexed[(c.domain,c.regime,c.seed,cid)].get("status")!="ok" for c in plan) for cid in roster},
        "stratum_counts":{"noise_only":6,"outlier_only":6,"combined":8},"comparisons":comparisons,
        "primary_claims_supported":{c["comparator"]:c["claim_supported"] for c in comparisons if c["primary_claim"]}}

def _wave12_plot_data(ranking):
    return [{"comparator":c["comparator"],"primary_claim":c["primary_claim"],"pass_count":c["pass_count"],
        "pairs":[{"seed":p["seed"],"tradeoff_pass":p["tradeoff_pass"],
            "tv_reduction_fraction":p["tv_reduction_fraction"],
            "total_iae_degradation_fraction":p["total_iae_degradation_fraction"],
            "event_iae_degradation_fraction":p["event_iae_degradation_fraction"]} for p in c["pairs"]]}
        for c in ranking["comparisons"]]

def benchmark_wave12_compute(selected_it2,selected_tsk):
    """Isolated deterministic controller-compute benchmark; never used in ranking/gates."""
    import time
    observations=((0.0,0.0,0.0),(.25,-.15,.2),(-.4,.1,-.25))
    controllers={"mamdani":Comparator("mamdani"),selected_it2:Wave12FuzzyController(selected_it2),
        selected_tsk:Wave12FuzzyController(selected_tsk)}
    warmups=20; repetitions=200; report={}
    for cid,controller in controllers.items():
        for _ in range(warmups):
            for obs in observations: controller.command(obs)
        samples=[]
        for _ in range(repetitions):
            for obs in observations:
                start=time.perf_counter_ns(); controller.command(obs); samples.append(time.perf_counter_ns()-start)
        report[cid]={"warmup_calls":warmups*len(observations),"timed_calls":len(samples),
            "median_microseconds_per_call":_median_defined(x/1000 for x in samples),
            "p95_microseconds_per_call":sorted(samples)[math.ceil(.95*len(samples))-1]/1000,
            "observations":observations,"scope":"isolated controller command compute only; excluded from simulation and selection"}
    return report

def write_wave12_plots(plot_data):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    colors={plot_data[0]["comparator"]:"#2874a6",plot_data[1]["comparator"]:"#c0392b",
        plot_data[2]["comparator"]:"#7d3c98"}
    body='<text x="500" y="540" text-anchor="middle" font-size="13">'+WAVE12_PAIRED_X_LABEL+'</text>'
    body+='<text transform="translate(24,290) rotate(-90)" text-anchor="middle" font-size="13">'+WAVE12_PAIRED_Y_LABEL+'</text>'
    left,top,width,height=90,65,840,400
    for frac in (0,.25,.5,.75,1):
        x=left+frac*width; y=top+frac*height
        body+=f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+height}" class="grid"/><line x1="{left}" y1="{y}" x2="{left+width}" y2="{y}" class="grid"/>'
        body+=f'<text x="{x}" y="{top+height+20}" text-anchor="middle" class="small">{int(-50+frac*200)}</text>'
        body+=f'<text x="{left-10}" y="{y+4}" text-anchor="end" class="small">{int(50-frac*100)}</text>'
    for series in plot_data:
        color=colors[series["comparator"]]
        for p in series["pairs"]:
            x=left+max(0,min(1,(p["tv_reduction_fraction"]+.5)/2))*width
            y=top+max(0,min(1,(.5-p["total_iae_degradation_fraction"])/1.0))*height
            body+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" fill-opacity="0.7"><title>{series["comparator"]}; seed={p["seed"]}; total degradation={p["total_iae_degradation_fraction"]:.3f}</title></circle>'
    for i,series in enumerate(plot_data):
        x=100+i*260; color=colors[series["comparator"]]
        body+=f'<line x1="{x}" y1="505" x2="{x+22}" y2="505" stroke="{color}" stroke-width="4"/><text x="{x+28}" y="509" class="small">{series["comparator"]}</text>'
    _write_wave11_svg(OUTPUT_DIR/"wave12_paired_effect.svg","Wave12: P1 paired effects vs fuzzy comparators",body)

    body='<text x="500" y="540" text-anchor="middle" font-size="13">Condition seed (309101–309120)</text><text transform="translate(24,285) rotate(-90)" text-anchor="middle" font-size="13">Per-condition TV reduction (%)</text>'
    left,top,width,height=90,65,840,400
    for tick in (-50,0,50,100,150):
        y=top+(150-tick)/200*height
        body+=f'<line x1="{left}" y1="{y}" x2="{left+width}" y2="{y}" class="grid"/><text x="{left-10}" y="{y+4}" text-anchor="end" class="small">{tick}</text>'
    for index,series in enumerate(plot_data):
        color=colors[series["comparator"]]; xstep=width/20
        for i,p in enumerate(series["pairs"]):
            x=left+(i+.5)*xstep; y=top+(150-p["tv_reduction_fraction"]*100)/200*height
            fill="#239b56" if p["tradeoff_pass"] else "#cb4335"
            if index==0:
                mark=f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" fill="{fill}" stroke="{color}"><title>{series["comparator"]}, {p["seed"]}, pass={p["tradeoff_pass"]}, total IAE={p["total_iae_degradation_fraction"]:.3f}</title></rect>'
            elif index==1:
                mark=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{fill}" stroke="{color}"><title>{series["comparator"]}, {p["seed"]}, pass={p["tradeoff_pass"]}, total IAE={p["total_iae_degradation_fraction"]:.3f}</title></circle>'
            else:
                mark=f'<path d="M{x:.1f},{y-5:.1f} l5,9 h-10 z" fill="{fill}" stroke="{color}"><title>{series["comparator"]}, {p["seed"]}, pass={p["tradeoff_pass"]}, total IAE={p["total_iae_degradation_fraction"]:.3f}</title></path>'
            body+=mark
    body+='<circle cx="790" cy="505" r="5" fill="#239b56"/><text x="800" y="509" class="small">gate pass</text><circle cx="875" cy="505" r="5" fill="#cb4335"/><text x="885" y="509" class="small">fail</text>'
    _write_wave11_svg(OUTPUT_DIR/"wave12_condition_effects.svg","Wave12: per-condition gate and effects",body)
    return [str(OUTPUT_DIR/"wave12_paired_effect.svg"),str(OUTPUT_DIR/"wave12_condition_effects.svg")]

def write_wave12_summary(rows,calibration_rows,calibration):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    selected_it2=calibration["selected_it2"]["controller_id"]; selected_tsk=calibration["selected_tsk"]["controller_id"]
    ranking=rank_wave12(rows,selected_it2,selected_tsk)
    with (OUTPUT_DIR/"wave12_raw.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    if not ranking["validation_complete"]:
        payload={"ranking":ranking,"calibration_selection":calibration,
            "inferential_outputs":"suppressed: incomplete/failed evaluation rows"}
        (OUTPUT_DIR/"wave12_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        raise RuntimeError("Wave12 validation incomplete; no inferential claim/CI/plots: "+"; ".join(ranking["validation_errors"]))
    plot_data=_wave12_plot_data(ranking); plots=write_wave12_plots(plot_data)
    try:
        compute_benchmark={"status":"ok","controllers":benchmark_wave12_compute(selected_it2,selected_tsk)}
    except Exception as exc:
        compute_benchmark={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc),
            "scope":"report-only; benchmark failure does not change simulation selection/gates"}
    with (OUTPUT_DIR/"wave12_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=("comparator","primary_claim","pass_count","claim_supported","median_tv_reduction_fraction","tv_ci95_low","tv_ci95_high",
            "median_event_iae_degradation_fraction","event_ci95_low","event_ci95_high","median_total_iae_degradation_fraction",
            "total_ci95_low","total_ci95_high","median_violation_count_difference","violation_ci95_low","violation_ci95_high",
            "noise_only_passes","outlier_only_passes","combined_passes")
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for comp in ranking["comparisons"]:
            b=comp["bootstrap"]; tv=b["median_tv_reduction_fraction"]; ev=b["median_event_iae_degradation_fraction"]
            total=b["median_total_iae_degradation_fraction"]; viol=b["median_violation_count_difference"]
            writer.writerow({"comparator":comp["comparator"],"primary_claim":comp["primary_claim"],"pass_count":comp["pass_count"],
                "claim_supported":comp["claim_supported"],"median_tv_reduction_fraction":tv["median"],"tv_ci95_low":tv["ci95_low"],"tv_ci95_high":tv["ci95_high"],
                "median_event_iae_degradation_fraction":ev["median"],"event_ci95_low":ev["ci95_low"],"event_ci95_high":ev["ci95_high"],
                "median_total_iae_degradation_fraction":total["median"],"total_ci95_low":total["ci95_low"],"total_ci95_high":total["ci95_high"],
                "median_violation_count_difference":viol["median"],"violation_ci95_low":viol["ci95_low"],"violation_ci95_high":viol["ci95_high"],
                "noise_only_passes":comp["stratum_pass_counts"]["noise_only"],
                "outlier_only_passes":comp["stratum_pass_counts"]["outlier_only"],
                "combined_passes":comp["stratum_pass_counts"]["combined"]})
    payload={"ranking":ranking,"calibration_selection":calibration,
        "calibration_rows":calibration_rows,"raw_row_count":len(rows),"plot_data":plot_data,"plots":plots,
        "compute_time_report_only":compute_benchmark,
        "bootstrap":{"method":"paired percentile bootstrap median CIs","resamples":10000,"master_seed":309011,
            "seed_derivation":"master + comparator_index + 100 * metric_index","confidence":.95},
        "controller_roster":[WAVE12_P1_ID,selected_it2,selected_tsk,WAVE12_CLASSIC_ID]}
    (OUTPUT_DIR/"wave12_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def analyze_wave12_tsk_gate_failures(pairs):
    """Explain every Wave12 P1-vs-TSK failed gate without selecting conditions."""
    failed=[p for p in pairs if not p.get("tradeoff_pass",False)]
    tv_ok=[p.get("tv_reduction_fraction") is not None and p["tv_reduction_fraction"]>=.20 for p in failed]
    event_high=[p.get("event_iae_degradation_fraction") is not None and p["event_iae_degradation_fraction"]>.10 for p in failed]
    total_high=[p.get("total_iae_degradation_fraction") is not None and p["total_iae_degradation_fraction"]>.10 for p in failed]
    violations=[not p.get("no_added_violations",False) for p in failed]
    chatter=[not p.get("chatter_nonincrease",False) for p in failed]
    improvement_branch=[(p.get("total_iae_degradation_fraction") is not None and
        p["total_iae_degradation_fraction"]<=-.10 and p.get("event_iae_degradation_fraction",math.inf)<=.10) or
        (p.get("event_iae_degradation_fraction") is not None and
        p["event_iae_degradation_fraction"]<=-.10 and p.get("total_iae_degradation_fraction",math.inf)<=.10)
        for p in failed]
    both_iae_high=[a and b for a,b in zip(event_high,total_high)]
    return {"failed_count":len(failed),"failed_seeds":[p.get("seed") for p in failed],
        "tv_reduction_at_least_20pct":sum(tv_ok),"event_iae_over_10pct":sum(event_high),
        "total_iae_over_10pct":sum(total_high),"any_iae_over_10pct":sum(a or b for a,b in zip(event_high,total_high)),
        "both_iae_over_10pct":sum(both_iae_high),"iae_improvement_branch_met":sum(improvement_branch),
        "added_violations":sum(violations),"chatter_increase":sum(chatter),
        "total_iae_and_chatter_overlap":sum(a and b for a,b in zip(total_high,chatter)),
        "total_iae_and_added_violation_overlap":sum(a and b for a,b in zip(total_high,violations)),
        "added_violation_and_chatter_overlap":sum(a and b for a,b in zip(violations,chatter)),
        "all_three_overlap":sum(a and b and c for a,b,c in zip(total_high,violations,chatter)),
        "tv_trigger_blocked_by_iae_cap":sum(t and (e or q) for t,e,q in zip(tv_ok,event_high,total_high))}

def _wave13_prior_seeds(cfg):
    return (_wave12_prior_seeds(cfg)|set(cfg["wave12"]["calibration_seeds"])|set(cfg["wave12"]["seeds"]))

def _wave13_prior_cells(cfg):
    result=set()
    for wave in ("wave9","wave10","wave11","wave12"):
        for key in ("conditions","calibration_conditions"):
            for cell in cfg[wave].get(key,[]):
                result.add(tuple(cell.get(k) for k in ("delay_steps","disturbance_amplitude","sensor_noise",
                    "sensor_outlier_probability","sensor_outlier_magnitude")))
    return result

def _wave13_conditions_plan(section,count,strata):
    cfg=load_config(); w13=cfg["wave13"]; seeds=w13[section+"_seeds"]; cells=w13[section+"_conditions"]
    if len(seeds)!=count or len(set(seeds))!=count or _wave13_prior_seeds(cfg).intersection(seeds):
        raise ValueError("Wave13 {} seeds must be fresh and unique".format(section))
    other="evaluation" if section=="calibration" else "calibration"
    if set(seeds).intersection(cfg["wave13"][other+"_seeds"]):
        raise ValueError("Wave13 calibration and evaluation seeds must be disjoint")
    if len(cells)!=count or len({tuple(c[k] for k in ("delay_steps","disturbance_amplitude","sensor_noise",
        "sensor_outlier_probability","sensor_outlier_magnitude")) for c in cells})!=count:
        raise ValueError("Wave13 {} full conditions must be unique".format(section))
    prior=_wave13_prior_cells(cfg)
    if prior.intersection(tuple(c[k] for k in ("delay_steps","disturbance_amplitude","sensor_noise",
        "sensor_outlier_probability","sensor_outlier_magnitude")) for c in cells):
        raise ValueError("Wave13 {} condition reused a prior Wave9-12 full cell".format(section))
    other_cells=cfg["wave13"][other+"_conditions"]
    if {tuple(c[k] for k in ("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")) for c in cells}&{
        tuple(c[k] for k in ("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")) for c in other_cells}:
        raise ValueError("Wave13 calibration/evaluation full conditions must be disjoint")
    if any(not (5<=c["delay_steps"]<=9 and .4<=c["disturbance_amplitude"]<=1.0) for c in cells):
        raise ValueError("Wave13 conditions must stay in the fixed application region")
    labels=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else
        "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if {x:labels.count(x) for x in ("noise_only","outlier_only","combined")}!=strata:
        raise ValueError("Wave13 {} corruption strata mismatch".format(section))
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def wave13_calibration_plan():
    cfg=load_config(); w13=cfg["wave13"]
    if tuple(tuple(row) for row in w13["pfc_candidates"])!=WAVE13_PFC_CONFIGS:
        raise ValueError("Wave13 PFC candidate grid is frozen")
    if w13["tsk_reference"]!=WAVE13_TSK_ID: raise ValueError("Wave13 TSK reference is frozen")
    return _wave13_conditions_plan("calibration",6,{"noise_only":2,"outlier_only":2,"combined":2})

def wave13_environment_plan():
    cfg=load_config(); w13=cfg["wave13"]
    if w13["evaluation_controllers"]!=["selected_pfc",WAVE13_TSK_ID,WAVE13_IT2_ID]:
        raise ValueError("Wave13 evaluation roster is frozen")
    return _wave13_conditions_plan("evaluation",20,{"noise_only":6,"outlier_only":6,"combined":8})

def _wave13_calibration_jobs():
    jobs=[]
    for case in wave13_calibration_plan():
        for (scale,rho),cid in zip(WAVE13_PFC_CONFIGS,WAVE13_PFC_IDS):
            jobs.append((case,cid,scale,rho,True))
        jobs.append((case,WAVE13_TSK_ID,1.0,0.0,False))
    if len(jobs)!=42: raise ValueError("Wave13 calibration requires exactly 42 runs")
    return jobs

def _wave13_pfc_parameters(controller_id):
    for (scale,rho),cid in zip(WAVE13_PFC_CONFIGS,WAVE13_PFC_IDS):
        if cid==controller_id: return scale,rho,True
    raise ValueError("Wave13 PFC ID is outside the frozen candidate mapping")

def _wave13_pair(candidate,reference):
    return _wave9_pair_gate(candidate,reference)

def rank_wave13_calibration(rows):
    cases=wave13_calibration_plan(); roster=set(WAVE13_PFC_IDS+(WAVE13_TSK_ID,))
    expected={(c.seed,cid) for c in cases for cid in roster}
    observed={(r.get("seed"),r.get("controller_id")) for r in rows}
    if len(rows)!=42 or len(observed)!=42 or observed!=expected:
        raise ValueError("Wave13 calibration ranking requires exact 42 unique planned rows")
    ranked=[]
    for cid in WAVE13_PFC_IDS:
        cand=[next(r for r in rows if r["seed"]==case.seed and r["controller_id"]==cid) for case in cases]
        ref=[next(r for r in rows if r["seed"]==case.seed and r["controller_id"]==WAVE13_TSK_ID) for case in cases]
        if any(r.get("status")!="ok" for r in cand+ref): continue
        pairs=[_wave13_pair(a,b) for a,b in zip(cand,ref)]
        safe=sum(p["no_added_violations"] and p["chatter_nonincrease"] for p in pairs)
        ranked.append({"controller_id":cid,"scale":next(s for (s,r),i in zip(WAVE13_PFC_CONFIGS,WAVE13_PFC_IDS) if i==cid),
            "rho":next(r for (s,r),i in zip(WAVE13_PFC_CONFIGS,WAVE13_PFC_IDS) if i==cid),
            "pass_count":sum(p["tradeoff_pass"] for p in pairs),"no_added_violation_and_chatter_count":safe,
            "median_total_iae_degradation_fraction":_median_defined(p["total_iae_degradation_fraction"] for p in pairs),
            "median_event_iae_degradation_fraction":_median_defined(p["event_iae_degradation_fraction"] for p in pairs),
            "median_tv_reduction_fraction":_median_defined(p["tv_reduction_fraction"] for p in pairs),"pairs":pairs})
    ranked.sort(key=lambda x:(-x["pass_count"],-x["no_added_violation_and_chatter_count"],
        float("inf") if x["median_total_iae_degradation_fraction"] is None else x["median_total_iae_degradation_fraction"],
        float("inf") if x["median_event_iae_degradation_fraction"] is None else x["median_event_iae_degradation_fraction"],
        float("inf") if x["median_tv_reduction_fraction"] is None else -x["median_tv_reduction_fraction"],x["controller_id"]))
    if not ranked: raise ValueError("all Wave13 PFC candidates failed calibration")
    return {"selection_rule":"max gate passes; max safe pairs; min median total/event IAE degradation; max median TV reduction; ID",
        "selected":ranked[0],"ranked":ranked}

def run_wave13_calibration():
    jobs=_wave13_calibration_jobs()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool: return list(pool.map(_safe_simulate_args,jobs))

def _wave13_final_jobs(selected_pfc_id):
    jobs=[]
    selected=_wave13_pfc_parameters(selected_pfc_id)
    for case in wave13_environment_plan():
        jobs.extend(((case,selected_pfc_id,selected[0],selected[1],selected[2]),
            (case,WAVE13_TSK_ID,1.0,0.0,False),(case,WAVE13_IT2_ID,1.0,0.0,False)))
    if len(jobs)!=60: raise ValueError("Wave13 evaluation requires exactly 60 runs")
    return jobs

def run_wave13_final(selected_pfc_id):
    jobs=_wave13_final_jobs(selected_pfc_id)
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for done,future in enumerate(as_completed(futures),1):
            i,job=futures[future]; row=future.result(); results.append((i,row)); case,cid=job[0],job[1]
            print("Wave13 completed {}/60 seed={} {}".format(done,case.seed,cid),flush=True)
    return [r for _,r in sorted(results)]

def _wave13_bootstrap(values,seed): return _bootstrap_median_ci(values,resamples=10000,seed=seed)

def rank_wave13(rows,selected_pfc_id):
    plan=wave13_environment_plan(); roster=(selected_pfc_id,WAVE13_TSK_ID,WAVE13_IT2_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in plan for cid in roster}
    observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    errors=[]
    if len(rows)!=60: errors.append("expected 60 final rows, got {}".format(len(rows)))
    if len(set(observed))!=len(observed): errors.append("duplicate rows")
    if set(observed)!=expected: errors.append("missing or unexpected final rows")
    if any(r.get("status")!="ok" for r in rows): errors.append("failed/non-ok final rows")
    if errors: return {"validation_complete":False,"validation_errors":errors,"row_count":len(rows),
        "primary_claims_supported":{WAVE13_TSK_ID:False,WAVE13_IT2_ID:False},"comparisons":[],"inferential_results_suppressed":True}
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}; comparisons=[]
    for ix,refid in enumerate((WAVE13_TSK_ID,WAVE13_IT2_ID)):
        pairs=[]
        for case in plan:
            gate=_wave13_pair(indexed[(case.domain,case.regime,case.seed,selected_pfc_id)],
                indexed[(case.domain,case.regime,case.seed,refid)])
            candidate=indexed[(case.domain,case.regime,case.seed,selected_pfc_id)]
            reference=indexed[(case.domain,case.regime,case.seed,refid)]
            pairs.append({"seed":case.seed,"delay_steps":case.delay_steps,"disturbance_amplitude":case.disturbance_amplitude,
                "stratum":_wave11_stratum(case),"violation_count_difference":candidate["violations"]-reference["violations"],**gate})
        stats={key:_wave13_bootstrap([p[src] for p in pairs],310011+ix+100*j) for j,(key,src) in enumerate((
            ("median_tv_reduction_fraction","tv_reduction_fraction"),
            ("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
            ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),
            ("median_violation_count_difference","violation_count_difference")))}
        passes=sum(p["tradeoff_pass"] for p in pairs)
        comparisons.append({"comparator":refid,"pass_count":passes,"claim_supported":passes>=15,
            "stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s)
                for s in ("noise_only","outlier_only","combined")},"bootstrap":stats,"pairs":pairs})
    return {"validation_complete":True,"validation_errors":[],"row_count":len(rows),
        "failure_counts":{cid:sum(indexed[(c.domain,c.regime,c.seed,cid)].get("status")!="ok" for c in plan) for cid in roster},
        "stratum_counts":{"noise_only":6,"outlier_only":6,"combined":8},"comparisons":comparisons,
        "primary_claims_supported":{c["comparator"]:c["claim_supported"] for c in comparisons}}

def benchmark_wave13_compute(selected_pfc_id,warmup_repetitions=5,timed_repetitions=20):
    """Report-only timing; constructors/caches excluded from timed intervals."""
    import time
    observations=((0.0,0.0,0.0),(.25,-.15,.2),(-.4,.1,-.25))
    scale,rho,reliability=_wave13_pfc_parameters(selected_pfc_id)
    controllers={selected_pfc_id:PFCSearchController(310999,scale,rho,reliability),
        WAVE13_TSK_ID:Wave12FuzzyController(WAVE13_TSK_ID),WAVE13_IT2_ID:Wave12FuzzyController(WAVE13_IT2_ID),
        "mamdani":Comparator("mamdani")}
    report={}
    for cid,ctrl in controllers.items():
        for _ in range(warmup_repetitions):
            for obs in observations: ctrl.command(obs)
        samples=[]
        for _ in range(timed_repetitions):
            for obs in observations:
                start=time.perf_counter_ns(); ctrl.command(obs); samples.append(time.perf_counter_ns()-start)
        report[cid]={"warmup_calls":warmup_repetitions*len(observations),"timed_calls":len(samples),
            "median_microseconds_per_call":_median_defined(x/1000 for x in samples),
            "p95_microseconds_per_call":sorted(samples)[math.ceil(.95*len(samples))-1]/1000,
            "controller_parameters":{"scale":scale,"rho":rho,"reliability":reliability} if cid==selected_pfc_id else None,
            "scope":"controller command only; initialization excluded; report-only, excluded from selection/gate"}
    return report

def _wave13_plot_data(ranking):
    return [{"comparator":c["comparator"],"pairs":[{"seed":p["seed"],"tradeoff_pass":p["tradeoff_pass"],
        "tv_reduction_fraction":p["tv_reduction_fraction"],
        "total_iae_degradation_fraction":p["total_iae_degradation_fraction"]} for p in c["pairs"]]}
        for c in ranking["comparisons"]]

def _write_wave13_plots(ranking):
    plotdir=OUTPUT_DIR; plotdir.mkdir(parents=True,exist_ok=True)
    colors={WAVE13_TSK_ID:"#c0392b",WAVE13_IT2_ID:"#2874a6"}
    legend_labels={WAVE13_TSK_ID:"PFC vs TSK (scale 0.8)",WAVE13_IT2_ID:"PFC vs IT2 (FOU 0.05)"}
    plot_data=_wave13_plot_data(ranking)
    body='<text x="500" y="540" text-anchor="middle">Per-condition paired TV reduction (%)</text><text transform="translate(24,285) rotate(-90)">Per-condition total IAE degradation (%)</text>'
    left,top,width,height=90,65,840,400
    for i in range(5):
        f=i/4; x=left+f*width; y=top+f*height
        body+=f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+height}" class="grid"/><line x1="{left}" y1="{y}" x2="{left+width}" y2="{y}" class="grid"/>'
        body+=f'<text x="{x}" y="{top+height+18}" text-anchor="middle" class="small">{-50+f*200:.0f}%</text>'
        body+=f'<text x="{left-10}" y="{y+4}" text-anchor="end" class="small">{50-f*100:.0f}%</text>'
    body+=f'<line x1="{left}" y1="{top+height}" x2="{left+width}" y2="{top+height}" class="axis"/><line x1="{left}" y1="{top}" x2="{left}" y2="{top+height}" class="axis"/>'
    for comp in plot_data:
        for i,p in enumerate(comp["pairs"]):
            x=90+max(0,min(1,(p["tv_reduction_fraction"]+.5)/2))*840
            y=65+max(0,min(1,(.5-p["total_iae_degradation_fraction"])/1))*400
            body+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[comp["comparator"]]}"><title>{comp["comparator"]}; seed={p["seed"]}; pass={p["tradeoff_pass"]}</title></circle>'
    for i,cid in enumerate((WAVE13_TSK_ID,WAVE13_IT2_ID)):
        x=220+i*300; body+=f'<line x1="{x}" y1="505" x2="{x+22}" y2="505" stroke="{colors[cid]}" stroke-width="4"/><text x="{x+28}" y="509" class="small">{legend_labels[cid]}</text>'
    _write_wave11_svg(plotdir/"wave13_paired_effect.svg","Wave13 paired effects",body)
    body='<text x="500" y="540" text-anchor="middle">Evaluation condition seed</text><text transform="translate(24,285) rotate(-90)">Per-condition TV reduction (%)</text>'
    for i,tick in enumerate((-50,0,50,100,150)):
        f=(150-tick)/200; y=65+f*400
        body+=f'<line x1="90" y1="{y}" x2="930" y2="{y}" class="grid"/><text x="80" y="{y+4}" text-anchor="end" class="small">{tick}%</text>'
    for index in (0,4,9,14,19):
        x=90+(index+.5)*42; seed=310101+index
        body+=f'<line x1="{x}" y1="65" x2="{x}" y2="465" class="grid"/><text x="{x}" y="483" text-anchor="middle" class="small">{seed}</text>'
    body+='<line x1="90" y1="465" x2="930" y2="465" class="axis"/><line x1="90" y1="65" x2="90" y2="465" class="axis"/>'
    for comp in plot_data:
        for i,p in enumerate(comp["pairs"]):
            x=90+(i+.5)*42; y=65+(150-p["tv_reduction_fraction"]*100)/200*400
            fill="#239b56" if p["tradeoff_pass"] else "#cb4335"
            if comp["comparator"]==WAVE13_TSK_ID:
                body+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{fill}" stroke="{colors[comp["comparator"]]}"><title>{comp["comparator"]}; seed={p["seed"]}; pass={p["tradeoff_pass"]}</title></circle>'
            else:
                body+=f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" fill="{fill}" stroke="{colors[comp["comparator"]]}"><title>{comp["comparator"]}; seed={p["seed"]}; pass={p["tradeoff_pass"]}</title></rect>'
    for i,cid in enumerate((WAVE13_TSK_ID,WAVE13_IT2_ID)):
        x=245+i*280; marker=(f'<circle cx="{x}" cy="514" r="5" fill="#d5d8dc" stroke="{colors[cid]}"/>' if cid==WAVE13_TSK_ID else
            f'<rect x="{x-4}" y="510" width="8" height="8" fill="#d5d8dc" stroke="{colors[cid]}"/>')
        body+=marker+f'<text x="{x+12}" y="518" class="small">{legend_labels[cid]}</text>'
    body+='<circle cx="815" cy="514" r="5" fill="#239b56"/><text x="825" y="518" class="small">gate pass</text><circle cx="900" cy="514" r="5" fill="#cb4335"/><text x="910" y="518" class="small">fail</text>'
    _write_wave11_svg(plotdir/"wave13_condition_effects.svg","Wave13 per-condition effects",body)
    return [str(plotdir/"wave13_paired_effect.svg"),str(plotdir/"wave13_condition_effects.svg")]

def write_wave13_summary(rows,calibration_rows,selection):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"wave13_raw.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    ranking=rank_wave13(rows,selection["selected"]["controller_id"])
    if not ranking["validation_complete"]:
        payload={"ranking":ranking,"selection":selection,"raw_row_count":len(rows),"plots":None,"compute_time_report_only":None}
        (OUTPUT_DIR/"wave13_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        return payload
    plots=_write_wave13_plots(ranking)
    try:
        benchmark_report={"status":"ok","controllers":benchmark_wave13_compute(selection["selected"]["controller_id"])}
    except Exception as exc:
        benchmark_report={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc),
            "scope":"report-only benchmark failure; inferential ranking, claims, bootstrap, plots, and summary CSV are unaffected"}
    payload={"ranking":ranking,"selection":selection,"calibration_rows":calibration_rows,"raw_row_count":len(rows),
        "plots":plots,"compute_time_report_only":benchmark_report,
        "bootstrap":{"method":"paired percentile bootstrap median CIs","resamples":10000,"master_seed":310011,"confidence":.95}}
    (OUTPUT_DIR/"wave13_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (OUTPUT_DIR/"wave13_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=("comparator","pass_count","claim_supported","median_tv_reduction_fraction","tv_ci95_low","tv_ci95_high",
            "median_event_iae_degradation_fraction","event_ci95_low","event_ci95_high","median_total_iae_degradation_fraction",
            "total_ci95_low","total_ci95_high","median_violation_count_difference","violation_ci95_low","violation_ci95_high",
            "noise_only_passes","outlier_only_passes","combined_passes")
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for c in ranking["comparisons"]:
            b=c["bootstrap"]; writer.writerow({"comparator":c["comparator"],"pass_count":c["pass_count"],"claim_supported":c["claim_supported"],
                "median_tv_reduction_fraction":b["median_tv_reduction_fraction"]["median"],
                "tv_ci95_low":b["median_tv_reduction_fraction"]["ci95_low"],"tv_ci95_high":b["median_tv_reduction_fraction"]["ci95_high"],
                "median_event_iae_degradation_fraction":b["median_event_iae_degradation_fraction"]["median"],
                "event_ci95_low":b["median_event_iae_degradation_fraction"]["ci95_low"],"event_ci95_high":b["median_event_iae_degradation_fraction"]["ci95_high"],
                "median_total_iae_degradation_fraction":b["median_total_iae_degradation_fraction"]["median"],
                "total_ci95_low":b["median_total_iae_degradation_fraction"]["ci95_low"],"total_ci95_high":b["median_total_iae_degradation_fraction"]["ci95_high"],
                "median_violation_count_difference":b["median_violation_count_difference"]["median"],
                "violation_ci95_low":b["median_violation_count_difference"]["ci95_low"],"violation_ci95_high":b["median_violation_count_difference"]["ci95_high"],
                "noise_only_passes":c["stratum_pass_counts"]["noise_only"],"outlier_only_passes":c["stratum_pass_counts"]["outlier_only"],
                "combined_passes":c["stratum_pass_counts"]["combined"]})
    return payload

def _wave14_prior_seeds(cfg):
    return (_wave13_prior_seeds(cfg)|set(cfg["wave13"]["calibration_seeds"])|set(cfg["wave13"]["evaluation_seeds"]))

def _wave14_prior_cells(cfg):
    cells=set()
    for wave in ("wave9","wave10","wave11","wave12"):
        for key in ("conditions","calibration_conditions"):
            for c in cfg[wave].get(key,[]):
                cells.add(tuple(c[k] for k in ("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")))
    for key in ("calibration_conditions","evaluation_conditions"):
        for c in cfg["wave13"][key]:
            cells.add(tuple(c[k] for k in ("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")))
    return cells

def _wave14_conditions_plan(section,count,strata):
    cfg=load_config(); w=cfg["wave14"]
    seeds=w[section+"_seeds"]; cells=w[section+"_conditions"]
    if len(seeds)!=count or len(set(seeds))!=count or _wave14_prior_seeds(cfg).intersection(seeds):
        raise ValueError("Wave14 {} seeds must be new and unique".format(section))
    other="evaluation" if section=="calibration" else "calibration"
    if set(seeds).intersection(w[other+"_seeds"]): raise ValueError("Wave14 calibration/evaluation seeds must be disjoint")
    key_fields=("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")
    full=[tuple(c[k] for k in key_fields) for c in cells]
    if len(cells)!=count or len(set(full))!=count: raise ValueError("Wave14 {} cells must be unique".format(section))
    if _wave14_prior_cells(cfg).intersection(full): raise ValueError("Wave14 {} full cell reused a prior wave".format(section))
    other_full={tuple(c[k] for k in key_fields) for c in w[other+"_conditions"]}
    if set(full).intersection(other_full): raise ValueError("Wave14 calibration/evaluation cells must be disjoint")
    if any(not (5<=c["delay_steps"]<=9 and .4<=c["disturbance_amplitude"]<=1.0) for c in cells):
        raise ValueError("Wave14 condition is outside the frozen application region")
    labels=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else
        "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if {s:labels.count(s) for s in ("noise_only","outlier_only","combined")}!=strata:
        raise ValueError("Wave14 {} sensor-corruption strata mismatch".format(section))
    return tuple(_wave9_case(seed,c) for seed,c in zip(seeds,cells))

def wave14_calibration_plan():
    cfg=load_config(); w=cfg["wave14"]
    if tuple(tuple(x) for x in w["far_candidates"])!=WAVE14_FAR_CONFIGS:
        raise ValueError("Wave14 far-mode grid is frozen")
    if w["near_mode"]!={"scale":WAVE14_NEAR_SCALE,"rho":WAVE14_NEAR_RHO,"reliability":True}:
        raise ValueError("Wave14 near-mode P1 parameters are frozen")
    if w["thresholds"]!={"far_entry_abs_error":WAVE14_FAR_ENTRY,"near_exit_abs_error":WAVE14_NEAR_EXIT}:
        raise ValueError("Wave14 hysteresis thresholds are frozen")
    return _wave14_conditions_plan("calibration",6,{"noise_only":2,"outlier_only":2,"combined":2})

def wave14_environment_plan():
    cfg=load_config(); w=cfg["wave14"]
    if w["evaluation_controllers"]!=["selected_adaptive_pfc",WAVE14_TSK_ID,WAVE14_IT2_ID]:
        raise ValueError("Wave14 evaluation roster is frozen")
    return _wave14_conditions_plan("evaluation",20,{"noise_only":6,"outlier_only":6,"combined":8})

def _wave14_calibration_jobs():
    jobs=[]
    for case in wave14_calibration_plan():
        jobs.extend((case,cid,1.0,0.0,False) for cid in WAVE14_PFC_IDS)
        jobs.append((case,WAVE14_TSK_ID,1.0,0.0,False))
    if len(jobs)!=42: raise ValueError("Wave14 calibration requires exactly 42 runs")
    return jobs

def rank_wave14_calibration(rows):
    cases=wave14_calibration_plan(); roster=set(WAVE14_PFC_IDS+(WAVE14_TSK_ID,))
    expected={(c.seed,cid) for c in cases for cid in roster}
    observed={(r.get("seed"),r.get("controller_id")) for r in rows}
    if len(rows)!=42 or len(observed)!=42 or observed!=expected:
        raise ValueError("Wave14 calibration ranking requires exact 42 unique planned rows")
    if any(r.get("status")!="ok" for r in rows):
        raise ValueError("Wave14 calibration selection requires all 42 planned rows to be status=ok")
    ranked=[]
    for cid in WAVE14_PFC_IDS:
        cand=[next(r for r in rows if r["seed"]==case.seed and r["controller_id"]==cid) for case in cases]
        ref=[next(r for r in rows if r["seed"]==case.seed and r["controller_id"]==WAVE14_TSK_ID) for case in cases]
        if any(r.get("status")!="ok" for r in cand+ref): continue
        pairs=[_wave9_pair_gate(a,b) for a,b in zip(cand,ref)]
        ranked.append({"controller_id":cid,"high_scale":next(v["high_scale"] for v in WAVE14_CANDIDATES if v["controller_id"]==cid),
            "low_rho":next(v["low_rho"] for v in WAVE14_CANDIDATES if v["controller_id"]==cid),
            "pass_count":sum(p["tradeoff_pass"] for p in pairs),
            "no_added_violation_and_chatter_count":sum(p["no_added_violations"] and p["chatter_nonincrease"] for p in pairs),
            "median_total_iae_degradation_fraction":_median_defined(p["total_iae_degradation_fraction"] for p in pairs),
            "median_event_iae_degradation_fraction":_median_defined(p["event_iae_degradation_fraction"] for p in pairs),
            "median_tv_reduction_fraction":_median_defined(p["tv_reduction_fraction"] for p in pairs),"pairs":pairs})
    ranked.sort(key=lambda x:(-x["pass_count"],-x["no_added_violation_and_chatter_count"],
        float("inf") if x["median_total_iae_degradation_fraction"] is None else x["median_total_iae_degradation_fraction"],
        float("inf") if x["median_event_iae_degradation_fraction"] is None else x["median_event_iae_degradation_fraction"],
        float("inf") if x["median_tv_reduction_fraction"] is None else -x["median_tv_reduction_fraction"],x["controller_id"]))
    if not ranked: raise ValueError("all Wave14 adaptive candidates failed calibration")
    return {"selected":ranked[0],"ranked":ranked,
        "selection_rule":"max pass count; max safe-pair count; min median total/event IAE degradation; max median TV reduction; lexical controller ID"}

def run_wave14_calibration():
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool: return list(pool.map(_safe_simulate_args,_wave14_calibration_jobs()))

def _wave14_final_jobs(selected_id):
    if selected_id not in WAVE14_PFC_IDS: raise ValueError("Wave14 winner outside frozen candidate grid")
    jobs=[]
    for case in wave14_environment_plan():
        jobs.extend(((case,selected_id,1.0,0.0,False),(case,WAVE14_TSK_ID,1.0,0.0,False),(case,WAVE14_IT2_ID,1.0,0.0,False)))
    if len(jobs)!=60: raise ValueError("Wave14 evaluation requires exactly 60 runs")
    return jobs

def run_wave14_final(selected_id):
    jobs=_wave14_final_jobs(selected_id); results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,future in enumerate(as_completed(futures),1):
            i,j=futures[future]; row=future.result(); results.append((i,row))
            print("Wave14 completed {}/60 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [r for _,r in sorted(results)]

def rank_wave14(rows,selected_id):
    plan=wave14_environment_plan(); roster=(selected_id,WAVE14_TSK_ID,WAVE14_IT2_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in plan for cid in roster}
    observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    errors=[]
    if len(rows)!=60: errors.append("expected 60 evaluation rows, got {}".format(len(rows)))
    if len(set(observed))!=len(observed): errors.append("duplicate rows")
    if set(observed)!=expected: errors.append("missing or unexpected evaluation rows")
    if any(r.get("status")!="ok" for r in rows): errors.append("failed/non-ok evaluation rows")
    if errors: return {"validation_complete":False,"validation_errors":errors,"row_count":len(rows),
        "primary_claims_supported":{WAVE14_TSK_ID:False,WAVE14_IT2_ID:False},"comparisons":[],"inferential_results_suppressed":True}
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}; comparisons=[]
    for ix,refid in enumerate((WAVE14_TSK_ID,WAVE14_IT2_ID)):
        pairs=[]
        for case in plan:
            cand=indexed[(case.domain,case.regime,case.seed,selected_id)]; ref=indexed[(case.domain,case.regime,case.seed,refid)]
            pairs.append({"seed":case.seed,"delay_steps":case.delay_steps,"disturbance_amplitude":case.disturbance_amplitude,
                "stratum":_wave11_stratum(case),"violation_count_difference":cand["violations"]-ref["violations"],
                **_wave9_pair_gate(cand,ref)})
        stats={key:_bootstrap_median_ci([p[src] for p in pairs],resamples=10000,seed=311011+ix+100*j)
            for j,(key,src) in enumerate((("median_tv_reduction_fraction","tv_reduction_fraction"),
                ("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
                ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),
                ("median_violation_count_difference","violation_count_difference")))}
        passes=sum(p["tradeoff_pass"] for p in pairs)
        comparisons.append({"comparator":refid,"pass_count":passes,"claim_supported":passes>=15,
            "failure_reasons":analyze_wave12_tsk_gate_failures(pairs),
            "stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s)
                for s in ("noise_only","outlier_only","combined")},"bootstrap":stats,"pairs":pairs})
    pfc_rows=[indexed[(c.domain,c.regime,c.seed,selected_id)] for c in plan]
    near=sum(r["wave14_mode_counts"]["NEAR"] for r in pfc_rows); far=sum(r["wave14_mode_counts"]["FAR"] for r in pfc_rows)
    occupancy={"NEAR":near,"FAR":far,"total_steps":near+far,"FAR_fraction":far/(near+far) if near+far else 0.0,
        "transitions":sum(r["wave14_mode_transitions"] for r in pfc_rows),
        "conditions_with_far_mode":sum(r["wave14_mode_counts"]["FAR"]>0 for r in pfc_rows),
        "conditions_with_transition":sum(r["wave14_mode_transitions"]>0 for r in pfc_rows)}
    return {"validation_complete":True,"validation_errors":[],"row_count":60,
        "failure_counts":{cid:0 for cid in roster},"stratum_counts":{"noise_only":6,"outlier_only":6,"combined":8},
        "adaptive_mode_occupancy":occupancy,"comparisons":comparisons,
        "primary_claims_supported":{c["comparator"]:c["claim_supported"] for c in comparisons}}

def benchmark_wave14_compute(selected_id,warmup_repetitions=5,timed_repetitions=20):
    import time
    variant=next((x for x in WAVE14_CANDIDATES if x["controller_id"]==selected_id),None)
    if variant is None: raise ValueError("benchmark controller outside frozen Wave14 grid")
    observations=((.04,0.0,0.0),(.11,0.0,0.0),(.05,0.0,0.0))
    controllers={selected_id:AdaptivePFCSearchController(311999,variant["high_scale"],variant["low_rho"]),
        WAVE14_TSK_ID:Wave12FuzzyController(WAVE14_TSK_ID),WAVE14_IT2_ID:Wave12FuzzyController(WAVE14_IT2_ID),
        "mamdani":Comparator("mamdani")}
    results={}
    for cid,ctrl in controllers.items():
        for _ in range(warmup_repetitions):
            for obs in observations: ctrl.command(obs)
        samples=[]
        for _ in range(timed_repetitions):
            for obs in observations:
                start=time.perf_counter_ns(); ctrl.command(obs); samples.append(time.perf_counter_ns()-start)
        results[cid]={"warmup_calls":warmup_repetitions*len(observations),"timed_calls":len(samples),
            "median_microseconds_per_call":_median_defined(x/1000 for x in samples),
            "p95_microseconds_per_call":sorted(samples)[math.ceil(.95*len(samples))-1]/1000,
            "controller_parameters":({"near_scale":WAVE14_NEAR_SCALE,"near_rho":WAVE14_NEAR_RHO,
                "high_scale":variant["high_scale"],"low_rho":variant["low_rho"],"reliability":True}
                if cid==selected_id else None),
            "mode_counts":dict(ctrl.mode_counts) if isinstance(ctrl,AdaptivePFCSearchController) else None,
            "mode_transitions":ctrl.transition_count if isinstance(ctrl,AdaptivePFCSearchController) else None,
            "scope":"isolated command compute only; initialization excluded; report-only and excluded from selection/gate"}
    return results

def _wave14_plot_data(ranking):
    return [{"comparator":c["comparator"],"pairs":[{"seed":p["seed"],"tradeoff_pass":p["tradeoff_pass"],
        "tv_reduction_fraction":p["tv_reduction_fraction"],
        "total_iae_degradation_fraction":p["total_iae_degradation_fraction"]} for p in c["pairs"]]}
        for c in ranking["comparisons"]]

def _write_wave14_plots(ranking):
    plotdir=OUTPUT_DIR; plotdir.mkdir(parents=True,exist_ok=True)
    colors={WAVE14_TSK_ID:"#c0392b",WAVE14_IT2_ID:"#2874a6"}
    labels={WAVE14_TSK_ID:"Adaptive PFC vs TSK (scale 0.8)",WAVE14_IT2_ID:"Adaptive PFC vs IT2 (FOU 0.05)"}
    data=_wave14_plot_data(ranking); left,top,width,height=90,65,840,400
    body=f'<text x="500" y="540" text-anchor="middle">{WAVE14_LABEL_X}</text><text transform="translate(24,285) rotate(-90)">{WAVE14_LABEL_Y}</text>'
    for i in range(5):
        f=i/4; x=left+f*width; y=top+f*height
        body+=f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+height}" class="grid"/><line x1="{left}" y1="{y}" x2="{left+width}" y2="{y}" class="grid"/>'
        body+=f'<text x="{x}" y="{top+height+18}" text-anchor="middle" class="small">{-50+f*200:.0f}%</text><text x="{left-10}" y="{y+4}" text-anchor="end" class="small">{50-f*100:.0f}%</text>'
    body+=f'<line x1="{left}" y1="{top+height}" x2="{left+width}" y2="{top+height}" class="axis"/><line x1="{left}" y1="{top}" x2="{left}" y2="{top+height}" class="axis"/>'
    for comp in data:
        for p in comp["pairs"]:
            x=left+max(0,min(1,(p["tv_reduction_fraction"]+.5)/2))*width
            y=top+max(0,min(1,(.5-p["total_iae_degradation_fraction"])/1))*height
            body+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[comp["comparator"]]}"><title>{comp["comparator"]}; seed={p["seed"]}; pass={p["tradeoff_pass"]}</title></circle>'
    for i,cid in enumerate((WAVE14_TSK_ID,WAVE14_IT2_ID)):
        x=210+i*340; body+=f'<line x1="{x}" y1="505" x2="{x+22}" y2="505" stroke="{colors[cid]}" stroke-width="4"/><text x="{x+28}" y="509" class="small">{labels[cid]}</text>'
    _write_wave11_svg(plotdir/"wave14_paired_effect.svg","Wave14 paired effects",body)
    body='<text x="500" y="540" text-anchor="middle">Evaluation condition seed</text><text transform="translate(24,285) rotate(-90)">Per-condition TV reduction (%)</text>'
    for i,tick in enumerate((-50,0,50,100,150)):
        f=(150-tick)/200; y=65+f*400
        body+=f'<line x1="90" y1="{y}" x2="930" y2="{y}" class="grid"/><text x="80" y="{y+4}" text-anchor="end" class="small">{tick}%</text>'
    for i in (0,4,9,14,19):
        x=90+(i+.5)*42; seed=311101+i
        body+=f'<line x1="{x}" y1="65" x2="{x}" y2="465" class="grid"/><text x="{x}" y="483" text-anchor="middle" class="small">{seed}</text>'
    body+='<line x1="90" y1="465" x2="930" y2="465" class="axis"/><line x1="90" y1="65" x2="90" y2="465" class="axis"/>'
    for comp in data:
        for i,p in enumerate(comp["pairs"]):
            x=90+(i+.5)*42; y=65+(150-p["tv_reduction_fraction"]*100)/200*400
            fill="#239b56" if p["tradeoff_pass"] else "#cb4335"
            marker=(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{fill}" stroke="{colors[comp["comparator"]]}"/>' if comp["comparator"]==WAVE14_TSK_ID else
                f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" fill="{fill}" stroke="{colors[comp["comparator"]]}"/>')
            body+=marker
    for i,cid in enumerate((WAVE14_TSK_ID,WAVE14_IT2_ID)):
        x=245+i*300; body+=f'<text x="{x}" y="518" class="small" fill="{colors[cid]}">{labels[cid]}</text>'
    _write_wave11_svg(plotdir/"wave14_condition_effects.svg","Wave14 per-condition effects",body)
    return [str(plotdir/"wave14_paired_effect.svg"),str(plotdir/"wave14_condition_effects.svg")]

def write_wave14_summary(rows,calibration_rows,selection):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"wave14_raw.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    ranking=rank_wave14(rows,selection["selected"]["controller_id"])
    if not ranking["validation_complete"]:
        payload={"ranking":ranking,"selection":selection,"calibration_rows":calibration_rows,"raw_row_count":len(rows),"plots":None,"compute_time_report_only":None}
        (OUTPUT_DIR/"wave14_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        return payload
    plots=_write_wave14_plots(ranking)
    try: benchmark={"status":"ok","controllers":benchmark_wave14_compute(selection["selected"]["controller_id"])}
    except Exception as exc: benchmark={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc),"scope":"report-only; claims/bootstrap/plots unaffected"}
    payload={"ranking":ranking,"selection":selection,"calibration_rows":calibration_rows,"raw_row_count":len(rows),
        "plots":plots,"compute_time_report_only":benchmark,"bootstrap":{"method":"paired percentile bootstrap median CIs","resamples":10000,"master_seed":311011,"confidence":.95}}
    with (OUTPUT_DIR/"wave14_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=("comparator","pass_count","claim_supported","median_tv_reduction_fraction","median_event_iae_degradation_fraction","median_total_iae_degradation_fraction","median_violation_count_difference","noise_only_passes","outlier_only_passes","combined_passes")
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for c in ranking["comparisons"]:
            b=c["bootstrap"]; writer.writerow({"comparator":c["comparator"],"pass_count":c["pass_count"],"claim_supported":c["claim_supported"],
                "median_tv_reduction_fraction":b["median_tv_reduction_fraction"]["median"],"median_event_iae_degradation_fraction":b["median_event_iae_degradation_fraction"]["median"],
                "median_total_iae_degradation_fraction":b["median_total_iae_degradation_fraction"]["median"],"median_violation_count_difference":b["median_violation_count_difference"]["median"],
                "noise_only_passes":c["stratum_pass_counts"]["noise_only"],"outlier_only_passes":c["stratum_pass_counts"]["outlier_only"],"combined_passes":c["stratum_pass_counts"]["combined"]})
    (OUTPUT_DIR/"wave14_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def _wave15_prior_seeds(cfg):
    return _wave14_prior_seeds(cfg)|set(cfg["wave14"]["calibration_seeds"])|set(cfg["wave14"]["evaluation_seeds"])

def _wave15_prior_cells(cfg):
    cells=_wave14_prior_cells(cfg)
    for key in ("calibration_conditions","evaluation_conditions"):
        for c in cfg["wave14"][key]:
            cells.add(tuple(c[k] for k in ("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")))
    return cells

def _wave15_conditions_plan(section,count,expected_strata):
    cfg=load_config(); w=cfg["wave15"]; seeds=w[section+"_seeds"]; cells=w[section+"_conditions"]
    if len(seeds)!=count or len(set(seeds))!=count or _wave15_prior_seeds(cfg).intersection(seeds):
        raise ValueError("Wave15 {} seeds must be unique and fresh".format(section))
    other="evaluation" if section=="calibration" else "calibration"
    if set(seeds).intersection(w[other+"_seeds"]): raise ValueError("Wave15 seeds must be disjoint")
    fields=("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")
    full=[tuple(c[k] for k in fields) for c in cells]
    if len(cells)!=count or len(set(full))!=count: raise ValueError("Wave15 cells must be unique")
    if _wave15_prior_cells(cfg).intersection(full): raise ValueError("Wave15 full cell overlaps a prior wave")
    if set(full).intersection(tuple(c[k] for k in fields) for c in w[other+"_conditions"]):
        raise ValueError("Wave15 calibration/evaluation cells overlap")
    if any(not 5<=c["delay_steps"]<=9 or not .4<=c["disturbance_amplitude"]<=1.0 for c in cells):
        raise ValueError("Wave15 cell is outside frozen fixed application region")
    strata=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else
        "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if {s:strata.count(s) for s in ("noise_only","outlier_only","combined")}!=expected_strata:
        raise ValueError("Wave15 sensor-corruption strata mismatch")
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def wave15_calibration_plan():
    cfg=load_config(); expected=list(WAVE15_CANDIDATE_IDS+(WAVE15_TSK_ID,))
    if cfg["wave15"]["calibration_controllers_per_cell"]!=expected:
        raise ValueError("Wave15 calibration controller IDs must exactly match generated candidates and TSK")
    return _wave15_conditions_plan("calibration",6,{"noise_only":2,"outlier_only":2,"combined":2})

def wave15_environment_plan():
    if load_config()["wave15"]["evaluation_controllers"]!=["selected_ew_pfc",*WAVE15_FINAL_REFERENCES]:
        raise ValueError("Wave15 final controller roster differs from frozen evaluation roster")
    return _wave15_conditions_plan("evaluation",20,{"noise_only":6,"outlier_only":6,"combined":8})

def _wave16_conditions(section):
    """Frozen Wave16 cells: Wave15 design strata with a declared tiny amplitude offset.

    The offset creates new full condition tuples while retaining the fixed application
    region and the same noise/outlier stratum balance; seeds are independently fresh.
    """
    cfg=load_config(); base=cfg["wave15"][section+"_conditions"]
    result=[]
    for i,cell in enumerate(base):
        row=dict(cell); row["disturbance_amplitude"]=round(float(row["disturbance_amplitude"])+.001*(i+1),3)
        result.append(row)
    return result

def _wave16_plan(section,count,expected_strata):
    cfg=load_config(); w=cfg["wave16"]; seeds=w[section+"_seeds"]; cells=_wave16_conditions(section)
    prior=_wave15_prior_seeds(cfg)|set(cfg["wave15"]["calibration_seeds"])|set(cfg["wave15"]["evaluation_seeds"])
    if len(seeds)!=count or len(set(seeds))!=count or prior.intersection(seeds):
        raise ValueError("Wave16 {} requires fresh unique seeds".format(section))
    other="evaluation" if section=="calibration" else "calibration"
    if set(seeds).intersection(w[other+"_seeds"]): raise ValueError("Wave16 calibration/evaluation seeds overlap")
    fields=("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")
    full=[tuple(c[k] for k in fields) for c in cells]
    if len(cells)!=count or len(set(full))!=count: raise ValueError("Wave16 cells must be unique")
    previous=set(_wave15_prior_cells(cfg))
    for old_section in ("calibration","evaluation"):
        previous.update(tuple(c[k] for k in fields) for c in cfg["wave15"][old_section+"_conditions"])
    if previous.intersection(full): raise ValueError("Wave16 full conditions must be fresh versus prior waves")
    other_cells={tuple(c[k] for k in fields) for c in _wave16_conditions(other)}
    if other_cells.intersection(full): raise ValueError("Wave16 calibration/evaluation full conditions overlap")
    if any(not 5<=c["delay_steps"]<=9 or not .4<=c["disturbance_amplitude"]<=1.0 for c in cells):
        raise ValueError("Wave16 conditions outside frozen tank application region")
    strata=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else
        "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if {s:strata.count(s) for s in ("noise_only","outlier_only","combined")}!=expected_strata:
        raise ValueError("Wave16 corruption strata mismatch")
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def wave16_calibration_plan():
    cfg=load_config()
    if cfg["wave16"]["candidate_grid"]!={"scale":[.08,.12,.16,.20],"rho":[0.0,.35,.70],"reliability":True}:
        raise ValueError("Wave16 candidate grid is frozen")
    return _wave16_plan("calibration",6,{"noise_only":2,"outlier_only":2,"combined":2})

def wave16_environment_plan():
    if load_config()["wave16"]["evaluation_controllers"]!=["selected_mean_field_pfc",WAVE16_TSK_ID,WAVE16_IT2_ID,WAVE16_ORIGINAL_PFC_ID]:
        raise ValueError("Wave16 final roster differs from frozen controller set")
    return _wave16_plan("evaluation",20,{"noise_only":6,"outlier_only":6,"combined":8})

def wave17_pilot_plan():
    cfg=load_config(); w=cfg["wave17"]
    seeds=w["pilot_seeds"]
    # Replay order is frozen explicitly: the eight known failures, then four guards.
    expected=(313101,313104,313105,313115,313116,313118,313119,313120,313102,313106,313110,313114)
    if (tuple(w["prior_total_iae_failure_seeds"])!=WAVE17_PILOT_TOTAL_FAILURE_SEEDS
        or tuple(w["prior_chatter_failure_seeds"])!=WAVE17_PILOT_CHATTER_FAILURE_SEEDS
        or tuple(w["guard_pass_seeds"])!=WAVE17_PILOT_GUARD_SEEDS
        or w["pilot_decision"]!={"prior_total_iae_failures_with_degradation_le_10pct":4,
            "prior_chatter_failures_with_nonincrease":2,"no_added_violations_all_conditions":True,
            "tv_reduction_ge_20pct_conditions":10,"median_total_iae_degradation_le_10pct":True}):
        raise ValueError("Wave17 pilot subsets and decision thresholds are frozen")
    wave16_by_seed={case.seed:case for case in wave16_environment_plan()}
    if seeds!=list(expected) or len(set(seeds))!=12 or any(seed not in wave16_by_seed for seed in seeds):
        raise ValueError("Wave17 pilot must replay the exact 8 failures and 4 guard seeds from Wave16")
    return tuple(wave16_by_seed[seed] for seed in seeds)

def wave17_environment_plan():
    cfg=load_config(); w=cfg["wave17"]; seeds=w["evaluation_seeds"]
    if w["evaluation_conditions_source"]!="Wave15 evaluation condition tuples with disturbance amplitude reduced by 0.023; fixed nonlinear-tank region, distinct full tuples versus Waves 11-16":
        raise ValueError("Wave17 final evaluation condition construction is frozen")
    prior_seeds=(_wave15_prior_seeds(cfg)|set(cfg["wave15"]["calibration_seeds"])|set(cfg["wave15"]["evaluation_seeds"])
        |set(cfg["wave16"]["calibration_seeds"])|set(cfg["wave16"]["evaluation_seeds"]))
    if seeds!=list(range(314101,314121)) or len(set(seeds))!=20 or prior_seeds.intersection(seeds):
        raise ValueError("Wave17 final evaluation requires exactly 20 new seeds 314101-314120")
    if set(seeds).intersection(cfg["wave17"]["pilot_seeds"]):
        raise ValueError("Wave17 pilot and evaluation seeds overlap")
    cells=[]
    for cell in cfg["wave15"]["evaluation_conditions"]:
        row=dict(cell); row["disturbance_amplitude"]=round(float(row["disturbance_amplitude"])-.023,3); cells.append(row)
    fields=("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")
    tuples=[tuple(c[k] for k in fields) for c in cells]
    previous=_wave15_prior_cells(cfg)
    for section in ("calibration","evaluation"):
        previous.update(tuple(c[k] for k in fields) for c in cfg["wave15"][section+"_conditions"])
    for section in ("calibration","evaluation"):
        previous.update(tuple(c[k] for k in fields) for c in _wave16_conditions(section))
    if len(tuples)!=20 or len(set(tuples))!=20 or previous.intersection(tuples):
        raise ValueError("Wave17 full condition tuples must be unique and new versus Waves 11-16")
    if any(not 5<=c["delay_steps"]<=9 or not .4<=c["disturbance_amplitude"]<=1.0 for c in cells):
        raise ValueError("Wave17 conditions are outside the fixed nonlinear-tank adverse region")
    strata=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else
        "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if [strata.count(s) for s in ("noise_only","outlier_only","combined")]!=[6,6,8]:
        raise ValueError("Wave17 evaluation strata must be 6/6/8")
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def wave18_pilot_plan():
    cfg=load_config(); w=cfg["wave18"]
    if w["pilot_seeds"]!=cfg["wave17"]["pilot_seeds"]:
        raise ValueError("Wave18 pilot must replay the exact Wave17 12-cell development set")
    if tuple(w["prior_total_iae_failure_seeds"])!=WAVE17_PILOT_TOTAL_FAILURE_SEEDS \
        or tuple(w["prior_chatter_failure_seeds"])!=WAVE17_PILOT_CHATTER_FAILURE_SEEDS \
        or tuple(w["guard_pass_seeds"])!=WAVE17_PILOT_GUARD_SEEDS:
        raise ValueError("Wave18 pilot subsets are frozen to the Wave17 development outcomes")
    if w["pilot_decision"]!={"prior_total_iae_failures_with_degradation_le_10pct":4,
        "prior_chatter_failures_with_nonincrease":2,"no_added_violations_all_conditions":True,
        "tv_reduction_ge_20pct_conditions":10,"median_total_iae_degradation_le_10pct":True}:
        raise ValueError("Wave18 preregistered pilot thresholds are frozen")
    roster=tuple(w["pilot_controllers"])
    if roster!=(WAVE18_ID,WAVE18_TSK_ID,WAVE18_WAVE17_ABLATION_ID):
        raise ValueError("Wave18 pilot controller roster is frozen")
    return wave17_pilot_plan()

def wave18_environment_plan():
    cfg=load_config(); w=cfg["wave18"]; seeds=w["evaluation_seeds"]
    if w["evaluation_conditions_source"]!="Wave15 evaluation condition tuples with disturbance amplitude reduced by 0.041; fixed nonlinear-tank region, distinct full tuples versus Waves 11-17":
        raise ValueError("Wave18 evaluation condition construction is frozen")
    prior_seeds=(_wave15_prior_seeds(cfg)|set(cfg["wave15"]["calibration_seeds"])|set(cfg["wave15"]["evaluation_seeds"])
        |set(cfg["wave16"]["calibration_seeds"])|set(cfg["wave16"]["evaluation_seeds"])
        |set(cfg["wave17"]["evaluation_seeds"])|set(cfg["wave17"]["pilot_seeds"]))
    if seeds!=list(range(315101,315121)) or len(set(seeds))!=20 or prior_seeds.intersection(seeds):
        raise ValueError("Wave18 final evaluation requires exactly 20 fresh seeds 315101-315120")
    cells=[]
    for cell in cfg["wave15"]["evaluation_conditions"]:
        row=dict(cell); row["disturbance_amplitude"]=round(float(row["disturbance_amplitude"])-.041,3); cells.append(row)
    fields=("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")
    full=[tuple(c[k] for k in fields) for c in cells]
    previous=_wave15_prior_cells(cfg)
    for section in ("calibration","evaluation"):
        previous.update(tuple(c[k] for k in fields) for c in cfg["wave15"][section+"_conditions"])
        previous.update(tuple(c[k] for k in fields) for c in _wave16_conditions(section))
    previous.update((c.delay_steps,c.disturbance_amplitude,c.parameters["sensor_noise"],
        c.parameters["sensor_outlier_probability"],c.parameters["sensor_outlier_magnitude"]) for c in wave17_environment_plan())
    if len(cells)!=20 or len(set(full))!=20 or previous.intersection(full):
        raise ValueError("Wave18 full condition tuples must be new versus Waves 11-17")
    if any(not 5<=c["delay_steps"]<=9 or not .4<=c["disturbance_amplitude"]<=1.0 for c in cells):
        raise ValueError("Wave18 conditions are outside the fixed nonlinear-tank adverse region")
    strata=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else
        "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if [strata.count(s) for s in ("noise_only","outlier_only","combined")]!=[6,6,8]:
        raise ValueError("Wave18 evaluation strata must be 6/6/8")
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def wave19_pilot_plan():
    cfg=load_config(); w=cfg["wave19"]
    if w["pilot_seeds"]!=cfg["wave17"]["pilot_seeds"] or tuple(w["pilot_controllers"])!=(WAVE19_ID,WAVE19_TSK_ID,WAVE19_WAVE18_ABLATION_ID):
        raise ValueError("Wave19 pilot replay roster and seeds are frozen")
    if tuple(w["prior_total_iae_failure_seeds"])!=WAVE17_PILOT_TOTAL_FAILURE_SEEDS or tuple(w["prior_chatter_failure_seeds"])!=WAVE17_PILOT_CHATTER_FAILURE_SEEDS or tuple(w["guard_pass_seeds"])!=WAVE17_PILOT_GUARD_SEEDS:
        raise ValueError("Wave19 pilot subsets are frozen to the development replay")
    return wave17_pilot_plan()

def wave19_environment_plan():
    cfg=load_config(); w=cfg["wave19"]; seeds=w["evaluation_seeds"]
    if seeds!=list(range(316101,316121)) or len(set(seeds))!=20:
        raise ValueError("Wave19 requires exactly 20 fresh seeds 316101-316120")
    prior_seeds=set()
    for wave in ("wave15","wave16","wave17","wave18"):
        prior_seeds.update(cfg[wave].get("calibration_seeds",[])); prior_seeds.update(cfg[wave].get("evaluation_seeds",[])); prior_seeds.update(cfg[wave].get("pilot_seeds",[]))
    if prior_seeds.intersection(seeds): raise ValueError("Wave19 seeds overlap a prior wave")
    cells=[]
    for cell in cfg["wave15"]["evaluation_conditions"]:
        row=dict(cell); row["disturbance_amplitude"]=round(float(row["disturbance_amplitude"])-.063,3); cells.append(row)
    fields=("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")
    full=[tuple(c[k] for k in fields) for c in cells]
    previous=set()
    for wave in ("wave15","wave16","wave17","wave18"):
        for section in ("calibration","evaluation"):
            key=section+"_conditions"
            if key in cfg[wave]: previous.update(tuple(c[k] for k in fields) for c in cfg[wave][key])
    if len(set(full))!=20 or previous.intersection(full): raise ValueError("Wave19 full condition tuples must be unique and disjoint")
    strata=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if [strata.count(s) for s in ("noise_only","outlier_only","combined")]!=[6,6,8]: raise ValueError("Wave19 strata must be exactly 6/6/8")
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def wave20_pilot_plan():
    cfg=load_config(); w=cfg["wave20"]
    if w["pilot_seeds"]!=cfg["wave17"]["pilot_seeds"] or tuple(w["pilot_controllers"])!=(WAVE20_ID,WAVE20_TSK_ID,WAVE20_WAVE18_ABLATION_ID):
        raise ValueError("Wave20 pilot roster and seeds are frozen")
    if tuple(w["prior_total_iae_failure_seeds"])!=WAVE17_PILOT_TOTAL_FAILURE_SEEDS or tuple(w["prior_chatter_failure_seeds"])!=WAVE17_PILOT_CHATTER_FAILURE_SEEDS or tuple(w["guard_pass_seeds"])!=WAVE17_PILOT_GUARD_SEEDS:
        raise ValueError("Wave20 pilot subsets are frozen")
    return wave17_pilot_plan()

def wave20_environment_plan():
    cfg=load_config(); w=cfg["wave20"]; seeds=w["evaluation_seeds"]
    if seeds!=list(range(317101,317121)): raise ValueError("Wave20 requires exactly 20 fresh seeds 317101-317120")
    prior_seeds=set()
    for wave in ("wave15","wave16","wave17","wave18","wave19"):
        for field in ("calibration_seeds","evaluation_seeds","pilot_seeds"): prior_seeds.update(cfg[wave].get(field,[]))
    if prior_seeds.intersection(seeds): raise ValueError("Wave20 seeds overlap prior waves")
    cells=[]
    for cell in cfg["wave15"]["evaluation_conditions"]:
        row=dict(cell); row["disturbance_amplitude"]=round(float(row["disturbance_amplitude"])-.080,3); cells.append(row)
    fields=("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")
    full=[tuple(c[k] for k in fields) for c in cells]; prior=set()
    for wave in ("wave15","wave16","wave17","wave18","wave19"):
        for section in ("calibration","evaluation"):
            key=section+"_conditions"
            if key in cfg[wave]: prior.update(tuple(c[k] for k in fields) for c in cfg[wave][key])
    if len(set(full))!=20 or prior.intersection(full): raise ValueError("Wave20 cells must be unique and disjoint")
    if any(not 5<=c["delay_steps"]<=9 or not .4<=c["disturbance_amplitude"]<=1.0 for c in cells):
        raise ValueError("Wave20 cells must remain inside the frozen adverse region")
    strata=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if [strata.count(s) for s in ("noise_only","outlier_only","combined")]!=[6,6,8]: raise ValueError("Wave20 strata must be 6/6/8")
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def wave21_pilot_plan():
    cfg=load_config(); w=cfg["wave21"]
    if w["pilot_seeds"]!=cfg["wave17"]["pilot_seeds"] or tuple(w["pilot_controllers"])!=(WAVE21_ID,WAVE21_TSK_ID,WAVE21_WAVE18_ABLATION_ID):
        raise ValueError("Wave21 pilot roster/seeds are frozen for direct comparability")
    if tuple(w["prior_total_iae_failure_seeds"])!=WAVE17_PILOT_TOTAL_FAILURE_SEEDS or tuple(w["prior_chatter_failure_seeds"])!=WAVE17_PILOT_CHATTER_FAILURE_SEEDS or tuple(w["guard_pass_seeds"])!=WAVE17_PILOT_GUARD_SEEDS:
        raise ValueError("Wave21 pilot subsets are frozen")
    return wave17_pilot_plan()

def wave21_environment_plan():
    cfg=load_config(); w=cfg["wave21"]; seeds=w["evaluation_seeds"]
    if seeds!=list(range(318101,318121)): raise ValueError("Wave21 requires fresh seeds 318101-318120")
    prior_seeds=set()
    for wave in ("wave15","wave16","wave17","wave18","wave19","wave20"):
        for f in ("calibration_seeds","evaluation_seeds","pilot_seeds"): prior_seeds.update(cfg[wave].get(f,[]))
    if prior_seeds.intersection(seeds): raise ValueError("Wave21 seeds overlap prior waves")
    cells=[]
    for cell in cfg["wave15"]["evaluation_conditions"]:
        row=dict(cell); row["disturbance_amplitude"]=round(float(row["disturbance_amplitude"])-.079,3); cells.append(row)
    fields=("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")
    full=[tuple(c[k] for k in fields) for c in cells]; previous=set()
    for wave in ("wave15","wave16","wave17","wave18","wave19","wave20"):
        for section in ("calibration","evaluation"):
            key=section+"_conditions"
            if key in cfg[wave]: previous.update(tuple(c[k] for k in fields) for c in cfg[wave][key])
    if len(set(full))!=20 or previous.intersection(full): raise ValueError("Wave21 condition tuples must be unique and fresh")
    if any(not 5<=c["delay_steps"]<=9 or not .4<=c["disturbance_amplitude"]<=1.0 for c in cells): raise ValueError("Wave21 conditions outside adverse region")
    strata=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if [strata.count(s) for s in ("noise_only","outlier_only","combined")]!=[6,6,8]: raise ValueError("Wave21 strata must be 6/6/8")
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def wave22_pilot_plan():
    cfg=load_config(); w=cfg["wave22"]
    if w["pilot_seeds"]!=cfg["wave21"]["pilot_seeds"] or tuple(w["pilot_controllers"])!=(WAVE22_ID,WAVE22_TSK_ID,WAVE22_WAVE18_ABLATION_ID): raise ValueError("Wave22 pilot roster/seeds frozen")
    if tuple(w["prior_total_iae_failure_seeds"])!=WAVE17_PILOT_TOTAL_FAILURE_SEEDS or tuple(w["prior_chatter_failure_seeds"])!=WAVE17_PILOT_CHATTER_FAILURE_SEEDS or tuple(w["guard_pass_seeds"])!=WAVE17_PILOT_GUARD_SEEDS: raise ValueError("Wave22 pilot cells frozen")
    if w["alpha"]!=.75 or not w["selection_disclosure"].startswith("development-selected after offline screening of stored Wave18 pilot target traces"): raise ValueError("Wave22 alpha provenance disclosure is frozen")
    return wave17_pilot_plan()

def wave22_environment_plan():
    cfg=load_config(); w=cfg["wave22"]; seeds=w["evaluation_seeds"]
    if seeds!=list(range(319101,319121)): raise ValueError("Wave22 requires fresh seeds 319101-319120")
    prior_seeds=set()
    for wave in ("wave15","wave16","wave17","wave18","wave19","wave20","wave21"):
        for f in ("calibration_seeds","evaluation_seeds","pilot_seeds"): prior_seeds.update(cfg[wave].get(f,[]))
    if prior_seeds.intersection(seeds): raise ValueError("Wave22 seeds overlap earlier waves")
    cells=[]
    for c in cfg["wave15"]["evaluation_conditions"]:
        row=dict(c); row["disturbance_amplitude"]=round(float(row["disturbance_amplitude"])-.078,3); cells.append(row)
    fields=("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")
    full=[tuple(c[k] for k in fields) for c in cells]; prior=set()
    for wave in ("wave15","wave16","wave17","wave18","wave19","wave20","wave21"):
        for section in ("calibration","evaluation"):
            key=section+"_conditions"
            if key in cfg[wave]: prior.update(tuple(c[k] for k in fields) for c in cfg[wave][key])
    if len(set(full))!=20 or prior.intersection(full): raise ValueError("Wave22 condition tuples must be unique and new")
    if any(not 5<=c["delay_steps"]<=9 or not .4<=c["disturbance_amplitude"]<=1.0 for c in cells): raise ValueError("Wave22 conditions outside adverse bounds")
    strata=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if [strata.count(s) for s in ("noise_only","outlier_only","combined")]!=[6,6,8]: raise ValueError("Wave22 cells must have 6/6/8 strata")
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def _wave23_tuple(case):
    p=case.parameters
    return (case.delay_steps,case.disturbance_amplitude,float(p.get("sensor_noise",0)),
        float(p.get("sensor_outlier_probability",0)),float(p.get("sensor_outlier_magnitude",0)))

def _wave23_generated_prior_cells():
    """Materialize deterministic Wave11-22 plans without running or writing experiments."""
    plans=(wave11_environment_plan,wave12_calibration_plan,wave12_environment_plan,
        wave13_calibration_plan,wave13_environment_plan,wave14_calibration_plan,wave14_environment_plan,
        wave15_calibration_plan,wave15_environment_plan,wave16_calibration_plan,wave16_environment_plan,
        wave17_pilot_plan,wave17_environment_plan,wave18_pilot_plan,wave18_environment_plan,
        wave19_pilot_plan,wave19_environment_plan,wave20_pilot_plan,wave20_environment_plan,
        wave21_pilot_plan,wave21_environment_plan,wave22_pilot_plan,wave22_environment_plan)
    return {_wave23_tuple(case) for plan in plans for case in plan()}

def wave23_environment_plan():
    cfg=load_config(); w=cfg["wave23"]; seeds=w["evaluation_seeds"]
    if seeds!=list(range(320101,320121)): raise ValueError("Wave23 requires exactly 20 fresh seeds 320101-320120")
    prior_seeds=_wave15_prior_seeds(cfg)
    for wave in ("wave15","wave16","wave17","wave18","wave19","wave20","wave21","wave22"):
        for field in ("calibration_seeds","evaluation_seeds","pilot_seeds"): prior_seeds.update(cfg[wave].get(field,[]))
    if prior_seeds.intersection(seeds): raise ValueError("Wave23 seeds overlap generated Waves 11-22")
    cells=[]
    for c in cfg["wave15"]["evaluation_conditions"]:
        row=dict(c); row["disturbance_amplitude"]=round(float(row["disturbance_amplitude"])-.077,3); cells.append(row)
    fields=("delay_steps","disturbance_amplitude","sensor_noise","sensor_outlier_probability","sensor_outlier_magnitude")
    full=[tuple(c[k] for k in fields) for c in cells]; previous=set(_wave23_generated_prior_cells())
    previous.update(_wave15_prior_cells(cfg))
    for section in ("calibration","evaluation"):
        previous.update(tuple(c[k] for k in fields) for c in cfg["wave15"][section+"_conditions"])
    for wave in ("wave16","wave17","wave18","wave19","wave20","wave21","wave22"):
        for section in ("calibration","evaluation"):
            key=section+"_conditions"
            if key in cfg[wave]:
                previous.update(tuple(c[k] for k in fields) for c in (cfg[wave][key] if wave!="wave16" else _wave16_conditions(section)))
    if len(set(full))!=20 or previous.intersection(full): raise ValueError("Wave23 full condition tuples must be unique and new vs Waves 11-22")
    if any(not 5<=c["delay_steps"]<=9 or not .4<=c["disturbance_amplitude"]<=1.0 for c in cells): raise ValueError("Wave23 conditions outside frozen adverse region")
    strata=["noise_only" if c["sensor_noise"]>0 and c["sensor_outlier_probability"]==0 else "outlier_only" if c["sensor_noise"]==0 and c["sensor_outlier_probability"]>0 else "combined" for c in cells]
    if [strata.count(s) for s in ("noise_only","outlier_only","combined")]!=[6,6,8]: raise ValueError("Wave23 strata must be 6/6/8")
    return tuple(_wave9_case(seed,cell) for seed,cell in zip(seeds,cells))

def _wave15_calibration_jobs():
    jobs=[]
    for case in wave15_calibration_plan():
        jobs.extend((case,cid,1.0,0.0,False) for cid in WAVE15_CANDIDATE_IDS)
        jobs.append((case,WAVE15_TSK_ID,1.0,0.0,False))
    if len(jobs)!=36: raise ValueError("Wave15 calibration requires exactly 36 runs")
    return jobs

def _wave15_pair(candidate,reference): return _wave9_pair_gate(candidate,reference)

def rank_wave15_calibration(rows):
    cases=wave15_calibration_plan(); roster=set(WAVE15_CANDIDATE_IDS+(WAVE15_TSK_ID,))
    expected={(c.seed,cid) for c in cases for cid in roster}
    observed={(r.get("seed"),r.get("controller_id")) for r in rows}
    if len(rows)!=36 or len(observed)!=36 or observed!=expected: raise ValueError("Wave15 calibration requires exact 36 planned unique rows")
    if any(r.get("status")!="ok" for r in rows): raise ValueError("Wave15 calibration selection requires all rows status=ok")
    ranked=[]
    for cid in WAVE15_CANDIDATE_IDS:
        cand=[next(r for r in rows if r["seed"]==c.seed and r["controller_id"]==cid) for c in cases]
        refs=[next(r for r in rows if r["seed"]==c.seed and r["controller_id"]==WAVE15_TSK_ID) for c in cases]
        pairs=[_wave15_pair(a,b) for a,b in zip(cand,refs)]
        ranked.append({"controller_id":cid,"pass_count":sum(p["tradeoff_pass"] for p in pairs),
            "safe_pair_count":sum(p["no_added_violations"] and p["chatter_nonincrease"] for p in pairs),
            "median_total_iae_degradation_fraction":_median_defined(p["total_iae_degradation_fraction"] for p in pairs),
            "median_event_iae_degradation_fraction":_median_defined(p["event_iae_degradation_fraction"] for p in pairs),
            "median_tv_reduction_fraction":_median_defined(p["tv_reduction_fraction"] for p in pairs),"pairs":pairs})
    ranked.sort(key=lambda x:(-x["pass_count"],-x["safe_pair_count"],
        math.inf if x["median_total_iae_degradation_fraction"] is None else x["median_total_iae_degradation_fraction"],
        math.inf if x["median_event_iae_degradation_fraction"] is None else x["median_event_iae_degradation_fraction"],
        math.inf if x["median_tv_reduction_fraction"] is None else -x["median_tv_reduction_fraction"],x["controller_id"]))
    return {"selected":ranked[0],"ranked":ranked,
        "selection_rule":"max unchanged gate passes; max safe pairs; min median total then event IAE degradation; max median TV reduction; lexical ID"}

def run_wave15_calibration():
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool: return list(pool.map(_safe_simulate_args,_wave15_calibration_jobs()))

def _wave15_final_jobs(selected_id):
    if selected_id not in WAVE15_CANDIDATE_IDS: raise ValueError("Wave15 selected candidate outside frozen grid")
    jobs=[]
    for case in wave15_environment_plan():
        jobs.extend((case,cid,1.0,0.0,False) for cid in (selected_id,)+WAVE15_FINAL_REFERENCES)
    if len(jobs)!=80: raise ValueError("Wave15 final plan requires exactly 80 runs")
    return jobs

def run_wave15_final(selected_id):
    jobs=_wave15_final_jobs(selected_id); results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,future in enumerate(as_completed(futures),1):
            i,j=futures[future]; results.append((i,future.result()))
            print("Wave15 completed {}/80 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [row for _,row in sorted(results)]

def _wave16_calibration_jobs():
    jobs=[]
    for case in wave16_calibration_plan():
        jobs.extend((case,cid,scale,rho,rel) for cid,scale,rho,rel in WAVE16_CANDIDATES)
        jobs.append((case,WAVE16_TSK_ID,1.0,0.0,False))
    if len(jobs)!=78: raise ValueError("Wave16 calibration must contain exactly 78 runs")
    return jobs

def rank_wave16_calibration(rows):
    cases=wave16_calibration_plan(); roster=[x[0] for x in WAVE16_CANDIDATES]+[WAVE16_TSK_ID]
    expected={(c.seed,cid) for c in cases for cid in roster}
    found={(r.get("seed"),r.get("controller_id")) for r in rows}
    if len(rows)!=78 or len(found)!=78 or found!=expected or any(r.get("status")!="ok" for r in rows):
        raise ValueError("Wave16 calibration requires all 78 unique successful planned rows")
    ranked=[]
    for cid,scale,rho,reliability in WAVE16_CANDIDATES:
        cand=[next(r for r in rows if r["seed"]==c.seed and r["controller_id"]==cid) for c in cases]
        refs=[next(r for r in rows if r["seed"]==c.seed and r["controller_id"]==WAVE16_TSK_ID) for c in cases]
        pairs=[_wave9_pair_gate(a,b) for a,b in zip(cand,refs)]
        ranked.append({"controller_id":cid,"scale":scale,"rho":rho,"reliability":reliability,
            "pass_count":sum(p["tradeoff_pass"] for p in pairs),
            "safe_pair_count":sum(p["no_added_violations"] and p["chatter_nonincrease"] for p in pairs),
            "median_total_iae_degradation_fraction":_median_defined(p["total_iae_degradation_fraction"] for p in pairs),
            "median_event_iae_degradation_fraction":_median_defined(p["event_iae_degradation_fraction"] for p in pairs),
            "median_tv_reduction_fraction":_median_defined(p["tv_reduction_fraction"] for p in pairs)})
    ranked.sort(key=lambda x:(-x["pass_count"],-x["safe_pair_count"],
        math.inf if x["median_total_iae_degradation_fraction"] is None else x["median_total_iae_degradation_fraction"],
        math.inf if x["median_event_iae_degradation_fraction"] is None else x["median_event_iae_degradation_fraction"],
        math.inf if x["median_tv_reduction_fraction"] is None else -x["median_tv_reduction_fraction"],x["controller_id"]))
    return {"selected":ranked[0],"ranked":ranked}

def run_wave16_calibration():
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool: return list(pool.map(_safe_simulate_args,_wave16_calibration_jobs()))

def _wave16_final_jobs(selected):
    if selected not in [x[0] for x in WAVE16_CANDIDATES]: raise ValueError("selected mean-field candidate is unplanned")
    spec=next(x for x in WAVE16_CANDIDATES if x[0]==selected)
    jobs=[]
    for case in wave16_environment_plan():
        for cid in (selected,*WAVE16_FINAL_REFERENCES):
            parameters=(spec[1],spec[2],True) if cid==selected else (.12,.70,True) if cid==WAVE16_ORIGINAL_PFC_ID else (1.0,0.0,False)
            jobs.append((case,cid,*parameters))
    if len(jobs)!=80: raise ValueError("Wave16 evaluation must contain exactly 80 runs")
    return jobs

def run_wave16_final(selected):
    jobs=_wave16_final_jobs(selected); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result()))
            print("Wave16 completed {}/80 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [row for _,row in sorted(done)]

def _wave16_zero_active_rate(rows):
    steps=[x for r in rows for x in (r.get("wave16_diagnostics_trace") or ())]
    return {"zero_active_steps":sum(bool(x["zero_active_all_terms"]) for x in steps),
        "steps":len(steps),"rate":(sum(bool(x["zero_active_all_terms"]) for x in steps)/len(steps) if steps else None)}

def _wave16_relative_zero_active_reduction(mean_field_rate,stochastic_rate):
    if stochastic_rate is None or stochastic_rate==0 or mean_field_rate is None: return None
    return (stochastic_rate-mean_field_rate)/stochastic_rate

def rank_wave16(rows,selected):
    plan=wave16_environment_plan(); roster=(selected,*WAVE16_FINAL_REFERENCES)
    expected={(c.domain,c.regime,c.seed,cid) for c in plan for cid in roster}
    observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    if len(rows)!=80 or len(set(observed))!=80 or set(observed)!=expected or any(r.get("status")!="ok" for r in rows):
        return {"validation_complete":False,"row_count":len(rows),"primary_claims_supported":{WAVE16_TSK_ID:False,WAVE16_IT2_ID:False},"comparisons":[]}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    comparisons=[]
    for idx,ref in enumerate(WAVE16_FINAL_REFERENCES):
        pairs=[]
        for c in plan:
            a=by[(c.domain,c.regime,c.seed,selected)]; b=by[(c.domain,c.regime,c.seed,ref)]
            pairs.append({"seed":c.seed,"stratum":_wave11_stratum(c),"violation_count_difference":a["violations"]-b["violations"],**_wave9_pair_gate(a,b)})
        boot={name:_bootstrap_median_ci([p[src] for p in pairs],resamples=10000,seed=313011+idx+j*100)
            for j,(name,src) in enumerate((("median_tv_reduction_fraction","tv_reduction_fraction"),
                ("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
                ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),
                ("median_violation_count_difference","violation_count_difference")))}
        n=sum(p["tradeoff_pass"] for p in pairs)
        comparisons.append({"comparator":ref,"pass_count":n,"claim_supported":bool(ref in (WAVE16_TSK_ID,WAVE16_IT2_ID) and n>=15),
            "stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s) for s in ("noise_only","outlier_only","combined")},
            "failure_reasons":analyze_wave12_tsk_gate_failures(pairs),"bootstrap":boot,"pairs":pairs})
    meanrows=[by[(c.domain,c.regime,c.seed,selected)] for c in plan]
    pfcrows=[by[(c.domain,c.regime,c.seed,WAVE16_ORIGINAL_PFC_ID)] for c in plan]
    mf_rate=_wave16_zero_active_rate(meanrows); pfc_rate=_wave15_zero_active_rate(pfcrows)
    relative=_wave16_relative_zero_active_reduction(mf_rate["rate"],pfc_rate["rate"])
    return {"validation_complete":True,"row_count":80,"primary_claims_supported":{c["comparator"]:c["claim_supported"] for c in comparisons if c["comparator"] in (WAVE16_TSK_ID,WAVE16_IT2_ID)},
        "comparisons":comparisons,"zero_active_endpoint":{"mean_field":mf_rate,"original_stochastic_pfc":pfc_rate,
            "relative_reduction":relative,"at_least_50_percent_reduction":None if relative is None else relative>=.5},
        "coverage_projection_rate":sum(bool(x.get("coverage_projection",{}).get("applied")) for r in meanrows for x in (r.get("wave16_diagnostics_trace") or ()))/(HORIZON*len(meanrows))}

def _wave15_zero_active_rate(rows):
    steps=[x for r in rows for x in (r.get("wave16_original_pfc_trace") or ())]
    flags=[x.get("zero_active_all_terms") for x in steps if "zero_active_all_terms" in x]
    return {"zero_active_steps":sum(bool(x) for x in flags),"steps":len(flags),
        "rate":sum(bool(x) for x in flags)/len(flags) if flags else None}

def write_wave16_summary(rows,calibration,selection):
    import time
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    (OUTPUT_DIR/"wave16_raw.csv").write_text("",encoding="utf-8")
    if rows:
        # Failures can occur before a controller has populated its trace fields.
        # Use one stable schema for the complete mixed-status result set.
        fieldnames=list(dict.fromkeys(key for row in rows for key in row))
        with (OUTPUT_DIR/"wave16_raw.csv").open("w",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=fieldnames); writer.writeheader(); writer.writerows(rows)
    selected=selection["selected"]["controller_id"]; ranking=rank_wave16(rows,selected)
    payload={"selection":selection,"calibration_rows":calibration,"ranking":ranking,"raw_row_count":len(rows),
        "bootstrap":{"resamples":10000,"seed":313011,"confidence":.95},"plots":None,"runtime_report_only":None}
    if ranking["validation_complete"]:
        comparisons=ranking["comparisons"]
        colors={WAVE16_TSK_ID:"#1f77b4",WAVE16_IT2_ID:"#e67e22",WAVE16_ORIGINAL_PFC_ID:"#888888"}
        def fmt_metric(value):
            return "undefined" if value is None else f"{value:.3f}"
        body='<text x="500" y="540" text-anchor="middle">TV reduction (%)</text><text transform="translate(24,280) rotate(-90)">Total IAE degradation (%)</text>'
        undefined_pair_count=sum(pair["tv_reduction_fraction"] is None or pair["total_iae_degradation_fraction"] is None
            for comp in comparisons for pair in comp["pairs"])
        body+=f'<text x="500" y="74" text-anchor="middle" font-size="11">Undefined TV and/or total IAE: {undefined_pair_count} pair(s) omitted from numeric plot</text>'
        for c in comparisons:
            comparator_index=list(colors).index(c["comparator"])
            for pair in c["pairs"]:
                tv=pair["tv_reduction_fraction"]; total=pair["total_iae_degradation_fraction"]
                if tv is None or total is None:
                    continue
                x=100+max(0,min(1,(tv+.5)/2))*800+(comparator_index-1)*4
                y=90+max(0,min(1,(.5-total)/1))*390
                body+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[c["comparator"]]}"><title>{c["comparator"]} seed={pair["seed"]} TV={fmt_metric(tv)} eventIAE={fmt_metric(pair["event_iae_degradation_fraction"])} totalIAE={fmt_metric(total)}</title></circle>'
        for i,(cid,color) in enumerate(colors.items()):
            x=130+i*285
            body+=f'<circle cx="{x}" cy="52" r="5" fill="{color}"/><text class="comparator-legend" x="{x+10}" y="56" font-size="11">{cid}</text>'
        for frac in (0,.25,.5,.75,1):
            x=100+frac*800; y=90+frac*390
            body+=f'<text x="{x}" y="510" text-anchor="middle" font-size="10">{int(-50+frac*200)}</text><text x="84" y="{y+3}" text-anchor="end" font-size="10">{int(50-frac*100)}</text>'
        body+='<line x1="90" y1="480" x2="930" y2="480" class="axis"/><line x1="90" y1="90" x2="90" y2="480" class="axis"/>'
        _write_wave11_svg(OUTPUT_DIR/"wave16_paired_effect.svg","Wave16 deterministic mean-field PFC paired effects",body)
        body='<text x="500" y="535" text-anchor="middle">Evaluation condition</text><text transform="translate(24,280) rotate(-90)">Gate result</text>'
        for i,(cid,color) in enumerate(colors.items()):
            x=130+i*285
            body+=f'<circle cx="{x}" cy="52" r="5" fill="none" stroke="{color}"/><text class="comparator-legend" x="{x+10}" y="56" font-size="11">{cid}</text>'
        body+='<line x1="90" y1="460" x2="930" y2="460" class="axis"/><line x1="90" y1="100" x2="90" y2="460" class="axis"/>'
        body+='<line x1="85" y1="150" x2="90" y2="150" class="axis"/><line x1="85" y1="410" x2="90" y2="410" class="axis"/>'
        body+='<text x="80" y="154" text-anchor="end" font-size="11">Pass</text><text x="80" y="414" text-anchor="end" font-size="11">Fail</text>'
        for c in comparisons:
            for i,pair in enumerate(c["pairs"]):
                comparator_index=list(colors).index(c["comparator"])
                x=110+i*40+(comparator_index-1)*7; y=150 if pair["tradeoff_pass"] else 410; color=colors[c["comparator"]]
                body+=f'<circle cx="{x}" cy="{y}" r="5" fill="{"#239b56" if pair["tradeoff_pass"] else "#cb4335"}" stroke="{color}"><title>{c["comparator"]} seed={pair["seed"]} TV={fmt_metric(pair["tv_reduction_fraction"])} eventIAE={fmt_metric(pair["event_iae_degradation_fraction"])} totalIAE={fmt_metric(pair["total_iae_degradation_fraction"])}</title></circle>'
        for i,pair in enumerate(comparisons[0]["pairs"]):
            x=110+i*40
            body+=f'<text x="{x}" y="480" text-anchor="middle" font-size="8">{pair["seed"]}</text>'
        _write_wave11_svg(OUTPUT_DIR/"wave16_condition_effects.svg","Wave16 per-condition paired gate and effects",body)
        payload["plots"]=[str(OUTPUT_DIR/"wave16_paired_effect.svg"),str(OUTPUT_DIR/"wave16_condition_effects.svg")]
        try:
            observations=((.2,.01,-.02),(.05,-.03,.01),(-.1,.04,-.02))
            specs={selected:lambda:MeanFieldPFCSearchController(selection["selected"]["scale"],selection["selected"]["rho"],True),
                WAVE16_ORIGINAL_PFC_ID:lambda:PFCSearchController(314123,.12,.70,True),
                WAVE16_TSK_ID:lambda:Wave12FuzzyController(WAVE16_TSK_ID),
                WAVE16_IT2_ID:lambda:Wave12FuzzyController(WAVE16_IT2_ID)}
            bench={}
            for cid,factory in specs.items():
                ctrl=factory();
                for _ in range(5):
                    for obs in observations: ctrl.command(obs)
                samples=[]
                for _ in range(20):
                    for obs in observations:
                        start=time.perf_counter_ns(); ctrl.command(obs); samples.append(time.perf_counter_ns()-start)
                xs=sorted(samples); bench[cid]={"warmup_calls":15,"timed_calls":60,
                    "median_microseconds_per_call":_median_defined(xs)/1000,
                    "p95_microseconds_per_call":xs[math.ceil(.95*len(xs))-1]/1000,
                    "scope":"report-only command compute; initialization excluded; not part of gate"}
            payload["runtime_report_only"]={"status":"ok","controllers":bench}
        except Exception as exc:
            payload["runtime_report_only"]={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc)}
    with (OUTPUT_DIR/"wave16_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=("comparator","pass_count","claim_supported","median_tv_reduction_fraction","median_event_iae_degradation_fraction","median_total_iae_degradation_fraction","noise_only_passes","outlier_only_passes","combined_passes")
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for c in ranking.get("comparisons",[]):
            b=c["bootstrap"]; writer.writerow({"comparator":c["comparator"],"pass_count":c["pass_count"],"claim_supported":c["claim_supported"],
                "median_tv_reduction_fraction":b["median_tv_reduction_fraction"]["median"],
                "median_event_iae_degradation_fraction":b["median_event_iae_degradation_fraction"]["median"],
                "median_total_iae_degradation_fraction":b["median_total_iae_degradation_fraction"]["median"],**{s+"_passes":c["stratum_pass_counts"][s] for s in ("noise_only","outlier_only","combined")}})
    (OUTPUT_DIR/"wave16_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def _wave17_pilot_jobs():
    cfg=load_config(); roster=tuple(cfg["wave17"]["pilot_controllers"])
    if roster!=(WAVE17_ID,WAVE17_TSK_ID,WAVE17_SELECTED_TERM_ID):
        raise ValueError("Wave17 pilot controller roster is frozen")
    jobs=[(case,cid,1.0,0.0,True) for case in wave17_pilot_plan() for cid in roster]
    if len(jobs)!=36: raise ValueError("Wave17 development replay must contain exactly 36 runs")
    return jobs

def _wave17_final_jobs():
    cfg=load_config(); roster=tuple(cfg["wave17"]["evaluation_controllers"])
    expected=(WAVE17_ID,WAVE17_TSK_ID,WAVE17_IT2_ID,WAVE17_SELECTED_TERM_ID)
    if roster!=expected: raise ValueError("Wave17 final controller roster is frozen")
    jobs=[(case,cid,1.0,0.0,True) for case in wave17_environment_plan() for cid in roster]
    if len(jobs)!=80: raise ValueError("Wave17 final evaluation must contain exactly 80 runs")
    return jobs

def run_wave17_pilot():
    jobs=_wave17_pilot_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result()))
            print("Wave17 pilot completed {}/36 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [row for _,row in sorted(done)]

def run_wave17_final(pilot_decision):
    if not isinstance(pilot_decision,dict) or not pilot_decision.get("validation_complete") or not pilot_decision.get("proceed"):
        raise ValueError("Wave17 final evaluation is locked until every preregistered pilot criterion passes")
    jobs=_wave17_final_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result()))
            print("Wave17 final completed {}/80 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [row for _,row in sorted(done)]

def rank_wave17_pilot(rows):
    cases=wave17_pilot_plan(); roster=(WAVE17_ID,WAVE17_TSK_ID,WAVE17_SELECTED_TERM_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in cases for cid in roster}
    observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    complete=(len(rows)==36 and len(set(observed))==36 and set(observed)==expected
        and all(r.get("status")=="ok" for r in rows))
    if not complete:
        return {"validation_complete":False,"row_count":len(rows),"proceed":False,
            "failure_reasons":["pilot requires exact 36 unique successful planned rows"],"criteria":{}}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    pairs=[]
    for case in cases:
        candidate=by[(case.domain,case.regime,case.seed,WAVE17_ID)]
        reference=by[(case.domain,case.regime,case.seed,WAVE17_TSK_ID)]
        pairs.append({"seed":case.seed,"stratum":_wave11_stratum(case),
            "total_iae_degradation_fraction":_relative_degradation(candidate["total_iae_normalized"],reference["total_iae_normalized"]),
            "tv_reduction_fraction":None if reference["command_total_variation"]<=0 else
                (reference["command_total_variation"]-candidate["command_total_variation"])/reference["command_total_variation"],
            "chatter_nonincrease":candidate["command_chatter_count"]<=reference["command_chatter_count"],
            "no_added_violations":candidate["violations"]<=reference["violations"]})
    total_failures=[p for p in pairs if p["seed"] in WAVE17_PILOT_TOTAL_FAILURE_SEEDS]
    chatter_failures=[p for p in pairs if p["seed"] in WAVE17_PILOT_CHATTER_FAILURE_SEEDS]
    total_failure_pass=sum(p["total_iae_degradation_fraction"] is not None and p["total_iae_degradation_fraction"]<=.10 for p in total_failures)
    chatter_pass=sum(p["chatter_nonincrease"] for p in chatter_failures)
    no_violations=all(p["no_added_violations"] for p in pairs)
    tv_pass=sum(p["tv_reduction_fraction"] is not None and p["tv_reduction_fraction"]>=.20 for p in pairs)
    total_degradations=[p["total_iae_degradation_fraction"] for p in pairs]
    median_total=_median_defined(total_degradations) if all(x is not None for x in total_degradations) else None
    criteria={
        "prior_total_iae_failures":{"observed":total_failure_pass,"required":4,"pass":total_failure_pass>=4},
        "prior_chatter_failures":{"observed":chatter_pass,"required":2,"pass":chatter_pass>=2},
        "no_added_violations_all_12":{"observed":no_violations,"required":True,"pass":no_violations},
        "tv_reduction_ge_20pct":{"observed":tv_pass,"required":10,"pass":tv_pass>=10},
        "median_total_iae_degradation":{"observed":median_total,"required_max":.10,"pass":median_total is not None and median_total<=.10},
    }
    failed=[name for name,item in criteria.items() if not item["pass"]]
    return {"validation_complete":True,"row_count":36,"proceed":not failed,"criteria":criteria,
        "failure_reasons":failed,"median_total_iae_degradation_fraction":median_total,"pairs":pairs,
        "selection_firewall":"fixed all-bank candidate; pilot is pass/stop only and does not tune or select parameters"}

def rank_wave17(rows):
    cases=wave17_environment_plan(); selected=WAVE17_ID
    roster=(WAVE17_ID,WAVE17_TSK_ID,WAVE17_IT2_ID,WAVE17_SELECTED_TERM_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in cases for cid in roster}
    observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    if len(rows)!=80 or len(set(observed))!=80 or set(observed)!=expected or any(r.get("status")!="ok" for r in rows):
        return {"validation_complete":False,"row_count":len(rows),"primary_claim_supported":False,
            "primary_comparator":WAVE17_TSK_ID,"comparisons":[]}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    comparisons=[]
    for idx,ref in enumerate((WAVE17_TSK_ID,WAVE17_IT2_ID,WAVE17_SELECTED_TERM_ID)):
        pairs=[]
        for case in cases:
            cand=by[(case.domain,case.regime,case.seed,selected)]; base=by[(case.domain,case.regime,case.seed,ref)]
            pairs.append({"seed":case.seed,"stratum":_wave11_stratum(case),
                "violation_count_difference":cand["violations"]-base["violations"],**_wave9_pair_gate(cand,base)})
        boot={name:_bootstrap_median_ci([p[src] for p in pairs],resamples=10000,seed=314111+idx+j*100)
            for j,(name,src) in enumerate((("median_tv_reduction_fraction","tv_reduction_fraction"),
                ("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
                ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),
                ("median_violation_count_difference","violation_count_difference")))}
        passes=sum(p["tradeoff_pass"] for p in pairs)
        comparisons.append({"comparator":ref,"pass_count":passes,"claim_supported":ref==WAVE17_TSK_ID and passes>=15,
            "primary":ref==WAVE17_TSK_ID,
            "stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s) for s in ("noise_only","outlier_only","combined")},
            "failure_reasons":analyze_wave12_tsk_gate_failures(pairs),"bootstrap":boot,"pairs":pairs})
    return {"validation_complete":True,"row_count":80,"primary_comparator":WAVE17_TSK_ID,
        "primary_claim_supported":comparisons[0]["claim_supported"],"comparisons":comparisons}

def _wave17_raw_csv(path,rows,empty_fields=None):
    if not rows and not empty_fields:
        path.write_text("",encoding="utf-8"); return
    fields=list(dict.fromkeys(key for row in rows for key in row)) if rows else list(empty_fields)
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows(rows)

def write_wave17_pilot_artifacts(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    raw_fields=("domain","regime","seed","controller_id","status","error_type","error_message",
        "total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave17_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave17_pilot_raw.csv",rows,raw_fields)
    (OUTPUT_DIR/"wave17_pilot_raw.json").write_text(json.dumps(rows,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    decision=rank_wave17_pilot(rows)
    summary_rows=[]
    for pair in decision.get("pairs",[]):
        summary_rows.append({"seed":pair["seed"],"stratum":pair["stratum"],
            "total_iae_degradation_fraction":pair["total_iae_degradation_fraction"],
            "tv_reduction_fraction":pair["tv_reduction_fraction"],
            "chatter_nonincrease":pair["chatter_nonincrease"],"no_added_violations":pair["no_added_violations"]})
    _wave17_raw_csv(OUTPUT_DIR/"wave17_pilot_summary.csv",summary_rows,
        ("seed","stratum","total_iae_degradation_fraction","tv_reduction_fraction","chatter_nonincrease","no_added_violations"))
    payload={"pilot_decision":decision,"raw_row_count":len(rows),"max_runs":116,
        "final_evaluation_authorized_by_rule":bool(decision.get("proceed"))}
    (OUTPUT_DIR/"wave17_pilot_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def write_wave17_summary(rows,pilot_decision):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    raw_fields=("domain","regime","seed","controller_id","status","error_type","error_message",
        "total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave17_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave17_raw.csv",rows,raw_fields)
    ranking=rank_wave17(rows)
    payload={"pilot_decision":pilot_decision,"ranking":ranking,"raw_row_count":len(rows),
        "bootstrap":{"resamples":10000,"seed":314111,"confidence":.95},"runtime_report_only":None,"plots":None}
    if ranking["validation_complete"]:
        comparisons=ranking["comparisons"]
        colors={WAVE17_TSK_ID:"#1f77b4",WAVE17_IT2_ID:"#e67e22",WAVE17_SELECTED_TERM_ID:"#888888"}
        fmt=lambda value:"undefined" if value is None else f"{value:.3f}"
        paired='<text x="500" y="540" text-anchor="middle">TV reduction (%)</text><text transform="translate(24,280) rotate(-90)">Total IAE degradation (%)</text>'
        undefined_count=sum(p["tv_reduction_fraction"] is None or p["total_iae_degradation_fraction"] is None
            for comp in comparisons for p in comp["pairs"])
        paired+=f'<text x="500" y="74" text-anchor="middle" font-size="11">Undefined TV and/or total IAE: {undefined_count} pair(s) omitted</text>'
        for comp in comparisons:
            offset=(list(colors).index(comp["comparator"])-1)*4
            for pair in comp["pairs"]:
                tv=pair["tv_reduction_fraction"]; total=pair["total_iae_degradation_fraction"]
                if tv is None or total is None: continue
                x=100+max(0,min(1,(tv+.5)/2))*800+offset; y=90+max(0,min(1,(.5-total)))*390
                paired+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[comp["comparator"]]}"><title>{comp["comparator"]} seed={pair["seed"]} TV={fmt(tv)} eventIAE={fmt(pair["event_iae_degradation_fraction"])} totalIAE={fmt(total)}</title></circle>'
        for i,(cid,color) in enumerate(colors.items()):
            x=130+i*285; paired+=f'<circle cx="{x}" cy="52" r="5" fill="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'
        for frac in (0,.25,.5,.75,1):
            x=100+frac*800; y=90+frac*390
            paired+=f'<text x="{x}" y="510" text-anchor="middle" font-size="10">{int(-50+frac*200)}</text><text x="84" y="{y+3}" text-anchor="end" font-size="10">{int(50-frac*100)}</text>'
        paired+='<line x1="90" y1="480" x2="930" y2="480" class="axis"/><line x1="90" y1="90" x2="90" y2="480" class="axis"/>'
        condition='<text x="500" y="535" text-anchor="middle">Evaluation condition</text><text transform="translate(24,280) rotate(-90)">Gate result</text>'
        for i,(cid,color) in enumerate(colors.items()):
            x=130+i*285; condition+=f'<circle cx="{x}" cy="52" r="5" fill="none" stroke="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'
        condition+='<line x1="90" y1="460" x2="930" y2="460" class="axis"/><line x1="90" y1="100" x2="90" y2="460" class="axis"/>'
        condition+='<line x1="85" y1="130" x2="90" y2="130" class="axis"/><line x1="85" y1="390" x2="90" y2="390" class="axis"/>'
        condition+='<text x="80" y="134" text-anchor="end" font-size="11">Pass</text><text x="80" y="394" text-anchor="end" font-size="11">Fail</text>'
        for comp in comparisons:
            ci=list(colors).index(comp["comparator"])
            for i,pair in enumerate(comp["pairs"]):
                x=110+i*40+(ci-1)*7; y=130 if pair["tradeoff_pass"] else 390; color=colors[comp["comparator"]]
                condition+=f'<circle cx="{x}" cy="{y}" r="5" fill="{"#239b56" if pair["tradeoff_pass"] else "#cb4335"}" stroke="{color}"><title>{comp["comparator"]} seed={pair["seed"]} TV={fmt(pair["tv_reduction_fraction"])} eventIAE={fmt(pair["event_iae_degradation_fraction"])} totalIAE={fmt(pair["total_iae_degradation_fraction"])}</title></circle>'
        for i,pair in enumerate(comparisons[0]["pairs"]): condition+=f'<text x="{110+i*40}" y="480" text-anchor="middle" font-size="8">{pair["seed"]}</text>'
        _write_wave11_svg(OUTPUT_DIR/"wave17_paired_effect.svg","Wave17 all-bank MF paired effects",paired)
        _write_wave11_svg(OUTPUT_DIR/"wave17_condition_effects.svg","Wave17 per-condition primary and secondary gates",condition)
        payload["plots"]=[str(OUTPUT_DIR/"wave17_paired_effect.svg"),str(OUTPUT_DIR/"wave17_condition_effects.svg")]
        try:
            observations=((.2,.01,-.02),(.05,-.03,.01),(-.1,.04,-.02))
            specs={WAVE17_ID:MeanFieldAllBankPFCController,
                WAVE17_TSK_ID:lambda:Wave12FuzzyController(WAVE17_TSK_ID),
                WAVE17_IT2_ID:lambda:Wave12FuzzyController(WAVE17_IT2_ID),
                WAVE17_SELECTED_TERM_ID:lambda:MeanFieldPFCSearchController(.08,0.,True)}
            bench={}
            for cid,factory in specs.items():
                ctrl=factory()
                for _ in range(5):
                    for obs in observations: ctrl.command(obs)
                samples=[]
                for _ in range(20):
                    for obs in observations:
                        start=time.perf_counter_ns(); ctrl.command(obs); samples.append(time.perf_counter_ns()-start)
                xs=sorted(samples); bench[cid]={"warmup_calls":15,"timed_calls":60,
                    "median_microseconds_per_call":_median_defined(xs)/1000,
                    "p95_microseconds_per_call":xs[math.ceil(.95*len(xs))-1]/1000}
            payload["runtime_report_only"]={"status":"ok","controllers":bench,
                "scope":"report-only command runtime; initialization excluded; not used by pilot or evaluation gate"}
        except Exception as exc:
            payload["runtime_report_only"]={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc),
                "scope":"report-only command runtime; not used by pilot or evaluation gate"}
    _wave17_raw_csv(OUTPUT_DIR/"wave17_summary.csv",[
        {"comparator":c["comparator"],"primary":c["primary"],"pass_count":c["pass_count"],"claim_supported":c["claim_supported"],
            "median_tv_reduction_fraction":c["bootstrap"]["median_tv_reduction_fraction"]["median"],
            "median_total_iae_degradation_fraction":c["bootstrap"]["median_total_iae_degradation_fraction"]["median"]}
        for c in ranking.get("comparisons",[])],
        ("comparator","primary","pass_count","claim_supported","median_tv_reduction_fraction","median_total_iae_degradation_fraction"))
    (OUTPUT_DIR/"wave17_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def _wave18_pilot_jobs():
    jobs=[(case,cid,1.0,0.0,True) for case in wave18_pilot_plan()
        for cid in (WAVE18_ID,WAVE18_TSK_ID,WAVE18_WAVE17_ABLATION_ID)]
    if len(jobs)!=36: raise ValueError("Wave18 pilot must contain exactly 36 runs")
    return jobs

def _wave18_final_jobs():
    cfg=load_config(); roster=tuple(cfg["wave18"]["evaluation_controllers"])
    expected=(WAVE18_ID,WAVE18_TSK_ID,WAVE18_IT2_ID,WAVE18_WAVE17_ABLATION_ID)
    if roster!=expected: raise ValueError("Wave18 final controller roster is frozen")
    jobs=[(case,cid,1.0,0.0,True) for case in wave18_environment_plan() for cid in roster]
    if len(jobs)!=80: raise ValueError("Wave18 final evaluation must contain exactly 80 runs")
    return jobs

def run_wave18_pilot():
    jobs=_wave18_pilot_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result()))
            print("Wave18 pilot completed {}/36 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [row for _,row in sorted(done)]

def run_wave18_final(pilot_decision):
    if not isinstance(pilot_decision,dict) or not pilot_decision.get("validation_complete") or not pilot_decision.get("proceed"):
        raise ValueError("Wave18 final evaluation is locked until every preregistered pilot criterion passes")
    jobs=_wave18_final_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result()))
            print("Wave18 final completed {}/80 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [row for _,row in sorted(done)]

def _wave19_pilot_jobs():
    jobs=[(case,cid,1.0,0.0,True) for case in wave19_pilot_plan() for cid in (WAVE19_ID,WAVE19_TSK_ID,WAVE19_WAVE18_ABLATION_ID)]
    if len(jobs)!=36: raise ValueError("Wave19 pilot must contain 36 runs")
    return jobs

def _wave19_final_jobs():
    roster=tuple(load_config()["wave19"]["evaluation_controllers"])
    if roster!=(WAVE19_ID,WAVE19_TSK_ID,WAVE19_IT2_ID,WAVE19_WAVE18_ABLATION_ID): raise ValueError("Wave19 final roster is frozen")
    jobs=[(case,cid,1.0,0.0,True) for case in wave19_environment_plan() for cid in roster]
    if len(jobs)!=80: raise ValueError("Wave19 final evaluation must contain 80 runs")
    return jobs

def run_wave19_pilot():
    jobs=_wave19_pilot_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result())); print("Wave19 pilot completed {}/36 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [row for _,row in sorted(done)]

def run_wave19_final(pilot_decision):
    if not isinstance(pilot_decision,dict) or not pilot_decision.get("validation_complete") or not pilot_decision.get("proceed"):
        raise ValueError("Wave19 final evaluation is locked until every preregistered pilot criterion passes")
    jobs=_wave19_final_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result())); print("Wave19 final completed {}/80 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [row for _,row in sorted(done)]

def rank_wave19_pilot(rows):
    cases=wave19_pilot_plan(); roster=(WAVE19_ID,WAVE19_TSK_ID,WAVE19_WAVE18_ABLATION_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in cases for cid in roster}; observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    if len(rows)!=36 or len(set(observed))!=36 or set(observed)!=expected or any(r.get("status")!="ok" for r in rows):
        return {"validation_complete":False,"row_count":len(rows),"proceed":False,"failure_reasons":["pilot requires exact 36 unique successful planned rows"],"criteria":{}}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}; pairs=[]
    for case in cases:
        cand=by[(case.domain,case.regime,case.seed,WAVE19_ID)]; base=by[(case.domain,case.regime,case.seed,WAVE19_TSK_ID)]
        pairs.append({"seed":case.seed,"stratum":_wave11_stratum(case),
            "total_iae_degradation_fraction":_relative_degradation(cand["total_iae_normalized"],base["total_iae_normalized"]),
            "tv_reduction_fraction":None if base["command_total_variation"]<=0 else (base["command_total_variation"]-cand["command_total_variation"])/base["command_total_variation"],
            "chatter_nonincrease":cand["command_chatter_count"]<=base["command_chatter_count"],"no_added_violations":cand["violations"]<=base["violations"]})
    total=[p for p in pairs if p["seed"] in WAVE17_PILOT_TOTAL_FAILURE_SEEDS]; chatter=[p for p in pairs if p["seed"] in WAVE17_PILOT_CHATTER_FAILURE_SEEDS]
    tp=sum(p["total_iae_degradation_fraction"] is not None and p["total_iae_degradation_fraction"]<=.10 for p in total); cp=sum(p["chatter_nonincrease"] for p in chatter)
    nv=all(p["no_added_violations"] for p in pairs); tv=sum(p["tv_reduction_fraction"] is not None and p["tv_reduction_fraction"]>=.20 for p in pairs)
    ds=[p["total_iae_degradation_fraction"] for p in pairs]; med=_median_defined(ds) if all(x is not None for x in ds) else None
    criteria={"prior_total_iae_failures":{"observed":tp,"required":4,"pass":tp>=4},"prior_chatter_failures":{"observed":cp,"required":2,"pass":cp>=2},
        "no_added_violations_all_12":{"observed":nv,"required":True,"pass":nv},"tv_reduction_ge_20pct":{"observed":tv,"required":10,"pass":tv>=10},
        "median_total_iae_degradation":{"observed":med,"required_max":.10,"pass":med is not None and med<=.10}}
    failed=[k for k,v in criteria.items() if not v["pass"]]
    return {"validation_complete":True,"row_count":36,"proceed":not failed,"criteria":criteria,"failure_reasons":failed,
        "median_total_iae_degradation_fraction":med,"pairs":pairs,"selection_firewall":"fixed rho=0.35 candidate; pass/stop only, no parameter tuning"}

def rank_wave19(rows):
    cases=wave19_environment_plan(); roster=(WAVE19_ID,WAVE19_TSK_ID,WAVE19_IT2_ID,WAVE19_WAVE18_ABLATION_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in cases for cid in roster}; observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    if len(rows)!=80 or len(set(observed))!=80 or set(observed)!=expected or any(r.get("status")!="ok" for r in rows):
        return {"validation_complete":False,"row_count":len(rows),"primary_claim_supported":False,"primary_comparator":WAVE19_TSK_ID,"comparisons":[]}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}; comparisons=[]
    for idx,ref in enumerate((WAVE19_TSK_ID,WAVE19_IT2_ID,WAVE19_WAVE18_ABLATION_ID)):
        pairs=[]
        for case in cases:
            cand=by[(case.domain,case.regime,case.seed,WAVE19_ID)]; base=by[(case.domain,case.regime,case.seed,ref)]
            pairs.append({"seed":case.seed,"stratum":_wave11_stratum(case),"violation_count_difference":cand["violations"]-base["violations"],**_wave9_pair_gate(cand,base)})
        boot={name:_bootstrap_median_ci([p[src] for p in pairs],resamples=10000,seed=316111+idx+j*100) for j,(name,src) in enumerate((
            ("median_tv_reduction_fraction","tv_reduction_fraction"),("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
            ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),("median_violation_count_difference","violation_count_difference")))}
        passes=sum(p["tradeoff_pass"] for p in pairs)
        comparisons.append({"comparator":ref,"pass_count":passes,"claim_supported":ref==WAVE19_TSK_ID and passes>=15,"primary":ref==WAVE19_TSK_ID,
            "stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s) for s in ("noise_only","outlier_only","combined")},
            "failure_reasons":analyze_wave12_tsk_gate_failures(pairs),"bootstrap":boot,"pairs":pairs})
    return {"validation_complete":True,"row_count":80,"primary_comparator":WAVE19_TSK_ID,"primary_claim_supported":comparisons[0]["claim_supported"],"comparisons":comparisons}

def _wave20_pilot_jobs():
    jobs=[(c,cid,1.0,0.0,True) for c in wave20_pilot_plan() for cid in (WAVE20_ID,WAVE20_TSK_ID,WAVE20_WAVE18_ABLATION_ID)]
    if len(jobs)!=36: raise ValueError("Wave20 pilot must contain 36 runs")
    return jobs

def _wave20_final_jobs():
    roster=tuple(load_config()["wave20"]["evaluation_controllers"])
    if roster!=(WAVE20_ID,WAVE20_TSK_ID,WAVE20_IT2_ID,WAVE20_WAVE18_ABLATION_ID): raise ValueError("Wave20 final roster is frozen")
    jobs=[(c,cid,1.0,0.0,True) for c in wave20_environment_plan() for cid in roster]
    if len(jobs)!=80: raise ValueError("Wave20 final evaluation must contain 80 runs")
    return jobs

def run_wave20_pilot():
    jobs=_wave20_pilot_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result())); print("Wave20 pilot completed {}/36 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [r for _,r in sorted(done)]

def run_wave20_final(pilot_decision):
    if not isinstance(pilot_decision,dict) or not pilot_decision.get("validation_complete") or not pilot_decision.get("proceed"):
        raise ValueError("Wave20 final evaluation locked until all pilot criteria pass")
    jobs=_wave20_final_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result())); print("Wave20 final completed {}/80 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [r for _,r in sorted(done)]

def rank_wave20_pilot(rows):
    cases=wave20_pilot_plan(); roster=(WAVE20_ID,WAVE20_TSK_ID,WAVE20_WAVE18_ABLATION_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in cases for cid in roster}; observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    if len(rows)!=36 or len(set(observed))!=36 or set(observed)!=expected or any(r.get("status")!="ok" for r in rows):
        return {"validation_complete":False,"row_count":len(rows),"proceed":False,"failure_reasons":["pilot requires exact 36 unique successful planned rows"],"criteria":{}}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}; pairs=[]
    for c in cases:
        a=by[(c.domain,c.regime,c.seed,WAVE20_ID)]; b=by[(c.domain,c.regime,c.seed,WAVE20_TSK_ID)]
        pairs.append({"seed":c.seed,"stratum":_wave11_stratum(c),"total_iae_degradation_fraction":_relative_degradation(a["total_iae_normalized"],b["total_iae_normalized"]),
            "tv_reduction_fraction":None if b["command_total_variation"]<=0 else (b["command_total_variation"]-a["command_total_variation"])/b["command_total_variation"],
            "chatter_nonincrease":a["command_chatter_count"]<=b["command_chatter_count"],"no_added_violations":a["violations"]<=b["violations"]})
    iae=[p for p in pairs if p["seed"] in WAVE17_PILOT_TOTAL_FAILURE_SEEDS]; chat=[p for p in pairs if p["seed"] in WAVE17_PILOT_CHATTER_FAILURE_SEEDS]
    ip=sum(p["total_iae_degradation_fraction"] is not None and p["total_iae_degradation_fraction"]<=.1 for p in iae); cp=sum(p["chatter_nonincrease"] for p in chat)
    no_v=all(p["no_added_violations"] for p in pairs); tv=sum(p["tv_reduction_fraction"] is not None and p["tv_reduction_fraction"]>=.2 for p in pairs)
    vals=[p["total_iae_degradation_fraction"] for p in pairs]; med=_median_defined(vals) if all(x is not None for x in vals) else None
    criteria={"prior_total_iae_failures":{"observed":ip,"required":4,"pass":ip>=4},"prior_chatter_failures":{"observed":cp,"required":2,"pass":cp>=2},
        "no_added_violations_all_12":{"observed":no_v,"required":True,"pass":no_v},"tv_reduction_ge_20pct":{"observed":tv,"required":10,"pass":tv>=10},
        "median_total_iae_degradation":{"observed":med,"required_max":.1,"pass":med is not None and med<=.1}}
    failed=[k for k,v in criteria.items() if not v["pass"]]
    return {"validation_complete":True,"row_count":36,"proceed":not failed,"criteria":criteria,"failure_reasons":failed,"pairs":pairs,
        "median_total_iae_degradation_fraction":med,"selection_firewall":"fixed source-derived play operator; pilot pass/stop only"}

def rank_wave20(rows):
    cases=wave20_environment_plan(); roster=(WAVE20_ID,WAVE20_TSK_ID,WAVE20_IT2_ID,WAVE20_WAVE18_ABLATION_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in cases for cid in roster}; observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    if len(rows)!=80 or len(set(observed))!=80 or set(observed)!=expected or any(r.get("status")!="ok" for r in rows):
        return {"validation_complete":False,"row_count":len(rows),"primary_claim_supported":False,"primary_comparator":WAVE20_TSK_ID,"comparisons":[]}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}; comparisons=[]
    for idx,ref in enumerate((WAVE20_TSK_ID,WAVE20_IT2_ID,WAVE20_WAVE18_ABLATION_ID)):
        pairs=[]
        for c in cases:
            a=by[(c.domain,c.regime,c.seed,WAVE20_ID)]; b=by[(c.domain,c.regime,c.seed,ref)]
            pairs.append({"seed":c.seed,"stratum":_wave11_stratum(c),"violation_count_difference":a["violations"]-b["violations"],**_wave9_pair_gate(a,b)})
        boot={name:_bootstrap_median_ci([p[src] for p in pairs],resamples=10000,seed=317111+idx+j*100) for j,(name,src) in enumerate((
            ("median_tv_reduction_fraction","tv_reduction_fraction"),("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
            ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),("median_violation_count_difference","violation_count_difference")))}
        passes=sum(p["tradeoff_pass"] for p in pairs)
        comparisons.append({"comparator":ref,"pass_count":passes,"claim_supported":ref==WAVE20_TSK_ID and passes>=15,"primary":ref==WAVE20_TSK_ID,
            "stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s) for s in ("noise_only","outlier_only","combined")},
            "failure_reasons":analyze_wave12_tsk_gate_failures(pairs),"bootstrap":boot,"pairs":pairs})
    return {"validation_complete":True,"row_count":80,"primary_comparator":WAVE20_TSK_ID,"primary_claim_supported":comparisons[0]["claim_supported"],"comparisons":comparisons}

def _wave21_pilot_jobs():
    jobs=[(c,cid,1.0,0.0,True) for c in wave21_pilot_plan() for cid in (WAVE21_ID,WAVE21_TSK_ID,WAVE21_WAVE18_ABLATION_ID)]
    if len(jobs)!=36: raise ValueError("Wave21 pilot must contain exactly 36 runs")
    return jobs

def _wave21_final_jobs():
    roster=tuple(load_config()["wave21"]["evaluation_controllers"])
    if roster!=(WAVE21_ID,WAVE21_TSK_ID,WAVE21_IT2_ID,WAVE21_WAVE18_ABLATION_ID): raise ValueError("Wave21 roster is frozen")
    jobs=[(c,cid,1.0,0.0,True) for c in wave21_environment_plan() for cid in roster]
    if len(jobs)!=80: raise ValueError("Wave21 final must contain 80 runs")
    return jobs

def run_wave21_pilot():
    jobs=_wave21_pilot_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result())); print("Wave21 pilot completed {}/36 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [r for _,r in sorted(done)]

def run_wave21_final(pilot_decision):
    if not isinstance(pilot_decision,dict) or not pilot_decision.get("validation_complete") or not pilot_decision.get("proceed"):
        raise ValueError("Wave21 final is locked until every preregistered pilot criterion passes")
    jobs=_wave21_final_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result())); print("Wave21 final completed {}/80 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [r for _,r in sorted(done)]

def rank_wave21_pilot(rows):
    mapped=[{**r,"controller_id":WAVE20_ID if r.get("controller_id")==WAVE21_ID else r.get("controller_id")} for r in rows]
    result=rank_wave20_pilot(mapped)
    result["selection_firewall"]="fixed alpha=0.5 source-derived play operator; same pilot conditions/gates; pass/stop only"
    return result

def rank_wave21(rows):
    cases=wave21_environment_plan(); roster=(WAVE21_ID,WAVE21_TSK_ID,WAVE21_IT2_ID,WAVE21_WAVE18_ABLATION_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in cases for cid in roster}; observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    if len(rows)!=80 or len(set(observed))!=80 or set(observed)!=expected or any(r.get("status")!="ok" for r in rows):
        return {"validation_complete":False,"row_count":len(rows),"primary_claim_supported":False,"primary_comparator":WAVE21_TSK_ID,"comparisons":[]}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}; comps=[]
    for idx,ref in enumerate((WAVE21_TSK_ID,WAVE21_IT2_ID,WAVE21_WAVE18_ABLATION_ID)):
        pairs=[]
        for c in cases:
            a=by[(c.domain,c.regime,c.seed,WAVE21_ID)]; b=by[(c.domain,c.regime,c.seed,ref)]
            pairs.append({"seed":c.seed,"stratum":_wave11_stratum(c),"violation_count_difference":a["violations"]-b["violations"],**_wave9_pair_gate(a,b)})
        boot={name:_bootstrap_median_ci([p[src] for p in pairs],resamples=10000,seed=318111+idx+j*100) for j,(name,src) in enumerate((
            ("median_tv_reduction_fraction","tv_reduction_fraction"),("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
            ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),("median_violation_count_difference","violation_count_difference")))}
        passes=sum(p["tradeoff_pass"] for p in pairs)
        comps.append({"comparator":ref,"pass_count":passes,"claim_supported":ref==WAVE21_TSK_ID and passes>=15,"primary":ref==WAVE21_TSK_ID,
            "stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s) for s in ("noise_only","outlier_only","combined")},
            "failure_reasons":analyze_wave12_tsk_gate_failures(pairs),"bootstrap":boot,"pairs":pairs})
    return {"validation_complete":True,"row_count":80,"primary_comparator":WAVE21_TSK_ID,"primary_claim_supported":comps[0]["claim_supported"],"comparisons":comps}

def _wave22_pilot_jobs():
    jobs=[(c,cid,1.0,0.0,True) for c in wave22_pilot_plan() for cid in (WAVE22_ID,WAVE22_TSK_ID,WAVE22_WAVE18_ABLATION_ID)]
    if len(jobs)!=36: raise ValueError("Wave22 pilot must have exactly 36 runs")
    return jobs

def _wave22_final_jobs():
    roster=tuple(load_config()["wave22"]["evaluation_controllers"])
    if roster!=(WAVE22_ID,WAVE22_TSK_ID,WAVE22_IT2_ID,WAVE22_WAVE18_ABLATION_ID): raise ValueError("Wave22 evaluation roster is frozen")
    jobs=[(c,cid,1.0,0.0,True) for c in wave22_environment_plan() for cid in roster]
    if len(jobs)!=80: raise ValueError("Wave22 final roster must contain 80 runs")
    return jobs

def run_wave22_pilot():
    jobs=_wave22_pilot_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result())); print("Wave22 pilot completed {}/36 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [r for _,r in sorted(done)]

def run_wave22_final(pilot_decision):
    if not isinstance(pilot_decision,dict) or not pilot_decision.get("validation_complete") or not pilot_decision.get("proceed"): raise ValueError("Wave22 final locked until pilot criteria pass")
    jobs=_wave22_final_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result())); print("Wave22 final completed {}/80 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [r for _,r in sorted(done)]

def rank_wave22_pilot(rows):
    mapped=[{**r,"controller_id":WAVE21_ID if r.get("controller_id")==WAVE22_ID else r.get("controller_id")} for r in rows]
    result=rank_wave21_pilot(mapped)
    result["selection_firewall"]="fixed development-selected alpha=.75; shared 12-case pilot and gates; pass/stop only, no alpha grid in plant simulations"
    return result

def rank_wave22(rows):
    cases=wave22_environment_plan(); roster=(WAVE22_ID,WAVE22_TSK_ID,WAVE22_IT2_ID,WAVE22_WAVE18_ABLATION_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in cases for cid in roster}; observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    if len(rows)!=80 or len(set(observed))!=80 or set(observed)!=expected or any(r.get("status")!="ok" for r in rows): return {"validation_complete":False,"row_count":len(rows),"primary_claim_supported":False,"primary_comparator":WAVE22_TSK_ID,"comparisons":[]}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}; comps=[]
    for idx,ref in enumerate((WAVE22_TSK_ID,WAVE22_IT2_ID,WAVE22_WAVE18_ABLATION_ID)):
        pairs=[]
        for c in cases:
            a=by[(c.domain,c.regime,c.seed,WAVE22_ID)]; b=by[(c.domain,c.regime,c.seed,ref)]
            pairs.append({"seed":c.seed,"stratum":_wave11_stratum(c),"violation_count_difference":a["violations"]-b["violations"],**_wave9_pair_gate(a,b)})
        boot={name:_bootstrap_median_ci([p[src] for p in pairs],resamples=10000,seed=319111+idx+j*100) for j,(name,src) in enumerate((
            ("median_tv_reduction_fraction","tv_reduction_fraction"),("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
            ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),("median_violation_count_difference","violation_count_difference")))}
        passed=sum(p["tradeoff_pass"] for p in pairs)
        comps.append({"comparator":ref,"pass_count":passed,"claim_supported":ref==WAVE22_TSK_ID and passed>=15,"primary":ref==WAVE22_TSK_ID,
            "stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s) for s in ("noise_only","outlier_only","combined")},
            "failure_reasons":analyze_wave12_tsk_gate_failures(pairs),"bootstrap":boot,"pairs":pairs})
    return {"validation_complete":True,"row_count":80,"primary_comparator":WAVE22_TSK_ID,"primary_claim_supported":comps[0]["claim_supported"],"comparisons":comps}

def wave19_runtime_benchmark():
    observations=((.2,.01,-.02),(.05,-.03,.01),(-.1,.04,-.02))
    specs={WAVE19_ID:MeanFieldPersistentReadinessPFCController,
        WAVE19_TSK_ID:lambda:Wave12FuzzyController(WAVE19_TSK_ID),
        WAVE19_IT2_ID:lambda:Wave12FuzzyController(WAVE19_IT2_ID),
        WAVE19_WAVE18_ABLATION_ID:MeanFieldReadinessGatedPFCController}
    results={}
    for cid,factory in specs.items():
        try:
            ctrl=factory()
            for _ in range(5):
                for obs in observations: ctrl.command(obs)
            samples=[]
            for _ in range(20):
                for obs in observations:
                    start=time.perf_counter_ns(); ctrl.command(obs); samples.append(time.perf_counter_ns()-start)
            xs=sorted(samples); results[cid]={"status":"ok","warmup_calls":15,"timed_calls":60,
                "median_microseconds_per_call":_median_defined(xs)/1000,"p95_microseconds_per_call":xs[math.ceil(.95*len(xs))-1]/1000}
        except Exception as exc:
            results[cid]={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc)}
    return {"status":"ok" if all(r["status"]=="ok" for r in results.values()) else "partial",
        "controllers":results,"roster":list(specs),
        "scope":"report-only command runtime; initialization excluded; 15 warmup and 60 timed calls/controller; not used by pilot or evaluation gate"}

def wave20_runtime_benchmark():
    observations=((.2,.01,-.02),(.05,-.03,.01),(-.1,.04,-.02))
    specs={WAVE20_ID:MeanFieldLinguisticPlayPFCController,WAVE20_TSK_ID:lambda:Wave12FuzzyController(WAVE20_TSK_ID),
        WAVE20_IT2_ID:lambda:Wave12FuzzyController(WAVE20_IT2_ID),WAVE20_WAVE18_ABLATION_ID:MeanFieldReadinessGatedPFCController}
    results={}
    for cid,factory in specs.items():
        try:
            ctrl=factory()
            for _ in range(5):
                for obs in observations: ctrl.command(obs)
            samples=[]
            for _ in range(20):
                for obs in observations:
                    started=time.perf_counter_ns(); ctrl.command(obs); samples.append(time.perf_counter_ns()-started)
            xs=sorted(samples); results[cid]={"status":"ok","warmup_calls":15,"timed_calls":60,
                "median_microseconds_per_call":_median_defined(xs)/1000,"p95_microseconds_per_call":xs[math.ceil(.95*len(xs))-1]/1000}
        except Exception as exc: results[cid]={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc)}
    return {"status":"ok" if all(x["status"]=="ok" for x in results.values()) else "partial","controllers":results,"roster":list(specs),
        "scope":"report-only command runtime; initialization excluded; 15 warmup and 60 timed calls/controller; not used by pilot or evaluation gate"}

def wave21_runtime_benchmark():
    observations=((.2,.01,-.02),(.05,-.03,.01),(-.1,.04,-.02))
    specs={WAVE21_ID:MeanFieldAlphaCutPlayPFCController,WAVE21_TSK_ID:lambda:Wave12FuzzyController(WAVE21_TSK_ID),
        WAVE21_IT2_ID:lambda:Wave12FuzzyController(WAVE21_IT2_ID),WAVE21_WAVE18_ABLATION_ID:MeanFieldReadinessGatedPFCController}
    results={}
    for cid,factory in specs.items():
        try:
            ctrl=factory()
            for _ in range(5):
                for obs in observations: ctrl.command(obs)
            samples=[]
            for _ in range(20):
                for obs in observations:
                    t=time.perf_counter_ns(); ctrl.command(obs); samples.append(time.perf_counter_ns()-t)
            xs=sorted(samples); results[cid]={"status":"ok","warmup_calls":15,"timed_calls":60,"median_microseconds_per_call":_median_defined(xs)/1000,"p95_microseconds_per_call":xs[math.ceil(.95*len(xs))-1]/1000}
        except Exception as exc: results[cid]={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc)}
    return {"status":"ok" if all(x["status"]=="ok" for x in results.values()) else "partial","controllers":results,"roster":list(specs),
        "scope":"report-only command runtime; initialization excluded; 15 warmup and 60 timed calls/controller; not used by pilot or evaluation gate"}

def wave22_runtime_benchmark():
    observations=((.2,.01,-.02),(.05,-.03,.01),(-.1,.04,-.02))
    specs={WAVE22_ID:MeanFieldAlpha75PlayPFCController,WAVE22_TSK_ID:lambda:Wave12FuzzyController(WAVE22_TSK_ID),WAVE22_IT2_ID:lambda:Wave12FuzzyController(WAVE22_IT2_ID),WAVE22_WAVE18_ABLATION_ID:MeanFieldReadinessGatedPFCController}
    results={}
    for cid,factory in specs.items():
        try:
            ctrl=factory()
            for _ in range(5):
                for obs in observations: ctrl.command(obs)
            samples=[]
            for _ in range(20):
                for obs in observations:
                    t=time.perf_counter_ns(); ctrl.command(obs); samples.append(time.perf_counter_ns()-t)
            xs=sorted(samples); results[cid]={"status":"ok","warmup_calls":15,"timed_calls":60,"median_microseconds_per_call":_median_defined(xs)/1000,"p95_microseconds_per_call":xs[math.ceil(.95*len(xs))-1]/1000}
        except Exception as exc: results[cid]={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc)}
    return {"status":"ok" if all(x["status"]=="ok" for x in results.values()) else "partial","controllers":results,"roster":list(specs),
        "scope":"report-only command runtime; initialization excluded; 15 warmup and 60 timed calls/controller; not used by pilot or evaluation gate"}

def wave23_runtime_benchmark():
    observations=((.2,.01,-.02),(.05,-.03,.01),(-.1,.04,-.02))
    specs={WAVE23_ID:MeanFieldAlpha75PlayPFCController,WAVE23_IT2_ID:lambda:Wave12FuzzyController(WAVE23_IT2_ID),WAVE23_TSK_ID:lambda:Wave12FuzzyController(WAVE23_TSK_ID)}
    results={}
    for cid,factory in specs.items():
        try:
            ctrl=factory()
            for _ in range(5):
                for obs in observations: ctrl.command(obs)
            samples=[]
            for _ in range(20):
                for obs in observations:
                    t=time.perf_counter_ns(); ctrl.command(obs); samples.append(time.perf_counter_ns()-t)
            xs=sorted(samples); results[cid]={"status":"ok","warmup_calls":15,"timed_calls":60,"median_microseconds_per_call":_median_defined(xs)/1000,"p95_microseconds_per_call":xs[math.ceil(.95*len(xs))-1]/1000}
        except Exception as exc: results[cid]={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc)}
    return {"status":"ok" if all(x["status"]=="ok" for x in results.values()) else "partial","controllers":results,"roster":list(specs),
        "scope":"report-only command runtime; initialization excluded; 15 warmup and 60 timed calls/controller; not used in confirmatory gate"}

def _wave23_jobs():
    cfg=load_config(); roster=tuple(cfg["wave23"]["evaluation_controllers"])
    if roster!=(WAVE23_ID,WAVE23_IT2_ID,WAVE23_TSK_ID): raise ValueError("Wave23 confirmatory roster frozen")
    jobs=[(c,cid,1.0,0.0,True) for c in wave23_environment_plan() for cid in roster]
    if len(jobs)!=60: raise ValueError("Wave23 confirmatory evaluation must contain exactly 60 runs")
    return jobs

def run_wave23():
    jobs=_wave23_jobs(); done=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,j):(i,j) for i,j in enumerate(jobs)}
        for n,f in enumerate(as_completed(futures),1):
            i,j=futures[f]; done.append((i,f.result())); print("Wave23 confirmatory completed {}/60 seed={} {}".format(n,j[0].seed,j[1]),flush=True)
    return [r for _,r in sorted(done)]

def _wave23_pair(candidate,reference):
    event=_relative_degradation(candidate["event_iae_normalized"],reference["event_iae_normalized"])
    total=_relative_degradation(candidate["total_iae_normalized"],reference["total_iae_normalized"])
    tv=None if reference["command_total_variation"]<=0 else (reference["command_total_variation"]-candidate["command_total_variation"])/reference["command_total_variation"]
    no_violations=candidate["violations"]<=reference["violations"]
    chatter=candidate["command_chatter_count"]<=reference["command_chatter_count"]
    reasons=[]
    if tv is None or tv<.20: reasons.append("tv_reduction_below_20pct_or_undefined")
    if event is None or event>.10: reasons.append("event_iae_degradation_above_10pct_or_undefined")
    if total is None or total>.10: reasons.append("total_iae_degradation_above_10pct_or_undefined")
    if not no_violations: reasons.append("added_violations")
    if not chatter: reasons.append("chatter_increased")
    return {"event_iae_degradation_fraction":event,"total_iae_degradation_fraction":total,"tv_reduction_fraction":tv,
        "no_added_violations":no_violations,"chatter_nonincrease":chatter,"tradeoff_pass":not reasons,"failure_reasons":reasons}

def rank_wave23(rows):
    cases=wave23_environment_plan(); roster=(WAVE23_ID,WAVE23_IT2_ID,WAVE23_TSK_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in cases for cid in roster}; observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    if len(rows)!=60 or len(set(observed))!=60 or set(observed)!=expected or any(r.get("status")!="ok" for r in rows):
        return {"validation_complete":False,"row_count":len(rows),"primary_claim_supported":False,"primary_comparator":WAVE23_IT2_ID,"comparisons":[],"failure_reasons":["confirmatory evaluation requires exact 60 unique successful rows"]}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}; comparisons=[]
    for idx,ref in enumerate((WAVE23_IT2_ID,WAVE23_TSK_ID)):
        pairs=[]
        for c in cases:
            a=by[(c.domain,c.regime,c.seed,WAVE23_ID)]; b=by[(c.domain,c.regime,c.seed,ref)]
            pairs.append({"seed":c.seed,"stratum":_wave11_stratum(c),**_wave23_pair(a,b)})
        boot_tv=_bootstrap_median_ci([p["tv_reduction_fraction"] for p in pairs],resamples=10000,seed=320111+idx*100)
        boot_total=_bootstrap_median_ci([p["total_iae_degradation_fraction"] for p in pairs],resamples=10000,seed=320112+idx*100)
        passes=sum(p["tradeoff_pass"] for p in pairs)
        aggregate=(boot_tv["n"]==20 and boot_tv["ci95_low"] is not None and boot_tv["ci95_low"]>.20 and
            boot_total["n"]==20 and boot_total["ci95_high"] is not None and boot_total["ci95_high"]<.10)
        comparisons.append({"comparator":ref,"primary":ref==WAVE23_IT2_ID,"pass_count":passes,"cell_gate_pass":passes>=15,
            "aggregate_support_gate_pass":aggregate,"claim_supported":ref==WAVE23_IT2_ID and passes>=15 and aggregate,
            "aggregate_support":{"median_tv_reduction_fraction":boot_tv,"median_total_iae_degradation_fraction":boot_total},
            "stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s) for s in ("noise_only","outlier_only","combined")},
            "failure_reasons":{str(p["seed"]):p["failure_reasons"] for p in pairs if not p["tradeoff_pass"]},"pairs":pairs})
    return {"validation_complete":True,"row_count":60,"primary_comparator":WAVE23_IT2_ID,
        "primary_claim_supported":comparisons[0]["claim_supported"],"comparisons":comparisons,
        "selection_policy":"confirmatory test of frozen Wave22 alpha=.75 controller; no pilot, fallback, or retuning"}

def rank_wave18_pilot(rows):
    cases=wave18_pilot_plan(); roster=(WAVE18_ID,WAVE18_TSK_ID,WAVE18_WAVE17_ABLATION_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in cases for cid in roster}
    observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    complete=(len(rows)==36 and len(set(observed))==36 and set(observed)==expected
        and all(r.get("status")=="ok" for r in rows))
    if not complete:
        return {"validation_complete":False,"row_count":len(rows),"proceed":False,
            "failure_reasons":["pilot requires exact 36 unique successful planned rows"],"criteria":{}}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    pairs=[]
    for case in cases:
        cand=by[(case.domain,case.regime,case.seed,WAVE18_ID)]; base=by[(case.domain,case.regime,case.seed,WAVE18_TSK_ID)]
        pairs.append({"seed":case.seed,"stratum":_wave11_stratum(case),
            "total_iae_degradation_fraction":_relative_degradation(cand["total_iae_normalized"],base["total_iae_normalized"]),
            "tv_reduction_fraction":None if base["command_total_variation"]<=0 else
                (base["command_total_variation"]-cand["command_total_variation"])/base["command_total_variation"],
            "chatter_nonincrease":cand["command_chatter_count"]<=base["command_chatter_count"],
            "no_added_violations":cand["violations"]<=base["violations"]})
    total_rows=[p for p in pairs if p["seed"] in WAVE17_PILOT_TOTAL_FAILURE_SEEDS]
    chatter_rows=[p for p in pairs if p["seed"] in WAVE17_PILOT_CHATTER_FAILURE_SEEDS]
    total_pass=sum(p["total_iae_degradation_fraction"] is not None and p["total_iae_degradation_fraction"]<=.10 for p in total_rows)
    chatter_pass=sum(p["chatter_nonincrease"] for p in chatter_rows)
    no_violations=all(p["no_added_violations"] for p in pairs)
    tv_pass=sum(p["tv_reduction_fraction"] is not None and p["tv_reduction_fraction"]>=.20 for p in pairs)
    ds=[p["total_iae_degradation_fraction"] for p in pairs]
    median_total=_median_defined(ds) if all(x is not None for x in ds) else None
    criteria={
        "prior_total_iae_failures":{"observed":total_pass,"required":4,"pass":total_pass>=4},
        "prior_chatter_failures":{"observed":chatter_pass,"required":2,"pass":chatter_pass>=2},
        "no_added_violations_all_12":{"observed":no_violations,"required":True,"pass":no_violations},
        "tv_reduction_ge_20pct":{"observed":tv_pass,"required":10,"pass":tv_pass>=10},
        "median_total_iae_degradation":{"observed":median_total,"required_max":.10,"pass":median_total is not None and median_total<=.10},
    }
    failed=[name for name,criterion in criteria.items() if not criterion["pass"]]
    return {"validation_complete":True,"row_count":36,"proceed":not failed,"criteria":criteria,
        "failure_reasons":failed,"median_total_iae_degradation_fraction":median_total,"pairs":pairs,
        "selection_firewall":"fixed readiness-gated candidate; pilot is pass/stop only and does not tune parameters"}

def rank_wave18(rows):
    cases=wave18_environment_plan(); roster=(WAVE18_ID,WAVE18_TSK_ID,WAVE18_IT2_ID,WAVE18_WAVE17_ABLATION_ID)
    expected={(c.domain,c.regime,c.seed,cid) for c in cases for cid in roster}
    observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    if len(rows)!=80 or len(set(observed))!=80 or set(observed)!=expected or any(r.get("status")!="ok" for r in rows):
        return {"validation_complete":False,"row_count":len(rows),"primary_claim_supported":False,
            "primary_comparator":WAVE18_TSK_ID,"comparisons":[]}
    by={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    comparisons=[]
    for idx,ref in enumerate((WAVE18_TSK_ID,WAVE18_IT2_ID,WAVE18_WAVE17_ABLATION_ID)):
        pairs=[]
        for case in cases:
            cand=by[(case.domain,case.regime,case.seed,WAVE18_ID)]; base=by[(case.domain,case.regime,case.seed,ref)]
            pairs.append({"seed":case.seed,"stratum":_wave11_stratum(case),
                "violation_count_difference":cand["violations"]-base["violations"],**_wave9_pair_gate(cand,base)})
        boot={name:_bootstrap_median_ci([p[src] for p in pairs],resamples=10000,seed=315111+idx+j*100)
            for j,(name,src) in enumerate((("median_tv_reduction_fraction","tv_reduction_fraction"),
                ("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
                ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),
                ("median_violation_count_difference","violation_count_difference")))}
        passes=sum(p["tradeoff_pass"] for p in pairs)
        comparisons.append({"comparator":ref,"pass_count":passes,"claim_supported":ref==WAVE18_TSK_ID and passes>=15,
            "primary":ref==WAVE18_TSK_ID,
            "stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s) for s in ("noise_only","outlier_only","combined")},
            "failure_reasons":analyze_wave12_tsk_gate_failures(pairs),"bootstrap":boot,"pairs":pairs})
    return {"validation_complete":True,"row_count":80,"primary_comparator":WAVE18_TSK_ID,
        "primary_claim_supported":comparisons[0]["claim_supported"],"comparisons":comparisons}

def write_wave18_pilot_artifacts(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    raw_fields=("domain","regime","seed","controller_id","status","error_type","error_message",
        "total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave18_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave18_pilot_raw.csv",rows,raw_fields)
    (OUTPUT_DIR/"wave18_pilot_raw.json").write_text(json.dumps(rows,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    decision=rank_wave18_pilot(rows); summary=[]
    for p in decision.get("pairs",[]):
        summary.append({"seed":p["seed"],"stratum":p["stratum"],"total_iae_degradation_fraction":p["total_iae_degradation_fraction"],
            "tv_reduction_fraction":p["tv_reduction_fraction"],"chatter_nonincrease":p["chatter_nonincrease"],"no_added_violations":p["no_added_violations"]})
    _wave17_raw_csv(OUTPUT_DIR/"wave18_pilot_summary.csv",summary,
        ("seed","stratum","total_iae_degradation_fraction","tv_reduction_fraction","chatter_nonincrease","no_added_violations"))
    payload={"pilot_decision":decision,"raw_row_count":len(rows),"max_runs":116,
        "final_evaluation_authorized_by_rule":bool(decision.get("proceed"))}
    (OUTPUT_DIR/"wave18_pilot_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def write_wave18_summary(rows,pilot_decision):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    raw_fields=("domain","regime","seed","controller_id","status","error_type","error_message",
        "total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave18_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave18_raw.csv",rows,raw_fields)
    ranking=rank_wave18(rows)
    payload={"pilot_decision":pilot_decision,"ranking":ranking,"raw_row_count":len(rows),
        "command_output_policy":WAVE18_OUTPUT_POLICY,
        "readiness_numeric_policy":{"tolerance":WAVE18_READINESS_TOLERANCE,
            "raw":"finite readiness accepted only within [-tolerance,1+tolerance]; material excursions rejected",
            "effective":"readiness clamped to [0,1] for zero test and command multiplication; raw and effective values retained in diagnostics"},
        "command_semantics":{"controller_raw":"Wave18 controller output after readiness gate and output-range clamp, before shared CommonOutputConditioner",
            "plant_applied":"downstream shared CommonOutputConditioner output; conditioner is retained identically for every controller"},
        "bootstrap":{"resamples":10000,"seed":315111,"confidence":.95},"runtime_report_only":None,"plots":None}
    if ranking["validation_complete"]:
        comparisons=ranking["comparisons"]
        colors={WAVE18_TSK_ID:"#1f77b4",WAVE18_IT2_ID:"#e67e22",WAVE18_WAVE17_ABLATION_ID:"#888888"}
        fmt=lambda value:"undefined" if value is None else f"{value:.3f}"
        paired='<text x="500" y="540" text-anchor="middle">TV reduction (%)</text><text transform="translate(24,280) rotate(-90)">Total IAE degradation (%)</text>'
        undefined_count=sum(p["tv_reduction_fraction"] is None or p["total_iae_degradation_fraction"] is None for comp in comparisons for p in comp["pairs"])
        paired+=f'<text x="500" y="74" text-anchor="middle" font-size="11">Undefined TV and/or total IAE: {undefined_count} pair(s) omitted</text>'
        for comp in comparisons:
            offset=(list(colors).index(comp["comparator"])-1)*4
            for p in comp["pairs"]:
                tv=p["tv_reduction_fraction"]; total=p["total_iae_degradation_fraction"]
                if tv is None or total is None: continue
                x=100+max(0,min(1,(tv+.5)/2))*800+offset; y=90+max(0,min(1,.5-total))*390
                paired+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[comp["comparator"]]}"><title>{comp["comparator"]} seed={p["seed"]} TV={fmt(tv)} totalIAE={fmt(total)}</title></circle>'
        for i,(cid,color) in enumerate(colors.items()):
            x=130+i*285; paired+=f'<circle cx="{x}" cy="52" r="5" fill="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'
        for frac in (0,.25,.5,.75,1):
            x=100+frac*800; y=90+frac*390
            paired+=f'<text x="{x}" y="510" text-anchor="middle" font-size="10">{int(-50+frac*200)}</text><text x="84" y="{y+3}" text-anchor="end" font-size="10">{int(50-frac*100)}</text>'
        paired+='<line x1="90" y1="480" x2="930" y2="480" class="axis"/><line x1="90" y1="90" x2="90" y2="480" class="axis"/>'
        condition='<text x="500" y="535" text-anchor="middle">Evaluation condition</text><text transform="translate(24,280) rotate(-90)">Gate result</text>'
        for i,(cid,color) in enumerate(colors.items()):
            x=130+i*285; condition+=f'<circle cx="{x}" cy="52" r="5" fill="none" stroke="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'
        condition+='<line x1="90" y1="460" x2="930" y2="460" class="axis"/><line x1="90" y1="100" x2="90" y2="460" class="axis"/><line x1="85" y1="130" x2="90" y2="130" class="axis"/><line x1="85" y1="390" x2="90" y2="390" class="axis"/><text x="80" y="134" text-anchor="end" font-size="11">Pass</text><text x="80" y="394" text-anchor="end" font-size="11">Fail</text>'
        for comp in comparisons:
            ci=list(colors).index(comp["comparator"])
            for i,p in enumerate(comp["pairs"]):
                x=110+i*40+(ci-1)*7; y=130 if p["tradeoff_pass"] else 390
                condition+=f'<circle cx="{x}" cy="{y}" r="5" fill="{"#239b56" if p["tradeoff_pass"] else "#cb4335"}" stroke="{colors[comp["comparator"]]}"><title>{comp["comparator"]} seed={p["seed"]} TV={fmt(p["tv_reduction_fraction"])} totalIAE={fmt(p["total_iae_degradation_fraction"])}</title></circle>'
        for i,p in enumerate(comparisons[0]["pairs"]): condition+=f'<text x="{110+i*40}" y="480" text-anchor="middle" font-size="8">{p["seed"]}</text>'
        _write_wave11_svg(OUTPUT_DIR/"wave18_paired_effect.svg","Wave18 readiness-gated MF paired effects",paired)
        _write_wave11_svg(OUTPUT_DIR/"wave18_condition_effects.svg","Wave18 per-condition primary and secondary gates",condition)
        payload["plots"]=[str(OUTPUT_DIR/"wave18_paired_effect.svg"),str(OUTPUT_DIR/"wave18_condition_effects.svg")]
        try:
            observations=((.2,.01,-.02),(.05,-.03,.01),(-.1,.04,-.02)); specs={
                WAVE18_ID:MeanFieldReadinessGatedPFCController,
                WAVE18_TSK_ID:lambda:Wave12FuzzyController(WAVE18_TSK_ID),
                WAVE18_IT2_ID:lambda:Wave12FuzzyController(WAVE18_IT2_ID),
                WAVE18_WAVE17_ABLATION_ID:MeanFieldAllBankPFCController}
            bench={}
            for cid,factory in specs.items():
                ctrl=factory()
                for _ in range(5):
                    for obs in observations: ctrl.command(obs)
                samples=[]
                for _ in range(20):
                    for obs in observations:
                        start=time.perf_counter_ns(); ctrl.command(obs); samples.append(time.perf_counter_ns()-start)
                xs=sorted(samples); bench[cid]={"warmup_calls":15,"timed_calls":60,
                    "median_microseconds_per_call":_median_defined(xs)/1000,"p95_microseconds_per_call":xs[math.ceil(.95*len(xs))-1]/1000}
            payload["runtime_report_only"]={"status":"ok","controllers":bench,
                "scope":"report-only command runtime; initialization excluded; not used by pilot or evaluation gate"}
        except Exception as exc:
            payload["runtime_report_only"]={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc),
                "scope":"report-only command runtime; not used by pilot or evaluation gate"}
    summary_fields=("comparator","primary","pass_count","claim_supported","median_tv_reduction_fraction","median_total_iae_degradation_fraction")
    _wave17_raw_csv(OUTPUT_DIR/"wave18_summary.csv",[
        {"comparator":c["comparator"],"primary":c["primary"],"pass_count":c["pass_count"],"claim_supported":c["claim_supported"],
            "median_tv_reduction_fraction":c["bootstrap"]["median_tv_reduction_fraction"]["median"],
            "median_total_iae_degradation_fraction":c["bootstrap"]["median_total_iae_degradation_fraction"]["median"]}
        for c in ranking.get("comparisons",[])],summary_fields)
    (OUTPUT_DIR/"wave18_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def _wave15_bootstrap(values,seed): return _bootstrap_median_ci(values,resamples=10000,seed=seed)

def write_wave19_pilot_artifacts(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    fields=("domain","regime","seed","controller_id","status","error_type","error_message","total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave19_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave19_pilot_raw.csv",rows,fields)
    (OUTPUT_DIR/"wave19_pilot_raw.json").write_text(json.dumps(rows,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    decision=rank_wave19_pilot(rows); summary=[{"seed":p["seed"],"stratum":p["stratum"],"total_iae_degradation_fraction":p["total_iae_degradation_fraction"],"tv_reduction_fraction":p["tv_reduction_fraction"],"chatter_nonincrease":p["chatter_nonincrease"],"no_added_violations":p["no_added_violations"]} for p in decision.get("pairs",[])]
    _wave17_raw_csv(OUTPUT_DIR/"wave19_pilot_summary.csv",summary,("seed","stratum","total_iae_degradation_fraction","tv_reduction_fraction","chatter_nonincrease","no_added_violations"))
    payload={"pilot_decision":decision,"raw_row_count":len(rows),"max_runs":116,"final_evaluation_authorized_by_rule":bool(decision.get("proceed")),"persistence":WAVE19_RHO}
    (OUTPUT_DIR/"wave19_pilot_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def write_wave19_summary(rows,pilot_decision):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    fields=("domain","regime","seed","controller_id","status","error_type","error_message","total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave19_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave19_raw.csv",rows,fields); ranking=rank_wave19(rows)
    payload={"pilot_decision":pilot_decision,"ranking":ranking,"raw_row_count":len(rows),"persistence":WAVE19_RHO,
        "persistence_provenance":"fixed rho=0.35 reused from Wave16 preregistered grid; not tuned on Wave18 outcomes",
        "output_policy":WAVE19_OUTPUT_POLICY,
        "command_semantics":{"raw":"Wave19 controller output after PFC-internal persistence and range clamp, before shared CommonOutputConditioner","applied":"downstream shared CommonOutputConditioner output; identical across controllers"},
        "bootstrap":{"resamples":10000,"seed":316111,"confidence":.95},"runtime_report_only":None,"plots":None}
    if ranking["validation_complete"]:
        payload["runtime_report_only"]=wave19_runtime_benchmark()
        colors={WAVE19_TSK_ID:"#1f77b4",WAVE19_IT2_ID:"#e67e22",WAVE19_WAVE18_ABLATION_ID:"#888888"}
        paired='<text x="500" y="540">TV reduction (%)</text><text transform="translate(24,280) rotate(-90)">Total IAE degradation (%)</text>'
        omitted=sum(p["tv_reduction_fraction"] is None or p["total_iae_degradation_fraction"] is None for comp in ranking["comparisons"] for p in comp["pairs"])
        paired+=f'<text x="500" y="74">Undefined TV and/or total IAE: {omitted} pair(s) omitted</text>'
        for comp in ranking["comparisons"]:
            for p in comp["pairs"]:
                tv=p["tv_reduction_fraction"]; total=p["total_iae_degradation_fraction"]
                if tv is None or total is None: continue
                ci=list(colors).index(comp["comparator"])
                x=100+max(0,min(1,(tv+.5)/2))*800+(ci-1)*5; y=90+max(0,min(1,.5-total))*390
                paired+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[comp["comparator"]]}"><title>{comp["comparator"]} seed={p["seed"]}</title></circle>'
        condition='<text x="500" y="535">Evaluation condition</text><text transform="translate(24,280) rotate(-90)">Gate result</text>'
        condition+='<line x1="90" y1="460" x2="930" y2="460" class="axis"/><line x1="90" y1="100" x2="90" y2="460" class="axis"/><line x1="85" y1="130" x2="90" y2="130" class="axis"/><line x1="85" y1="390" x2="90" y2="390" class="axis"/><text x="80" y="134">Pass</text><text x="80" y="394">Fail</text>'
        for comp in ranking["comparisons"]:
            ci=list(colors).index(comp["comparator"])
            for i,p in enumerate(comp["pairs"]):
                x=110+i*40+(ci-1)*7; y=130 if p["tradeoff_pass"] else 390
                condition+=f'<circle cx="{x}" cy="{y}" r="5" fill="{"#239b56" if p["tradeoff_pass"] else "#cb4335"}" stroke="{colors[comp["comparator"]]}"><title>{comp["comparator"]} seed={p["seed"]}</title></circle>'
        for i,(cid,color) in enumerate(colors.items()):
            x=130+i*285
            paired+=f'<circle cx="{x}" cy="52" r="5" fill="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'
            condition+=f'<circle cx="{x}" cy="52" r="5" fill="none" stroke="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'
        paired+='<line x1="90" y1="480" x2="930" y2="480" class="axis"/><line x1="90" y1="90" x2="90" y2="480" class="axis"/>'
        for frac in (0,.25,.5,.75,1):
            x=100+frac*800; y=90+frac*390
            paired+=f'<text x="{x}" y="510" text-anchor="middle">{int(-50+frac*200)}</text><text x="84" y="{y+3}" text-anchor="end">{int(50-frac*100)}</text>'
        _write_wave11_svg(OUTPUT_DIR/"wave19_paired_effect.svg","Wave19 fixed-persistence MF paired effects",paired)
        _write_wave11_svg(OUTPUT_DIR/"wave19_condition_effects.svg","Wave19 per-condition primary and secondary gates",condition)
        payload["plots"]=[str(OUTPUT_DIR/"wave19_paired_effect.svg"),str(OUTPUT_DIR/"wave19_condition_effects.svg")]
    _wave17_raw_csv(OUTPUT_DIR/"wave19_summary.csv",[{"comparator":c["comparator"],"primary":c["primary"],"pass_count":c["pass_count"],"claim_supported":c["claim_supported"],"median_tv_reduction_fraction":c["bootstrap"]["median_tv_reduction_fraction"]["median"],"median_total_iae_degradation_fraction":c["bootstrap"]["median_total_iae_degradation_fraction"]["median"]} for c in ranking.get("comparisons",[])],("comparator","primary","pass_count","claim_supported","median_tv_reduction_fraction","median_total_iae_degradation_fraction"))
    (OUTPUT_DIR/"wave19_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def write_wave22_pilot_artifacts(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    fields=("domain","regime","seed","controller_id","status","error_type","error_message","total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave22_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave22_pilot_raw.csv",rows,fields); (OUTPUT_DIR/"wave22_pilot_raw.json").write_text(json.dumps(rows,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    decision=rank_wave22_pilot(rows)
    _wave17_raw_csv(OUTPUT_DIR/"wave22_pilot_summary.csv",decision.get("pairs",[]),("seed","stratum","total_iae_degradation_fraction","tv_reduction_fraction","chatter_nonincrease","no_added_violations"))
    payload={"pilot_decision":decision,"raw_row_count":len(rows),"max_runs":116,"alpha":.75,"selection_disclosure":load_config()["wave22"]["selection_disclosure"]}
    (OUTPUT_DIR/"wave22_pilot_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8"); return payload

def write_wave22_summary(rows,pilot_decision):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    fields=("domain","regime","seed","controller_id","status","error_type","error_message","total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave22_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave22_raw.csv",rows,fields); ranking=rank_wave22(rows)
    payload={"pilot_decision":pilot_decision,"ranking":ranking,"raw_row_count":len(rows),"alpha":.75,"selection_disclosure":load_config()["wave22"]["selection_disclosure"],
        "output_policy":WAVE22_OUTPUT_POLICY,"deadband_source":{"term":"None","alpha":.75,"provenance":"half-width of fixed alpha=.75 cut derived from supplied triangular MF geometry"},
        "command_semantics":{"raw":"Wave22 output after play operator and range clamp, before shared CommonOutputConditioner","applied":"downstream shared CommonOutputConditioner retained identically for every controller"},
        "bootstrap":{"resamples":10000,"seed":319111,"confidence":.95},"runtime_report_only":None,"plots":None}
    if ranking["validation_complete"]:
        payload["runtime_report_only"]=wave22_runtime_benchmark(); colors={WAVE22_TSK_ID:"#1f77b4",WAVE22_IT2_ID:"#e67e22",WAVE22_WAVE18_ABLATION_ID:"#888888"}
        omitted=sum(p["tv_reduction_fraction"] is None or p["total_iae_degradation_fraction"] is None for co in ranking["comparisons"] for p in co["pairs"])
        paired=f'<text x="500" y="74">Undefined TV and/or total IAE: {omitted} pair(s) omitted</text><text x="500" y="540">TV reduction (%)</text><text transform="translate(24,280) rotate(-90)">Total IAE degradation (%)</text>'
        condition='<text x="500" y="535">Evaluation condition</text><text transform="translate(24,280) rotate(-90)">Gate result</text><line x1="90" y1="460" x2="930" y2="460" class="axis"/><line x1="90" y1="100" x2="90" y2="460" class="axis"/><line x1="85" y1="130" x2="90" y2="130" class="axis"/><line x1="85" y1="390" x2="90" y2="390" class="axis"/><text x="80" y="134">Pass</text><text x="80" y="394">Fail</text>'
        for comp in ranking["comparisons"]:
            ci=list(colors).index(comp["comparator"])
            for i,p in enumerate(comp["pairs"]):
                tv=p["tv_reduction_fraction"]; total=p["total_iae_degradation_fraction"]
                if tv is not None and total is not None:
                    x=100+max(0,min(1,(tv+.5)/2))*800+(ci-1)*5; y=90+max(0,min(1,.5-total))*390
                    paired+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[comp["comparator"]]}"><title>{comp["comparator"]} seed={p["seed"]}</title></circle>'
                x=110+i*40+(ci-1)*7; y=130 if p["tradeoff_pass"] else 390
                condition+=f'<circle cx="{x}" cy="{y}" r="5" fill="{"#239b56" if p["tradeoff_pass"] else "#cb4335"}" stroke="{colors[comp["comparator"]]}"><title>{comp["comparator"]} seed={p["seed"]}</title></circle>'
        for i,(cid,color) in enumerate(colors.items()):
            x=130+i*285; paired+=f'<circle cx="{x}" cy="52" r="5" fill="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'; condition+=f'<circle cx="{x}" cy="52" r="5" fill="none" stroke="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'
        paired+='<line x1="90" y1="480" x2="930" y2="480" class="axis"/><line x1="90" y1="90" x2="90" y2="480" class="axis"/>'
        for f in (0,.25,.5,.75,1):
            x=100+f*800; y=90+f*390; paired+=f'<text x="{x}" y="510">{int(-50+f*200)}</text><text x="84" y="{y+3}">{int(50-f*100)}</text>'
        _write_wave11_svg(OUTPUT_DIR/"wave22_paired_effect.svg","Wave22 alpha=.75 play-hysteresis paired effects",paired); _write_wave11_svg(OUTPUT_DIR/"wave22_condition_effects.svg","Wave22 per-condition gates",condition)
        payload["plots"]=[str(OUTPUT_DIR/"wave22_paired_effect.svg"),str(OUTPUT_DIR/"wave22_condition_effects.svg")]
    summary=[{"comparator":c["comparator"],"primary":c["primary"],"pass_count":c["pass_count"],"claim_supported":c["claim_supported"],"median_tv_reduction_fraction":c["bootstrap"]["median_tv_reduction_fraction"]["median"],"median_total_iae_degradation_fraction":c["bootstrap"]["median_total_iae_degradation_fraction"]["median"]} for c in ranking.get("comparisons",[])]
    _wave17_raw_csv(OUTPUT_DIR/"wave22_summary.csv",summary,("comparator","primary","pass_count","claim_supported","median_tv_reduction_fraction","median_total_iae_degradation_fraction"))
    (OUTPUT_DIR/"wave22_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8"); return payload

def write_wave23_summary(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    fields=("domain","regime","seed","controller_id","status","error_type","error_message","total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave22_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave23_raw.csv",rows,fields)
    (OUTPUT_DIR/"wave23_raw.json").write_text(json.dumps(rows,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    ranking=rank_wave23(rows)
    payload={"ranking":ranking,"raw_row_count":len(rows),"controller_id":WAVE23_ID,"frozen_controller":"identical Wave22 MeanFieldAlpha75PlayPFCController; alpha=.75, d derived 1.5 for supplied None MF",
        "lineage_disclosure":load_config()["wave23"]["lineage_disclosure"],"bootstrap":{"resamples":10000,"seed":320111,"confidence":.95},
        "runtime_report_only":None,"plots":None}
    if ranking["validation_complete"]:
        payload["runtime_report_only"]=wave23_runtime_benchmark()
        colors={WAVE23_IT2_ID:"#e67e22",WAVE23_TSK_ID:"#1f77b4"}
        primary=ranking["comparisons"][0]
        tvci=primary["aggregate_support"]["median_tv_reduction_fraction"]
        iaeci=primary["aggregate_support"]["median_total_iae_degradation_fraction"]
        paired=(f'<text x="500" y="70">Primary IT2 aggregate CI: TV lower={tvci["ci95_low"]} (&gt;0.20 required); total IAE upper={iaeci["ci95_high"]} (&lt;0.10 required)</text>'
            '<text x="500" y="540">TV reduction (%)</text><text transform="translate(24,280) rotate(-90)">Total IAE degradation (%)</text>')
        omitted=sum(p["tv_reduction_fraction"] is None or p["total_iae_degradation_fraction"] is None for c in ranking["comparisons"] for p in c["pairs"])
        paired+=f'<text x="500" y="86">Undefined TV/IAE: {omitted} pair(s) omitted</text>'
        condition='<text x="500" y="535">Evaluation condition</text><text transform="translate(24,280) rotate(-90)">Primary IT2 cell gate</text><line x1="90" y1="460" x2="930" y2="460" class="axis"/><line x1="90" y1="100" x2="90" y2="460" class="axis"/><line x1="85" y1="130" x2="90" y2="130" class="axis"/><line x1="85" y1="390" x2="90" y2="390" class="axis"/><text x="80" y="134">Pass</text><text x="80" y="394">Fail</text>'
        for comp in ranking["comparisons"]:
            ci=list(colors).index(comp["comparator"])
            for i,p in enumerate(comp["pairs"]):
                tv=p["tv_reduction_fraction"]; total=p["total_iae_degradation_fraction"]
                if tv is not None and total is not None:
                    x=100+max(0,min(1,(tv+.5)/2))*800+(ci-.5)*5; y=100+max(0,min(1,.5-total))*380
                    paired+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[comp["comparator"]]}"><title>{comp["comparator"]} seed={p["seed"]} TV={tv:.3f} totalIAE={total:.3f}</title></circle>'
                if comp["primary"]:
                    x=110+i*40; y=130 if p["tradeoff_pass"] else 390
                    condition+=f'<circle cx="{x}" cy="{y}" r="5" fill="{"#239b56" if p["tradeoff_pass"] else "#cb4335"}" stroke="{colors[comp["comparator"]]}"><title>{comp["comparator"]} seed={p["seed"]} reasons={",".join(p["failure_reasons"])}</title></circle>'
        for i,(cid,color) in enumerate(colors.items()):
            x=260+i*360; role="primary" if cid==WAVE23_IT2_ID else "descriptive"
            paired+=f'<circle cx="{x}" cy="52" r="5" fill="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid} ({role})</text>'
            condition+=f'<circle cx="{x}" cy="52" r="5" fill="none" stroke="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid} ({role})</text>'
        paired+='<line x1="90" y1="480" x2="930" y2="480" class="axis"/><line x1="90" y1="100" x2="90" y2="480" class="axis"/>'
        for f in (0,.25,.5,.75,1):
            x=100+f*800; y=100+f*380; paired+=f'<text x="{x}" y="510">{int(-50+f*200)}</text><text x="84" y="{y+3}">{int(50-f*100)}</text>'
        for i,c in enumerate(wave23_environment_plan()): condition+=f'<text x="{110+i*40}" y="480" font-size="8">{c.seed}</text>'
        _write_wave11_svg(OUTPUT_DIR/"wave23_paired_effect.svg","Wave23 confirmatory paired effects",paired)
        _write_wave11_svg(OUTPUT_DIR/"wave23_condition_effects.svg","Wave23 primary IT2 cell gate; TSK descriptive",condition)
        payload["plots"]=[str(OUTPUT_DIR/"wave23_paired_effect.svg"),str(OUTPUT_DIR/"wave23_condition_effects.svg")]
    summary=[]
    for comp in ranking.get("comparisons",[]):
        tv=comp.get("aggregate_support",{}).get("median_tv_reduction_fraction",{}); total=comp.get("aggregate_support",{}).get("median_total_iae_degradation_fraction",{})
        summary.append({"comparator":comp["comparator"],"primary":comp["primary"],"pass_count":comp["pass_count"],"cell_gate_pass":comp.get("cell_gate_pass"),
            "aggregate_support_gate_pass":comp.get("aggregate_support_gate_pass"),"claim_supported":comp.get("claim_supported"),"tv_ci95_low":tv.get("ci95_low"),"total_iae_ci95_high":total.get("ci95_high")})
    _wave17_raw_csv(OUTPUT_DIR/"wave23_summary.csv",summary,("comparator","primary","pass_count","cell_gate_pass","aggregate_support_gate_pass","claim_supported","tv_ci95_low","total_iae_ci95_high"))
    (OUTPUT_DIR/"wave23_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def write_wave21_pilot_artifacts(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    fields=("domain","regime","seed","controller_id","status","error_type","error_message","total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave21_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave21_pilot_raw.csv",rows,fields)
    (OUTPUT_DIR/"wave21_pilot_raw.json").write_text(json.dumps(rows,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    decision=rank_wave21_pilot(rows)
    summary=[{"seed":p["seed"],"stratum":p["stratum"],"total_iae_degradation_fraction":p["total_iae_degradation_fraction"],"tv_reduction_fraction":p["tv_reduction_fraction"],"chatter_nonincrease":p["chatter_nonincrease"],"no_added_violations":p["no_added_violations"]} for p in decision.get("pairs",[])]
    _wave17_raw_csv(OUTPUT_DIR/"wave21_pilot_summary.csv",summary,("seed","stratum","total_iae_degradation_fraction","tv_reduction_fraction","chatter_nonincrease","no_added_violations"))
    payload={"pilot_decision":decision,"raw_row_count":len(rows),"max_runs":116,"final_evaluation_authorized_by_rule":bool(decision.get("proceed")),"deadband_source":"None triangular MF alpha=0.5 cut"}
    (OUTPUT_DIR/"wave21_pilot_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def write_wave21_summary(rows,pilot_decision):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    fields=("domain","regime","seed","controller_id","status","error_type","error_message","total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave21_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave21_raw.csv",rows,fields); ranking=rank_wave21(rows)
    payload={"pilot_decision":pilot_decision,"ranking":ranking,"raw_row_count":len(rows),"output_policy":WAVE21_OUTPUT_POLICY,
        "deadband_source":{"term":"None","alpha":.5,"provenance":"half-width of fixed alpha=0.5 cut derived from supplied symmetric triangular MF geometry"},
        "command_semantics":{"raw":"Wave21 output after play operator and range clamp, before shared CommonOutputConditioner","applied":"downstream shared CommonOutputConditioner, identical for every controller"},
        "bootstrap":{"resamples":10000,"seed":318111,"confidence":.95},"runtime_report_only":None,"plots":None}
    if ranking["validation_complete"]:
        payload["runtime_report_only"]=wave21_runtime_benchmark()
        colors={WAVE21_TSK_ID:"#1f77b4",WAVE21_IT2_ID:"#e67e22",WAVE21_WAVE18_ABLATION_ID:"#888888"}
        omitted=sum(p["tv_reduction_fraction"] is None or p["total_iae_degradation_fraction"] is None for co in ranking["comparisons"] for p in co["pairs"])
        paired=f'<text x="500" y="74">Undefined TV and/or total IAE: {omitted} pair(s) omitted</text><text x="500" y="540">TV reduction (%)</text><text transform="translate(24,280) rotate(-90)">Total IAE degradation (%)</text>'
        condition='<text x="500" y="535">Evaluation condition</text><text transform="translate(24,280) rotate(-90)">Gate result</text><line x1="90" y1="460" x2="930" y2="460" class="axis"/><line x1="90" y1="100" x2="90" y2="460" class="axis"/><line x1="85" y1="130" x2="90" y2="130" class="axis"/><line x1="85" y1="390" x2="90" y2="390" class="axis"/><text x="80" y="134">Pass</text><text x="80" y="394">Fail</text>'
        for co in ranking["comparisons"]:
            ci=list(colors).index(co["comparator"])
            for i,p in enumerate(co["pairs"]):
                tv=p["tv_reduction_fraction"]; total=p["total_iae_degradation_fraction"]
                if tv is not None and total is not None:
                    x=100+max(0,min(1,(tv+.5)/2))*800+(ci-1)*5; y=90+max(0,min(1,.5-total))*390
                    paired+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[co["comparator"]]}"><title>{co["comparator"]} seed={p["seed"]}</title></circle>'
                x=110+i*40+(ci-1)*7; y=130 if p["tradeoff_pass"] else 390
                condition+=f'<circle cx="{x}" cy="{y}" r="5" fill="{"#239b56" if p["tradeoff_pass"] else "#cb4335"}" stroke="{colors[co["comparator"]]}"><title>{co["comparator"]} seed={p["seed"]}</title></circle>'
        for i,(cid,color) in enumerate(colors.items()):
            x=130+i*285
            paired+=f'<circle cx="{x}" cy="52" r="5" fill="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'
            condition+=f'<circle cx="{x}" cy="52" r="5" fill="none" stroke="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'
        paired+='<line x1="90" y1="480" x2="930" y2="480" class="axis"/><line x1="90" y1="90" x2="90" y2="480" class="axis"/>'
        for f in (0,.25,.5,.75,1):
            x=100+f*800; y=90+f*390; paired+=f'<text x="{x}" y="510">{int(-50+f*200)}</text><text x="84" y="{y+3}">{int(50-f*100)}</text>'
        _write_wave11_svg(OUTPUT_DIR/"wave21_paired_effect.svg","Wave21 alpha-cut play-hysteresis paired effects",paired)
        _write_wave11_svg(OUTPUT_DIR/"wave21_condition_effects.svg","Wave21 per-condition primary and secondary gates",condition)
        payload["plots"]=[str(OUTPUT_DIR/"wave21_paired_effect.svg"),str(OUTPUT_DIR/"wave21_condition_effects.svg")]
    summary=[{"comparator":c["comparator"],"primary":c["primary"],"pass_count":c["pass_count"],"claim_supported":c["claim_supported"],"median_tv_reduction_fraction":c["bootstrap"]["median_tv_reduction_fraction"]["median"],"median_total_iae_degradation_fraction":c["bootstrap"]["median_total_iae_degradation_fraction"]["median"]} for c in ranking.get("comparisons",[])]
    _wave17_raw_csv(OUTPUT_DIR/"wave21_summary.csv",summary,("comparator","primary","pass_count","claim_supported","median_tv_reduction_fraction","median_total_iae_degradation_fraction"))
    (OUTPUT_DIR/"wave21_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def write_wave20_pilot_artifacts(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    fields=("domain","regime","seed","controller_id","status","error_type","error_message","total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave20_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave20_pilot_raw.csv",rows,fields)
    (OUTPUT_DIR/"wave20_pilot_raw.json").write_text(json.dumps(rows,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    decision=rank_wave20_pilot(rows)
    summary=[{"seed":p["seed"],"stratum":p["stratum"],"total_iae_degradation_fraction":p["total_iae_degradation_fraction"],"tv_reduction_fraction":p["tv_reduction_fraction"],"chatter_nonincrease":p["chatter_nonincrease"],"no_added_violations":p["no_added_violations"]} for p in decision.get("pairs",[])]
    _wave17_raw_csv(OUTPUT_DIR/"wave20_pilot_summary.csv",summary,("seed","stratum","total_iae_degradation_fraction","tv_reduction_fraction","chatter_nonincrease","no_added_violations"))
    payload={"pilot_decision":decision,"raw_row_count":len(rows),"max_runs":116,"final_evaluation_authorized_by_rule":bool(decision.get("proceed")),"deadband_source":"supplied output MF None"}
    (OUTPUT_DIR/"wave20_pilot_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def write_wave20_summary(rows,pilot_decision):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    fields=("domain","regime","seed","controller_id","status","error_type","error_message","total_iae_normalized","event_iae_normalized","command_total_variation","command_chatter_count","violations","wave20_diagnostics_trace")
    _wave17_raw_csv(OUTPUT_DIR/"wave20_raw.csv",rows,fields); ranking=rank_wave20(rows)
    payload={"pilot_decision":pilot_decision,"ranking":ranking,"raw_row_count":len(rows),"output_policy":WAVE20_OUTPUT_POLICY,
        "deadband_source":{"term":"None","provenance":"half support width derived from supplied output MF; validated normal, finite, symmetric about output midpoint"},
        "command_semantics":{"raw":"Wave20 output after play operator and range clamp, before shared CommonOutputConditioner","applied":"downstream shared CommonOutputConditioner, retained identically for every controller"},
        "bootstrap":{"resamples":10000,"seed":317111,"confidence":.95},"runtime_report_only":None,"plots":None}
    if ranking["validation_complete"]:
        payload["runtime_report_only"]=wave20_runtime_benchmark()
        colors={WAVE20_TSK_ID:"#1f77b4",WAVE20_IT2_ID:"#e67e22",WAVE20_WAVE18_ABLATION_ID:"#888888"}
        omitted=sum(p["tv_reduction_fraction"] is None or p["total_iae_degradation_fraction"] is None for c in ranking["comparisons"] for p in c["pairs"])
        paired=f'<text x="500" y="74">Undefined TV and/or total IAE: {omitted} pair(s) omitted</text><text x="500" y="540">TV reduction (%)</text><text transform="translate(24,280) rotate(-90)">Total IAE degradation (%)</text>'
        condition='<text x="500" y="535">Evaluation condition</text><text transform="translate(24,280) rotate(-90)">Gate result</text><line x1="90" y1="460" x2="930" y2="460" class="axis"/><line x1="90" y1="100" x2="90" y2="460" class="axis"/><line x1="85" y1="130" x2="90" y2="130" class="axis"/><line x1="85" y1="390" x2="90" y2="390" class="axis"/><text x="80" y="134">Pass</text><text x="80" y="394">Fail</text>'
        for comp in ranking["comparisons"]:
            ci=list(colors).index(comp["comparator"])
            for i,p in enumerate(comp["pairs"]):
                tv=p["tv_reduction_fraction"]; total=p["total_iae_degradation_fraction"]
                if tv is not None and total is not None:
                    x=100+max(0,min(1,(tv+.5)/2))*800+(ci-1)*5; y=90+max(0,min(1,.5-total))*390
                    paired+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[comp["comparator"]]}"><title>{comp["comparator"]} seed={p["seed"]} TV={tv:.3f} totalIAE={total:.3f}</title></circle>'
                x=110+i*40+(ci-1)*7; y=130 if p["tradeoff_pass"] else 390
                condition+=f'<circle cx="{x}" cy="{y}" r="5" fill="{"#239b56" if p["tradeoff_pass"] else "#cb4335"}" stroke="{colors[comp["comparator"]]}"><title>{comp["comparator"]} seed={p["seed"]}</title></circle>'
        for i,(cid,color) in enumerate(colors.items()):
            x=130+i*285
            paired+=f'<circle cx="{x}" cy="52" r="5" fill="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'
            condition+=f'<circle cx="{x}" cy="52" r="5" fill="none" stroke="{color}"/><text class="comparator-legend" x="{x+10}" y="56">{cid}</text>'
        paired+='<line x1="90" y1="480" x2="930" y2="480" class="axis"/><line x1="90" y1="90" x2="90" y2="480" class="axis"/>'
        for frac in (0,.25,.5,.75,1):
            x=100+frac*800; y=90+frac*390; paired+=f'<text x="{x}" y="510">{int(-50+frac*200)}</text><text x="84" y="{y+3}">{int(50-frac*100)}</text>'
        _write_wave11_svg(OUTPUT_DIR/"wave20_paired_effect.svg","Wave20 linguistic play-hysteresis paired effects",paired)
        _write_wave11_svg(OUTPUT_DIR/"wave20_condition_effects.svg","Wave20 per-condition primary and secondary gates",condition)
        payload["plots"]=[str(OUTPUT_DIR/"wave20_paired_effect.svg"),str(OUTPUT_DIR/"wave20_condition_effects.svg")]
    summary=[{"comparator":c["comparator"],"primary":c["primary"],"pass_count":c["pass_count"],"claim_supported":c["claim_supported"],"median_tv_reduction_fraction":c["bootstrap"]["median_tv_reduction_fraction"]["median"],"median_total_iae_degradation_fraction":c["bootstrap"]["median_total_iae_degradation_fraction"]["median"]} for c in ranking.get("comparisons",[])]
    _wave17_raw_csv(OUTPUT_DIR/"wave20_summary.csv",summary,("comparator","primary","pass_count","claim_supported","median_tv_reduction_fraction","median_total_iae_degradation_fraction"))
    (OUTPUT_DIR/"wave20_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def _wave15_diagnostic_summary(rows):
    values={"entropy_normalized":[],"readiness_heuristic":[],"q":[],"gain":[],"rho":[]}
    for row in rows:
        for step in row.get("wave15_diagnostics_trace") or ():
            for key in values:
                if step.get(key) is not None: values[key].append(float(step[key]))
    return {key:{"count":len(xs),"mean":sum(xs)/len(xs) if xs else None,"median":_median_defined(xs),
        "min":min(xs) if xs else None,"max":max(xs) if xs else None} for key,xs in values.items()}

def rank_wave15(rows,selected_id):
    plan=wave15_environment_plan(); roster=(selected_id,)+WAVE15_FINAL_REFERENCES
    expected={(c.domain,c.regime,c.seed,cid) for c in plan for cid in roster}
    observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    errors=[]
    if len(rows)!=80: errors.append("expected 80 rows, got {}".format(len(rows)))
    if len(set(observed))!=len(observed): errors.append("duplicate rows")
    if set(observed)!=expected: errors.append("missing or unexpected planned row")
    if any(r.get("status")!="ok" for r in rows): errors.append("failed/non-ok evaluation row")
    if errors: return {"validation_complete":False,"validation_errors":errors,"row_count":len(rows),
        "primary_claims_supported":{WAVE15_TSK_ID:False,WAVE15_IT2_ID:False},"comparisons":[],"inferential_results_suppressed":True}
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    comparisons=[]
    for ix,refid in enumerate(WAVE15_FINAL_REFERENCES):
        pairs=[]
        for case in plan:
            cand=indexed[(case.domain,case.regime,case.seed,selected_id)]; ref=indexed[(case.domain,case.regime,case.seed,refid)]
            pairs.append({"seed":case.seed,"stratum":_wave11_stratum(case),"violation_count_difference":cand["violations"]-ref["violations"],
                **_wave15_pair(cand,ref)})
        boot={key:_wave15_bootstrap([p[source] for p in pairs],312011+ix+100*j) for j,(key,source) in enumerate((
            ("median_tv_reduction_fraction","tv_reduction_fraction"),("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
            ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),("median_violation_count_difference","violation_count_difference")))}
        passes=sum(p["tradeoff_pass"] for p in pairs); primary=refid in (WAVE15_TSK_ID,WAVE15_IT2_ID)
        comparisons.append({"comparator":refid,"primary_claim":primary,"pass_count":passes,
            "claim_supported":bool(primary and passes>=15),"stratum_pass_counts":{s:sum(p["tradeoff_pass"] for p in pairs if p["stratum"]==s) for s in ("noise_only","outlier_only","combined")},
            "failure_reasons":analyze_wave12_tsk_gate_failures(pairs),"bootstrap":boot,"pairs":pairs})
    selected_rows=[indexed[(c.domain,c.regime,c.seed,selected_id)] for c in plan]
    candidate=next(x for x in WAVE15_CANDIDATES if x["controller_id"]==selected_id)
    return {"validation_complete":True,"validation_errors":[],"row_count":80,"failure_counts":{cid:0 for cid in roster},
        "stratum_counts":{"noise_only":6,"outlier_only":6,"combined":8},"selected_candidate":candidate,
        "evidence_weight_diagnostics":_wave15_diagnostic_summary(selected_rows),
        "adaptation_active":candidate["method"]=="uncertainty_aware" and
            _wave15_diagnostic_summary(selected_rows)["q"]["max"] is not None and
            _wave15_diagnostic_summary(selected_rows)["q"]["max"]>_wave15_diagnostic_summary(selected_rows)["q"]["min"],
        "adaptation_status":("not_selected_plain_winner" if candidate["method"]=="plain" else
            "active" if _wave15_diagnostic_summary(selected_rows)["q"]["max"] is not None and
                _wave15_diagnostic_summary(selected_rows)["q"]["max"]>_wave15_diagnostic_summary(selected_rows)["q"]["min"] else "configured_but_not_varying"),
        "comparisons":comparisons,"primary_claims_supported":{x["comparator"]:x["claim_supported"] for x in comparisons if x["primary_claim"]}}

def benchmark_wave15_compute(selected_id,warmup_repetitions=5,timed_repetitions=20):
    import time
    candidate=next((x for x in WAVE15_CANDIDATES if x["controller_id"]==selected_id),None)
    if candidate is None: raise ValueError("benchmark candidate outside frozen Wave15 grid")
    observations=((.04,0.0,0.0),(.11,0.02,.03),(.05,0.0,0.0))
    controllers={selected_id:EvidenceWeightedPFCController(312999,candidate),
        WAVE15_ORIGINAL_PFC_ID:PFCSearchController(312999,.12,.70,True),
        WAVE15_TSK_ID:Wave12FuzzyController(WAVE15_TSK_ID),WAVE15_IT2_ID:Wave12FuzzyController(WAVE15_IT2_ID),
        "mamdani":Comparator("mamdani")}
    report={}
    for cid,ctrl in controllers.items():
        for _ in range(warmup_repetitions):
            for obs in observations: ctrl.command(obs)
        samples=[]
        for _ in range(timed_repetitions):
            for obs in observations:
                start=time.perf_counter_ns(); ctrl.command(obs); samples.append(time.perf_counter_ns()-start)
        report[cid]={"warmup_calls":warmup_repetitions*len(observations),"timed_calls":len(samples),
            "median_microseconds_per_call":_median_defined(x/1000 for x in samples),
            "p95_microseconds_per_call":sorted(samples)[math.ceil(.95*len(samples))-1]/1000,
            "controller_parameters":(candidate if cid==selected_id else
                {"scale":.12,"rho":.70,"reliability":True} if cid==WAVE15_ORIGINAL_PFC_ID else
                {"method":"zero_order_tsk","scale":.8} if cid==WAVE15_TSK_ID else
                {"method":"interval_type2_mamdani","fou_width":.05} if cid==WAVE15_IT2_ID else {"method":"classic_mamdani"}),
            "scope":"isolated command compute only; init excluded; report-only and excluded from gate"}
    return report

def _wave15_plot_data(ranking):
    return [{"comparator":c["comparator"],"primary_claim":c["primary_claim"],"pairs":[{
        "seed":p["seed"],"tradeoff_pass":p["tradeoff_pass"],"tv_reduction_fraction":p["tv_reduction_fraction"],
        "total_iae_degradation_fraction":p["total_iae_degradation_fraction"]} for p in c["pairs"]]} for c in ranking["comparisons"]]

def _write_wave15_plots(ranking):
    plotdir=OUTPUT_DIR; plotdir.mkdir(parents=True,exist_ok=True); data=_wave15_plot_data(ranking)
    colors={WAVE15_TSK_ID:"#c0392b",WAVE15_IT2_ID:"#2874a6",WAVE15_ORIGINAL_PFC_ID:"#7d3c98"}
    labels={WAVE15_TSK_ID:"EW-PFC vs TSK (.8)",WAVE15_IT2_ID:"EW-PFC vs IT2 (.05)",WAVE15_ORIGINAL_PFC_ID:"EW-PFC vs original PFC"}
    left,top,width,height=90,65,840,400
    body=f'<text x="500" y="540" text-anchor="middle">{WAVE15_X_LABEL}</text><text transform="translate(24,285) rotate(-90)">{WAVE15_Y_LABEL}</text>'
    for i in range(5):
        f=i/4; x=left+f*width; y=top+f*height
        body+=f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+height}" class="grid"/><line x1="{left}" y1="{y}" x2="{left+width}" y2="{y}" class="grid"/>'
        body+=f'<text x="{x}" y="{top+height+18}" text-anchor="middle" class="small">{-50+f*200:.0f}%</text><text x="{left-10}" y="{y+4}" text-anchor="end" class="small">{50-f*100:.0f}%</text>'
    body+=f'<line x1="{left}" y1="{top+height}" x2="{left+width}" y2="{top+height}" class="axis"/><line x1="{left}" y1="{top}" x2="{left}" y2="{top+height}" class="axis"/>'
    for comp in data:
        for p in comp["pairs"]:
            x=left+max(0,min(1,(p["tv_reduction_fraction"]+.5)/2))*width
            y=top+max(0,min(1,(.5-p["total_iae_degradation_fraction"])/1))*height
            body+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[comp["comparator"]]}"><title>{comp["comparator"]}; {p["seed"]}; pass={p["tradeoff_pass"]}</title></circle>'
    for i,cid in enumerate(WAVE15_FINAL_REFERENCES):
        x=100+i*295; body+=f'<line x1="{x}" y1="505" x2="{x+20}" y2="505" stroke="{colors[cid]}" stroke-width="4"/><text x="{x+26}" y="509" class="small">{labels[cid]}</text>'
    _write_wave11_svg(plotdir/"wave15_paired_effect.svg","Wave15: evidence-weighted PFC paired effects",body)
    body='<text x="500" y="540" text-anchor="middle">Evaluation condition seed</text><text transform="translate(24,285) rotate(-90)">Per-condition TV reduction (%)</text>'
    for tick in (-50,0,50,100,150):
        y=65+(150-tick)/200*400; body+=f'<line x1="90" y1="{y}" x2="930" y2="{y}" class="grid"/><text x="80" y="{y+4}" text-anchor="end" class="small">{tick}%</text>'
    for i in (0,4,9,14,19):
        x=90+(i+.5)*42; body+=f'<line x1="{x}" y1="65" x2="{x}" y2="465" class="grid"/><text x="{x}" y="483" text-anchor="middle" class="small">{312101+i}</text>'
    body+='<line x1="90" y1="465" x2="930" y2="465" class="axis"/><line x1="90" y1="65" x2="90" y2="465" class="axis"/>'
    for comp in data:
        for i,p in enumerate(comp["pairs"]):
            x=90+(i+.5)*42; y=65+(150-p["tv_reduction_fraction"]*100)/200*400; fill="#239b56" if p["tradeoff_pass"] else "#cb4335"
            shape=(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{fill}" stroke="{colors[comp["comparator"]]}"/>' if comp["comparator"]==WAVE15_TSK_ID else
                f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" fill="{fill}" stroke="{colors[comp["comparator"]]}"/>')
            body+=shape
    for i,cid in enumerate(WAVE15_FINAL_REFERENCES):
        x=105+i*290; body+=f'<text x="{x}" y="518" class="small" fill="{colors[cid]}">{labels[cid]}</text>'
    _write_wave11_svg(plotdir/"wave15_condition_effects.svg","Wave15: evidence-weighted per-condition effects and gate",body)
    return [str(plotdir/"wave15_paired_effect.svg"),str(plotdir/"wave15_condition_effects.svg")]

def write_wave15_summary(rows,calibration_rows,selection):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"wave15_raw.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    ranking=rank_wave15(rows,selection["selected"]["controller_id"])
    if not ranking["validation_complete"]:
        payload={"ranking":ranking,"selection":selection,"calibration_rows":calibration_rows,"raw_row_count":len(rows),"plots":None,"compute_time_report_only":None}
        (OUTPUT_DIR/"wave15_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        return payload
    plots=_write_wave15_plots(ranking)
    try: benchmark={"status":"ok","controllers":benchmark_wave15_compute(selection["selected"]["controller_id"])}
    except Exception as exc: benchmark={"status":"unavailable","error_type":type(exc).__name__,"error_message":str(exc),"scope":"report-only; claims/bootstrap/plots unaffected"}
    payload={"ranking":ranking,"selection":selection,"calibration_rows":calibration_rows,"raw_row_count":len(rows),"plots":plots,
        "compute_time_report_only":benchmark,"bootstrap":{"method":"paired percentile bootstrap median CIs","resamples":10000,"master_seed":312011,"confidence":.95}}
    with (OUTPUT_DIR/"wave15_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        fields=("comparator","primary_claim","pass_count","claim_supported","median_tv_reduction_fraction","median_event_iae_degradation_fraction","median_total_iae_degradation_fraction","median_violation_count_difference","noise_only_passes","outlier_only_passes","combined_passes")
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for c in ranking["comparisons"]:
            b=c["bootstrap"]; writer.writerow({"comparator":c["comparator"],"primary_claim":c["primary_claim"],"pass_count":c["pass_count"],"claim_supported":c["claim_supported"],
                "median_tv_reduction_fraction":b["median_tv_reduction_fraction"]["median"],"median_event_iae_degradation_fraction":b["median_event_iae_degradation_fraction"]["median"],
                "median_total_iae_degradation_fraction":b["median_total_iae_degradation_fraction"]["median"],"median_violation_count_difference":b["median_violation_count_difference"]["median"],
                "noise_only_passes":c["stratum_pass_counts"]["noise_only"],"outlier_only_passes":c["stratum_pass_counts"]["outlier_only"],"combined_passes":c["stratum_pass_counts"]["combined"]})
    (OUTPUT_DIR/"wave15_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def softmax_command_from_confidences(term_confidences, profile=None):
    """Decode source-FIS output terms with centroid representatives in source order."""
    profile=load_supplied_fis_profile() if profile is None else profile
    terms=tuple(mf["name"] for mf in profile.outputs[0]["memberships"])
    scores=dict(term_confidences)
    if set(scores)!=set(terms):
        raise ValueError("softmax confidences must exactly cover source FIS output terms")
    mus=[float(scores[name]) for name in terms]
    if any(not math.isfinite(mu) or not 0<=mu<=1 for mu in mus):
        raise ValueError("softmax confidence must be finite and in [0,1]")
    reps=derive_term_representatives(profile)
    logits=[4*(mu-max(mus)) for mu in mus]
    weights=[math.exp(max(-40,min(0,logit))) for logit in logits]
    return sum(w*reps[name] for w,name in zip(weights,terms))/sum(weights)

def _fixed_coverage_evaluate(inputs,profile,knobs):
    names=("Speed","Angle","Acceleration")
    key=tuple(inputs[name] for name in names)
    projected=_COVERAGE_PROJECTION_CACHE.get(key)
    if projected is None:
        try:
            return profile.evaluate(inputs)
        except ValueError as exc:
            if str(exc)!="aggregated membership has zero or non-finite area": raise
            projected=r29c._nearest_rule_projection(inputs,profile,knobs)[0]
            _COVERAGE_PROJECTION_CACHE[key]=tuple(projected[name] for name in names)
            return profile.evaluate(projected)
    return profile.evaluate(dict(zip(names,projected)))

def _wave12_effective_inputs(inputs,profile,knobs):
    names=("Speed","Angle","Acceleration"); key=tuple(inputs[n] for n in names)
    projected=_COVERAGE_PROJECTION_CACHE.get(key)
    if projected is not None: return dict(zip(names,projected))
    try:
        profile.evaluate(inputs); return dict(inputs)
    except ValueError as exc:
        if str(exc)!="aggregated membership has zero or non-finite area": raise
        projected=r29c._nearest_rule_projection(inputs,profile,knobs)[0]
        _COVERAGE_PROJECTION_CACHE[key]=tuple(projected[n] for n in names)
        return dict(projected)

def _wave17_effective_evaluate(inputs,profile,knobs):
    """Evaluate Wave17 FIS once on covered/cached input, projecting only after zero-area failure."""
    names=("Speed","Angle","Acceleration"); key=tuple(inputs[n] for n in names)
    cached=_COVERAGE_PROJECTION_CACHE.get(key)
    if cached is not None:
        effective=dict(zip(names,cached))
        result=profile.evaluate(effective)
    else:
        effective=dict(inputs)
        try:
            result=profile.evaluate(effective)
        except ValueError as exc:
            if str(exc)!="aggregated membership has zero or non-finite area": raise
            effective=r29c._nearest_rule_projection(effective,profile,knobs)[0]
            _COVERAGE_PROJECTION_CACHE[key]=tuple(effective[n] for n in names)
            result=profile.evaluate(effective)
    projection={"applied":effective!=inputs,"requested_inputs":dict(inputs),"effective_inputs":effective}
    return effective,result,projection

def sensor_corruption_stream(seed,regime,steps=HORIZON):
    """Seeded sensor-only innovations, independent of controller identity or state."""
    rng=random.Random(seed^0x4D2); stream=[]
    sigma=float(regime.get("sensor_noise",0.0))
    probability=float(regime.get("sensor_outlier_probability",0.0))
    magnitude=float(regime.get("sensor_outlier_magnitude",0.0))
    for _ in range(steps):
        gaussian=sigma*rng.gauss(0.0,1.0)
        impulse=0.0
        if probability>0 and rng.random()<probability:
            impulse=magnitude*(1.0 if rng.random()<.5 else -1.0)
        stream.append((gaussian,impulse))
    return tuple(stream)

def _true_state_errors(target,true_states):
    return [abs(float(target)-float(state)) for state in true_states]

class ScreeningPlant:
    """Normalized [-1,1] state; fixed explicit model per application class."""
    def __init__(self, domain, regime, seed):
        self.domain,self.regime=domain,regime
        self.observation_corruption=sensor_corruption_stream(seed,regime,HORIZON)
        self.packet_rng=random.Random(seed^0x91)
        self.x,self.v=0.0,0.0; self.command_delay=[]; self.obs_history=[]
        self.bank=[0.0,0.0,0.0]; self.i=0; self.violations=0
        self.target=regime.get("reference_target",.65 if domain=="nonlinear_tank" else .55 if domain=="thermal_delay" else 0.0)
        self.start,self.end=regime.get("fault_start",20),regime.get("fault_end",50)
    def observe(self):
        error=self.target-self.x
        noise,outlier=self.observation_corruption[min(self.i,HORIZON-1)]
        state_scale={"robot_drive":1.0,"servo_backlash":1.0,"thermal_delay":.55,
                     "nonlinear_tank":.65,"redundant_actuators":1.0}[self.domain]
        observed=max(-1.0,min(1.0,(error+noise+outlier)/state_scale))
        delay=self.regime.get("observation_delay",0)
        self.obs_history.append(observed)
        if delay and self.i>=delay: observed=self.obs_history[-(delay+1)]
        rate_scale={"robot_drive":1.0,"servo_backlash":1.0,"thermal_delay":.75,
                    "nonlinear_tank":.8,"redundant_actuators":1.0}[self.domain]
        normalized_rate=max(-1.0,min(1.0,self.v/rate_scale))
        return observed,-normalized_rate,normalized_rate
    def step(self, command):
        u=max(-1.0,min(1.0,command)); p=self.regime
        active=self.start<=self.i<self.end
        disturbance=p.get("disturbance",0.0) if active else 0.0
        loss=p.get("effectiveness_loss",0.0) if active else 0.0
        gain=p.get("gain",1.0) if active else 1.0
        if self.domain=="robot_drive":
            self.v+=DT*((gain*(1-loss)*u-self.v)/.45-.20*self.v+disturbance)
            self.x+=DT*self.v
        elif self.domain=="servo_backlash":
            ueff=0.0 if abs(u)<(.12 if active else .06) else u
            friction=.08*(1 if self.v>0 else -1 if self.v<0 else 0)
            self.v+=DT*(gain*(1-loss)*ueff-.28*self.v-friction)/.55
            self.x+=DT*self.v
        elif self.domain=="thermal_delay":
            self.command_delay.append(u)
            command_delay=p.get("plant_delay",0)
            delayed=self.command_delay[-1-command_delay] if self.i>=command_delay else 0.0
            self.v=(-self.x+gain*(1-loss)*delayed+disturbance)/1.4
            self.x+=DT*self.v
        elif self.domain=="nonlinear_tank":
            self.command_delay.append(u)
            tank_u=u
            wave5_delay=p.get("wave5_delay_steps")
            if wave5_delay is not None:
                delayed_index=self.i-wave5_delay
                tank_u=self.command_delay[delayed_index] if delayed_index>=0 else 0.0
            amplitude=p.get("wave5_disturbance_amplitude",p.get("disturbance",0.0))
            disturbance=amplitude if active else 0.0
            inflow=.9*math.sqrt(max(0,tank_u))*(1-loss)
            outflow=.32*math.sqrt(max(0,self.x))
            self.v=gain*inflow-outflow+disturbance
            self.x+=DT*self.v
        elif self.domain=="redundant_actuators":
            if not (active and self.packet_rng.random()<p.get("packet_loss",0.0)):
                health=(1-loss,1.0,1.0)
                self.bank=[gain*u*h for h in health]
            self.v=(sum(self.bank)/3-self.x)/.65+disturbance
            self.x+=DT*self.v
        else: raise ValueError("unknown domain")
        lo=0.0 if self.domain=="nonlinear_tank" else -1.0
        old=self.x; self.x=max(lo,min(1.0,self.x))
        self.violations+=int(old!=self.x)
        self.i+=1
        return self.x,self.v

class PFCSearchController:
    def __init__(self,seed,scale,rho,reliability):
        self.engine=EngineeredPFC(POP32); self.engine.reset(seed)
        self.scale,self.rho,self.reliability=scale,rho,reliability
        self.state=0.0
        self.profile=load_supplied_fis_profile()
        self.coverage_knobs=r29c._config()
    def command(self,obs):
        return self.command_with_parameters(obs,self.scale,self.rho,self.reliability)
    def command_with_parameters(self,obs,scale,rho,reliability):
        e,de,a=obs
        inputs={"Speed":85*e,"Angle":45*de,"Acceleration":120*a}
        key=tuple(inputs[name] for name in ("Speed","Angle","Acceleration"))
        cached=_COVERAGE_PROJECTION_CACHE.get(key)
        if cached is not None:
            inputs=dict(zip(("Speed","Angle","Acceleration"),cached))
            diag=self.engine.step(inputs)
        else:
            try:
                # EngineeredPFC evaluates before RNG draws/state mutation; avoid an
                # extra full FIS evaluation on ordinary covered inputs.
                diag=self.engine.step(inputs)
            except ValueError as exc:
                if str(exc)!="aggregated membership has zero or non-finite area": raise
                inputs=r29c._nearest_rule_projection(inputs,self.profile,self.coverage_knobs)[0]
                _COVERAGE_PROJECTION_CACHE[key]=tuple(inputs[name] for name in ("Speed","Angle","Acceleration"))
                diag=self.engine.step(inputs)
        bank=next(row for row in diag.term_banks if row.term==diag.selected_term)
        sign=1.0 if diag.selected_group=="POS" else -1.0 if diag.selected_group=="NEG" else 0.0
        evidence=sign*bank.A_fraction if sign and bank.A_fraction>0 and diag.reliability>0 else 0.0
        self.state=rho*self.state if evidence==0 else rho*self.state+(1-rho)*evidence
        active_sign=sign if evidence else 0.0
        state_sign=1 if self.state>0 else -1 if self.state<0 else 0
        strength=abs(self.state) if rho else diag.confidence
        if reliability: strength*=diag.reliability
        raw=active_sign*strength*85 if active_sign and (not rho or state_sign==active_sign) else 0.0
        self.last_diagnostics={"selected_term":diag.selected_term,"selected_group":diag.selected_group,
            "selection_basis":diag.selection_basis,"evidence":evidence,"fuzzy_reliability":diag.reliability,
            "confidence":diag.confidence,"evidence_state":self.state,"active_scale":scale,
            "active_rho":rho,"reliability_enabled":bool(reliability),
            "zero_active_all_terms":all(row.A_fraction==0 for row in diag.term_banks),
            "term_bank_occupancy":{row.term:{"PE":row.PE_fraction,"P":row.P_fraction,"A":row.A_fraction} for row in diag.term_banks}}
        return scale*raw

class MeanFieldPFCSearchController:
    """PFC decoder with exact expected occupancy in place of finite bank draws."""
    def __init__(self,scale,rho,reliability=True):
        self.profile=load_supplied_fis_profile()
        self.mean_field=MeanFieldPFC(self.profile,scale,rho,reliability)
        self.coverage_knobs=r29c._config(); self.last_diagnostics={}
    def command(self,obs):
        started=time.perf_counter_ns()
        e,de,a=obs
        requested={"Speed":85*e,"Angle":45*de,"Acceleration":120*a}
        inputs=_wave12_effective_inputs(requested,self.profile,self.coverage_knobs)
        result=self.profile.evaluate(inputs)
        projection={"applied":inputs!=requested,"requested_inputs":requested,"effective_inputs":inputs}
        output=self.mean_field.command_from_confidences(result.term_confidences,projection=projection)
        self.mean_field.diagnostics["runtime_ns"]=time.perf_counter_ns()-started
        self.last_diagnostics=dict(self.mean_field.diagnostics)
        return output

class MeanFieldAllBankPFCController:
    """Fixed-gain centroid command from all exact expected term-bank occupancies."""
    def __init__(self):
        self.profile=load_supplied_fis_profile()
        self.mean_field=MeanFieldPFC(self.profile,1.0,0.0,True)
        self.coverage_knobs=r29c._config()
        self.terms=tuple(mf["name"] for mf in self.profile.outputs[0]["memberships"])
        self.centroids=tsk_singleton_representatives(self.profile)
        self.output_range=tuple(float(x) for x in self.profile.output_range)
        self.diagnostics={}

    def command(self,obs):
        started=time.perf_counter_ns()
        e,de,a=obs
        requested={"Speed":85*e,"Angle":45*de,"Acceleration":120*a}
        _,fis_result,projection=_wave17_effective_evaluate(requested,self.profile,self.coverage_knobs)
        # This advances every mean-field bank using the unchanged source transition model.
        self.mean_field.command_from_confidences(fis_result.term_confidences,projection=projection)
        occupancy_rows=self.mean_field.diagnostics["occupancy"]
        aggregate=wave17_all_bank_aggregate(occupancy_rows,self.centroids,self.terms)
        zero_mass=aggregate["zero_mass"]; raw=aggregate["weighted_centroid"]
        output=max(self.output_range[0],min(self.output_range[1],0.0 if zero_mass else raw))
        self.diagnostics={
            "method":"deterministic_mean_field_all_bank_centroid",
            "evidence_weight_interpretation":"size-biased heuristic n=A*(P+A) over exact expected occupancies; normalized weights are not calibrated probabilities",
            "evidence_numerators":aggregate["evidence_numerators"],"weights":aggregate["weights"],"evidence_mass":aggregate["mass"],
            "mass":aggregate["mass"],"zero_mass_fallback":zero_mass,"zero_mass":zero_mass,"entropy_normalized":aggregate["entropy_normalized"],
            "readiness_heuristic":aggregate["readiness_heuristic"],"weighted_centroid":raw,
            "occupancy":occupancy_rows,"selected_term_diagnostic_only":self.mean_field.diagnostics["selected_term"],
            "coverage_projection":projection,"output_range":self.output_range,
            "raw_command":raw,"command":output,"random_draws":0,
            "runtime_ns":time.perf_counter_ns()-started,
        }
        return output

def wave17_all_bank_aggregate(occupancies,centroids,terms=None):
    """Aggregate deterministic expected banks using the Wave15 size-biased heuristic."""
    terms=tuple(centroids) if terms is None else tuple(terms)
    if not terms or len(set(terms))!=len(terms) or set(terms)!=set(centroids) or set(terms)!=set(occupancies):
        raise ValueError("all-bank aggregation requires the exact named output terms")
    numerators={term:float(occupancies[term]["A"])*(float(occupancies[term]["P"])+float(occupancies[term]["A"]))
        for term in terms}
    if any(not math.isfinite(v) or v<0 for v in numerators.values()):
        raise ValueError("all-bank evidence mass must be finite and nonnegative")
    mass=sum(numerators.values()); zero_mass=mass<=0.0
    weights={term:(0.0 if zero_mass else numerators[term]/mass) for term in terms}
    entropy=0.0 if zero_mass or len(terms)<=1 else -sum(w*math.log(w) for w in weights.values() if w>0)/math.log(len(terms))
    entropy=max(0.0,min(1.0,entropy))
    readiness=0.0 if zero_mass else sum(weights[t]*(float(occupancies[t]["P"])+float(occupancies[t]["A"])) for t in terms)
    centroid=0.0 if zero_mass else sum(weights[t]*float(centroids[t]) for t in terms)
    return {"evidence_numerators":numerators,"weights":weights,"mass":mass,"zero_mass":zero_mass,
        "entropy_normalized":entropy,"readiness_heuristic":readiness,"weighted_centroid":centroid}

class MeanFieldReadinessGatedPFCController(MeanFieldAllBankPFCController):
    """Wave18 fixed population-readiness gate over the Wave17 all-bank centroid."""
    def command(self,obs):
        started=time.perf_counter_ns()
        e,de,a=obs
        requested={"Speed":85*e,"Angle":45*de,"Acceleration":120*a}
        _,fis_result,projection=_wave17_effective_evaluate(requested,self.profile,self.coverage_knobs)
        self.mean_field.command_from_confidences(fis_result.term_confidences,projection=projection)
        occupancy_rows=self.mean_field.diagnostics["occupancy"]
        aggregate=wave17_all_bank_aggregate(occupancy_rows,self.centroids,self.terms)
        readiness_raw=aggregate["readiness_heuristic"]
        centroid=aggregate["weighted_centroid"]
        gated=wave18_readiness_gate(readiness_raw,centroid,self.output_range)
        readiness=gated["readiness_effective"]
        zero_readiness=gated["zero_readiness"]
        raw=gated["raw_command"]; output=gated["command"]
        self.diagnostics={
            "method":"deterministic_mean_field_population_readiness_gate",
            "interpretation":"PFC-internal population-readiness gate; readiness is a heuristic, not a probability or calibrated confidence",
            "output_policy":WAVE18_OUTPUT_POLICY,
            "output_stage":"controller output after readiness gate and range clamp, before shared CommonOutputConditioner",
            "evidence_numerators":aggregate["evidence_numerators"],"weights":aggregate["weights"],
            "evidence_weight_interpretation":"size-biased heuristic n=A*(P+A) over exact expected occupancies; normalized weights are not calibrated probabilities",
            "mass":aggregate["mass"],"zero_mass":aggregate["zero_mass"],"zero_mass_fallback":aggregate["zero_mass"],
            "entropy_normalized":aggregate["entropy_normalized"],"readiness_raw":readiness_raw,
            "readiness_effective":readiness,"readiness_heuristic":readiness,
            "readiness_tolerance":WAVE18_READINESS_TOLERANCE,
            "readiness_clamped_by_roundoff":gated["clamped_by_roundoff"],
            "zero_readiness":zero_readiness,"weighted_centroid":centroid,"ungated_centroid_command":centroid,
            "raw_command":raw,"command":output,"controller_raw_command":raw,
            "controller_output_before_common_conditioner":output,"occupancy":occupancy_rows,
            "selected_term_diagnostic_only":self.mean_field.diagnostics["selected_term"],
            "coverage_projection":projection,"output_range":self.output_range,"gain":1.0,"rho":0.0,
            "random_draws":0,"runtime_ns":time.perf_counter_ns()-started,
        }
        return output

def wave18_readiness_gate(readiness,centroid,output_range):
    readiness=float(readiness); centroid=float(centroid)
    if not all(math.isfinite(x) for x in (readiness,centroid)):
        raise ValueError("population readiness and centroid must be finite")
    if readiness < -WAVE18_READINESS_TOLERANCE or readiness > 1.0+WAVE18_READINESS_TOLERANCE:
        raise ValueError("population readiness materially outside [0,1]")
    effective=min(1.0,max(0.0,readiness))
    clamped=effective!=readiness
    low,high=(float(x) for x in output_range)
    if not math.isfinite(low) or not math.isfinite(high) or low>high:
        raise ValueError("invalid source output range")
    raw=0.0 if effective<=0.0 else effective*centroid
    return {"readiness":effective,"readiness_raw":readiness,"readiness_effective":effective,
        "readiness_tolerance":WAVE18_READINESS_TOLERANCE,"clamped_by_roundoff":clamped,
        "raw_command":raw,"command":max(low,min(high,raw)),"zero_readiness":effective<=0.0}

class MeanFieldPersistentReadinessPFCController(MeanFieldReadinessGatedPFCController):
    """Wave19 reuses Wave18's target with the fixed Wave16 PFC persistence rho."""
    def __init__(self):
        super().__init__()
        self.persistence_state=0.0

    def reset(self):
        self.mean_field.reset()
        self.mean_field.diagnostics={}
        self.persistence_state=0.0
        self.diagnostics={}

    def command(self,obs):
        started=time.perf_counter_ns()
        target=super().command(obs)
        previous=self.persistence_state
        state,output=wave19_persistence_step(target,previous,self.output_range)
        self.persistence_state=output
        self.diagnostics={**self.diagnostics,
            "method":"deterministic_mean_field_population_readiness_gate_fixed_persistence",
            "interpretation":"Wave18 readiness target with PFC-internal fixed persistence; rho reused from Wave16 preregistered grid, not tuned on Wave18 outcomes",
            "readiness_target_command":self.diagnostics["raw_command"],
            "previous_persistence_state":previous,"persistence_state":self.persistence_state,
            "rho":WAVE19_RHO,"gain":1.0,
            "controller_specific_smoothing":"fixed PFC-internal persistence only",
            "controller_specific_rate_limit":False,
            "shared_common_output_conditioner":"retained downstream identically for every controller",
            "raw_command":state,"command":output,"controller_raw_command":state,
            "controller_output_before_common_conditioner":output,
            "output_policy":WAVE19_OUTPUT_POLICY,"runtime_ns":time.perf_counter_ns()-started}
        return output

def wave19_persistence_step(target,previous_state,output_range):
    target=float(target); previous_state=float(previous_state)
    if not all(math.isfinite(x) for x in (target,previous_state)): raise ValueError("Wave19 target and state must be finite")
    low,high=(float(x) for x in output_range)
    if not math.isfinite(low) or not math.isfinite(high) or low>high: raise ValueError("invalid source output range")
    raw=WAVE19_RHO*previous_state+(1.0-WAVE19_RHO)*target
    return raw,max(low,min(high,raw))

def wave20_linguistic_deadband(profile,tolerance=1e-9):
    output=profile.outputs[0]; midpoint=sum(float(x) for x in profile.output_range)/2
    matches=[mf for mf in output["memberships"] if mf["name"]=="None"]
    if len(matches)!=1: raise ValueError("Wave20 requires exactly one supplied output term named None")
    mf=matches[0]; params=tuple(float(x) for x in mf["parameters"])
    expected_arity={"trimf":3,"trapmf":4}.get(mf["type"])
    if expected_arity is None or len(params)!=expected_arity or not all(math.isfinite(x) for x in params):
        raise ValueError("Wave20 None term must be a finite normal triangular/trapezoidal MF")
    left,right=params[0],params[-1]
    if left>=midpoint or right<=midpoint or abs((midpoint-left)-(right-midpoint))>tolerance:
        raise ValueError("Wave20 None support must straddle output midpoint symmetrically")
    if mf["type"]=="trimf" and len(params)==3 and not left<params[1]<right:
        raise ValueError("Wave20 None triangular MF is not normal")
    if mf["type"]=="trapmf" and len(params)==4 and not params[0]<=params[1]<=params[2]<=params[3]:
        raise ValueError("Wave20 None trapezoidal MF is not normal")
    return {"deadband":(right-left)/2,"source_term":"None","support":[left,right],"midpoint":midpoint,
        "membership_type":mf["type"],"provenance":"half support width derived from supplied output MF term None","tolerance":tolerance}

def _alpha_cut_deadband(profile,alpha,tolerance=1e-9):
    output=profile.outputs[0]; midpoint=sum(float(x) for x in profile.output_range)/2
    matches=[mf for mf in output["memberships"] if mf["name"]=="None"]
    if len(matches)!=1: raise ValueError("fixed alpha-cut play controller requires exactly one output term named None")
    mf=matches[0]; params=tuple(float(x) for x in mf["parameters"])
    if mf["type"]!="trimf" or len(params)!=3 or not all(math.isfinite(x) for x in params):
        raise ValueError("None term must be a finite triangular MF with exactly three parameters")
    left,peak,right=params
    if not left<peak<right or not abs(peak-midpoint)<=tolerance or not abs((midpoint-left)-(right-midpoint))<=tolerance:
        raise ValueError("triangular None MF must be normal and symmetric about output midpoint")
    alpha=float(alpha)
    if not math.isfinite(alpha) or not 0.0<alpha<1.0: raise ValueError("alpha cut level must be finite and strictly between zero and one")
    cut_left=left+alpha*(peak-left); cut_right=right-alpha*(right-peak)
    if not cut_left<cut_right: raise ValueError("alpha-cut has empty support")
    return {"deadband":(cut_right-cut_left)/2,"source_term":"None","alpha":alpha,
        "support":[left,right],"alpha_cut":[cut_left,cut_right],"midpoint":midpoint,
        "membership_type":"trimf","provenance":"half width of fixed alpha={} cut derived geometrically from supplied triangular output MF None".format(alpha),"tolerance":tolerance}

def wave21_alpha_cut_deadband(profile,tolerance=1e-9): return _alpha_cut_deadband(profile,.5,tolerance)
def wave22_alpha_cut_deadband(profile,tolerance=1e-9): return _alpha_cut_deadband(profile,.75,tolerance)

def wave20_play_step(target,previous_state,deadband,output_range):
    target=float(target); previous_state=float(previous_state); deadband=float(deadband)
    if not all(math.isfinite(x) for x in (target,previous_state,deadband)) or deadband<0: raise ValueError("Wave20 play inputs must be finite with nonnegative deadband")
    low,high=(float(x) for x in output_range)
    if not math.isfinite(low) or not math.isfinite(high) or low>high: raise ValueError("invalid source output range")
    if target>previous_state+deadband: raw=target-deadband; branch="increase"
    elif target<previous_state-deadband: raw=target+deadband; branch="decrease"
    else: raw=previous_state; branch="hold"
    return raw,max(low,min(high,raw)),branch

class MeanFieldLinguisticPlayPFCController(MeanFieldReadinessGatedPFCController):
    """Wave20 source-derived play hysteresis over the unchanged Wave18 target."""
    def __init__(self):
        super().__init__()
        self.hysteresis_source=wave20_linguistic_deadband(self.profile)
        self.play_state=0.0

    def reset(self):
        self.mean_field.reset(); self.mean_field.diagnostics={}
        self.play_state=0.0; self.diagnostics={}

    def command(self,obs):
        started=time.perf_counter_ns(); target=super().command(obs); previous=self.play_state
        raw,output,branch=wave20_play_step(target,previous,self.hysteresis_source["deadband"],self.output_range)
        self.play_state=output
        self.diagnostics={**self.diagnostics,
            "method":"deterministic_mean_field_source_linguistic_play_hysteresis",
            "interpretation":"PFC-internal linguistic hysteresis engineering extension over the Wave18 readiness target",
            "readiness_target_command":target,"previous_play_state":previous,"play_state":self.play_state,
            "deadband":self.hysteresis_source["deadband"],"deadband_source_term":self.hysteresis_source["source_term"],
            "deadband_source_support":self.hysteresis_source["support"],"deadband_source_provenance":self.hysteresis_source["provenance"],
            "hysteresis_branch":branch,"play_state_raw":raw,
            "command_specific_policy":WAVE20_OUTPUT_POLICY,
            "controller_specific_rate_limit":False,
            "shared_common_output_conditioner":"retained downstream identically for every controller",
            "output_policy":WAVE20_OUTPUT_POLICY,"raw_command":raw,"command":output,
            "controller_raw_command":raw,"controller_output_before_common_conditioner":output,
            "runtime_ns":time.perf_counter_ns()-started}
        self.diagnostics.pop("gain",None); self.diagnostics.pop("rho",None)
        return output

class MeanFieldAlphaCutPlayPFCController(MeanFieldLinguisticPlayPFCController):
    """Wave21 fixed alpha-cut play deadband over the exact Wave20/Wave18 target."""
    def __init__(self):
        super().__init__()
        self.hysteresis_source=wave21_alpha_cut_deadband(self.profile)

    def command(self,obs):
        output=super().command(obs)
        self.diagnostics.update({"method":"deterministic_mean_field_fixed_alpha_cut_play_hysteresis",
            "interpretation":"PFC-internal linguistic hysteresis extension over the Wave18 target; alpha fixed at 0.5, not tuned",
            "deadband_source_alpha":self.hysteresis_source["alpha"],
            "deadband_source_alpha_cut":self.hysteresis_source["alpha_cut"],
            "deadband_source_provenance":self.hysteresis_source["provenance"],
            "command_specific_policy":WAVE21_OUTPUT_POLICY,"output_policy":WAVE21_OUTPUT_POLICY})
        return output

class MeanFieldAlpha75PlayPFCController(MeanFieldAlphaCutPlayPFCController):
    """Wave22 development-selected fixed alpha=.75 variant, disclosed explicitly."""
    def __init__(self):
        super().__init__()
        self.hysteresis_source=wave22_alpha_cut_deadband(self.profile)

    def command(self,obs):
        output=super().command(obs)
        self.diagnostics.update({"method":"deterministic_mean_field_development_selected_alpha75_play_hysteresis",
            "interpretation":"PFC-internal play hysteresis over Wave18 target; alpha=.75 was development-selected from stored Wave18 pilot target traces, not source-determined",
            "selection_disclosure":"development-selected after offline screening of stored Wave18 pilot target traces; not preregistered/source-determined",
            "deadband_source_alpha":self.hysteresis_source["alpha"],"deadband":self.hysteresis_source["deadband"],
            "deadband_source_alpha_cut":self.hysteresis_source["alpha_cut"],"deadband_source_provenance":self.hysteresis_source["provenance"],
            "command_specific_policy":WAVE22_OUTPUT_POLICY,"output_policy":WAVE22_OUTPUT_POLICY})
        return output

class AdaptivePFCSearchController:
    """Two-mode gain/persistence wrapper over the unchanged persistent PFC engine."""
    def __init__(self,seed,high_scale,low_rho):
        self.near_scale=WAVE14_NEAR_SCALE; self.near_rho=WAVE14_NEAR_RHO
        self.high_scale=float(high_scale); self.low_rho=float(low_rho)
        if self.high_scale not in (.16,.20,.24) or self.low_rho not in (.30,.50):
            raise ValueError("adaptive PFC candidate is outside the frozen Wave14 grid")
        self.base=PFCSearchController(seed,self.near_scale,self.near_rho,True)
        self.mode="NEAR"; self.transition_count=0; self.mode_counts={"NEAR":0,"FAR":0}
        self.last_diagnostics={}
    @property
    def state(self): return self.base.state
    def command(self,obs):
        error=float(obs[0]); previous=self.mode; transitioned=False
        if self.mode=="NEAR" and abs(error)>=WAVE14_FAR_ENTRY:
            self.mode="FAR"; transitioned=True
        elif self.mode=="FAR" and abs(error)<=WAVE14_NEAR_EXIT:
            self.mode="NEAR"; transitioned=True
        if transitioned: self.transition_count+=1
        self.mode_counts[self.mode]+=1
        scale,rho=(self.near_scale,self.near_rho) if self.mode=="NEAR" else (self.high_scale,self.low_rho)
        previous_state=self.base.state
        output=self.base.command_with_parameters(obs,scale,rho,True)
        self.last_diagnostics={**self.base.last_diagnostics,"mode":self.mode,"previous_mode":previous,
            "mode_transition":transitioned,"active_scale":scale,"active_rho":rho,
            "previous_evidence_state":previous_state,"command":output}
        return output

def normalize_term_evidence_weights(term_banks,term_representatives):
    """Normalize the preregistered size-biased heuristic n_k=A_k*(P_k+A_k)."""
    terms=tuple(term_representatives)
    if not terms or len(term_banks)!=len(terms) or len({row.term for row in term_banks})!=len(terms) or set(terms)!={row.term for row in term_banks}:
        raise ValueError("evidence weights must cover the exact named FIS output terms")
    by_term={row.term:row for row in term_banks}
    numerators={term:float(by_term[term].A_fraction)*(float(by_term[term].P_fraction)+float(by_term[term].A_fraction))
        for term in terms}
    if any(not math.isfinite(value) or value<0 for value in numerators.values()):
        raise ValueError("heuristic evidence weight mass must be finite and nonnegative")
    mass=sum(numerators.values())
    zero_mass=mass<=0
    weights=({term:1.0/len(terms) for term in terms} if zero_mass else
        {term:numerators[term]/mass for term in terms})
    if len(terms)<=1: entropy_norm=0.0
    else:
        entropy=-sum(w*math.log(w) for w in weights.values() if w>0)
        entropy_norm=max(0.0,min(1.0,entropy/math.log(len(terms))))
        if math.isclose(entropy_norm,1.0,rel_tol=0.0,abs_tol=1e-14): entropy_norm=1.0
    readiness=sum(weights[t]*(float(by_term[t].P_fraction)+float(by_term[t].A_fraction)) for t in terms)
    weighted_centroid=sum(weights[t]*float(term_representatives[t]) for t in terms)
    neutral_centroid=sum(float(term_representatives[t]) for t in terms)/len(terms)
    if math.isclose(neutral_centroid,0.0,rel_tol=0.0,abs_tol=1e-12): neutral_centroid=0.0
    return {"normalized_evidence_weights":weights,"evidence_numerators":numerators,"evidence_mass":mass,
        "zero_mass_uniform_weight_fallback":zero_mass,"entropy_normalized":entropy_norm,
        "readiness_heuristic":readiness,"evidence_weighted_term_centroid_command":neutral_centroid if zero_mass else weighted_centroid,
        "zero_mass_neutral_centroid":neutral_centroid}

def uncertainty_aware_gain_rho(readiness,entropy,config):
    q=max(0.0,min(1.0,float(readiness)*(1.0-float(entropy))))
    gain=float(config["g_min"])+(float(config["g_max"])-float(config["g_min"]))*q
    rho=float(config["rho_min"])+(float(config["rho_max"])-float(config["rho_min"])) * (1.0-q)
    return q,gain,rho

class EvidenceWeightedPFCController:
    """Evidence-weighted named-term centroid decoder over EngineeredPFC banks."""
    def __init__(self,seed,candidate):
        self.profile=load_supplied_fis_profile(); self.engine=EngineeredPFC(POP32); self.engine.reset(seed)
        self.coverage_knobs=r29c._config()
        self.terms=tuple(mf["name"] for mf in self.profile.outputs[0]["memberships"])
        self.representatives=tsk_singleton_representatives(self.profile)
        self.output_scale=WAVE15_OUTPUT_TO_COMMAND_SCALE
        self.candidate=dict(candidate); self.method=candidate["method"]
        self.state=0.0; self.diagnostics={}
        if self.method=="plain":
            self.fixed_gain=float(candidate["gain"])
        elif self.method=="uncertainty_aware":
            self.g_min=float(candidate["g_min"]); self.g_max=float(candidate["g_max"])
            self.rho_min=float(candidate["rho_min"]); self.rho_max=float(candidate["rho_max"])
        else: raise ValueError("unknown Wave15 evidence-weighted PFC method")

    def command(self,obs):
        e,de,a=obs; requested={"Speed":85*e,"Angle":45*de,"Acceleration":120*a}
        effective=_wave12_effective_inputs(requested,self.profile,self.coverage_knobs)
        step=self.engine.step(effective)
        distribution=normalize_term_evidence_weights(step.term_banks,self.representatives)
        h=distribution["entropy_normalized"]; readiness=distribution["readiness_heuristic"]
        if self.method=="plain":
            q=None; gain=self.fixed_gain; rho=0.0; output=gain*distribution["evidence_weighted_term_centroid_command"]
        else:
            q,gain,rho=uncertainty_aware_gain_rho(readiness,h,self.candidate)
            self.state=rho*self.state+(1.0-rho)*(gain*distribution["evidence_weighted_term_centroid_command"])
            output=self.state
        self.diagnostics={"method":self.method,"normalized_evidence_weights":distribution["normalized_evidence_weights"],
            "evidence_weight_interpretation":"preregistered monotone size-biased heuristic from realized stochastic banks; not calibrated probabilities",
            "evidence_numerators":distribution["evidence_numerators"],"evidence_mass":distribution["evidence_mass"],
            "zero_mass_uniform_weight_fallback":distribution["zero_mass_uniform_weight_fallback"],
            "zero_mass_neutral_centroid":distribution["zero_mass_neutral_centroid"],
            "entropy_normalized":h,"entropy_definition":"Shannon entropy of normalized evidence weights / log(K), K=all {} source output terms".format(len(self.terms)),
            "readiness_heuristic":readiness,"readiness_interpretation":"heuristic weighted non-PE bank occupancy in [0,1], not calibrated reliability",
            "q":q,"evidence_weighted_term_centroid_command":distribution["evidence_weighted_term_centroid_command"],"gain":gain,"rho":rho,
            "state_decay_semantics":"higher q lowers rho for faster tracking; lower q raises rho for slower state decay" if self.method=="uncertainty_aware" else "no persistence; fixed-gain output",
            "state":self.state,"command":output,"term_representatives":self.representatives,
            "output_to_command_scale":self.output_scale,"coverage_projection":{"applied":effective!=requested,
                "requested_inputs":requested,"effective_inputs":effective},
            "source_selected_term_diagnostic_only":step.selected_term,
            "source_rule_indices":tuple(row[0] for row in step.rule_firings)}
        return output

class HybridPFCSearchController:
    """Bounded residual integral and explicit smoothing around unchanged PFC B."""
    def __init__(self,seed,variant):
        self.base=PFCSearchController(seed,.15,.85,False)
        self.integral_gain=float(variant["integral_gain"])
        self.integral_limit=float(variant["integral_limit"])
        self.smoothing_alpha=float(variant["smoothing_alpha"])
        self.rate_limit_per_step=float(variant["rate_limit_per_step"])
        if self.integral_gain<0 or self.integral_limit<=0 or not 0<=self.smoothing_alpha<1 or self.rate_limit_per_step<=0:
            raise ValueError("invalid Wave8 hybrid parameters")
        self.integral_state=0.0
        self.previous_output=0.0
    def command(self,obs):
        error=float(obs[0])
        trial=max(-self.integral_limit,min(self.integral_limit,self.integral_state+error*DT))
        base_output=self.base.command(obs)/85.0
        unsaturated=base_output+self.integral_gain*trial
        pushes_saturation=(unsaturated>1.0 and error>0) or (unsaturated< -1.0 and error<0)
        if not pushes_saturation: self.integral_state=trial
        target=max(-1.0,min(1.0,base_output+self.integral_gain*self.integral_state))
        smoothed=self.smoothing_alpha*self.previous_output+(1-self.smoothing_alpha)*target
        delta=max(-self.rate_limit_per_step,min(self.rate_limit_per_step,smoothed-self.previous_output))
        self.previous_output=max(-1.0,min(1.0,self.previous_output+delta))
        return 85.0*self.previous_output

class Comparator:
    def __init__(self,kind):
        self.kind,self.integral=kind,0.0
        self.profile=load_supplied_fis_profile() if kind!="pid" else None
        self.coverage_knobs=r29c._config() if kind!="pid" else None
        self.pid_gains=(55.0,2.0,5.0)
        if kind.startswith("pid:kp"):
            parts=kind.split(":")
            if len(parts)!=4 or not parts[1].startswith("kp") or not parts[2].startswith("ki") or not parts[3].startswith("kd"):
                raise ValueError("PID tuning ID malformed")
            self.pid_gains=tuple(float(part[2:]) for part in parts[1:])
    def command(self,obs):
        e,de,a=obs
        if self.kind=="pid" or self.kind.startswith("pid:kp"):
            self.integral=max(-2,min(2,self.integral+e*DT))
            kp,ki,kd=self.pid_gains
            return max(-85,min(85,kp*e+ki*self.integral+kd*de))
        inputs={"Speed":85*e,"Angle":45*de,"Acceleration":120*a}
        result=_fixed_coverage_evaluate(inputs,self.profile,self.coverage_knobs)
        if self.kind=="mamdani": return result.crisp_output
        return softmax_command_from_confidences(result.term_confidences,self.profile)

class Wave12FuzzyController:
    def __init__(self,controller_id):
        self.profile=load_supplied_fis_profile(); self.coverage_knobs=r29c._config()
        if controller_id.startswith("wave12:it2:fou"):
            self.method="it2_mamdani"; self.fou_width=float(controller_id.split("fou",1)[1])
            if self.fou_width not in WAVE12_IT2_WIDTHS: raise ValueError("unplanned Wave12 FOU width")
            self.output_scale=None
        elif controller_id.startswith("wave12:tsk:scale"):
            self.method="zero_order_tsk"; self.output_scale=float(controller_id.rsplit("scale",1)[1])
            if self.output_scale not in WAVE12_TSK_SCALES: raise ValueError("unplanned Wave12 TSK scale")
            self.fou_width=None
        else: raise ValueError("unknown Wave12 fuzzy controller ID")
        self.parameters={"method":self.method,"fou_width":self.fou_width,"output_scale":self.output_scale}
        self.tsk_singletons=(tsk_singleton_representatives(self.profile)
            if self.method=="zero_order_tsk" else None)
        self.diagnostics={}
    def command(self,obs):
        e,de,a=obs
        requested_inputs={"Speed":85*e,"Angle":45*de,"Acceleration":120*a}
        inputs=_wave12_effective_inputs(requested_inputs,
            self.profile,self.coverage_knobs)
        if self.method=="it2_mamdani": output,self.diagnostics=it2_mamdani(inputs,self.profile,self.fou_width)
        else: output,self.diagnostics=zero_order_tsk(inputs,self.profile,self.output_scale,
            representatives=self.tsk_singletons)
        self.diagnostics["coverage_projection"]={"applied":inputs!=requested_inputs,
            "requested_inputs":requested_inputs,"effective_inputs":inputs}
        return output

def _wave14_reported_parameters(controller_id,scale,rho,reliability):
    candidate=next((x for x in WAVE14_CANDIDATES if x["controller_id"]==controller_id),None)
    if candidate is None:
        return {"scale":scale,"persistence":rho,"reliability":bool(reliability),"wave14_parameters":None}
    return {"scale":None,"persistence":None,"reliability":True,
        "wave14_parameters":{"near_scale":WAVE14_NEAR_SCALE,"near_rho":WAVE14_NEAR_RHO,
            "high_scale":candidate["high_scale"],"low_rho":candidate["low_rho"],
            "far_entry_abs_error":WAVE14_FAR_ENTRY,"near_exit_abs_error":WAVE14_NEAR_EXIT}}

def simulate(case,controller_id,scale=1.0,rho=0.0,reliability=False):
    plant=ScreeningPlant(case.domain,case.parameters,case.seed)
    adaptive_spec=next((x for x in WAVE14_CANDIDATES if x["controller_id"]==controller_id),None)
    ev_spec=next((x for x in WAVE15_CANDIDATES if x["controller_id"]==controller_id),None)
    mean_field_spec=next((x for x in WAVE16_CANDIDATES if x[0]==controller_id),None)
    if adaptive_spec is not None:
        variant=adaptive_spec
        ctrl=AdaptivePFCSearchController(case.seed+1009,variant["high_scale"],variant["low_rho"])
    elif ev_spec is not None:
        variant=ev_spec; ctrl=EvidenceWeightedPFCController(case.seed+1009,variant)
    elif mean_field_spec is not None:
        variant=None; ctrl=MeanFieldPFCSearchController(mean_field_spec[1],mean_field_spec[2],mean_field_spec[3])
    elif controller_id==WAVE17_ID:
        variant=None; ctrl=MeanFieldAllBankPFCController()
    elif controller_id==WAVE18_ID:
        variant=None; ctrl=MeanFieldReadinessGatedPFCController()
    elif controller_id==WAVE19_ID:
        variant=None; ctrl=MeanFieldPersistentReadinessPFCController()
    elif controller_id==WAVE20_ID:
        variant=None; ctrl=MeanFieldLinguisticPlayPFCController()
    elif controller_id==WAVE21_ID:
        variant=None; ctrl=MeanFieldAlphaCutPlayPFCController()
    elif controller_id==WAVE22_ID:
        variant=None; ctrl=MeanFieldAlpha75PlayPFCController()
    elif controller_id.startswith("pfc:hybrid:"):
        variant=next((v for v in WAVE8_VARIANTS if v["controller_id"]==controller_id),None)
        if variant is None: raise ValueError("unknown Wave8 hybrid variant")
        ctrl=HybridPFCSearchController(case.seed+1009,variant)
    else:
        variant=None
        if controller_id.startswith("wave12:"): ctrl=Wave12FuzzyController(controller_id)
        else: ctrl=PFCSearchController(case.seed+1009,scale,rho,reliability) if controller_id.startswith("pfc:") else Comparator(controller_id)
    conditioner=CommonOutputConditioner(); states=[]; commands=[]; adaptive_trace=[]; ev_trace=[]; mf_trace=[]; stochastic_trace=[]; w17_trace=[]; w18_trace=[]; w19_trace=[]; w20_trace=[]; w21_trace=[]; w22_trace=[]
    for _ in range(HORIZON):
        raw=ctrl.command(plant.observe())
        if isinstance(ctrl,AdaptivePFCSearchController): adaptive_trace.append(dict(ctrl.last_diagnostics))
        if isinstance(ctrl,EvidenceWeightedPFCController): ev_trace.append(dict(ctrl.diagnostics))
        if isinstance(ctrl,MeanFieldPFCSearchController): mf_trace.append(dict(ctrl.last_diagnostics))
        if type(ctrl) is MeanFieldAllBankPFCController: w17_trace.append(dict(ctrl.diagnostics))
        if type(ctrl) is MeanFieldReadinessGatedPFCController: w18_trace.append(dict(ctrl.diagnostics))
        if isinstance(ctrl,MeanFieldPersistentReadinessPFCController): w19_trace.append(dict(ctrl.diagnostics))
        if type(ctrl) is MeanFieldLinguisticPlayPFCController: w20_trace.append(dict(ctrl.diagnostics))
        if type(ctrl) is MeanFieldAlphaCutPlayPFCController: w21_trace.append(dict(ctrl.diagnostics))
        if isinstance(ctrl,MeanFieldAlpha75PlayPFCController): w22_trace.append(dict(ctrl.diagnostics))
        if isinstance(ctrl,PFCSearchController): stochastic_trace.append(dict(ctrl.last_diagnostics))
        conditioned=conditioner.condition(ControllerProposal(raw,False,None,()),DT)
        u=max(-1.0,min(1.0,conditioned.command/85))
        true_state,_=plant.step(u); states.append(true_state); commands.append(u)
    errors=_true_state_errors(plant.target,states)
    settling=next((i*DT for i in range(50,HORIZON-9) if all(e<=.05 for e in errors[i:i+10])),None)
    fault_start,fault_end=plant.start,plant.end
    event_errors=errors[fault_start:min(fault_end,len(errors))] or errors
    post_fault_errors=errors[min(fault_end,len(errors)):]
    tv_window=_command_tv_window(commands,case)
    deltas=[b-a for a,b in zip(tv_window,tv_window[1:])]
    chatter=sum(1 for a,b in zip(deltas,deltas[1:]) if abs(a)>1e-9 and abs(b)>1e-9 and a*b<0)
    event_iae=sum(event_errors)*DT
    post_fault_iae=sum(post_fault_errors)*DT
    recovery_step=next((i for i in range(fault_end,max(fault_end,HORIZON-9))
        if all(e<=.05 for e in errors[i:i+10])),None)
    recovery_seconds=None if recovery_step is None else (recovery_step-fault_end)*DT
    wave14_params=_wave14_reported_parameters(controller_id,scale,rho,reliability)
    is_wave15_ev=isinstance(ctrl,EvidenceWeightedPFCController); is_wave16_mf=isinstance(ctrl,MeanFieldPFCSearchController)
    is_wave17_ab=type(ctrl) is MeanFieldAllBankPFCController
    is_wave18_rg=type(ctrl) is MeanFieldReadinessGatedPFCController
    is_wave19_pr=isinstance(ctrl,MeanFieldPersistentReadinessPFCController)
    is_wave20_ph=type(ctrl) is MeanFieldLinguisticPlayPFCController
    is_wave21_ph=type(ctrl) is MeanFieldAlphaCutPlayPFCController
    is_wave22_ph=isinstance(ctrl,MeanFieldAlpha75PlayPFCController)
    result={"domain":case.domain,"regime":case.regime,"seed":case.seed,
        "delay_steps":case.delay_steps,"disturbance_amplitude":case.disturbance_amplitude,
        "fault_start":fault_start,"fault_end":fault_end,
        "effectiveness_loss":float(case.parameters.get("effectiveness_loss",0.0)),
        "packet_loss":float(case.parameters.get("packet_loss",0.0)),
        "sensor_noise_std":float(case.parameters.get("sensor_noise",0.0)),
        "sensor_outlier_probability":float(case.parameters.get("sensor_outlier_probability",0.0)),
        "sensor_outlier_magnitude":float(case.parameters.get("sensor_outlier_magnitude",0.0)),
        "controller_id":controller_id,
        "status":"ok","error_type":"","error_message":"",
        "scale":None if is_wave15_ev or is_wave20_ph or is_wave21_ph or is_wave22_ph else (ctrl.mean_field.scale if is_wave16_mf else 1.0 if is_wave17_ab or is_wave18_rg else wave14_params["scale"]),
        "persistence":None if is_wave15_ev or is_wave20_ph or is_wave21_ph or is_wave22_ph else (ctrl.mean_field.rho if is_wave16_mf else WAVE19_RHO if is_wave19_pr else 0.0 if is_wave17_ab or is_wave18_rg else wave14_params["persistence"]),
        "reliability":None if is_wave15_ev else (ctrl.mean_field.reliability if is_wave16_mf else True if is_wave17_ab or is_wave18_rg or is_wave19_pr or is_wave20_ph or is_wave21_ph or is_wave22_ph else wave14_params["reliability"]),
        "pid_gains":ctrl.pid_gains if isinstance(ctrl,Comparator) and (ctrl.kind=="pid" or ctrl.kind.startswith("pid:kp")) else None,
        "hybrid_parameters":None if not isinstance(ctrl,HybridPFCSearchController) else {k:variant[k] for k in
            ("integral_gain","integral_limit","smoothing_alpha","rate_limit_per_step")},
        "wave12_parameters":ctrl.parameters if isinstance(ctrl,Wave12FuzzyController) else None,
        "wave12_diagnostics":ctrl.diagnostics if isinstance(ctrl,Wave12FuzzyController) else None,
        "wave14_parameters":wave14_params["wave14_parameters"],
        "wave14_mode_counts":dict(ctrl.mode_counts) if isinstance(ctrl,AdaptivePFCSearchController) else None,
        "wave14_mode_transitions":ctrl.transition_count if isinstance(ctrl,AdaptivePFCSearchController) else None,
        "wave14_mode_trace":adaptive_trace if isinstance(ctrl,AdaptivePFCSearchController) else None,
        "wave15_parameters":({"method":ctrl.method,"candidate":ctrl.candidate,"output_to_command_scale":ctrl.output_scale,
            "term_representatives":ctrl.representatives} if is_wave15_ev else None),
        "wave15_diagnostics_trace":ev_trace if is_wave15_ev else None,
        "wave16_diagnostics_trace":mf_trace if mean_field_spec else None,
        "wave16_original_pfc_trace":stochastic_trace if controller_id==WAVE16_ORIGINAL_PFC_ID else None,
        "wave17_diagnostics_trace":w17_trace if is_wave17_ab else None,
        "wave18_diagnostics_trace":w18_trace if is_wave18_rg else None,
        "wave19_diagnostics_trace":w19_trace if is_wave19_pr else None,
        "wave20_diagnostics_trace":w20_trace if is_wave20_ph else None,
        "wave21_diagnostics_trace":w21_trace if is_wave21_ph else None,
        "wave22_diagnostics_trace":w22_trace if is_wave22_ph else None,
        "iae_normalized":event_iae,"event_iae_normalized":event_iae,
        "fault_iae_normalized":event_iae,"post_fault_iae_normalized":post_fault_iae,
        "fault_peak_error_normalized":max(event_errors),"recovery_seconds":recovery_seconds,
        "p95_true_abs_error_normalized":sorted(errors)[math.ceil(.95*len(errors))-1],
        "worst_true_abs_error_normalized":max(errors),
        "total_iae_normalized":sum(errors)*DT,"peak_error_normalized":max(event_errors),
        "settling_seconds":settling,"command_total_variation":_total_variation(tv_window),
        "command_chatter_count":chatter,
        "command_effort":sum(abs(x) for x in commands)*DT,"violations":plant.violations}
    return result

def safe_simulate(case,controller_id,scale=1.0,rho=0.0,reliability=False):
    try:
        return simulate(case,controller_id,scale,rho,reliability)
    except Exception as exc:
        ev_spec=next((x for x in WAVE15_CANDIDATES if x["controller_id"]==controller_id),None)
        mf_spec=next((x for x in WAVE16_CANDIDATES if x[0]==controller_id),None)
        return {"domain":case.domain,"regime":case.regime,"seed":case.seed,
            "delay_steps":case.delay_steps,"disturbance_amplitude":case.disturbance_amplitude,
            "fault_start":case.parameters.get("fault_start",20),"fault_end":case.parameters.get("fault_end",50),
            "effectiveness_loss":float(case.parameters.get("effectiveness_loss",0.0)),
            "packet_loss":float(case.parameters.get("packet_loss",0.0)),
            "sensor_noise_std":float(case.parameters.get("sensor_noise",0.0)),
            "sensor_outlier_probability":float(case.parameters.get("sensor_outlier_probability",0.0)),
            "sensor_outlier_magnitude":float(case.parameters.get("sensor_outlier_magnitude",0.0)),
            "controller_id":controller_id,
            "status":"failed","error_type":type(exc).__name__,"error_message":str(exc),
            "scale":None if ev_spec else (mf_spec[1] if mf_spec else _wave14_reported_parameters(controller_id,scale,rho,reliability)["scale"]),
            "persistence":None if ev_spec else (mf_spec[2] if mf_spec else _wave14_reported_parameters(controller_id,scale,rho,reliability)["persistence"]),
            "reliability":None if ev_spec else (mf_spec[3] if mf_spec else _wave14_reported_parameters(controller_id,scale,rho,reliability)["reliability"]),
            "hybrid_parameters":next(({k:v[k] for k in ("integral_gain","integral_limit","smoothing_alpha","rate_limit_per_step")}
                for v in WAVE8_VARIANTS if v["controller_id"]==controller_id),None),
            "wave12_parameters":({"method":"interval_type2_mamdani","fou_width":float(controller_id.split("fou",1)[1]),"output_scale":None}
                if controller_id.startswith("wave12:it2:fou") else
                {"method":"zero_order_tsk","fou_width":None,"output_scale":float(controller_id.rsplit("scale",1)[1])}
                if controller_id.startswith("wave12:tsk:scale") else None),
            "wave12_diagnostics":None,
            "wave14_parameters":_wave14_reported_parameters(controller_id,scale,rho,reliability)["wave14_parameters"],
            "wave14_mode_counts":{"NEAR":0,"FAR":0} if controller_id in WAVE14_PFC_IDS else None,
            "wave14_mode_transitions":0 if controller_id in WAVE14_PFC_IDS else None,
            "wave14_mode_trace":[] if controller_id in WAVE14_PFC_IDS else None,
            "wave15_parameters":({"method":ev_spec["method"],"candidate":ev_spec,
                "output_to_command_scale":WAVE15_OUTPUT_TO_COMMAND_SCALE,
                "term_representatives":tsk_singleton_representatives(load_supplied_fis_profile())} if ev_spec else None),
            "wave15_diagnostics_trace":[] if ev_spec else None,
            "wave16_diagnostics_trace":[] if mf_spec else None,
            "wave16_original_pfc_trace":[] if controller_id==WAVE16_ORIGINAL_PFC_ID else None,
            "wave17_diagnostics_trace":[] if controller_id==WAVE17_ID else None,
            "wave18_diagnostics_trace":[] if controller_id==WAVE18_ID else None,
            "wave19_diagnostics_trace":[] if controller_id==WAVE19_ID else None,
            "wave20_diagnostics_trace":[] if controller_id==WAVE20_ID else None,
            "wave21_diagnostics_trace":[] if controller_id==WAVE21_ID else None,
            "wave22_diagnostics_trace":[] if controller_id==WAVE22_ID else None,
            "iae_normalized":6.0,"event_iae_normalized":6.0,"fault_iae_normalized":6.0,
            "post_fault_iae_normalized":6.0,"fault_peak_error_normalized":2.0,
            "recovery_seconds":HORIZON*DT,"p95_true_abs_error_normalized":2.0,
            "worst_true_abs_error_normalized":2.0,"total_iae_normalized":6.0,
            "peak_error_normalized":2.0,"settling_seconds":HORIZON*DT,
            "command_total_variation":2.0*69,"command_chatter_count":69,
            "command_effort":float(HORIZON),"violations":HORIZON}

def run_wave2():
    jobs=[]
    for case in wave2_environment_plan():
        for s,p,r in WAVE2_PFC_CONFIGS:
            cid="pfc:s{:g}:rho{:g}:rel{}".format(s,p,int(r))
            jobs.append((case,cid,s,p,r))
        jobs.extend((case,cid,1.0,0.0,False) for cid in WAVE2_REFERENCES)
    if len(jobs)!=384:
        raise ValueError("Wave2 plan must contain exactly 384 rows")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]
            results.append((index,future.result()))
            case,cid=job[0],job[1]
            print("Wave2 completed {}/{} {}:{} seed={} {}".format(
                completed,len(jobs),case.domain,case.regime,case.seed,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def _wave3_configs(domain):
    case=next(c for c in WAVE3_CASES if c["domain"]==domain)
    return tuple((s,p,r) for s in case["scales"] for p in case["persistences"] for r in case["reliability"])

def _wave3_id(scale,rho,reliability):
    return "pfc:s{:g}:rho{:g}:rel{}".format(scale,rho,int(reliability))

def run_wave3():
    jobs=[]
    for case in wave3_environment_plan():
        for s,p,r in _wave3_configs(case.domain):
            jobs.append((case,_wave3_id(s,p,r),s,p,r))
        jobs.extend((case,cid,1.0,0.0,False) for cid in WAVE2_REFERENCES)
    if len(jobs)!=304: raise ValueError("Wave3 plan must contain exactly 304 rows")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]
            results.append((index,future.result()))
            case,cid=job[0],job[1]
            print("Wave3 completed {}/{} {}:{} seed={} {}".format(
                completed,len(jobs),case.domain,case.regime,case.seed,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def rank_wave3(rows):
    """Per-comparator niche hypotheses; requires >=3 of four fresh seed passes."""
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows): raise ValueError("duplicate Wave3 paired result row")
    cases=tuple(dict.fromkeys((r["domain"],r["regime"],r["seed"]) for r in rows))
    all_candidate_ids=tuple(dict.fromkeys(_wave3_id(s,p,r)
        for spec in WAVE3_CASES for s,p,r in _wave3_configs(spec["domain"])))
    failures={cid:sum(r["controller_id"]==cid and r.get("status")!="ok" for r in rows)
              for cid in all_candidate_ids+WAVE2_REFERENCES}
    candidates=tuple(dict.fromkeys((r["domain"],r["controller_id"]) for r in rows
        if r["controller_id"].startswith("pfc:s")))
    summaries=[]
    pareto_metrics=("event_iae_normalized","total_iae_normalized","peak_error_normalized",
                    "command_total_variation","command_chatter_count","command_effort","violations")
    for domain,cid in candidates:
        for refid in WAVE2_REFERENCES:
            pairs=[]
            for d,regime,seed in cases:
                if d!=domain: continue
                cand=indexed.get((d,regime,seed,cid)); ref=indexed.get((d,regime,seed,refid))
                if cand is None or ref is None:
                    continue
                if cand.get("status")!="ok" or ref.get("status")!="ok":
                    pairs.append({"domain":d,"regime":regime,"seed":seed,
                        "candidate_status":cand.get("status"),"comparator_status":ref.get("status"),
                        "tv_reduction_fraction":None,"event_iae_degradation_fraction":None,
                        "total_iae_degradation_fraction":None,"no_added_violations":False,
                        "chatter_nonincrease":False,"tradeoff_pass":False,"pareto_dominates":False})
                    continue
                ref_tv=ref["command_total_variation"]
                tv_red=None if ref_tv<=0 else (ref_tv-cand["command_total_variation"])/ref_tv
                event_deg=_relative_degradation(cand["event_iae_normalized"],ref["event_iae_normalized"])
                total_deg=_relative_degradation(cand["total_iae_normalized"],ref["total_iae_normalized"])
                event_ok=(event_deg is not None and event_deg<=.15) or (event_deg is None and cand["event_iae_normalized"]==0)
                total_ok=(total_deg is not None and total_deg<=.15) or (total_deg is None and cand["total_iae_normalized"]==0)
                chatter_ok=cand["command_chatter_count"]<=ref["command_chatter_count"]
                passed=bool(tv_red is not None and tv_red>=.30 and event_ok and total_ok
                    and cand["violations"]<=ref["violations"] and chatter_ok)
                dominated=all(cand[m]<=ref[m] for m in pareto_metrics) and any(cand[m]<ref[m] for m in pareto_metrics)
                pairs.append({"domain":d,"regime":regime,"seed":seed,"tv_reduction_fraction":tv_red,
                    "event_iae_degradation_fraction":event_deg,"total_iae_degradation_fraction":total_deg,
                    "no_added_violations":cand["violations"]<=ref["violations"],
                    "chatter_nonincrease":chatter_ok,"tradeoff_pass":passed,"pareto_dominates":bool(dominated)})
            count=sum(p["tradeoff_pass"] for p in pairs)
            summaries.append({"config_id":cid,"domain":domain,"comparator":refid,
                "paired_rows":len(pairs),"tradeoff_pass_seeds":count,"signal_at_least_3_of_4":count>=3,
                "pareto_dominance_seeds":sum(p["pareto_dominates"] for p in pairs),
                "median_tv_reduction_fraction":_median_defined(p["tv_reduction_fraction"] for p in pairs),
                "median_event_iae_degradation_fraction":_median_defined(p["event_iae_degradation_fraction"] for p in pairs),
                "median_total_iae_degradation_fraction":_median_defined(p["total_iae_degradation_fraction"] for p in pairs),
                "pairs":pairs})
    summaries.sort(key=lambda x:(-x["signal_at_least_3_of_4"],-x["tradeoff_pass_seeds"],
        x["median_total_iae_degradation_fraction"] if x["median_total_iae_degradation_fraction"] is not None else float("inf"),
        -(x["median_tv_reduction_fraction"] or -1),x["config_id"],x["comparator"]))
    return {"failures":failures,"pairwise":summaries,
        "signals":[s for s in summaries if s["signal_at_least_3_of_4"]],
        "no_signal":not any(s["signal_at_least_3_of_4"] for s in summaries)}

def _relative_degradation(candidate,reference):
    if reference>0: return (candidate-reference)/reference
    return 0.0 if candidate==0 else None

def _command_tv_window(commands,case):
    if case.domain=="redundant_actuators" and case.regime=="actuator_fault":
        return commands[max(0,int(case.parameters.get("fault_start",20))-1):]
    return commands[19:70] or commands

def _total_variation(values):
    return sum(abs(b-a) for a,b in zip(values,values[1:]))

def write_wave3_summary(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"wave3_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    payload={"rows":rows,"ranking":rank_wave3(rows)}
    (OUTPUT_DIR/"wave3_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def run_wave4():
    jobs=[]
    for case in wave4_environment_plan():
        hyps=[h for h in WAVE4_HYPOTHESES if h["domain"]==case.domain and h["regime"]==case.regime]
        candidate_ids=tuple(dict.fromkeys(h["controller_id"] for h in hyps))
        for cid in candidate_ids:
            s,p,r=next((s,p,r) for s,p,r in (
                (.10,.9,False),(.10,.8,False),(.25,.8,False)) if _wave3_id(s,p,r)==cid)
            jobs.append((case,cid,s,p,r))
        refs=tuple(dict.fromkeys(h["comparator"] for h in hyps))
        refs=WAVE2_REFERENCES
        jobs.extend((case,cid,1.0,0.0,False) for cid in refs)
    if len(jobs)!=88: raise ValueError("Wave4 plan must contain exactly 88 rows")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]
            results.append((index,future.result()))
            case,cid=job[0],job[1]
            print("Wave4 completed {}/{} {}:{} seed={} {}".format(
                completed,len(jobs),case.domain,case.regime,case.seed,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def rank_wave4(rows):
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows): raise ValueError("duplicate Wave4 row")
    summaries=[]; failures={}
    roster=tuple(dict.fromkeys([h["controller_id"] for h in WAVE4_HYPOTHESES]+list(WAVE2_REFERENCES)))
    for cid in roster:
        failures[cid]=sum(r["controller_id"]==cid and r.get("status")!="ok" for r in rows)
    pareto_metrics=("event_iae_normalized","total_iae_normalized","peak_error_normalized",
                    "command_total_variation","command_chatter_count","command_effort","violations")
    for hyp in WAVE4_HYPOTHESES:
        cid,refid=hyp["controller_id"],hyp["comparator"]
        pairs=[]
        for case in wave4_environment_plan():
            if (case.domain,case.regime)!=(hyp["domain"],hyp["regime"]): continue
            cand=indexed.get((case.domain,case.regime,case.seed,cid))
            ref=indexed.get((case.domain,case.regime,case.seed,refid))
            if cand is None or ref is None: raise ValueError("Wave4 plan missing paired controller row")
            if cand.get("status")!="ok" or ref.get("status")!="ok":
                pairs.append({"seed":case.seed,"status":"failed","tv_reduction_fraction":None,
                    "event_iae_degradation_fraction":None,"total_iae_degradation_fraction":None,
                    "no_added_violations":False,"chatter_nonincrease":False,
                    "replication_pass":False,"pareto_dominates":False,
                    "candidate_violations":cand.get("violations"),"comparator_violations":ref.get("violations")})
                continue
            tv_base=ref["command_total_variation"]
            tv_red=None if tv_base<=0 else (tv_base-cand["command_total_variation"])/tv_base
            event_deg=_relative_degradation(cand["event_iae_normalized"],ref["event_iae_normalized"])
            total_deg=_relative_degradation(cand["total_iae_normalized"],ref["total_iae_normalized"])
            event_ok=(event_deg is not None and event_deg<=.15) or (event_deg is None and cand["event_iae_normalized"]==0)
            total_ok=(total_deg is not None and total_deg<=.15) or (total_deg is None and cand["total_iae_normalized"]==0)
            chatter_ok=cand["command_chatter_count"]<=ref["command_chatter_count"]
            safe_ok=cand["violations"]<=ref["violations"]
            passed=bool(tv_red is not None and tv_red>=.30 and event_ok and total_ok and chatter_ok and safe_ok)
            dominated=all(cand[m]<=ref[m] for m in pareto_metrics) and any(cand[m]<ref[m] for m in pareto_metrics)
            pairs.append({"seed":case.seed,"status":"ok","tv_reduction_fraction":tv_red,
                "event_iae_degradation_fraction":event_deg,"total_iae_degradation_fraction":total_deg,
                "no_added_violations":safe_ok,"chatter_nonincrease":chatter_ok,
                "replication_pass":passed,"pareto_dominates":bool(dominated),
                "candidate_violations":cand["violations"],"comparator_violations":ref["violations"]})
        pass_count=sum(p["replication_pass"] for p in pairs)
        summaries.append({"hypothesis_id":cid+"_vs_"+refid,"domain":hyp["domain"],
            "regime":hyp["regime"],"candidate":cid,"comparator":refid,"paired_seed_count":len(pairs),
            "passes":pass_count,"replication_signal":pass_count>=6,
            "median_tv_reduction_fraction":_median_defined(p["tv_reduction_fraction"] for p in pairs),
            "median_event_iae_degradation_fraction":_median_defined(p["event_iae_degradation_fraction"] for p in pairs),
            "median_total_iae_degradation_fraction":_median_defined(p["total_iae_degradation_fraction"] for p in pairs),
            "pareto_dominance_count":sum(p["pareto_dominates"] for p in pairs),
            "candidate_violation_count":sum(p.get("candidate_violations") or 0 for p in pairs),
            "comparator_violation_count":sum(p.get("comparator_violations") or 0 for p in pairs),
            "pairs":pairs})
    return {"failure_counts":failures,"hypotheses":summaries,
        "replicated_signals":[s for s in summaries if s["replication_signal"]],
        "no_replicated_signal":not any(s["replication_signal"] for s in summaries)}

def write_wave4_summary(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"wave4_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    payload={"rows":rows,"ranking":rank_wave4(rows)}
    (OUTPUT_DIR/"wave4_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def run_wave5():
    jobs=[]
    for case in wave5_environment_plan():
        for s,p,r in WAVE5_PFC_CONFIGS:
            jobs.append((case,_wave3_id(s,p,r),s,p,r))
        jobs.extend((case,cid,1.0,0.0,False) for cid in WAVE2_REFERENCES)
    if len(jobs)!=540: raise ValueError("Wave5 plan must contain exactly 540 rows")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]
            results.append((index,future.result()))
            case,cid=job[0],job[1]
            print("Wave5 completed {}/{} {}:{} delay={} disturbance={} seed={} {}".format(
                completed,len(jobs),case.domain,case.regime,case.delay_steps,
                case.disturbance_amplitude,case.seed,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def rank_wave5(rows):
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows): raise ValueError("duplicate Wave5 paired row")
    cases=tuple(dict.fromkeys((r["domain"],r["regime"],r["seed"]) for r in rows))
    candidates=tuple(cid for cid in WAVE5_PFC_IDS if any(k[3]==cid for k in indexed))
    roster=WAVE5_PFC_IDS+WAVE2_REFERENCES
    failures={cid:sum(r["controller_id"]==cid and r.get("status")!="ok" for r in rows) for cid in roster}
    pareto_metrics=("event_iae_normalized","total_iae_normalized","peak_error_normalized",
        "command_total_variation","command_chatter_count","command_effort","violations")
    pairwise=[]
    boundary_map=[]
    for refid in WAVE2_REFERENCES:
        for delay in (0,2,4,6,8):
            for disturbance in (.10,.30,.50,.70,.90):
                # Boundary cells are exact observed cases only; missing grid cells remain empty.
                matching=[(d,g,seed) for d,g,seed in cases
                    if any(row["domain"]==d and row["regime"]==g and row["seed"]==seed
                        and row.get("delay_steps")==delay and row.get("disturbance_amplitude")==disturbance
                        for row in rows)]
                if not matching:
                    boundary_map.append({"comparator":refid,"delay_steps":delay,
                        "disturbance_amplitude":disturbance,"observed_cases":0,"candidate_pass_rows":0})
                    continue
                casekey=matching[0]; passed=0
                for cid in candidates:
                    cand=indexed.get(casekey+(cid,)); ref=indexed.get(casekey+(refid,))
                    if cand is not None and ref is not None and cand.get("status")=="ok" and ref.get("status")=="ok":
                        tv=ref["command_total_variation"]
                        ev=_relative_degradation(cand["event_iae_normalized"],ref["event_iae_normalized"])
                        tot=_relative_degradation(cand["total_iae_normalized"],ref["total_iae_normalized"])
                        passed+=int(tv>0 and (tv-cand["command_total_variation"])/tv>=.30
                            and ev is not None and ev<=.15 and tot is not None and tot<=.15
                            and cand["violations"]<=ref["violations"]
                            and cand["command_chatter_count"]<=ref["command_chatter_count"])
                boundary_map.append({"comparator":refid,"delay_steps":delay,
                    "disturbance_amplitude":disturbance,"observed_cases":len(matching),
                    "candidate_pass_rows":passed})
    for cid in candidates:
        for refid in WAVE2_REFERENCES:
            pairs=[]
            for d,g,seed in cases:
                cand=indexed.get((d,g,seed,cid)); ref=indexed.get((d,g,seed,refid))
                if cand is None or ref is None: continue
                if cand.get("status")!="ok" or ref.get("status")!="ok":
                    pairs.append({"seed":seed,"delay_steps":cand.get("delay_steps"),
                        "disturbance_amplitude":cand.get("disturbance_amplitude"),"status":"failed",
                        "tradeoff_pass":False,"pareto_dominates":False})
                    continue
                tvbase=ref["command_total_variation"]
                tvred=None if tvbase<=0 else (tvbase-cand["command_total_variation"])/tvbase
                eventdeg=_relative_degradation(cand["event_iae_normalized"],ref["event_iae_normalized"])
                totaldeg=_relative_degradation(cand["total_iae_normalized"],ref["total_iae_normalized"])
                safe=cand["violations"]<=ref["violations"]
                chatter=cand["command_chatter_count"]<=ref["command_chatter_count"]
                passed=bool(tvred is not None and tvred>=.30 and eventdeg is not None and eventdeg<=.15
                    and totaldeg is not None and totaldeg<=.15 and safe and chatter)
                dominated=all(cand[m]<=ref[m] for m in pareto_metrics) and any(cand[m]<ref[m] for m in pareto_metrics)
                pairs.append({"seed":seed,"delay_steps":cand["delay_steps"],
                    "disturbance_amplitude":cand["disturbance_amplitude"],"status":"ok",
                    "tv_reduction_fraction":tvred,"event_iae_degradation_fraction":eventdeg,
                    "total_iae_degradation_fraction":totaldeg,"candidate_event_iae":cand["event_iae_normalized"],
                    "reference_event_iae":ref["event_iae_normalized"],"candidate_total_iae":cand["total_iae_normalized"],
                    "reference_total_iae":ref["total_iae_normalized"],"candidate_violations":cand["violations"],
                    "reference_violations":ref["violations"],"candidate_chatter":cand["command_chatter_count"],
                    "reference_chatter":ref["command_chatter_count"],"candidate_effort":cand["command_effort"],
                    "reference_effort":ref["command_effort"],"no_added_violations":safe,
                    "chatter_nonincrease":chatter,"tradeoff_pass":passed,"pareto_dominates":bool(dominated)})
            passes=sum(p.get("tradeoff_pass",False) for p in pairs)
            pairwise.append({"config_id":cid,"comparator":refid,"paired_cases":len(pairs),
                "pass_count":passes,"signal_at_least_7_of_10":passes>=7,
                "pareto_dominance_count":sum(p.get("pareto_dominates",False) for p in pairs),
                "median_tv_reduction_fraction":_median_defined(p.get("tv_reduction_fraction") for p in pairs),
                "median_event_iae_degradation_fraction":_median_defined(p.get("event_iae_degradation_fraction") for p in pairs),
                "median_total_iae_degradation_fraction":_median_defined(p.get("total_iae_degradation_fraction") for p in pairs),
                "pairs":pairs})
    pairwise.sort(key=lambda x:(-x["signal_at_least_7_of_10"],-x["pass_count"],
        x["median_total_iae_degradation_fraction"] if x["median_total_iae_degradation_fraction"] is not None else float("inf"),
        -(x["median_tv_reduction_fraction"] or -1),x["config_id"],x["comparator"]))
    return {"failure_counts":failures,"pairwise":pairwise,
        "configs_with_at_least_7_passes":[p for p in pairwise if p["signal_at_least_7_of_10"]],
        "boundary_map":boundary_map,"pareto_rows":[{"config_id":p["config_id"],"comparator":p["comparator"],**row}
            for p in pairwise for row in p["pairs"] if row.get("pareto_dominates")],
        "no_signal":not any(p["signal_at_least_7_of_10"] for p in pairwise),
        "boundary_interpolation":"none; only the ten observed delay×disturbance pairings are populated"}

def write_wave5_summary(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"wave5_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    payload={"rows":rows,"ranking":rank_wave5(rows)}
    (OUTPUT_DIR/"wave5_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def run_pid_tuning():
    jobs=[]
    for case in pid_tuning_environment_plan():
        jobs.extend((case,cid,1.0,0.0,False) for cid in PID_TUNING_IDS)
    if len(jobs)!=450: raise ValueError("PID tuning plan must contain exactly 450 rows")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]; row=future.result(); results.append((index,row))
            case,cid=job[0],job[1]
            print("PID tuning completed {}/450 delay={} disturbance={} seed={} {}".format(
                completed,case.delay_steps,case.disturbance_amplitude,case.seed,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def rank_pid_tuning(rows):
    indexed={(r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows): raise ValueError("duplicate PID tuning row")
    cases=pid_tuning_environment_plan(); expected_seeds={c.seed for c in cases}
    summaries=[]
    for cid in PID_TUNING_IDS:
        paired=[indexed.get((seed,cid)) for seed in sorted(expected_seeds)]
        if any(row is None for row in paired):
            continue
        if any(row.get("status")!="ok" for row in paired):
            summaries.append({"config_id":cid,"status":"failed","paired_cases":len(paired),
                "total_violations":None,"median_total_iae_normalized":None,
                "median_event_iae_normalized":None,"median_command_total_variation":None})
            continue
        summaries.append({"config_id":cid,"status":"ok","paired_cases":len(paired),
            "gains":{"kp":float(cid.split(":")[1][2:]),"ki":float(cid.split(":")[2][2:]),"kd":float(cid.split(":")[3][2:])},
            "total_violations":sum(r["violations"] for r in paired),
            "median_total_iae_normalized":_median_defined(r["total_iae_normalized"] for r in paired),
            "median_event_iae_normalized":_median_defined(r["event_iae_normalized"] for r in paired),
            "median_command_total_variation":_median_defined(r["command_total_variation"] for r in paired),
            "case_metrics":[{"seed":r["seed"],"violations":r["violations"],
                "total_iae_normalized":r["total_iae_normalized"],
                "event_iae_normalized":r["event_iae_normalized"],
                "command_total_variation":r["command_total_variation"]} for r in paired]})
    valid=[s for s in summaries if s["status"]=="ok"]
    for row in valid:
        row["pareto_dominance_count"]=sum(1 for other in valid if other is not row and
            other["total_violations"]<=row["total_violations"] and
            other["median_total_iae_normalized"]<=row["median_total_iae_normalized"] and
            other["median_event_iae_normalized"]<=row["median_event_iae_normalized"] and
            other["median_command_total_variation"]<=row["median_command_total_variation"] and
            (other["total_violations"]<row["total_violations"] or
             other["median_total_iae_normalized"]<row["median_total_iae_normalized"] or
             other["median_event_iae_normalized"]<row["median_event_iae_normalized"] or
             other["median_command_total_variation"]<row["median_command_total_variation"]))
    valid.sort(key=lambda r:(r["total_violations"],r["median_total_iae_normalized"],
        r["median_event_iae_normalized"],r["median_command_total_variation"],r["config_id"]))
    top5=valid[:5]
    frontier=[r for r in valid if r["pareto_dominance_count"]==0]
    return {"row_count":len(rows),"valid_config_count":len(valid),"failed_config_count":len(summaries)-len(valid),
        "selection_rule":"minimize total latent violations, then median total IAE, then median event IAE, then median command TV; lexical config ID deterministic tie-break",
        "selected":top5[0] if top5 else None,"top5":top5,"pareto_frontier":frontier,
        "ranked_configs":valid}

def write_pid_tuning_summary(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"pid_tuning.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    ranking=rank_pid_tuning(rows)
    (OUTPUT_DIR/"pid_tuning.json").write_text(json.dumps({"rows":rows,"ranking":ranking},
        sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return ranking

def run_wave6():
    jobs=[]
    for case in wave6_environment_plan():
        for _,cid,s,p,r in WAVE6_CANDIDATES:
            jobs.append((case,cid,s,p,r))
        jobs.extend((case,cid,1.0,0.0,False) for cid in WAVE6_REFERENCES)
    if len(jobs)!=84: raise ValueError("Wave6 plan must contain exactly 84 rows")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]; row=future.result(); results.append((index,row))
            case,cid=job[0],job[1]
            print("Wave6 completed {}/84 delay={} disturbance={} seed={} {}".format(
                completed,case.delay_steps,case.disturbance_amplitude,case.seed,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def rank_wave6(rows):
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows): raise ValueError("duplicate Wave6 paired row")
    plan=wave6_environment_plan(); expected={(c.domain,c.regime,c.seed) for c in plan}
    if len(rows)!=84 or {key[:3] for key in indexed}!=expected:
        raise ValueError("Wave6 ranking requires the complete 84-row plan")
    roster=tuple(cid for _,cid,_,_,_ in WAVE6_CANDIDATES)+WAVE6_REFERENCES
    if any((d,g,seed,cid) not in indexed for d,g,seed in expected for cid in roster):
        raise ValueError("Wave6 requires every candidate and reference for every case")
    failures={cid:sum(indexed[(d,g,seed,cid)].get("status")!="ok"
        for d,g,seed in expected) for cid in roster}
    objectives=("event_iae_normalized","total_iae_normalized","peak_error_normalized",
        "command_total_variation","command_chatter_count","command_effort","violations")
    pairwise=[]
    for label,cid,_,_,_ in WAVE6_CANDIDATES:
        for refid in WAVE6_REFERENCES:
            pairs=[]
            for case in plan:
                cand=indexed[(case.domain,case.regime,case.seed,cid)]
                ref=indexed[(case.domain,case.regime,case.seed,refid)]
                ok=cand.get("status")=="ok" and ref.get("status")=="ok"
                if not ok:
                    pairs.append({"seed":case.seed,"delay_steps":case.delay_steps,
                        "disturbance_amplitude":case.disturbance_amplitude,"status":"failed",
                        "tradeoff_pass":False,"pareto_dominates":False})
                    continue
                tv=ref["command_total_variation"]
                tvred=None if tv<=0 else (tv-cand["command_total_variation"])/tv
                eventdeg=_relative_degradation(cand["event_iae_normalized"],ref["event_iae_normalized"])
                totaldeg=_relative_degradation(cand["total_iae_normalized"],ref["total_iae_normalized"])
                no_added=cand["violations"]<=ref["violations"]
                chatter=cand["command_chatter_count"]<=ref["command_chatter_count"]
                passed=bool(tvred is not None and tvred>=.30 and eventdeg is not None and eventdeg<=.15
                    and totaldeg is not None and totaldeg<=.15 and no_added and chatter)
                dominated=all(cand[m]<=ref[m] for m in objectives) and any(cand[m]<ref[m] for m in objectives)
                pairs.append({"seed":case.seed,"delay_steps":case.delay_steps,
                    "disturbance_amplitude":case.disturbance_amplitude,"status":"ok",
                    "tv_reduction_fraction":tvred,"event_iae_degradation_fraction":eventdeg,
                    "total_iae_degradation_fraction":totaldeg,"candidate_violations":cand["violations"],
                    "reference_violations":ref["violations"],"candidate_chatter":cand["command_chatter_count"],
                    "reference_chatter":ref["command_chatter_count"],"no_added_violations":no_added,
                    "chatter_nonincrease":chatter,"tradeoff_pass":passed,"pareto_dominates":bool(dominated)})
            valid=[p for p in pairs if p["status"]=="ok"]
            passed=sum(p["tradeoff_pass"] for p in pairs)
            pairwise.append({"candidate_label":label,"config_id":cid,"comparator":refid,
                "paired_cases":len(pairs),"successful_pairs":len(valid),"pass_count":passed,
                "replication_signal_at_least_9_of_12":passed>=9,
                "pareto_dominance_count":sum(p["pareto_dominates"] for p in valid),
                "candidate_total_violations":sum(indexed[(c.domain,c.regime,c.seed,cid)]["violations"] for c in plan),
                "comparator_total_violations":sum(indexed[(c.domain,c.regime,c.seed,refid)]["violations"] for c in plan),
                "median_tv_reduction_fraction":_median_defined(p.get("tv_reduction_fraction") for p in valid),
                "median_event_iae_degradation_fraction":_median_defined(p.get("event_iae_degradation_fraction") for p in valid),
                "median_total_iae_degradation_fraction":_median_defined(p.get("total_iae_degradation_fraction") for p in valid),
                "pairs":pairs})
    pairwise.sort(key=lambda x:(-x["replication_signal_at_least_9_of_12"],-x["pass_count"],
        x["median_total_iae_degradation_fraction"] if x["median_total_iae_degradation_fraction"] is not None else float("inf"),
        -(x["median_tv_reduction_fraction"] or -1),x["candidate_label"],x["comparator"]))
    return {"row_count":len(rows),"failure_counts":failures,"pairwise":pairwise,
        "replicated_signals":[p for p in pairwise if p["replication_signal_at_least_9_of_12"]],
        "no_signal":not any(p["replication_signal_at_least_9_of_12"] for p in pairwise)}

def write_wave6_summary(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"wave6_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    payload={"rows":rows,"ranking":rank_wave6(rows)}
    (OUTPUT_DIR/"wave6_summary.json").write_text(json.dumps(payload,sort_keys=True,
        indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def run_wave7_pid_tuning():
    jobs=[(case,cid,1.0,0.0,False) for case in wave7_pid_tuning_plan()
        for cid in WAVE7_PID_TUNING_IDS]
    if len(jobs)!=12: raise ValueError("Wave7 PID tuning plan must contain exactly 12 runs")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        rows=list(pool.map(_safe_simulate_args,jobs))
    return rows

def rank_wave7_pid_tuning(rows):
    indexed={(r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows) or len(rows)!=12: raise ValueError("Wave7 PID tuning requires 12 unique rows")
    seeds=[c.seed for c in wave7_pid_tuning_plan()]
    ranked=[]
    for cid in WAVE7_PID_TUNING_IDS:
        paired=[indexed[(seed,cid)] for seed in seeds]
        if any(r.get("status")!="ok" for r in paired): continue
        ranked.append({"controller_id":cid,"gains":{"kp":float(cid.split(":")[1][2:]),
            "ki":float(cid.split(":")[2][2:]),"kd":float(cid.split(":")[3][2:])},
            "total_violations":sum(r["violations"] for r in paired),
            "median_post_fault_iae":_median_defined(r["post_fault_iae_normalized"] for r in paired),
            "median_fault_iae":_median_defined(r["fault_iae_normalized"] for r in paired),
            "median_recovery_seconds":_median_defined(_wave7_recovery_value(r) for r in paired),
            "median_command_tv":_median_defined(r["command_total_variation"] for r in paired)})
    ranked.sort(key=lambda r:(r["total_violations"],r["median_post_fault_iae"],
        r["median_recovery_seconds"] if r["median_recovery_seconds"] is not None else HORIZON*DT,
        r["median_fault_iae"],r["median_command_tv"],r["controller_id"]))
    if not ranked: raise ValueError("all Wave7 PID tuning candidates failed")
    return {"selection_rule":"minimize violations, then median post-fault IAE, recovery time, fault IAE, command TV; lexical ID tie-break",
        "selected":ranked[0],"ranked":ranked}

def run_wave7_final(pid_id):
    jobs=[]
    refs=(pid_id,)+WAVE7_REFERENCES
    for case in wave7_environment_plan():
        jobs.extend((case,cid,s,p,r) for _,cid,s,p,r in WAVE7_CANDIDATES)
        jobs.extend((case,cid,1.0,0.0,False) for cid in refs)
    if len(jobs)!=84: raise ValueError("Wave7 evaluation plan must contain exactly 84 runs")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]; row=future.result(); results.append((index,row))
            case,cid=job[0],job[1]
            print("Wave7 completed {}/84 fault={}..{} loss={} dropout={} seed={} {}".format(
                completed,case.parameters["fault_start"],case.parameters["fault_end"],
                case.parameters.get("effectiveness_loss",0),case.parameters.get("packet_loss",0),
                case.seed,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def _wave7_recovery_value(row):
    value=row.get("recovery_seconds")
    if value is not None: return value
    # Apply the same worst penalty to non-recovery across every fault window.
    return HORIZON*DT

def rank_wave7(rows,pid_id):
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows) or len(rows)!=84: raise ValueError("Wave7 ranking requires 84 unique evaluation rows")
    plan=wave7_environment_plan(); roster=tuple(cid for _,cid,_,_,_ in WAVE7_CANDIDATES)+(pid_id,)+WAVE7_REFERENCES
    if any((c.domain,c.regime,c.seed,cid) not in indexed for c in plan for cid in roster):
        raise ValueError("Wave7 requires each candidate and comparator on all 12 fault conditions")
    failures={cid:sum(indexed[(c.domain,c.regime,c.seed,cid)].get("status")!="ok" for c in plan) for cid in roster}
    objectives=("fault_iae_normalized","post_fault_iae_normalized","recovery_seconds",
        "command_total_variation","command_chatter_count","command_effort","violations")
    pairwise=[]
    for label,cid,_,_,_ in WAVE7_CANDIDATES:
        for refid in (pid_id,)+WAVE7_REFERENCES:
            pairs=[]
            for case in plan:
                cand=indexed[(case.domain,case.regime,case.seed,cid)]; ref=indexed[(case.domain,case.regime,case.seed,refid)]
                if cand.get("status")!="ok" or ref.get("status")!="ok":
                    pairs.append({"seed":case.seed,"status":"failed","tradeoff_pass":False,"advantage":False,"pareto_dominates":False})
                    continue
                fault_deg=_relative_degradation(cand["fault_iae_normalized"],ref["fault_iae_normalized"])
                post_deg=_relative_degradation(cand["post_fault_iae_normalized"],ref["post_fault_iae_normalized"])
                cand_recovery=_wave7_recovery_value(cand); ref_recovery=_wave7_recovery_value(ref)
                recovery_gain=((ref_recovery-cand_recovery)/ref_recovery if ref_recovery>0 else
                    (0.0 if cand_recovery==0 else -1.0))
                recovery_ok=cand_recovery<=ref_recovery
                violations_ok=cand["violations"]<=ref["violations"]
                tv_deg=_relative_degradation(cand["command_total_variation"],ref["command_total_variation"])
                guards=(fault_deg is not None and fault_deg<=.15 and post_deg is not None and post_deg<=.15
                    and recovery_ok and tv_deg is not None and tv_deg<=.20 and violations_ok)
                advantage=((fault_deg is not None and fault_deg<=-.20) or
                    (post_deg is not None and post_deg<=-.20) or
                    (recovery_gain is not None and recovery_gain>=.20) or
                    cand["violations"]<ref["violations"])
                pareto=all(((_wave7_recovery_value(cand)<=_wave7_recovery_value(ref)) if m=="recovery_seconds"
                    else cand[m]<=ref[m]) for m in objectives) and any((
                    (_wave7_recovery_value(cand)<_wave7_recovery_value(ref)) if m=="recovery_seconds"
                    else cand[m]<ref[m]) for m in objectives)
                pairs.append({"seed":case.seed,"fault_start":case.parameters["fault_start"],
                    "fault_end":case.parameters["fault_end"],"effectiveness_loss":case.parameters.get("effectiveness_loss",0),
                    "packet_loss":case.parameters.get("packet_loss",0),"status":"ok",
                    "fault_iae_degradation_fraction":fault_deg,"post_fault_iae_degradation_fraction":post_deg,
                    "recovery_improvement_fraction":recovery_gain,"tv_degradation_fraction":tv_deg,
                    "candidate_fault_iae":cand["fault_iae_normalized"],"reference_fault_iae":ref["fault_iae_normalized"],
                    "candidate_post_fault_iae":cand["post_fault_iae_normalized"],"reference_post_fault_iae":ref["post_fault_iae_normalized"],
                    "candidate_recovery_seconds":cand["recovery_seconds"],"reference_recovery_seconds":ref["recovery_seconds"],
                    "candidate_violations":cand["violations"],"reference_violations":ref["violations"],
                    "guards_pass":bool(guards),"advantage":bool(advantage),
                    "tradeoff_pass":bool(guards and advantage),"pareto_dominates":bool(pareto)})
            valid=[p for p in pairs if p["status"]=="ok"]
            passes=sum(p["tradeoff_pass"] for p in pairs)
            pairwise.append({"candidate_label":label,"config_id":cid,"comparator":refid,
                "paired_cases":len(pairs),"pass_count":passes,"replication_signal_at_least_7_of_12":passes>=7,
                "pareto_dominance_count":sum(p["pareto_dominates"] for p in valid),
                "candidate_total_violations":sum(indexed[(c.domain,c.regime,c.seed,cid)]["violations"] for c in plan),
                "comparator_total_violations":sum(indexed[(c.domain,c.regime,c.seed,refid)]["violations"] for c in plan),
                "median_fault_iae_degradation_fraction":_median_defined(p.get("fault_iae_degradation_fraction") for p in valid),
                "median_post_fault_iae_degradation_fraction":_median_defined(p.get("post_fault_iae_degradation_fraction") for p in valid),
                "median_recovery_improvement_fraction":_median_defined(p.get("recovery_improvement_fraction") for p in valid),
                "median_tv_degradation_fraction":_median_defined(p.get("tv_degradation_fraction") for p in valid),"pairs":pairs})
    pairwise.sort(key=lambda x:(-x["replication_signal_at_least_7_of_12"],-x["pass_count"],
        x["median_post_fault_iae_degradation_fraction"] if x["median_post_fault_iae_degradation_fraction"] is not None else float("inf"),
        x["candidate_label"],x["comparator"]))
    return {"row_count":len(rows),"failure_counts":failures,"pairwise":pairwise,
        "replicated_signals":[p for p in pairwise if p["replication_signal_at_least_7_of_12"]],
        "no_signal":not any(p["replication_signal_at_least_7_of_12"] for p in pairwise)}

def write_wave7_summary(rows,tuning_rows,tuning_ranking):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"wave7_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    payload={"rows":rows,"pid_tuning_rows":tuning_rows,"pid_tuning_ranking":tuning_ranking,
        "ranking":rank_wave7(rows,tuning_ranking["selected"]["controller_id"])}
    (OUTPUT_DIR/"wave7_summary.json").write_text(json.dumps(payload,sort_keys=True,
        indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def run_wave8():
    jobs=[]
    for case in wave8_environment_plan():
        jobs.extend((case,v["controller_id"],.15,.85,False) for v in WAVE8_VARIANTS)
        for cid in WAVE8_REFERENCES:
            args=(.15,.85,False) if cid=="pfc:s0.15:rho0.85:rel0" else (1.0,0.0,False)
            jobs.append((case,cid,*args))
    if len(jobs)!=120: raise ValueError("Wave8 plan must contain exactly 120 runs")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]; row=future.result(); results.append((index,row))
            case,cid=job[0],job[1]
            print("Wave8 completed {}/120 delay={} disturbance={} seed={} {}".format(
                completed,case.delay_steps,case.disturbance_amplitude,case.seed,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def _wave8_pair_gate(candidate,reference):
    event_deg=_relative_degradation(candidate["event_iae_normalized"],reference["event_iae_normalized"])
    total_deg=_relative_degradation(candidate["total_iae_normalized"],reference["total_iae_normalized"])
    tv_reduction=None if reference["command_total_variation"]<=0 else (
        reference["command_total_variation"]-candidate["command_total_variation"])/reference["command_total_variation"]
    iae_trigger=((total_deg is not None and total_deg<=-.10 and event_deg is not None and event_deg<=.10) or
        (event_deg is not None and event_deg<=-.10 and total_deg is not None and total_deg<=.10))
    tv_trigger=(tv_reduction is not None and tv_reduction>=.20 and
        event_deg is not None and event_deg<=.10 and total_deg is not None and total_deg<=.10)
    violations_ok=candidate["violations"]<=reference["violations"]
    chatter_ok=candidate["command_chatter_count"]<=reference["command_chatter_count"]
    return {"event_iae_degradation_fraction":event_deg,"total_iae_degradation_fraction":total_deg,
        "tv_reduction_fraction":tv_reduction,"no_added_violations":violations_ok,
        "chatter_nonincrease":chatter_ok,"tradeoff_pass":bool((iae_trigger or tv_trigger) and violations_ok and chatter_ok)}

def rank_wave8(rows):
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows) or len(rows)!=120: raise ValueError("Wave8 ranking requires 120 unique rows")
    plan=wave8_environment_plan(); roster=tuple(v["controller_id"] for v in WAVE8_VARIANTS)+WAVE8_REFERENCES
    if any((c.domain,c.regime,c.seed,cid) not in indexed for c in plan for cid in roster):
        raise ValueError("Wave8 requires all candidates/references on all 12 fresh conditions")
    failures={cid:sum(indexed[(c.domain,c.regime,c.seed,cid)].get("status")!="ok" for c in plan) for cid in roster}
    metrics=("event_iae_normalized","total_iae_normalized","peak_error_normalized",
        "command_total_variation","command_effort","violations","command_chatter_count")
    pairwise=[]
    for v in WAVE8_VARIANTS:
        cid=v["controller_id"]
        for refid in WAVE8_REFERENCES:
            pairs=[]
            for case in plan:
                cand=indexed[(case.domain,case.regime,case.seed,cid)]
                ref=indexed[(case.domain,case.regime,case.seed,refid)]
                if cand.get("status")!="ok" or ref.get("status")!="ok":
                    pairs.append({"seed":case.seed,"status":"failed","tradeoff_pass":False,"pareto_dominates":False})
                    continue
                gate=_wave8_pair_gate(cand,ref)
                dominated=all(cand[m]<=ref[m] for m in metrics) and any(cand[m]<ref[m] for m in metrics)
                pairs.append({"seed":case.seed,"delay_steps":case.delay_steps,
                    "disturbance_amplitude":case.disturbance_amplitude,"status":"ok",**gate,
                    "candidate_event_iae":cand["event_iae_normalized"],"reference_event_iae":ref["event_iae_normalized"],
                    "candidate_total_iae":cand["total_iae_normalized"],"reference_total_iae":ref["total_iae_normalized"],
                    "candidate_tv":cand["command_total_variation"],"reference_tv":ref["command_total_variation"],
                    "candidate_violations":cand["violations"],"reference_violations":ref["violations"],
                    "pareto_dominates":bool(dominated)})
            passes=sum(p.get("tradeoff_pass",False) for p in pairs)
            pairwise.append({"candidate_label":v["label"],"config_id":cid,"comparator":refid,
                "paired_cases":len(pairs),"pass_count":passes,
                "primary_pid_comparator":refid=="pid:kp2:ki0:kd3",
                "signal_at_least_8_of_12_vs_pid":refid=="pid:kp2:ki0:kd3" and passes>=8,
                "pareto_dominance_count":sum(p.get("pareto_dominates",False) for p in pairs),
                "candidate_total_violations":sum(indexed[(c.domain,c.regime,c.seed,cid)]["violations"] for c in plan),
                "comparator_total_violations":sum(indexed[(c.domain,c.regime,c.seed,refid)]["violations"] for c in plan),
                "median_tv_reduction_fraction":_median_defined(p.get("tv_reduction_fraction") for p in pairs),
                "median_event_iae_degradation_fraction":_median_defined(p.get("event_iae_degradation_fraction") for p in pairs),
                "median_total_iae_degradation_fraction":_median_defined(p.get("total_iae_degradation_fraction") for p in pairs),
                "pairs":pairs})
    pairwise.sort(key=lambda x:(not x["primary_pid_comparator"],-x["signal_at_least_8_of_12_vs_pid"],
        -x["pass_count"],x["median_total_iae_degradation_fraction"] if x["median_total_iae_degradation_fraction"] is not None else float("inf"),
        x["candidate_label"],x["comparator"]))
    return {"row_count":len(rows),"failure_counts":failures,"pairwise":pairwise,
        "pid_signals":[p for p in pairwise if p["signal_at_least_8_of_12_vs_pid"]],
        "no_pid_signal":not any(p["signal_at_least_8_of_12_vs_pid"] for p in pairwise)}

def write_wave8_summary(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"wave8_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    payload={"rows":rows,"ranking":rank_wave8(rows)}
    (OUTPUT_DIR/"wave8_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def run_wave9_pid_calibration():
    jobs=[(case,cid,1.0,0.0,False) for case in wave9_pid_calibration_plan() for cid in WAVE9_PID_IDS]
    if len(jobs)!=24: raise ValueError("Wave9 PID calibration must contain exactly 24 runs")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        rows=list(pool.map(_safe_simulate_args,jobs))
    return rows

def rank_wave9_pid_calibration(rows):
    indexed={(r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows) or len(rows)!=24: raise ValueError("Wave9 PID selection requires 24 unique rows")
    seeds=[c.seed for c in wave9_pid_calibration_plan()]; ranking=[]
    for cid in WAVE9_PID_IDS:
        paired=[indexed[(seed,cid)] for seed in seeds]
        if any(r.get("status")!="ok" for r in paired): continue
        ranking.append({"controller_id":cid,"gains":{"kp":float(cid.split(":")[1][2:]),
            "ki":float(cid.split(":")[2][2:]),"kd":float(cid.split(":")[3][2:])},
            "total_violations":sum(r["violations"] for r in paired),
            "median_true_total_iae":_median_defined(r["total_iae_normalized"] for r in paired),
            "median_true_event_iae":_median_defined(r["event_iae_normalized"] for r in paired),
            "median_command_tv":_median_defined(r["command_total_variation"] for r in paired)})
    ranking.sort(key=lambda r:(r["total_violations"],r["median_true_total_iae"],
        r["median_true_event_iae"],r["median_command_tv"],r["controller_id"]))
    if not ranking: raise ValueError("all Wave9 PID calibration candidates failed")
    return {"selection_rule":"minimize violations, then median true-state total IAE, true-state event IAE, command TV; lexical ID tie-break",
        "selected":ranking[0],"ranked":ranking}

def run_wave9_final(pid_id):
    jobs=[]; refs=(pid_id,)+WAVE9_REFERENCES
    for case in wave9_environment_plan():
        jobs.extend((case,cid,s,p,r) for _,cid,s,p,r in WAVE9_PFC_CANDIDATES)
        jobs.extend((case,cid,1.0,0.0,False) for cid in refs)
    if len(jobs)!=96: raise ValueError("Wave9 evaluation plan must contain exactly 96 runs")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]; row=future.result(); results.append((index,row))
            case,cid=job[0],job[1]
            print("Wave9 completed {}/96 noise={} outlier_p={} outlier_mag={} delay={} disturbance={} seed={} {}".format(
                completed,case.parameters.get("sensor_noise",0),case.parameters.get("sensor_outlier_probability",0),
                case.parameters.get("sensor_outlier_magnitude",0),case.delay_steps,case.disturbance_amplitude,case.seed,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def _wave9_pair_gate(candidate,reference):
    event_deg=_relative_degradation(candidate["event_iae_normalized"],reference["event_iae_normalized"])
    total_deg=_relative_degradation(candidate["total_iae_normalized"],reference["total_iae_normalized"])
    tv_reduction=None if reference["command_total_variation"]<=0 else (
        reference["command_total_variation"]-candidate["command_total_variation"])/reference["command_total_variation"]
    iae_trigger=((total_deg is not None and total_deg<=-.10 and event_deg is not None and event_deg<=.10) or
        (event_deg is not None and event_deg<=-.10 and total_deg is not None and total_deg<=.10))
    tv_trigger=(tv_reduction is not None and tv_reduction>=.20 and event_deg is not None and event_deg<=.10
        and total_deg is not None and total_deg<=.10)
    no_added=candidate["violations"]<=reference["violations"]
    chatter_ok=candidate["command_chatter_count"]<=reference["command_chatter_count"]
    return {"event_iae_degradation_fraction":event_deg,"total_iae_degradation_fraction":total_deg,
        "tv_reduction_fraction":tv_reduction,"no_added_violations":no_added,
        "chatter_nonincrease":chatter_ok,"tradeoff_pass":bool((iae_trigger or tv_trigger) and no_added and chatter_ok)}

def rank_wave9(rows,pid_id):
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows) or len(rows)!=96: raise ValueError("Wave9 ranking requires 96 unique evaluation rows")
    plan=wave9_environment_plan(); roster=tuple(cid for _,cid,_,_,_ in WAVE9_PFC_CANDIDATES)+(pid_id,)+WAVE9_REFERENCES
    if any((c.domain,c.regime,c.seed,cid) not in indexed for c in plan for cid in roster):
        raise ValueError("Wave9 requires every controller on all 12 fresh noise/outlier conditions")
    failures={cid:sum(indexed[(c.domain,c.regime,c.seed,cid)].get("status")!="ok" for c in plan) for cid in roster}
    metrics=("event_iae_normalized","total_iae_normalized","peak_error_normalized",
        "command_total_variation","command_effort","violations","command_chatter_count")
    pairwise=[]
    for label,cid,_,_,_ in WAVE9_PFC_CANDIDATES:
        for refid in (pid_id,)+WAVE9_REFERENCES:
            pairs=[]
            for case in plan:
                cand=indexed[(case.domain,case.regime,case.seed,cid)]; ref=indexed[(case.domain,case.regime,case.seed,refid)]
                if cand.get("status")!="ok" or ref.get("status")!="ok":
                    pairs.append({"seed":case.seed,"status":"failed","tradeoff_pass":False,"pareto_dominates":False})
                    continue
                gate=_wave9_pair_gate(cand,ref)
                dominated=all(cand[m]<=ref[m] for m in metrics) and any(cand[m]<ref[m] for m in metrics)
                pairs.append({"seed":case.seed,"delay_steps":case.delay_steps,
                    "disturbance_amplitude":case.disturbance_amplitude,
                    "sensor_noise_std":case.parameters.get("sensor_noise",0),
                    "sensor_outlier_probability":case.parameters.get("sensor_outlier_probability",0),
                    "sensor_outlier_magnitude":case.parameters.get("sensor_outlier_magnitude",0),
                    "status":"ok",**gate,"pareto_dominates":bool(dominated),
                    "candidate_p95_true_abs_error":cand["p95_true_abs_error_normalized"],
                    "reference_p95_true_abs_error":ref["p95_true_abs_error_normalized"],
                    "candidate_worst_true_abs_error":cand["worst_true_abs_error_normalized"],
                    "reference_worst_true_abs_error":ref["worst_true_abs_error_normalized"]})
            passes=sum(p.get("tradeoff_pass",False) for p in pairs)
            pairwise.append({"candidate_label":label,"config_id":cid,"comparator":refid,
                "paired_cases":len(pairs),"pass_count":passes,"primary_robust_pid":refid==pid_id,
                "signal_at_least_8_of_12_vs_robust_pid":refid==pid_id and passes>=8,
                "pareto_dominance_count":sum(p.get("pareto_dominates",False) for p in pairs),
                "candidate_total_violations":sum(indexed[(c.domain,c.regime,c.seed,cid)]["violations"] for c in plan),
                "comparator_total_violations":sum(indexed[(c.domain,c.regime,c.seed,refid)]["violations"] for c in plan),
                "median_tv_reduction_fraction":_median_defined(p.get("tv_reduction_fraction") for p in pairs),
                "median_event_iae_degradation_fraction":_median_defined(p.get("event_iae_degradation_fraction") for p in pairs),
                "median_total_iae_degradation_fraction":_median_defined(p.get("total_iae_degradation_fraction") for p in pairs),
                "median_p95_true_abs_error_delta":_median_defined(p.get("candidate_p95_true_abs_error",0)-p.get("reference_p95_true_abs_error",0) for p in pairs),
                "median_worst_true_abs_error_delta":_median_defined(p.get("candidate_worst_true_abs_error",0)-p.get("reference_worst_true_abs_error",0) for p in pairs),
                "pairs":pairs})
    pairwise.sort(key=lambda x:(not x["primary_robust_pid"],-x["signal_at_least_8_of_12_vs_robust_pid"],
        -x["pass_count"],x["median_total_iae_degradation_fraction"] if x["median_total_iae_degradation_fraction"] is not None else float("inf"),
        x["candidate_label"],x["comparator"]))
    return {"row_count":len(rows),"failure_counts":failures,"pairwise":pairwise,
        "pid_signals":[p for p in pairwise if p["signal_at_least_8_of_12_vs_robust_pid"]],
        "no_pid_signal":not any(p["signal_at_least_8_of_12_vs_robust_pid"] for p in pairwise)}

def write_wave9_summary(rows,calibration_rows,calibration_ranking):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"wave9_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    payload={"rows":rows,"pid_calibration_rows":calibration_rows,"pid_calibration_ranking":calibration_ranking,
        "ranking":rank_wave9(rows,calibration_ranking["selected"]["controller_id"])}
    (OUTPUT_DIR/"wave9_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def run_wave10_pid_calibration():
    jobs=[(case,cid,1.0,0.0,False) for case in wave10_pid_calibration_plan() for cid in WAVE10_PID_IDS]
    if len(jobs)!=20: raise ValueError("Wave10 PID calibration must contain exactly 20 runs")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return list(pool.map(_safe_simulate_args,jobs))

def rank_wave10_pid_calibration(rows):
    indexed={(r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=20 or len(rows)!=20: raise ValueError("Wave10 PID selection requires 20 unique rows")
    seeds=[c.seed for c in wave10_pid_calibration_plan()]; ranked=[]
    for cid in WAVE10_PID_IDS:
        paired=[indexed[(seed,cid)] for seed in seeds]
        if any(r.get("status")!="ok" for r in paired): continue
        ranked.append({"controller_id":cid,"gains":{"kp":float(cid.split(":")[1][2:]),
            "ki":float(cid.split(":")[2][2:]),"kd":float(cid.split(":")[3][2:])},
            "total_violations":sum(r["violations"] for r in paired),
            "median_true_total_iae":_median_defined(r["total_iae_normalized"] for r in paired),
            "median_true_event_iae":_median_defined(r["event_iae_normalized"] for r in paired),
            "median_command_tv":_median_defined(r["command_total_variation"] for r in paired)})
    ranked.sort(key=lambda r:(r["total_violations"],r["median_true_total_iae"],
        r["median_true_event_iae"],r["median_command_tv"],r["controller_id"]))
    if not ranked: raise ValueError("all Wave10 PID calibration candidates failed")
    return {"selection_rule":"minimize violations, median true total IAE, median true event IAE, command TV, then ID",
        "selected":ranked[0],"ranked":ranked}

def run_wave10_final(pid_id):
    jobs=[]
    for case in wave10_environment_plan():
        jobs.append((case,WAVE10_P1[1],WAVE10_P1[2],WAVE10_P1[3],WAVE10_P1[4]))
        jobs.extend((case,cid,1.0,0.0,False) for cid in (pid_id,)+WAVE10_REFERENCES)
    if len(jobs)!=60: raise ValueError("Wave10 evaluation plan must contain exactly 60 runs")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]; row=future.result(); results.append((index,row)); case,cid=job[0],job[1]
            print("Wave10 completed {}/60 delay={} disturbance={} noise={} outlier_p={} seed={} {}".format(
                completed,case.delay_steps,case.disturbance_amplitude,case.parameters.get("sensor_noise",0),
                case.parameters.get("sensor_outlier_probability",0),case.seed,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def rank_wave10(rows,pid_id):
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=60 or len(rows)!=60: raise ValueError("Wave10 ranking requires 60 unique evaluation rows")
    plan=wave10_environment_plan(); roster=(WAVE10_P1[1],pid_id)+WAVE10_REFERENCES
    if any((c.domain,c.regime,c.seed,cid) not in indexed for c in plan for cid in roster):
        raise ValueError("Wave10 requires all five controllers on all 12 fresh conditions")
    comparisons=[]
    for refid in (pid_id,)+WAVE10_REFERENCES:
        pairs=[]
        for case in plan:
            cand=indexed[(case.domain,case.regime,case.seed,WAVE10_P1[1])]
            ref=indexed[(case.domain,case.regime,case.seed,refid)]
            if cand.get("status")!="ok" or ref.get("status")!="ok":
                pairs.append({"seed":case.seed,"status":"failed","tradeoff_pass":False}); continue
            gate=_wave9_pair_gate(cand,ref)
            pairs.append({"seed":case.seed,"delay_steps":case.delay_steps,
                "disturbance_amplitude":case.disturbance_amplitude,"status":"ok",**gate,
                "candidate_p95_true_abs_error":cand["p95_true_abs_error_normalized"],
                "reference_p95_true_abs_error":ref["p95_true_abs_error_normalized"],
                "candidate_worst_true_abs_error":cand["worst_true_abs_error_normalized"],
                "reference_worst_true_abs_error":ref["worst_true_abs_error_normalized"]})
        passes=sum(p.get("tradeoff_pass",False) for p in pairs)
        comparisons.append({"comparator":refid,"pass_count":passes,"paired_cases":12,
            "primary_pid_comparison":refid==pid_id,
            "primary_region_signal":refid==pid_id and passes>=9,
            "candidate_violations":sum(indexed[(c.domain,c.regime,c.seed,WAVE10_P1[1])]["violations"] for c in plan),
            "comparator_violations":sum(indexed[(c.domain,c.regime,c.seed,refid)]["violations"] for c in plan),
            "median_total_iae_degradation_fraction":_median_defined(p.get("total_iae_degradation_fraction") for p in pairs),
            "median_event_iae_degradation_fraction":_median_defined(p.get("event_iae_degradation_fraction") for p in pairs),
            "median_tv_reduction_fraction":_median_defined(p.get("tv_reduction_fraction") for p in pairs),
            "pairs":pairs})
    return {"row_count":len(rows),"failure_counts":{cid:sum(indexed[(c.domain,c.regime,c.seed,cid)].get("status")!="ok" for c in plan)
        for cid in roster},"primary_signal":next(x["primary_region_signal"] for x in comparisons if x["primary_pid_comparison"]),
        "comparisons":comparisons}

def write_wave10_summary(rows,calibration_rows,calibration_ranking):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with (OUTPUT_DIR/"wave10_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    payload={"rows":rows,"pid_calibration_rows":calibration_rows,"pid_calibration_ranking":calibration_ranking,
        "ranking":rank_wave10(rows,calibration_ranking["selected"]["controller_id"])}
    (OUTPUT_DIR/"wave10_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def wave11_jobs():
    jobs=[]
    for case in wave11_environment_plan():
        for cid in WAVE11_CONTROLLERS:
            if cid==WAVE11_P1_ID: params=(.12,.70,True)
            elif cid=="mamdani": params=(1.0,0.0,False)
            elif cid==BASELINE_ID: params=(1.0,0.0,False)
            elif cid=="softmax": params=(1.0,0.0,False)
            elif cid==WAVE11_PID_ID: params=(1.0,0.0,False)
            else: raise ValueError("Unexpected Wave11 controller ID")
            jobs.append((case,cid,*params))
    return jobs

def run_wave11():
    jobs=wave11_jobs()
    if len(jobs)!=100: raise ValueError("Wave11 requires exactly 100 frozen controller-condition runs")
    results=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]; row=future.result(); results.append((index,row)); case,cid=job[0],job[1]
            print("Wave11 completed {}/100 seed={} delay={} disturbance={} {}".format(
                completed,case.seed,case.delay_steps,case.disturbance_amplitude,cid),flush=True)
    return [row for _,row in sorted(results,key=lambda item:item[0])]

def _bootstrap_median_ci(values,resamples=10000,seed=308011):
    values=[float(v) for v in values if v is not None]
    if not values: return {"median":None,"ci95_low":None,"ci95_high":None,"n":0}
    rng=random.Random(seed); n=len(values); medians=[]
    for _ in range(resamples):
        sample=sorted(values[rng.randrange(n)] for _ in range(n))
        medians.append(_median_defined(sample))
    medians.sort()
    return {"median":_median_defined(values),"ci95_low":medians[int(.025*(resamples-1))],
        "ci95_high":medians[int(.975*(resamples-1))],"n":n}

def _wave11_stratum(case):
    noise=case.parameters.get("sensor_noise",0); outlier=case.parameters.get("sensor_outlier_probability",0)
    return "noise_only" if noise>0 and outlier==0 else "outlier_only" if noise==0 and outlier>0 else "combined"

def _wave11_claim_supported(pass_count):
    return pass_count>=15

def rank_wave11(rows):
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    plan=wave11_environment_plan()
    expected={(c.domain,c.regime,c.seed,cid) for c in plan for cid in WAVE11_CONTROLLERS}
    observed=[(r.get("domain"),r.get("regime"),r.get("seed"),r.get("controller_id")) for r in rows]
    errors=[]
    if len(rows)!=100: errors.append("expected exactly 100 rows, got {}".format(len(rows)))
    if len(set(observed))!=len(observed): errors.append("duplicate condition/controller rows detected")
    if set(observed)!=expected: errors.append("missing or unexpected condition/controller rows detected")
    failed=[r for r in rows if r.get("status")!="ok"]
    if failed: errors.append("{} failed or non-ok simulation rows detected".format(len(failed)))
    if errors:
        return {"row_count":len(rows),"validation_complete":False,"validation_errors":errors,
            "failure_counts":{cid:sum(r.get("controller_id")==cid and r.get("status")!="ok" for r in rows)
                for cid in WAVE11_CONTROLLERS},
            "comparisons":[{"comparator":cid,"primary_claim":cid in WAVE11_PRIMARY_REFERENCES,
                "claim_supported":False,"pass_count":None,"bootstrap":None}
                for cid in WAVE11_PRIMARY_REFERENCES+WAVE11_SECONDARY_REFERENCES],
            "primary_claims_supported":{cid:False for cid in WAVE11_PRIMARY_REFERENCES},
            "inferential_results_suppressed":True}
    comparisons=[]
    for ref_index,refid in enumerate(WAVE11_PRIMARY_REFERENCES+WAVE11_SECONDARY_REFERENCES):
        pairs=[]
        for case in plan:
            cand=indexed[(case.domain,case.regime,case.seed,WAVE11_P1_ID)]
            ref=indexed[(case.domain,case.regime,case.seed,refid)]
            if cand.get("status")!="ok" or ref.get("status")!="ok":
                pairs.append({"seed":case.seed,"stratum":_wave11_stratum(case),"status":"failed","tradeoff_pass":False}); continue
            gate=_wave9_pair_gate(cand,ref)
            pairs.append({"seed":case.seed,"delay_steps":case.delay_steps,
                "disturbance_amplitude":case.disturbance_amplitude,"stratum":_wave11_stratum(case),"status":"ok",**gate,
                "violation_count_difference":cand["violations"]-ref["violations"],
                "candidate_p95_true_abs_error":cand["p95_true_abs_error_normalized"],
                "reference_p95_true_abs_error":ref["p95_true_abs_error_normalized"],
                "candidate_worst_true_abs_error":cand["worst_true_abs_error_normalized"],
                "reference_worst_true_abs_error":ref["worst_true_abs_error_normalized"]})
        passes=sum(p.get("tradeoff_pass",False) for p in pairs)
        seed0=308011+ref_index
        stats={key:_bootstrap_median_ci([p.get(source) for p in pairs if p.get("status")=="ok"],seed=seed0+i*100)
            for i,(key,source) in enumerate((("median_tv_reduction_fraction","tv_reduction_fraction"),
                ("median_event_iae_degradation_fraction","event_iae_degradation_fraction"),
                ("median_total_iae_degradation_fraction","total_iae_degradation_fraction"),
                ("median_violation_count_difference","violation_count_difference")))}
        primary=refid in WAVE11_PRIMARY_REFERENCES
        comparisons.append({"comparator":refid,"primary_claim":primary,"pass_count":passes,"total_cases":20,
            "pass_rate":passes/20,"signal_at_least_15_of_20":_wave11_claim_supported(passes),
            "claim_supported":primary and _wave11_claim_supported(passes),
            "candidate_violations":sum(indexed[(c.domain,c.regime,c.seed,WAVE11_P1_ID)]["violations"] for c in plan),
            "comparator_violations":sum(indexed[(c.domain,c.regime,c.seed,refid)]["violations"] for c in plan),
            "bootstrap":stats,
            "stratum_pass_counts":{name:sum(p.get("tradeoff_pass",False) for p in pairs if p["stratum"]==name)
                for name in ("noise_only","outlier_only","combined")},"pairs":pairs})
    failure_counts={cid:sum(indexed[(c.domain,c.regime,c.seed,cid)].get("status")!="ok" for c in plan)
        for cid in WAVE11_CONTROLLERS}
    return {"row_count":len(rows),"validation_complete":True,"validation_errors":[],
        "failure_counts":failure_counts,"conditions":len(plan),
        "stratum_counts":{"noise_only":6,"outlier_only":6,"combined":8},"comparisons":comparisons,
        "primary_claims_supported":{x["comparator"]:x["claim_supported"] for x in comparisons if x["primary_claim"]}}

def _wave11_plot_data(ranking):
    return [{"comparator":c["comparator"],"primary_claim":c["primary_claim"],"pass_count":c["pass_count"],
        "pairs":[{"seed":p["seed"],"tradeoff_pass":p["tradeoff_pass"],
            "tv_reduction_fraction":p.get("tv_reduction_fraction"),
            "total_iae_degradation_fraction":p.get("total_iae_degradation_fraction"),
            "event_iae_degradation_fraction":p.get("event_iae_degradation_fraction")} for p in c["pairs"]]}
        for c in ranking["comparisons"]]

def _write_wave11_svg(path,title,body):
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="560" viewBox="0 0 1000 560">'
        '<rect width="100%" height="100%" fill="white"/><style>text{font-family:Arial,sans-serif;fill:#17202a}.small{font-size:11px}.axis{stroke:#566573;stroke-width:1}.grid{stroke:#e5e7e9;stroke-width:1}</style>'
        '<text x="500" y="28" text-anchor="middle" font-size="19" font-weight="bold">'+title+'</text>'+body+'</svg>',encoding="utf-8")

def write_wave11_plots(plot_data):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    paired=[]
    colors={"mamdani":"#2874a6",BASELINE_ID:"#c0392b","softmax":"#7d3c98",WAVE11_PID_ID:"#117864"}
    for series in plot_data:
        if series["comparator"] not in WAVE11_PRIMARY_REFERENCES: continue
        label=series["comparator"]; color=colors[label]
        paired.append('<circle cx="0" cy="0" r="4" fill="'+color+'"/><text x="0" y="0" class="small">'+label+'</text>')
    body='<text x="500" y="540" text-anchor="middle" font-size="13">'+WAVE11_PAIRED_X_LABEL+'</text>'
    body+='<text transform="translate(24,290) rotate(-90)" text-anchor="middle" font-size="13">'+WAVE11_PAIRED_Y_LABEL+'</text>'
    left,top,width,height=90,65,840,400
    for frac in (0,.25,.5,.75,1):
        x=left+frac*width; y=top+frac*height
        body+=f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+height}" class="grid"/><line x1="{left}" y1="{y}" x2="{left+width}" y2="{y}" class="grid"/>'
        body+=f'<text x="{x}" y="{top+height+20}" text-anchor="middle" class="small">{int(-50+frac*200)}</text>'
        body+=f'<text x="{left-10}" y="{y+4}" text-anchor="end" class="small">{int(50-frac*100)}</text>'
    body+=f'<line x1="{left}" y1="{top+height/2}" x2="{left+width}" y2="{top+height/2}" stroke="#2c3e50" stroke-dasharray="5,4"/><line x1="{left}" y1="{top}" x2="{left+width}" y2="{top}" class="axis"/>'
    for series in plot_data:
        if series["comparator"] not in WAVE11_PRIMARY_REFERENCES: continue
        label=series["comparator"]; color=colors[label]
        for p in series["pairs"]:
            x=left+max(0,min(1,(p["tv_reduction_fraction"]+.5)/2.0))*width
            y=top+max(0,min(1,(.5-p["total_iae_degradation_fraction"])/1.0))*height
            body+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" fill-opacity="0.7"><title>{label} seed {p["seed"]}</title></circle>'
    body+=f'<line x1="110" y1="505" x2="135" y2="505" stroke="{colors["mamdani"]}" stroke-width="4"/><text x="140" y="509" class="small">Mamdani</text><line x1="225" y1="505" x2="250" y2="505" stroke="{colors[BASELINE_ID]}" stroke-width="4"/><text x="255" y="509" class="small">Unscaled PFC</text>'
    _write_wave11_svg(OUTPUT_DIR/"wave11_paired_effect.svg","Wave11: paired tracking / smoothness effects",body)

    body='<text x="500" y="540" text-anchor="middle" font-size="13">Condition seed (ordered 308101–308120)</text><text transform="translate(24,285) rotate(-90)" text-anchor="middle" font-size="13">TV reduction (%)</text>'
    left,top,width,height=90,65,840,400
    for tick in (-50,0,50,100,150):
        y=top+(150-tick)/200*height
        body+=f'<line x1="{left}" y1="{y}" x2="{left+width}" y2="{y}" class="grid"/><text x="{left-10}" y="{y+4}" text-anchor="end" class="small">{tick}</text>'
    for index,series in enumerate(x for x in plot_data if x["primary_claim"]):
        color=colors[series["comparator"]]; xstep=width/20
        body+=f'<text x="{left+width+8}" y="{top+18+index*18}" class="small" fill="{color}">{series["comparator"]}</text>'
        for i,p in enumerate(series["pairs"]):
            x=left+(i+.5)*xstep; y=top+(150-p["tv_reduction_fraction"]*100)/200*height
            point_color="#239b56" if p["tradeoff_pass"] else "#cb4335"
            if series["comparator"]=="mamdani":
                marker=f'<rect x="{x-4:.1f}" y="{y-4:.1f}" width="8" height="8" fill="{point_color}" stroke="{colors["mamdani"]}"><title>seed {p["seed"]}; comparator={series["comparator"]}; pass={p["tradeoff_pass"]}; total IAE degradation={p["total_iae_degradation_fraction"]:.3f}</title></rect>'
            else:
                marker=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{point_color}" stroke="{colors[BASELINE_ID]}"><title>seed {p["seed"]}; comparator={series["comparator"]}; pass={p["tradeoff_pass"]}; total IAE degradation={p["total_iae_degradation_fraction"]:.3f}</title></circle>'
            body+=marker
            body+=f'<text x="{x:.1f}" y="{top+height+16}" text-anchor="middle" class="small">{p["seed"]%1000:03d}</text>'
    body+='<circle cx="780" cy="505" r="5" fill="#239b56"/><text x="790" y="509" class="small">gate pass</text><circle cx="865" cy="505" r="5" fill="#cb4335"/><text x="875" y="509" class="small">fail</text>'
    _write_wave11_svg(OUTPUT_DIR/"wave11_condition_effects.svg","Wave11: per-condition primary gate and TV effect",body)
    return [str(OUTPUT_DIR/"wave11_paired_effect.svg"),str(OUTPUT_DIR/"wave11_condition_effects.svg")]

def write_wave11_summary(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True); ranking=rank_wave11(rows)
    with (OUTPUT_DIR/"wave11_raw.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    if not ranking["validation_complete"]:
        (OUTPUT_DIR/"wave11_summary.json").write_text(json.dumps({"ranking":ranking,
            "inferential_outputs":"suppressed: incomplete or failed validation rows"},sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        raise RuntimeError("Wave11 validation incomplete; claims, CIs, summary CSV, and plots suppressed: "
            +"; ".join(ranking["validation_errors"]))
    plot_data=_wave11_plot_data(ranking); plots=write_wave11_plots(plot_data)
    summary_fields=["comparator","primary_claim","pass_count","total_cases","pass_rate","claim_supported",
        "median_tv_reduction_fraction","tv_ci95_low","tv_ci95_high","median_event_iae_degradation_fraction",
        "event_iae_ci95_low","event_iae_ci95_high","median_total_iae_degradation_fraction",
        "total_iae_ci95_low","total_iae_ci95_high","median_violation_count_difference",
        "violation_ci95_low","violation_ci95_high","noise_only_passes","outlier_only_passes","combined_passes"]
    with (OUTPUT_DIR/"wave11_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=summary_fields); writer.writeheader()
        for comp in ranking["comparisons"]:
            b=comp["bootstrap"]
            writer.writerow({"comparator":comp["comparator"],"primary_claim":comp["primary_claim"],
                "pass_count":comp["pass_count"],"total_cases":20,"pass_rate":comp["pass_rate"],
                "claim_supported":comp["claim_supported"],"median_tv_reduction_fraction":b["median_tv_reduction_fraction"]["median"],
                "tv_ci95_low":b["median_tv_reduction_fraction"]["ci95_low"],"tv_ci95_high":b["median_tv_reduction_fraction"]["ci95_high"],
                "median_event_iae_degradation_fraction":b["median_event_iae_degradation_fraction"]["median"],
                "event_iae_ci95_low":b["median_event_iae_degradation_fraction"]["ci95_low"],
                "event_iae_ci95_high":b["median_event_iae_degradation_fraction"]["ci95_high"],
                "median_total_iae_degradation_fraction":b["median_total_iae_degradation_fraction"]["median"],
                "total_iae_ci95_low":b["median_total_iae_degradation_fraction"]["ci95_low"],
                "total_iae_ci95_high":b["median_total_iae_degradation_fraction"]["ci95_high"],
                "median_violation_count_difference":b["median_violation_count_difference"]["median"],
                "violation_ci95_low":b["median_violation_count_difference"]["ci95_low"],
                "violation_ci95_high":b["median_violation_count_difference"]["ci95_high"],
                "noise_only_passes":comp["stratum_pass_counts"]["noise_only"],
                "outlier_only_passes":comp["stratum_pass_counts"]["outlier_only"],
                "combined_passes":comp["stratum_pass_counts"]["combined"]})
    payload={"ranking":ranking,"plot_data":plot_data,"plots":plots,
        "bootstrap":{"method":"paired percentile bootstrap for medians","resamples":10000,"seed":308011,"confidence":.95},
        "controller_roster":list(WAVE11_CONTROLLERS)}
    (OUTPUT_DIR/"wave11_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def rank_wave2(rows):
    """Pairwise Wave2 analysis; each seed is compared only to its four references."""
    indexed={(r["domain"],r["regime"],r["seed"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows): raise ValueError("duplicate Wave2 paired result row")
    cases=tuple(dict.fromkeys((r["domain"],r["regime"],r["seed"]) for r in rows))
    candidates=tuple(cid for cid in WAVE2_PFC_IDS if any(k[3]==cid for k in indexed))
    failures={cid:sum(r["controller_id"]==cid and r.get("status")!="ok" for r in rows)
              for cid in WAVE2_PFC_IDS+WAVE2_REFERENCES}
    summaries=[]
    pareto_metrics=("event_iae_normalized","total_iae_normalized","peak_error_normalized",
                    "command_total_variation","command_chatter_count","command_effort","violations")
    for cid in candidates:
        for refid in WAVE2_REFERENCES:
            pairs=[]; tradeoff=[]
            for domain,regime,seed in cases:
                cand=indexed.get((domain,regime,seed,cid)); ref=indexed.get((domain,regime,seed,refid))
                if cand is None or ref is None or cand.get("status")!="ok" or ref.get("status")!="ok":
                    continue
                tv_base=ref["command_total_variation"]
                tv_red=None if tv_base<=0 else (tv_base-cand["command_total_variation"])/tv_base
                event_deg=(cand["event_iae_normalized"]-ref["event_iae_normalized"])/ref["event_iae_normalized"] if ref["event_iae_normalized"]>0 else None
                total_deg=(cand["total_iae_normalized"]-ref["total_iae_normalized"])/ref["total_iae_normalized"] if ref["total_iae_normalized"]>0 else None
                event_ok=event_deg<=.15 if event_deg is not None else cand["event_iae_normalized"]==0
                total_ok=total_deg<=.15 if total_deg is not None else cand["total_iae_normalized"]==0
                chatter_ok=cand["command_chatter_count"]<=ref["command_chatter_count"]
                gates=(tv_red is not None and tv_red>=.30 and event_ok and total_ok
                       and cand["violations"]<=ref["violations"] and chatter_ok)
                dominated=all(cand[m]<=ref[m] for m in pareto_metrics) and any(cand[m]<ref[m] for m in pareto_metrics)
                pairs.append({"domain":domain,"regime":regime,"seed":seed,"tv_reduction_fraction":tv_red,
                    "event_iae_degradation_fraction":event_deg,"total_iae_degradation_fraction":total_deg,
                    "no_added_violations":cand["violations"]<=ref["violations"],"chatter_nonincrease":chatter_ok,
                    "tradeoff_pass":bool(gates),"pareto_dominates":bool(dominated)})
                if gates: tradeoff.append((domain,regime,seed))
            by_domain_regime={}
            for domain,regime,_ in cases:
                ps=[p for p in pairs if p["domain"]==domain and p["regime"]==regime]
                # A regime counts only when both distinct fresh seeds pass.
                by_domain_regime[domain+":"+regime]=(len(ps)==2 and all(p["tradeoff_pass"] for p in ps))
            consistent_regimes=[]
            for regime in dict.fromkeys(r["regime"] for r in rows):
                if all(by_domain_regime.get(domain+":"+regime,False) for domain in WAVE2_DOMAINS):
                    consistent_regimes.append(regime)
            summaries.append({"config_id":cid,"comparator":refid,"paired_rows":len(pairs),
                "tradeoff_pass_rows":sum(p["tradeoff_pass"] for p in pairs),
                "pareto_dominance_rows":sum(p["pareto_dominates"] for p in pairs),
                "consistent_domain_regimes":sum(by_domain_regime.values()),
                "consistent_regimes_across_both_domains":consistent_regimes,
                "median_tv_reduction_fraction":_median_defined(p["tv_reduction_fraction"] for p in pairs),
                "median_event_iae_degradation_fraction":_median_defined(p["event_iae_degradation_fraction"] for p in pairs),
                "median_total_iae_degradation_fraction":_median_defined(p["total_iae_degradation_fraction"] for p in pairs),
                "pairs":pairs})
    return {"failure_counts":failures,"pairwise":summaries,
        "best_tracking_tv_tradeoffs":sorted(summaries,key=lambda s:(-s["tradeoff_pass_rows"],
            s["median_total_iae_degradation_fraction"] if s["median_total_iae_degradation_fraction"] is not None else float("inf"),
            -(s["median_tv_reduction_fraction"] or -1)))[:10],
        "consistency_rule":"candidate/comparator must pass both fresh seeds for a domain×regime; consistent regime requires both domains; highlight >=3 of 4 regimes"}

def _median_defined(values):
    vals=[v for v in values if v is not None and math.isfinite(v)]
    return None if not vals else float(__import__("statistics").median(vals))

def write_wave2_summary(rows):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    out=OUTPUT_DIR/"wave2_summary.csv"
    with out.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    payload={"rows":rows,"ranking":rank_wave2(rows)}
    (OUTPUT_DIR/"wave2_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return payload

def run_smoke():
    case=environment_plan()[0]
    return [simulate(case,"pfc:s0.05:rho0:rel0",.05,0.0,False),
            simulate(case,"pfc:s0.1:rho0:rel0",.1,0.0,False)]

def _safe_simulate_args(args):
    return safe_simulate(*args)

def run_coverage_smoke():
    jobs=[(case,"pfc:s0.1:rho0:rel0",.1,0.0,False) for case in environment_plan()]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return list(pool.map(_safe_simulate_args,jobs))

def run_reference_coverage_smoke():
    jobs=[(case,cid,1.0,0.0,False) for case in environment_plan()
          for cid in COMPARATORS+(BASELINE_ID,)]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return list(pool.map(_safe_simulate_args,jobs))

def run_wave1():
    jobs=[]
    for case in environment_plan():
        for s,p,r in PFC_CONFIGS:
            cid="pfc:s{:g}:rho{:g}:rel{}".format(s,p,int(r))
            jobs.append((case,cid,s,p,r))
        jobs.extend((case,cid,1.0,0.0,False) for cid in COMPARATORS+(BASELINE_ID,))
    rows=[]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures={pool.submit(_safe_simulate_args,job):(i,job) for i,job in enumerate(jobs)}
        for completed,future in enumerate(as_completed(futures),1):
            index,job=futures[future]
            rows.append((index,future.result()))
            case,cid=job[0],job[1]
            print("Wave1 completed {}/{} {}:{} {}".format(completed,len(jobs),case.domain,case.regime,cid),flush=True)
    return [row for _,row in sorted(rows,key=lambda item:item[0])]

def rank_hypotheses(rows):
    """Metric-wise Pareto screen; accepts complete paired rows for any case subset."""
    metrics=("peak_error_normalized","settling_seconds","command_total_variation","command_effort")
    indexed={(r["domain"],r["regime"],r["controller_id"]):r for r in rows}
    if len(indexed)!=len(rows): raise ValueError("duplicate paired result row")
    failure_counts={cid:sum(r["controller_id"]==cid and r.get("status","ok")!="ok" for r in rows)
                    for cid in PFC_IDS+(BASELINE_ID,)+COMPARATORS}
    candidates=tuple(cid for cid in PFC_IDS if any(r["controller_id"]==cid for r in rows)
                     and failure_counts[cid]==0)
    cases=tuple((domain,regime) for domain,regime,_ in indexed)
    cases=tuple(dict.fromkeys(cases))
    if not cases: raise ValueError("ranking requires at least one paired case")
    for domain,regime in cases:
        if any((domain,regime,cid) not in indexed for cid in COMPARATORS+(BASELINE_ID,)):
            raise ValueError("ranking requires all four reference rows for every represented case")
    wins={cid:[] for cid in candidates}
    by_case=[]
    for domain,regime in cases:
        refs=[indexed[(domain,regime,cid)] for cid in COMPARATORS+(BASELINE_ID,)]
        if any(r.get("status","ok")!="ok" for r in refs): continue
        best_iae=min(r["iae_normalized"] for r in refs)
        best_violations=min(r["violations"] for r in refs)
        case_wins=[]
        for cid in candidates:
            if (domain,regime,cid) not in indexed: continue
            row=indexed[(domain,regime,cid)]
            if row["iae_normalized"] > (1.10*best_iae if best_iae>0 else 0.0) or row["violations"]>best_violations:
                continue
            improved=[]
            for metric in metrics:
                reference=min((r[metric] for r in refs if r[metric] is not None),default=None)
                value=row[metric]
                if reference is not None and reference>0 and value is not None:
                    fraction=(reference-value)/reference
                    if fraction>=.20: improved.append((metric,fraction))
            if improved:
                best_metric,best_gain=max(improved,key=lambda item:(item[1],item[0]))
                wins[cid].append((domain,regime,best_metric,best_gain))
                case_wins.append((cid,best_metric,best_gain))
        by_case.append({"domain":domain,"regime":regime,"wins":case_wins})
    ordered=sorted(candidates,key=lambda cid:(-len(wins[cid]),-sum(w[3] for w in wins[cid]),cid))
    return {"failure_counts":failure_counts,"per_case_pareto_wins":by_case,"top8":[
        {"config_id":cid,"defensible_wins":len(wins[cid]),
         "metrics":[{"domain":d,"regime":g,"metric":m,"improvement_fraction":v} for d,g,m,v in wins[cid]]}
        for cid in ordered[:8]],"no_winner":not any(wins.values())}

def write_summary(rows,directory=OUTPUT_DIR):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    with (directory/"wave1_summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    ranking=rank_hypotheses(rows)
    payload={"rows":rows,"ranking":ranking}
    (directory/"wave1_summary.json").write_text(json.dumps(payload,sort_keys=True,indent=2)+"\n",encoding="utf-8")

def main():
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--smoke",action="store_true"); parser.add_argument("--wave1",action="store_true"); parser.add_argument("--wave2",action="store_true"); parser.add_argument("--wave3",action="store_true"); parser.add_argument("--wave4",action="store_true"); parser.add_argument("--wave5",action="store_true"); parser.add_argument("--pid-tuning",action="store_true"); parser.add_argument("--wave6",action="store_true"); parser.add_argument("--wave7",action="store_true"); parser.add_argument("--wave8",action="store_true"); parser.add_argument("--wave9",action="store_true"); parser.add_argument("--wave10",action="store_true"); parser.add_argument("--wave11",action="store_true"); parser.add_argument("--wave12",action="store_true"); parser.add_argument("--wave13",action="store_true"); parser.add_argument("--wave14",action="store_true"); parser.add_argument("--wave15",action="store_true"); parser.add_argument("--wave16",action="store_true"); parser.add_argument("--wave17",action="store_true"); parser.add_argument("--wave18",action="store_true"); parser.add_argument("--wave19",action="store_true"); parser.add_argument("--wave20",action="store_true"); parser.add_argument("--wave21",action="store_true"); parser.add_argument("--wave22",action="store_true"); parser.add_argument("--wave23",action="store_true")
    args=parser.parse_args()
    if args.wave1:
        rows=run_wave1()
        write_summary(rows)
        print(json.dumps({"row_count":len(rows),"ranking":rank_hypotheses(rows),
                          "output_dir":str(OUTPUT_DIR)},indent=2))
        return
    if args.wave2:
        rows=run_wave2()
        payload=write_wave2_summary(rows)
        print(json.dumps({"row_count":len(rows),"ranking":payload["ranking"],
                          "output_dir":str(OUTPUT_DIR)},indent=2,allow_nan=False))
        return
    if args.wave3:
        rows=run_wave3()
        payload=write_wave3_summary(rows)
        print(json.dumps({"row_count":len(rows),"ranking":payload["ranking"],
                          "output_dir":str(OUTPUT_DIR)},indent=2,allow_nan=False))
        return
    if args.wave4:
        rows=run_wave4()
        payload=write_wave4_summary(rows)
        print(json.dumps({"row_count":len(rows),"ranking":payload["ranking"],
                          "output_dir":str(OUTPUT_DIR)},indent=2,allow_nan=False))
        return
    if args.wave5:
        rows=run_wave5()
        payload=write_wave5_summary(rows)
        print(json.dumps({"row_count":len(rows),"ranking":payload["ranking"],
                          "output_dir":str(OUTPUT_DIR)},indent=2,allow_nan=False))
        return
    if args.pid_tuning:
        rows=run_pid_tuning()
        ranking=write_pid_tuning_summary(rows)
        print(json.dumps(ranking,indent=2,allow_nan=False))
        return
    if args.wave6:
        rows=run_wave6()
        payload=write_wave6_summary(rows)
        print(json.dumps({"row_count":len(rows),"ranking":payload["ranking"],
                          "output_dir":str(OUTPUT_DIR)},indent=2,allow_nan=False))
        return
    if args.wave7:
        tuning_rows=run_wave7_pid_tuning(); tuning=rank_wave7_pid_tuning(tuning_rows)
        rows=run_wave7_final(tuning["selected"]["controller_id"])
        payload=write_wave7_summary(rows,tuning_rows,tuning)
        compact={"evaluation_rows":len(rows),"tuning_rows":len(tuning_rows),
            "selected_pid":tuning["selected"],"signal_count":len(payload["ranking"]["replicated_signals"]),
            "replicated_signals":[{k:x[k] for k in ("candidate_label","config_id","comparator","pass_count",
                "median_fault_iae_degradation_fraction","median_post_fault_iae_degradation_fraction",
                "median_recovery_improvement_fraction","median_tv_degradation_fraction")}
                for x in payload["ranking"]["replicated_signals"]],"output_dir":str(OUTPUT_DIR)}
        print(json.dumps(compact,indent=2,allow_nan=False))
        return
    if args.wave8:
        rows=run_wave8(); payload=write_wave8_summary(rows)
        compact={"row_count":len(rows),"failure_counts":payload["ranking"]["failure_counts"],
            "pid_signals":[{k:x[k] for k in ("candidate_label","config_id","comparator","pass_count",
                "median_event_iae_degradation_fraction","median_total_iae_degradation_fraction",
                "median_tv_reduction_fraction")}
                for x in payload["ranking"]["pid_signals"]],
            "no_pid_signal":payload["ranking"]["no_pid_signal"],"output_dir":str(OUTPUT_DIR)}
        print(json.dumps(compact,indent=2,allow_nan=False))
        return
    if args.wave9:
        calibration_rows=run_wave9_pid_calibration(); calibration=rank_wave9_pid_calibration(calibration_rows)
        rows=run_wave9_final(calibration["selected"]["controller_id"])
        payload=write_wave9_summary(rows,calibration_rows,calibration)
        compact={"evaluation_rows":len(rows),"calibration_rows":len(calibration_rows),
            "selected_pid":calibration["selected"],"failure_counts":payload["ranking"]["failure_counts"],
            "pid_signals":[{k:x[k] for k in ("candidate_label","config_id","comparator","pass_count",
                "median_event_iae_degradation_fraction","median_total_iae_degradation_fraction",
                "median_tv_reduction_fraction")}
                for x in payload["ranking"]["pid_signals"]],
            "no_pid_signal":payload["ranking"]["no_pid_signal"],"output_dir":str(OUTPUT_DIR)}
        print(json.dumps(compact,indent=2,allow_nan=False))
        return
    if args.wave10:
        calibration_rows=run_wave10_pid_calibration(); calibration=rank_wave10_pid_calibration(calibration_rows)
        rows=run_wave10_final(calibration["selected"]["controller_id"])
        payload=write_wave10_summary(rows,calibration_rows,calibration)
        compact={"evaluation_rows":len(rows),"calibration_rows":len(calibration_rows),
            "selected_pid":calibration["selected"],"failure_counts":payload["ranking"]["failure_counts"],
            "primary_signal":payload["ranking"]["primary_signal"],
            "comparisons":[{k:x[k] for k in ("comparator","pass_count","primary_region_signal",
                "median_total_iae_degradation_fraction","median_event_iae_degradation_fraction",
                "median_tv_reduction_fraction")} for x in payload["ranking"]["comparisons"]],
            "output_dir":str(OUTPUT_DIR)}
        print(json.dumps(compact,indent=2,allow_nan=False)); return
    if args.wave11:
        rows=run_wave11(); payload=write_wave11_summary(rows)
        compact={"row_count":len(rows),"failure_counts":payload["ranking"]["failure_counts"],
            "primary_claims_supported":payload["ranking"]["primary_claims_supported"],
            "comparison_pass_counts":{x["comparator"]:x["pass_count"] for x in payload["ranking"]["comparisons"]},
            "artifacts":{"output_dir":str(OUTPUT_DIR),"plots":payload["plots"]}}
        print(json.dumps(compact,indent=2,allow_nan=False)); return
    if args.wave12:
        calibration_rows=run_wave12_calibration(); calibration=rank_wave12_calibration(calibration_rows)
        rows=run_wave12_final(calibration["selected_it2"]["controller_id"],calibration["selected_tsk"]["controller_id"])
        payload=write_wave12_summary(rows,calibration_rows,calibration)
        compact={"calibration_rows":len(calibration_rows),"evaluation_rows":len(rows),
            "selected_it2":calibration["selected_it2"],"selected_tsk":calibration["selected_tsk"],
            "validation_complete":payload["ranking"]["validation_complete"],
            "primary_claims_supported":payload["ranking"].get("primary_claims_supported"),
            "comparisons":[{k:x.get(k) for k in ("comparator","pass_count","claim_supported")} for x in payload["ranking"]["comparisons"]],
            "report_only_compute_benchmark":payload["compute_time_report_only"],"output_dir":str(OUTPUT_DIR)}
        print(json.dumps(compact,indent=2,allow_nan=False)); return
    if args.wave13:
        calibration_rows=run_wave13_calibration(); selection=rank_wave13_calibration(calibration_rows)
        rows=run_wave13_final(selection["selected"]["controller_id"])
        payload=write_wave13_summary(rows,calibration_rows,selection)
        print(json.dumps({"calibration_rows":len(calibration_rows),"evaluation_rows":len(rows),
            "selected_pfc":selection["selected"],"validation_complete":payload["ranking"]["validation_complete"],
            "primary_claims_supported":payload["ranking"].get("primary_claims_supported"),
            "output_dir":str(OUTPUT_DIR)},indent=2,allow_nan=False)); return
    if args.wave14:
        calibration_rows=run_wave14_calibration(); selection=rank_wave14_calibration(calibration_rows)
        rows=run_wave14_final(selection["selected"]["controller_id"])
        payload=write_wave14_summary(rows,calibration_rows,selection)
        print(json.dumps({"calibration_rows":len(calibration_rows),"evaluation_rows":len(rows),
            "selected_adaptive_pfc":selection["selected"],"validation_complete":payload["ranking"]["validation_complete"],
            "primary_claims_supported":payload["ranking"].get("primary_claims_supported"),
            "mode_occupancy":payload["ranking"].get("adaptive_mode_occupancy"),"artifacts":{"output_dir":str(OUTPUT_DIR),"plots":payload.get("plots")}},indent=2,allow_nan=False)); return
    if args.wave15:
        calibration_rows=run_wave15_calibration(); selection=rank_wave15_calibration(calibration_rows)
        rows=run_wave15_final(selection["selected"]["controller_id"])
        payload=write_wave15_summary(rows,calibration_rows,selection)
        print(json.dumps({"calibration_rows":len(calibration_rows),"evaluation_rows":len(rows),
            "selected_ew_pfc":selection["selected"],"validation_complete":payload["ranking"]["validation_complete"],
            "primary_claims_supported":payload["ranking"].get("primary_claims_supported"),
            "evidence_weight_diagnostics":payload["ranking"].get("evidence_weight_diagnostics"),"adaptation_active":payload["ranking"].get("adaptation_active"),
            "artifacts":{"output_dir":str(OUTPUT_DIR),"plots":payload.get("plots")}},indent=2,allow_nan=False)); return
    if args.wave16:
        calibration=run_wave16_calibration(); selection=rank_wave16_calibration(calibration)
        rows=run_wave16_final(selection["selected"]["controller_id"])
        payload=write_wave16_summary(rows,calibration,selection)
        print(json.dumps({"calibration_rows":len(calibration),"evaluation_rows":len(rows),
            "selected_mean_field_pfc":selection["selected"],"validation_complete":payload["ranking"]["validation_complete"],
            "primary_claims_supported":payload["ranking"].get("primary_claims_supported"),
            "zero_active_endpoint":payload["ranking"].get("zero_active_endpoint"),
            "coverage_projection_rate":payload["ranking"].get("coverage_projection_rate"),
            "artifacts":{"output_dir":str(OUTPUT_DIR),"plots":payload.get("plots")}},indent=2,allow_nan=False)); return
    if args.wave17:
        pilot=run_wave17_pilot(); pilot_payload=write_wave17_pilot_artifacts(pilot)
        decision=pilot_payload["pilot_decision"]
        if not decision.get("proceed"):
            print(json.dumps({"pilot_rows":len(pilot),"pilot_decision":decision,
                "final_evaluation":"stopped by preregistered pilot gate",
                "artifacts":{"output_dir":str(OUTPUT_DIR)}},indent=2,allow_nan=False)); return
        rows=run_wave17_final(decision); payload=write_wave17_summary(rows,decision)
        print(json.dumps({"pilot_rows":len(pilot),"evaluation_rows":len(rows),"pilot_decision":decision,
            "validation_complete":payload["ranking"]["validation_complete"],
            "primary_claim_supported":payload["ranking"].get("primary_claim_supported"),
            "artifacts":{"output_dir":str(OUTPUT_DIR),"plots":payload.get("plots")}},indent=2,allow_nan=False)); return
    if args.wave18:
        pilot=run_wave18_pilot(); pilot_payload=write_wave18_pilot_artifacts(pilot)
        decision=pilot_payload["pilot_decision"]
        if not decision.get("proceed"):
            print(json.dumps({"pilot_rows":len(pilot),"pilot_decision":decision,
                "final_evaluation":"stopped by preregistered pilot gate",
                "artifacts":{"output_dir":str(OUTPUT_DIR)}},indent=2,allow_nan=False)); return
        rows=run_wave18_final(decision); payload=write_wave18_summary(rows,decision)
        print(json.dumps({"pilot_rows":len(pilot),"evaluation_rows":len(rows),"pilot_decision":decision,
            "validation_complete":payload["ranking"]["validation_complete"],
            "primary_claim_supported":payload["ranking"].get("primary_claim_supported"),
            "artifacts":{"output_dir":str(OUTPUT_DIR),"plots":payload.get("plots")}},indent=2,allow_nan=False)); return
    if args.wave19:
        pilot=run_wave19_pilot(); pilot_payload=write_wave19_pilot_artifacts(pilot); decision=pilot_payload["pilot_decision"]
        if not decision.get("proceed"):
            print(json.dumps({"pilot_rows":len(pilot),"pilot_decision":decision,"final_evaluation":"stopped by preregistered pilot gate","artifacts":{"output_dir":str(OUTPUT_DIR)}},indent=2,allow_nan=False)); return
        rows=run_wave19_final(decision); payload=write_wave19_summary(rows,decision)
        print(json.dumps({"pilot_rows":len(pilot),"evaluation_rows":len(rows),"pilot_decision":decision,
            "validation_complete":payload["ranking"]["validation_complete"],"primary_claim_supported":payload["ranking"].get("primary_claim_supported"),
            "artifacts":{"output_dir":str(OUTPUT_DIR),"plots":payload.get("plots")}},indent=2,allow_nan=False)); return
    if args.wave20:
        pilot=run_wave20_pilot(); pilot_payload=write_wave20_pilot_artifacts(pilot); decision=pilot_payload["pilot_decision"]
        if not decision.get("proceed"):
            print(json.dumps({"pilot_rows":len(pilot),"pilot_decision":decision,"final_evaluation":"stopped by preregistered pilot gate","artifacts":{"output_dir":str(OUTPUT_DIR)}},indent=2,allow_nan=False)); return
        rows=run_wave20_final(decision); payload=write_wave20_summary(rows,decision)
        print(json.dumps({"pilot_rows":len(pilot),"evaluation_rows":len(rows),"pilot_decision":decision,"validation_complete":payload["ranking"]["validation_complete"],
            "primary_claim_supported":payload["ranking"].get("primary_claim_supported"),"artifacts":{"output_dir":str(OUTPUT_DIR),"plots":payload.get("plots")}},indent=2,allow_nan=False)); return
    if args.wave21:
        pilot=run_wave21_pilot(); p=write_wave21_pilot_artifacts(pilot); decision=p["pilot_decision"]
        if not decision.get("proceed"):
            print(json.dumps({"pilot_rows":len(pilot),"pilot_decision":decision,"final_evaluation":"stopped by preregistered pilot gate","artifacts":{"output_dir":str(OUTPUT_DIR)}},indent=2,allow_nan=False)); return
        rows=run_wave21_final(decision); payload=write_wave21_summary(rows,decision)
        print(json.dumps({"pilot_rows":len(pilot),"evaluation_rows":len(rows),"pilot_decision":decision,"validation_complete":payload["ranking"]["validation_complete"],
            "primary_claim_supported":payload["ranking"].get("primary_claim_supported"),"artifacts":{"output_dir":str(OUTPUT_DIR),"plots":payload.get("plots")}},indent=2,allow_nan=False)); return
    if args.wave22:
        pilot=run_wave22_pilot(); p=write_wave22_pilot_artifacts(pilot); decision=p["pilot_decision"]
        if not decision.get("proceed"):
            print(json.dumps({"pilot_rows":len(pilot),"pilot_decision":decision,"final_evaluation":"stopped by preregistered pilot gate","artifacts":{"output_dir":str(OUTPUT_DIR)}},indent=2,allow_nan=False)); return
        rows=run_wave22_final(decision); payload=write_wave22_summary(rows,decision)
        print(json.dumps({"pilot_rows":len(pilot),"evaluation_rows":len(rows),"pilot_decision":decision,"validation_complete":payload["ranking"]["validation_complete"],"primary_claim_supported":payload["ranking"].get("primary_claim_supported"),"artifacts":{"output_dir":str(OUTPUT_DIR),"plots":payload.get("plots")}},indent=2,allow_nan=False)); return
    if args.wave23:
        rows=run_wave23(); payload=write_wave23_summary(rows)
        print(json.dumps({"evaluation_rows":len(rows),"validation_complete":payload["ranking"]["validation_complete"],
            "primary_comparator":payload["ranking"].get("primary_comparator"),"primary_claim_supported":payload["ranking"].get("primary_claim_supported"),
            "lineage_disclosure":payload["lineage_disclosure"],"artifacts":{"output_dir":str(OUTPUT_DIR),"plots":payload.get("plots")}},indent=2,allow_nan=False)); return
    print(json.dumps(run_smoke(),indent=2))

if __name__=="__main__": main()
