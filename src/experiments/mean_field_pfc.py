"""Deterministic infinite-population expectation of the source actuator banks.

This engineering extension preserves the source's call-entry transition semantics,
but propagates probability mass instead of drawing finite actuator trajectories.
It is not a physical probability claim; it is the exact expected occupancy under
independent source sign draws with the supplied p(cf).
"""
from __future__ import annotations

from collections import defaultdict

from src.stochastic.source_virtual_actuator import ElementaryActuator, csharp_cf_to_probability


MICROSTATES = (("PE", 0, 0),) + tuple(("P", ip, 0) for ip in (-1, 0, 1, 2)) + tuple(
    ("A", 0, ia) for ia in (-1, 0, 1, 2, 3))
TERMS = ("nHigh", "None", "pHigh", "nMedium", "pMedium", "nLow", "pLow")


def transition_state(state, alpha):
    """Apply exactly one source ProcessInput sign, including threshold quirks."""
    kind, ip, ia = state
    actuator = ElementaryActuator()
    actuator.state, actuator.Ip, actuator.Ia = kind, ip, ia
    actuator.process_input(alpha)
    return actuator.state, actuator.Ip, actuator.Ia


TRANSITIONS = {s: (transition_state(s, -1), transition_state(s, +1)) for s in MICROSTATES}
if set(t for row in TRANSITIONS.values() for t in row) != set(MICROSTATES):
    raise RuntimeError("source actuator reachable microstate closure changed")


def propagate_mass(mass, p):
    """One row-stochastic expected transition; tuple order is (-1,+1)."""
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError("sign probability must be in [0,1]")
    if set(mass) - set(MICROSTATES):
        raise ValueError("mass contains an unknown source microstate")
    nxt = defaultdict(float)
    for state, value in mass.items():
        if value < 0:
            raise ValueError("microstate mass cannot be negative")
        minus, plus = TRANSITIONS[state]
        nxt[minus] += float(value) * (1.0 - p)
        nxt[plus] += float(value) * p
    for state in MICROSTATES:
        nxt.setdefault(state, 0.0)
    error = sum(nxt.values()) - sum(float(v) for v in mass.values())
    return dict(nxt), error


def occupancy(mass):
    result = {name: 0.0 for name in ("PE", "P", "A")}
    for (kind, _, _), value in mass.items():
        result[kind] += float(value)
    if any(v < -1e-14 or v > 1.0 + 1e-14 for v in result.values()):
        raise RuntimeError("expected occupancy escaped [0,1]")
    if abs(sum(result.values()) - sum(mass.values())) > 1e-12:
        raise RuntimeError("occupancy does not conserve mass")
    return result


def decode_pfc_occupancies(rows, confidences, *, scale, rho, reliability, state,
                           startup_override=False, terms=TERMS, command_scale=85.0):
    """Shared source PFC term-selection, confidence, reliability and output equations."""
    mu=dict(confidences)
    max_active=max(rows[t]["A"] for t in terms)
    if startup_override:
        max_mu=max(mu.values()); selected=next(t for t in terms if mu[t]==max_mu); basis="startup_fis_mu_override"
    elif max_active>0:
        selected=next(t for t in terms if rows[t]["A"]==max_active); basis="active_fraction"
    else:
        max_mu=max(mu.values()); selected=next(t for t in terms if mu[t]==max_mu); basis="no_active_fis_mu_fallback"
    bank=rows[selected]; group="POS" if selected in ("pHigh","pMedium","pLow") else "NEG" if selected in ("nHigh","nMedium","nLow") else "STOP"
    confidence=bank["A"] if basis=="active_fraction" else mu[selected]
    reliability_value=bank["P"]+bank["A"]
    sign=1.0 if group=="POS" else -1.0 if group=="NEG" else 0.0
    evidence=sign*bank["A"] if sign and bank["A"]>0 and reliability_value>0 else 0.0
    next_state=float(rho)*float(state) if evidence==0 else float(rho)*float(state)+(1-float(rho))*evidence
    strength=abs(next_state) if rho else confidence
    if reliability: strength*=reliability_value
    state_sign=1 if next_state>0 else -1 if next_state<0 else 0
    active_sign=sign if evidence else 0.0
    raw=active_sign*strength*command_scale if active_sign and (not rho or state_sign==active_sign) else 0.0
    return {"selected_term":selected,"selected_group":group,"selection_basis":basis,
        "confidence":confidence,"reliability":reliability_value,"evidence":evidence,
        "evidence_state":next_state,"active_sign":active_sign,"command":float(scale)*raw,
        "zero_active_all_terms":max_active==0.0}


class MeanFieldPFC:
    """PFC selection/output equations fed by exact expected bank occupancies."""
    method = "deterministic_mean_field_pfc"

    def __init__(self, profile, scale=.12, rho=.70, reliability=True):
        self.profile = profile
        self.scale, self.rho, self.reliability = float(scale), float(rho), bool(reliability)
        if self.scale < 0 or not 0 <= self.rho <= 1:
            raise ValueError("invalid mean-field PFC parameters")
        self.mass = {term: {s: float(s == MICROSTATES[0]) for s in MICROSTATES} for term in TERMS}
        self.state = 0.0
        self.step_index = 0
        self.startup_override_steps = 2
        self.diagnostics = {}
        self.random_draws = 0

    def reset(self):
        self.mass = {term: {s: float(s == MICROSTATES[0]) for s in MICROSTATES} for term in TERMS}
        self.state = 0.0
        self.step_index = 0

    @staticmethod
    def _group(term):
        if term in ("pHigh", "pMedium", "pLow"):
            return "POS"
        if term in ("nHigh", "nMedium", "nLow"):
            return "NEG"
        return "STOP"

    def command_from_confidences(self, confidences, *, projection=None, command_scale=85.0):
        """Advance all term-bank distributions then apply existing PFC decoding."""
        if tuple(name for name, _ in confidences) != tuple(TERMS):
            raise ValueError("mean-field evidence must preserve exact source output-term order")
        rows = {}
        errors = {}
        cf_probability = {}
        for term, mu in confidences:
            mu = float(mu)
            if not 0 <= mu <= 1:
                raise ValueError("source term membership must be in [0,1]")
            cf = 2.0 * mu - 1.0
            p = csharp_cf_to_probability(cf)
            self.mass[term], errors[term] = propagate_mass(self.mass[term], p)
            rows[term] = occupancy(self.mass[term])
            cf_probability[term] = {"mu": mu, "cf": cf, "p_plus": p}
        startup_override = self.step_index < self.startup_override_steps
        decoded=decode_pfc_occupancies(rows,confidences,scale=self.scale,rho=self.rho,
            reliability=self.reliability,state=self.state,startup_override=startup_override,
            terms=TERMS,command_scale=command_scale)
        self.state=decoded["evidence_state"]
        selected=decoded["selected_term"]; basis=decoded["selection_basis"]
        confidence=decoded["confidence"]; reliability=decoded["reliability"]
        evidence=decoded["evidence"]; output=decoded["command"]
        self.step_index += 1
        self.diagnostics = {
            "method": self.method,
            "transition_model": "exact expected mass over source-reachable PE/P(Ip)/A(Ia) microstates; source CF/Roulette p; no sampling",
            "mass_conservation_error": errors,
            "max_abs_mass_conservation_error": max((abs(x) for x in errors.values()), default=0.0),
            "term_evidence": cf_probability,
            "occupancy": rows,
            "selected_term": selected,
            "selected_group": decoded["selected_group"],
            "selection_basis": basis,
            "startup_selection_override": startup_override,
            "confidence": confidence,
            "reliability": reliability,
            "evidence": evidence,
            "evidence_state": self.state,
            "zero_active_all_terms": decoded["zero_active_all_terms"],
            "random_draws": self.random_draws,
            "coverage_projection": projection,
            "active_scale": self.scale,
            "active_rho": self.rho,
            "reliability_enabled": self.reliability,
        }
        return output
