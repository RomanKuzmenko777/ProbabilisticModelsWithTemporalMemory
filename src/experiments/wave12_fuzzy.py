"""Interpretable IT2 Mamdani and zero-order TSK alternatives over the supplied FIS."""
from __future__ import annotations

import math

from src.fuzzy.mamdani import mamdani_output
from src.fuzzy.membership import trapmf, trimf


def _mf_degree(mf, x):
    return (trimf if mf["type"] == "trimf" else trapmf)(x, *mf["parameters"])


def _bounded_fou(mf, x, width):
    """Symmetric horizontal FOU; radius is width times each MF support span."""
    width=float(width)
    if not 0<=width<=1: raise ValueError("FOU width must be in [0,1]")
    params=mf["parameters"]; radius=width*(float(params[-1])-float(params[0]))
    left,right=x-radius,x+radius
    probes=[left,right]
    probes.extend(float(point) for point in params if left<=point<=right)
    values=[_mf_degree(mf,z) for z in probes]
    return min(values),max(values)


def _rule_degrees(profile, inputs, width=0.0):
    by_name={}
    for variable in profile.inputs:
        x=float(inputs[variable["name"]]); lo,hi=variable["range"]
        if not lo<=x<=hi: raise ValueError("{} outside source FIS range".format(variable["name"]))
        by_name[variable["name"]]={}
        for mf in variable["memberships"]:
            by_name[variable["name"]][mf["name"]]=_bounded_fou(mf,x,width)
    firings=[]
    for rule in profile.rules:
        intervals=[]
        for variable,term in zip(profile.inputs,rule["antecedents"]):
            if term is not None: intervals.append(by_name[variable["name"]][term])
        if not intervals: raise ValueError("source rule cannot contain only don't-care antecedents")
        combine=min if rule["connection"]=="AND" else max
        lower=combine(pair[0] for pair in intervals)*float(rule["weight"])
        upper=combine(pair[1] for pair in intervals)*float(rule["weight"])
        firings.append({"index":rule["index"],"antecedents":tuple(rule["antecedents"]),
            "consequent":rule["consequent"],"weight":float(rule["weight"]),
            "firing_interval":(lower,upper)})
    return firings


def _km_centroid(grid, lower, upper, side, tolerance=1e-12, max_iterations=100):
    if side not in ("left","right"): raise ValueError("side must be left or right")
    if not (len(grid)==len(lower)==len(upper)) or not grid: raise ValueError("KM arrays must be nonempty and equal length")
    if any(l<0 or u>1 or l>u for l,u in zip(lower,upper)): raise ValueError("invalid interval membership bounds")
    dx=grid[1]-grid[0] if len(grid)>1 else 1.0
    weights=[dx*(.5 if i in (0,len(grid)-1) else 1.0) for i in range(len(grid))]
    support=[x for x,u in zip(grid,upper) if u>0]
    if not support: raise ValueError("KM type-reduced set has zero upper area")
    # With no lower membership anywhere, the embedded type-1 set may concentrate
    # arbitrarily near either end of the upper-set support. Its centroid interval
    # therefore has the support extrema as endpoints (the zero-area limit).
    if not any(value>0 for value in lower):
        return (min(support) if side=="left" else max(support)),0
    mid=[(l+u)*.5 for l,u in zip(lower,upper)]
    denominator=sum(w*m for w,m in zip(weights,mid))
    if denominator<=0: raise ValueError("type-reduced set has zero area")
    y=sum(x*w*m for x,w,m in zip(grid,weights,mid))/denominator
    previous=-2; iterations=0
    for iterations in range(1,max_iterations+1):
        k=max(-1,min(len(grid)-2,sum(x<=y for x in grid)-1))
        coeff=[]
        for i,(lo,hi) in enumerate(zip(lower,upper)):
            if side=="left": coeff.append(hi if i<=k else lo)
            else: coeff.append(lo if i<=k else hi)
        den=sum(w*c for w,c in zip(weights,coeff))
        if den<=0: raise ValueError("KM iteration has zero embedded-set area despite nonzero lower area")
        new_y=sum(x*w*c for x,w,c in zip(grid,weights,coeff))/den
        new_k=max(-1,min(len(grid)-2,sum(x<=new_y for x in grid)-1))
        if new_k==k or (new_k==previous and abs(new_y-y)<=tolerance):
            return new_y,iterations
        previous=k; y=new_y
    raise RuntimeError("Karnik-Mendel iteration did not converge")


def it2_mamdani(inputs, profile, fou_width=.15):
    """Interval type-2 Mamdani; additive symmetric horizontal FOU; KM centroid midpoint."""
    width=float(fou_width)
    if not 0<=width<=1: raise ValueError("FOU width must be in [0,1]")
    firings=_rule_degrees(profile,inputs,width)
    grid=profile.grid_policy.grid_for(profile.output_range)
    lower_aggregate=[]; upper_aggregate=[]
    for y in grid:
        lower_terms=[]; upper_terms=[]
        for fired in firings:
            output_mf=next(mf for mf in profile.outputs[0]["memberships"] if mf["name"]==fired["consequent"])
            mu_l,mu_u=_bounded_fou(output_mf,y,width)
            fl,fu=fired["firing_interval"]
            lower_terms.append(min(fl,mu_l)); upper_terms.append(min(fu,mu_u))
        lower_aggregate.append(max(lower_terms,default=0.0)); upper_aggregate.append(max(upper_terms,default=0.0))
    yl,it_l=_km_centroid(grid,lower_aggregate,upper_aggregate,"left")
    yr,it_r=_km_centroid(grid,lower_aggregate,upper_aggregate,"right")
    lo,hi=profile.output_range; midpoint=max(lo,min(hi,(yl+yr)*.5))
    return midpoint,{"method":"interval_type2_mamdani","fou_width":width,
        "fou_definition":"symmetric horizontal footprint: mu_lower=min_delta mu(x+delta), mu_upper=max_delta mu(x+delta), delta in [-width*MF_support_span,+width*MF_support_span]",
        "rule_firing_intervals":[(x["index"],*x["firing_interval"]) for x in firings],
        "left_centroid":yl,"right_centroid":yr,"km_iterations":(it_l,it_r),
        "output_range":tuple(profile.output_range)}


def tsk_singleton_representatives(profile):
    """Return exact source-term single-set centroid representatives on the source grid."""
    grid=profile.grid_policy.grid_for(profile.output_range)
    result={}
    for mf in profile.outputs[0]["memberships"]:
        strengths={other["name"]:float(other["name"]==mf["name"]) for other in profile.outputs[0]["memberships"]}
        result[mf["name"]]=mamdani_output(strengths,profile.output_memberships,grid,
            implication_operator="min",aggregation_operator="max",defuzzification="centroid").crisp_value
    return result


def zero_order_tsk(inputs, profile, output_scale=1.0, representatives=None):
    """Interpretable zero-order TSK: same rule antecedents/weights; centroid singleton consequents."""
    scale=float(output_scale)
    if not math.isfinite(scale) or scale<=0: raise ValueError("TSK output scale must be positive and finite")
    firings=_rule_degrees(profile,inputs,0.0)
    singleton=tsk_singleton_representatives(profile) if representatives is None else representatives
    expected={mf["name"] for mf in profile.outputs[0]["memberships"]}
    if set(singleton)!=expected: raise ValueError("TSK singleton cache does not match supplied output terms")
    weighted=[]; denominator=0.0
    for fired in firings:
        strength=fired["firing_interval"][1]
        weight=strength
        weighted.append((fired["index"],fired["consequent"],strength,singleton[fired["consequent"]]))
        denominator+=weight
    lo,hi=profile.output_range; center=(lo+hi)*.5
    raw=center if denominator<=0 else sum(w*z for _,_,w,z in weighted)/denominator
    output=max(lo,min(hi,center+scale*(raw-center)))
    return output,{"method":"zero_order_tsk","output_scale":scale,
        "singleton_policy":"each rule consequent equals its named supplied-output-term single-set Mamdani centroid on the declared source grid",
        "rule_singletons":weighted,"weighted_sum":sum(w*z for _,_,w,z in weighted),
        "weight_sum":denominator,"unscaled_weighted_average":raw,
        "output_range":tuple(profile.output_range)}
