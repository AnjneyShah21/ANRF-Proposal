"""Transparent constrained GARA action selection; weights are research parameters."""
from dataclasses import dataclass, asdict
from typing import Optional

@dataclass
class Candidate:
    name: str
    location: str
    energy_wh: float
    latency_ms: float
    communication_cost: float
    error_risk: float
    grid_risk: float
    switch_cost: float = 0.0
    memory_mb: float = 0.0
    available: bool = True

@dataclass
class Decision:
    selected: str
    location: str
    reason: str
    scores: dict
    degraded: bool
    def as_dict(self): return asdict(self)

def select_action(candidates, *, weights=None, max_latency_ms=30000, memory_mb=float("inf"), minimum_reliability=0.0, previous=None):
    w=weights or {"energy":.15,"latency":.15,"communication":.05,"error":.30,"grid":.30,"switch":.05}
    for c in candidates:
        costs=(c.energy_wh,c.latency_ms,c.communication_cost,c.switch_cost)
        if any(v<0 for v in costs) or not 0<=c.error_risk<=1 or not 0<=c.grid_risk<=1:
            raise ValueError(f"invalid candidate cost or risk for {c.name}")
    if any(v<0 for v in w.values()) or sum(w.values())<=0: raise ValueError("GARA weights must be nonnegative with positive total")
    eligible=[]; scores={}
    feasible=[c for c in candidates if c.available and c.latency_ms<=max_latency_ms and c.memory_mb<=memory_mb and 1-c.error_risk>=minimum_reliability]
    keys=("energy","latency","communication","error","grid","switch")
    fields=("energy_wh","latency_ms","communication_cost","error_risk","grid_risk","switch_cost")
    # Normalize unlike physical units by the feasible-set maximum for each cost.
    scales={k:max([max(0.0,getattr(c,f)) for c in feasible],default=0.0) for k,f in zip(keys,fields)}
    for c in feasible:
        vals=[getattr(c,f) for f in fields]
        score=sum(w[k]*(max(0.0,v)/scales[k] if scales[k]>0 else 0.0) for k,v in zip(keys,vals))
        scores[c.name] = round(score,6); eligible.append((score,c))
    if not eligible: return Decision("cached_fallback","local","No candidate met constraints; serve stale/persistence fallback with degraded status",scores,True)
    _,best=min(eligible,key=lambda x:x[0])
    return Decision(best.name,best.location,"Lowest normalized/configured candidate cost among feasible actions",scores,False)
