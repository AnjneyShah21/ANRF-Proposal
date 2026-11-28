"""Islandable microgrid energy balance and battery dispatch simulation."""
from dataclasses import dataclass

@dataclass
class Battery:
    capacity_kwh: float
    soc_kwh: float
    max_charge_kw: float
    max_discharge_kw: float
    charge_efficiency: float=.95
    discharge_efficiency: float=.95
    minimum_soc_kwh: float=0.0

def simulate_step(demand_kw, renewable_kw, battery: Battery, hours=0.25):
    if hours<=0 or battery.capacity_kwh<0 or not 0<=battery.soc_kwh<=battery.capacity_kwh: raise ValueError("invalid time step or battery state")
    net=float(demand_kw-renewable_kw)
    if net<0:
        charge=min(-net,battery.max_charge_kw,(battery.capacity_kwh-battery.soc_kwh)/(hours*battery.charge_efficiency))
        battery.soc_kwh+=charge*hours*battery.charge_efficiency
        return {"net_load_kw":net,"battery_charge_kw":charge,"battery_discharge_kw":0.0,"unserved_kw":0.0,"curtailment_kw":max(0,-net-charge)}
    discharge=min(net,battery.max_discharge_kw,max(0,battery.soc_kwh-battery.minimum_soc_kwh)*battery.discharge_efficiency/hours)
    battery.soc_kwh-=discharge*hours/battery.discharge_efficiency
    return {"net_load_kw":net,"battery_charge_kw":0.0,"battery_discharge_kw":discharge,"unserved_kw":max(0,net-discharge),"curtailment_kw":0.0}

def dsm_charge(actual_mwh, scheduled_mwh, bands, rates, *, jurisdiction, effective_date):
    """Configurable illustrative deviation charge. rates/bands MUST come from verified order."""
    if not jurisdiction or not effective_date: raise ValueError("regulatory jurisdiction and effective date are required")
    deviation=abs(actual_mwh-scheduled_mwh)
    for ceiling, rate in zip(bands,rates):
        if deviation<=ceiling: return deviation*rate
    return deviation*rates[-1] if rates else 0.0
