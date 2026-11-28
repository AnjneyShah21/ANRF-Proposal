"""Transparent physics-based conversion utilities for site-specific forecasts."""
import numpy as np

def pv_power_kw(ghi_w_m2, ambient_c, capacity_kw, *, temperature_coefficient=-0.004, noct=45.0, inverter_efficiency=0.96):
    ghi=np.asarray(ghi_w_m2,dtype=float); temp=np.asarray(ambient_c,dtype=float)
    if capacity_kw < 0 or not 0 < inverter_efficiency <= 1: raise ValueError("invalid system parameters")
    cell_temp=temp+(noct-20.0)*np.maximum(ghi,0)/800.0
    dc=capacity_kw*np.maximum(ghi,0)/1000*(1+temperature_coefficient*(cell_temp-25))
    return np.clip(dc*inverter_efficiency,0,capacity_kw)

def wind_power_kw(speed_ms, *, rated_kw, cut_in=3.0, rated_speed=12.0, cut_out=25.0):
    v=np.asarray(speed_ms,dtype=float)
    if not (0 <= cut_in < rated_speed < cut_out) or rated_kw < 0: raise ValueError("invalid turbine curve")
    fraction=np.clip((v**3-cut_in**3)/(rated_speed**3-cut_in**3),0,1)
    return np.where((v<cut_in)|(v>=cut_out),0,rated_kw*fraction)

def trapezoid_energy_kwh(power_kw, timestamps):
    p=np.asarray(power_kw,dtype=float); t=np.asarray(timestamps,dtype="datetime64[ns]")
    if len(p)!=len(t) or len(p)<2: raise ValueError("matching series with at least two samples required")
    hours=np.diff(t).astype("timedelta64[ns]").astype(float)/3.6e12
    if np.any(hours<=0): raise ValueError("timestamps must be strictly increasing")
    return float(np.sum((p[:-1]+p[1:])*0.5*hours))
