"""Validated edge telemetry and electrical integration helpers."""
from datetime import datetime, timezone

def validate_message(payload):
    required={"site_id","device_id","timestamp","measurement","value","unit","source","quality"}
    if not required<=payload.keys(): raise ValueError(f"missing fields: {sorted(required-payload.keys())}")
    dt=datetime.fromisoformat(payload["timestamp"].replace("Z","+00:00"))
    if dt.tzinfo is None: raise ValueError("timestamp must include timezone")
    if not isinstance(payload["value"],(int,float)): raise ValueError("measurement value must be numeric")
    return {**payload,"timestamp":dt.astimezone(timezone.utc).isoformat()}

def electrical_power_w(voltage_v,current_a): return float(voltage_v)*float(current_a)

def sensor_weather_features(ghi_w_m2, ambient_c, panel_c):
    """Returns local observed covariates, not a substitute for trained FM inputs."""
    return {"ghi_w_m2":float(ghi_w_m2),"ambient_c":float(ambient_c),"panel_c":float(panel_c),"panel_delta_c":float(panel_c)-float(ambient_c)}
