"""Opt-in NASA POWER hourly point downloader for development-only data.

POWER is not an ANRF reference/baseline; output is hourly at parameter-dependent
native source resolution. The 2025 evaluation period is deliberately rejected.
"""
from __future__ import annotations
from datetime import datetime,timezone
import re
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
import json,time
import numpy as np
import pandas as pd

BASE="https://power.larc.nasa.gov/api/temporal/hourly/point"
DEFAULT_PARAMETERS=("T2M","RH2M","WS10M","ALLSKY_SFC_SW_DWN","PRECTOTCORR")

def download_year(year:int, latitude:float, longitude:float, *, site_id="dev-site", parameters=DEFAULT_PARAMETERS, output_dir="data/raw", timeout=45, opener=urlopen):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",site_id): raise ValueError("site_id must contain only letters, digits, underscores or hyphens")
    if not 2001<=year<=2024: raise ValueError("Development downloader only accepts years 2001–2024; 2025 is reserved for ANRF evaluation")
    if not -90<=latitude<=90 or not -180<=longitude<=180: raise ValueError("invalid geographic coordinates")
    if not 1<=len(parameters)<=15: raise ValueError("NASA POWER allows up to 15 parameters per request")
    stamp=datetime.now(timezone.utc).isoformat()
    query=urlencode({"parameters":",".join(parameters),"community":"RE","longitude":longitude,"latitude":latitude,"start":f"{year}0101","end":f"{year}1231","format":"JSON","time-standard":"UTC"})
    req=Request(f"{BASE}?{query}",headers={"User-Agent":"AdaptiveGridAI/0.1 research prototype"})
    last=None
    for attempt in range(3):
        try:
            with opener(req,timeout=timeout) as response: payload=json.loads(response.read())
            break
        except Exception as e:
            last=e
            if attempt==2: raise RuntimeError(f"NASA POWER request failed after 3 attempts: {e}") from e
            time.sleep(.4*(2**attempt))
    params=payload.get("properties",{}).get("parameter",{})
    metadata=payload.get("parameters",{})
    missing=set(parameters)-set(params)
    if missing: raise ValueError(f"NASA POWER response omitted requested parameters: {sorted(missing)}")
    times=sorted(next(iter(params.values())).keys())
    if not times: raise ValueError("NASA POWER response has no hourly values")
    rows=[]
    for ts in times:
        row={"timestamp":pd.to_datetime(ts,format="%Y%m%d%H",utc=True),"site_id":site_id}
        for p in parameters:
            value=params[p].get(ts)
            row[p]=np.nan if value is None or float(value)==-999.0 else float(value)
        rows.append(row)
    frame=pd.DataFrame(rows)
    coords=payload.get("geometry",{}).get("coordinates",[longitude,latitude,None])
    frame["requested_latitude"]=latitude; frame["requested_longitude"]=longitude
    frame["api_grid_longitude"]=coords[0]; frame["api_grid_latitude"]=coords[1]
    frame["source"]="NASA POWER hourly point API (development only)"
    frame["source_resolution"]="parameter-dependent native resolution; not asserted as 5 km"
    frame["retrieved_at_utc"]=stamp
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    path=output_dir/f"nasa_power_{site_id}_{year}.csv"; frame.to_csv(path,index=False)
    meta={"provider":"NASA POWER","endpoint":BASE,"retrieved_at_utc":stamp,"year":year,"site_id":site_id,"requested_coordinates":{"latitude":latitude,"longitude":longitude},"api_point_coordinates":coords,"time_standard":"UTC","cadence":"hourly","parameters":metadata,"missing_value_handling":"API -999.0 mapped to NaN; no imputation","role":"development data only; not ANRF reference data and not valid for official benchmark claims","csv":path.name}
    path.with_suffix(".metadata.json").write_text(json.dumps(meta,indent=2))
    return {"csv":str(path),"metadata":str(path.with_suffix('.metadata.json')),"rows":len(frame),"parameters":metadata,"coordinates":coords,"cadence":"hourly","source_resolution":"parameter-dependent native; no 5 km claim"}
