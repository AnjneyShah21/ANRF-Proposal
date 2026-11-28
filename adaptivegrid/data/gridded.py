"""Lazy NetCDF gridded-data inspection and nearest-gridpoint extraction.

This does not regrid, downscale, infer variable names or convert units silently.
Forecast/GRIB issue-valid-time alignment remains a benchmark-specific adapter.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

COORD_ALIASES={"time":("time","valid_time"),"latitude":("latitude","lat","y"),"longitude":("longitude","lon","x")}

def _xarray():
    try: import xarray as xr
    except ImportError as e: raise RuntimeError("Install gridded-data support with `pip install adaptivegrid-ai[weather]`") from e
    return xr

def _coordinate(ds,kind):
    for name in COORD_ALIASES[kind]:
        if name in ds.coords or name in ds.dims: return name
    raise ValueError(f"NetCDF needs a declared {kind} coordinate; tried {COORD_ALIASES[kind]}")

def inspect_netcdf(path):
    xr=_xarray()
    with xr.open_dataset(path,decode_times=True) as ds:
        tn=_coordinate(ds,"time"); latn=_coordinate(ds,"latitude"); lonn=_coordinate(ds,"longitude")
        times=pd.to_datetime(ds[tn].values,utc=True,errors="coerce")
        if pd.isna(times).any(): raise ValueError("time coordinate is not a supported datetime series")
        coords={}
        for kind,name in (("latitude",latn),("longitude",lonn)):
            v=ds[name].values
            coords[kind]={"name":name,"dims":list(ds[name].dims),"shape":list(v.shape),"minimum":float(pd.Series(v.ravel()).min()),"maximum":float(pd.Series(v.ravel()).max())}
        grid_spacing=None
        if ds[latn].ndim==1 and ds[lonn].ndim==1 and len(ds[latn])>1 and len(ds[lonn])>1:
            import numpy as np
            dlat=float(np.median(abs(np.diff(ds[latn].values.astype(float)))))*111.32
            meanlat=float(ds[latn].mean())
            dlon=float(np.median(abs(np.diff(ds[lonn].values.astype(float)))))*111.32*abs(float(np.cos(np.deg2rad(meanlat))))
            grid_spacing={"approx_lat_km":dlat,"approx_lon_km":dlon,"is_product_resolution_claim":False}
        variables={name:{"dims":list(da.dims),"shape":list(da.shape),"units":da.attrs.get("units"),"standard_name":da.attrs.get("standard_name"),"long_name":da.attrs.get("long_name")} for name,da in ds.data_vars.items()}
        return {"path":str(Path(path).name),"format":"NetCDF/xarray","time_coordinate":tn,"latitude":coords["latitude"],"longitude":coords["longitude"],"time_start_utc":times.min().isoformat(),"time_end_utc":times.max().isoformat(),"time_count":len(times),"coordinate_spacing_estimate":grid_spacing,"variables":variables,"unit_transforms":"none"}

def extract_nearest_point(path, *, site_id, latitude, longitude, variable_map, time_standard="UTC"):
    """Return source values at the closest regular lat/lon cell; no interpolation.

    variable_map maps canonical output names to exact NetCDF data-variable names.
    If variables include extra dimensions (pressure level/ensemble/etc.), fail so
    callers must select those dimensions explicitly before using this adapter.
    """
    if not site_id or time_standard!="UTC": raise ValueError("provide a site_id and explicit UTC time standard")
    if not -90<=latitude<=90 or not -180<=longitude<=180: raise ValueError("invalid coordinates")
    if not variable_map: raise ValueError("variable_map must explicitly map canonical names to NetCDF variables")
    xr=_xarray()
    with xr.open_dataset(path,decode_times=True) as ds:
        tn=_coordinate(ds,"time"); latn=_coordinate(ds,"latitude"); lonn=_coordinate(ds,"longitude")
        if ds[latn].ndim!=1 or ds[lonn].ndim!=1: raise ValueError("curvilinear grids need a dedicated spatial-index adapter; no implicit nearest/interpolation")
        absent={source for source in variable_map.values() if source not in ds.data_vars}
        if absent: raise ValueError(f"NetCDF variables not found: {sorted(absent)}")
        point=ds[list(variable_map.values())].sel({latn:latitude,lonn:longitude},method="nearest")
        output={}
        for canonical,source in variable_map.items():
            da=point[source]
            if da.dims!=(tn,): raise ValueError(f"{source} has dimensions {da.dims}; select extra dimensions explicitly")
            output[canonical]=da.values
        frame=pd.DataFrame(output)
        frame.insert(0,"timestamp",pd.to_datetime(point[tn].values,utc=True,errors="coerce"))
        if frame.timestamp.isna().any(): raise ValueError("decoded time coordinate contains invalid timestamps")
        frame.insert(1,"site_id",site_id)
        frame["source"]="user-supplied NetCDF gridded file"
        frame["requested_latitude"]=latitude; frame["requested_longitude"]=longitude
        frame["grid_latitude"]=float(point[latn].values); frame["grid_longitude"]=float(point[lonn].values)
        frame["grid_selection"]="nearest source grid cell; no interpolation"
        units={canonical:point[source].attrs.get("units") for canonical,source in variable_map.items()}
        return frame,{"source_file":Path(path).name,"variable_map":variable_map,"source_units":units,"requested_coordinates":{"latitude":latitude,"longitude":longitude},"selected_grid_coordinates":{"latitude":float(point[latn].values),"longitude":float(point[lonn].values)},"time_standard":time_standard,"unit_transforms":[],"spatial_transform":"nearest grid cell; no interpolation","missing_values":"preserved; no imputation"}

def convert_explicit(values, *, source_unit, target_unit):
    """Small explicit conversion set. Returns transformed array and operation record."""
    import numpy as np
    x=np.asarray(values,dtype=float)
    pairs={("K","degC"):(x-273.15,"subtract 273.15"),("Pa","hPa"):(x/100,"divide by 100"),("kg m-2 s-1","mm h-1"):(x*3600,"multiply by 3600; liquid water equivalent")}
    if source_unit==target_unit:return x.copy(),{"from":source_unit,"to":target_unit,"operation":"identity"}
    if (source_unit,target_unit) not in pairs: raise ValueError(f"no explicit conversion defined for {source_unit} to {target_unit}")
    result,operation=pairs[(source_unit,target_unit)]
    return result,{"from":source_unit,"to":target_unit,"operation":operation}
