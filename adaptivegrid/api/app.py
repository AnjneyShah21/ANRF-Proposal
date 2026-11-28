from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import hmac, os, hashlib
import numpy as np
import pandas as pd
from adaptivegrid.edge.nodes import NodeRegistry
from adaptivegrid.decision.gara import Candidate, select_action
from adaptivegrid.models.power import pv_power_kw
from adaptivegrid.edge.telemetry import validate_message

node_registry=NodeRegistry()
app=FastAPI(title="AdaptiveGrid AI Research API",version="0.1.0",description="Research prototype; simulation only, no grid control")
class PVRequest(BaseModel): ghi_w_m2: float=Field(ge=0); ambient_c: float; capacity_kw: float=Field(ge=0)
class Telemetry(BaseModel): site_id:str; device_id:str; timestamp:str; measurement:str; value:float; unit:str; source:str; quality:str
class CandidateRequest(BaseModel): candidates:list[dict]; max_latency_ms:float=30000; memory_mb:float=float("inf"); minimum_reliability:float=0.0
class RemoteRequest(BaseModel): request_id:str=Field(min_length=1,max_length=128); model_version:str=Field(min_length=1,max_length=128); features:list[list[float]]
class NodeHeartbeat(BaseModel): node_id:str; region:str; memory_mb:float; cpu_percent:float=Field(ge=0,le=100); model_versions:list[str]; tasks:list[str]; queue_length:int=Field(ge=0); latency_ms:float=Field(ge=0); bandwidth_mbps:float=Field(ge=0); available_energy_wh:float=Field(ge=0)
@app.get("/health")
def health(): return {"status":"ok","mode":"research-simulation"}
@app.post("/forecast/solar")
def solar(req:PVRequest):
    return {"power_kw":float(pv_power_kw(req.ghi_w_m2,req.ambient_c,req.capacity_kw)),"status":"physics-baseline","source_data":"request inputs","national_validation":False}
@app.post("/telemetry/validate")
def telemetry(req:Telemetry):
    try: return validate_message(req.model_dump())
    except ValueError as e: raise HTTPException(422,str(e))
@app.post("/gara/select")
def gara(req:CandidateRequest):
    try: return select_action([Candidate(**c) for c in req.candidates],max_latency_ms=req.max_latency_ms,memory_mb=req.memory_mb,minimum_reliability=req.minimum_reliability).as_dict()
    except (TypeError,ValueError) as e: raise HTTPException(422,str(e))

@app.post("/nodes/inference")
def node_inference(req:RemoteRequest, authorization:str|None=Header(default=None)):
    token=os.getenv("ADAPTIVEGRID_NODE_TOKEN"); model_dir=os.getenv("ADAPTIVEGRID_MODEL_DIR")
    if not token or not model_dir: raise HTTPException(503,"Remote inference is not configured")
    supplied=(authorization or "").removeprefix("Bearer ")
    if not hmac.compare_digest(supplied,token): raise HTTPException(401,"Invalid node credentials")
    if sum(len(row) for row in req.features)>4096: raise HTTPException(413,"Feature payload too large")
    try:
        import json
        meta=json.loads((Path(model_dir)/"run.json").read_text())
        if not hmac.compare_digest(str(meta.get("checkpoint_sha256","")),req.model_version): raise HTTPException(409,"model version mismatch")
        from adaptivegrid.models.training import predict_window
        result=predict_window(req.features,model_dir)
        return {"request_id":req.request_id,"model_version":meta["checkpoint_sha256"],"forecast":result}
    except (ValueError,FileNotFoundError) as e: raise HTTPException(422,str(e))

app.mount("/dashboard",StaticFiles(directory=Path(__file__).resolve().parents[1]/"dashboard",html=True),name="dashboard")


def _authorize_node(authorization):
    token=os.getenv("ADAPTIVEGRID_NODE_TOKEN"); supplied=(authorization or "").removeprefix("Bearer ")
    return bool(token and hmac.compare_digest(supplied,token))

@app.post("/nodes/heartbeat")
def node_heartbeat(req:NodeHeartbeat, authorization:str|None=Header(default=None)):
    if not _authorize_node(authorization): raise HTTPException(401,"Node authentication required")
    try: return node_registry.heartbeat(req.model_dump())
    except (TypeError,ValueError) as e: raise HTTPException(422,str(e))

@app.get("/nodes")
def nodes(authorization:str|None=Header(default=None)):
    if not _authorize_node(authorization): raise HTTPException(401,"Node authentication required")
    return {"nodes":node_registry.online()}

class WindowForecast(BaseModel): features:list[list[float]]

class AdaptiveWindowForecast(BaseModel):
    features:list[list[float]]
    head:str=Field(default="solar",pattern="^(solar|wind|net_load)$")
    lead_steps:int=Field(default=1,ge=1)
    uncertainty:float=Field(default=0.25,ge=0,le=1,description="User-supplied prototype risk estimate; not calibrated model uncertainty")
    grid_risk:float=Field(default=0.25,ge=0,le=1)
    max_latency_ms:float=Field(default=30000,ge=0)
    memory_mb:float=Field(default=512,ge=0)

@app.post("/forecast/adaptive/window")
def adaptive_window(req:AdaptiveWindowForecast):
    """Select and run among compatible, hash-verified forecasting models."""
    model_dir=os.getenv("ADAPTIVEGRID_MODEL_DIR")
    candidate_dir=os.getenv("ADAPTIVEGRID_CANDIDATE_DIR")
    meta=None
    candidate_meta=None
    if model_dir:
        run=Path(model_dir)/"run.json"
        if run.is_file():
            import json
            meta=json.loads(run.read_text())
    if candidate_dir:
        manifest=Path(candidate_dir)/"candidates.json"
        if manifest.is_file():
            import json
            candidate_meta=json.loads(manifest.read_text())
    schema=meta or candidate_meta
    features=req.features
    try:
        feature_array=np.asarray(features,dtype=float)
        if feature_array.ndim!=2 or feature_array.shape[0]<1 or not np.isfinite(feature_array).all():
            raise ValueError("features must be a non-empty finite numeric matrix")
        if feature_array.size>4096:
            raise ValueError("feature window is too large")
        features=feature_array.tolist()
        target_index=0
        if schema:
            if len(features)!=schema["lookback"] or any(len(row)!=len(schema["feature_cols"]) for row in features):
                raise ValueError("feature window shape does not match configured model")
            if req.lead_steps not in schema["lead_steps"]:
                raise ValueError("requested lead is not supported by configured model")
            target_columns=meta.get("target_columns",{}).get(req.head,[]) if meta else []
            target_col=target_columns[0] if target_columns else (candidate_meta.get("target_col") if candidate_meta and candidate_meta.get("head")==req.head else None)
            if not target_col or target_col not in schema["feature_cols"]:
                raise ValueError(f"{req.head} target must be present among input features for persistence fallback")
            target_index=schema["feature_cols"].index(target_col)
        last=float(features[-1][target_index])
        if not np.isfinite(last):
            raise ValueError("latest target observation must be finite")
    except (KeyError,TypeError,ValueError,IndexError) as e:
        raise HTTPException(422,str(e))

    # GARA's costs are explicit development-profile estimates, not device measurements.
    checkpoint=Path(model_dir)/meta.get("checkpoint","") if meta and model_dir else None
    checkpoint_verified=bool(checkpoint and checkpoint.is_file() and meta.get("checkpoint_sha256") and hashlib.sha256(checkpoint.read_bytes()).hexdigest()==meta["checkpoint_sha256"])
    transformer_available=bool(meta and checkpoint_verified)
    transformer_memory=checkpoint.stat().st_size/(1024*1024) if transformer_available else 0.0
    candidate_profiles=[]
    persistence_risk=min(1.0,0.05+0.90*req.uncertainty)
    if candidate_meta and candidate_meta.get("head")==req.head and candidate_meta.get("target_col")==target_col and candidate_meta.get("feature_cols")==schema.get("feature_cols") and candidate_meta.get("lookback")==schema.get("lookback") and req.lead_steps in candidate_meta.get("lead_steps",[]):
        lead_index=candidate_meta["lead_steps"].index(req.lead_steps)
        persistence_rmse=candidate_meta.get("persistence",{}).get("validation_rmse_by_lead",[])
        if lead_index<len(persistence_rmse):
            persistence_risk=min(1.0,(persistence_rmse[lead_index]/max(candidate_meta["target_scale"],1e-8))+0.20*req.uncertainty)
        candidate_costs={"lstm":(0.02,45.0),"cnn1d":(0.015,35.0),"random_forest":(0.03,25.0)}
        for name,(energy,latency) in candidate_costs.items():
            info=candidate_meta.get("models",{}).get(name)
            if not info: continue
            path=Path(candidate_dir)/info["file"]
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=info.get("sha256"): continue
            rmses=info.get("validation_rmse_by_lead",[])
            if lead_index>=len(rmses): continue
            risk=min(1.0,(rmses[lead_index]/max(candidate_meta["target_scale"],1e-8))+0.20*req.uncertainty)
            candidate_profiles.append((name,energy,latency,max(1.0,path.stat().st_size/(1024*1024)),risk))
    candidates=[Candidate("persistence","local",0.001,5.0,0.0,persistence_risk,req.grid_risk*persistence_risk,memory_mb=1.0)]
    if transformer_available:
        transformer_risk=0.10+0.10*req.uncertainty
        validation=meta.get("validation_metrics_by_head_variable_lead",{}).get(req.head,{})
        variable=(target_columns[0] if meta else None)
        by_lead=validation.get("variables",{}).get(variable,{}).get("by_lead_steps",{}).get(str(req.lead_steps),{})
        trmse=by_lead.get("rmse")
        if trmse is not None and meta:
            target_index_for_scale=meta["target_columns"][req.head].index(variable)
            target_scale=meta["target_stats"][req.head]["std"][target_index_for_scale]
            transformer_risk=min(1.0,(trmse/max(target_scale,1e-8))+0.20*req.uncertainty)
        candidates.append(Candidate("transformer","local",0.02,55.0,0.0,transformer_risk,req.grid_risk*transformer_risk,memory_mb=max(1.0,transformer_memory)))
    for name,energy,latency,memory,risk in candidate_profiles:
        candidates.append(Candidate(name,"local",energy,latency,0.0,risk,req.grid_risk*risk,memory_mb=memory))
    priority=max(req.grid_risk,req.uncertainty)
    quality_weight=0.45+0.53*priority
    resource_weight=0.45-0.43*priority
    gara_weights={"energy":resource_weight/2,"latency":resource_weight/2,"communication":0.05,"error":quality_weight*0.65,"grid":quality_weight*0.35,"switch":0.05}
    decision=select_action(candidates,weights=gara_weights,max_latency_ms=req.max_latency_ms,memory_mb=req.memory_mb)
    if decision.selected=="transformer":
        try:
            from adaptivegrid.models.training import predict_window
            forecast=predict_window(features,model_dir)
            head_output=forecast[req.head]
            lead_index=meta["lead_steps"].index(req.lead_steps)
            variable_index=meta["target_columns"][req.head].index(target_columns[0])
            point=float(head_output["point"][lead_index][variable_index])
            quantiles=[float(v) for v in head_output["quantiles"][lead_index][variable_index]]
        except (KeyError,ValueError,IndexError,FileNotFoundError) as e:
            raise HTTPException(422,str(e))
        forecast_result={"model":"transformer","head":req.head,"lead_steps":req.lead_steps,"point":point,"quantiles":quantiles,"quantile_levels":meta["quantiles"]}
    elif decision.selected in ("lstm","cnn1d","random_forest"):
        try:
            from adaptivegrid.models.candidates import predict_candidate
            point=predict_candidate(features,candidate_dir,decision.selected,req.lead_steps)
        except (KeyError,ValueError,FileNotFoundError) as e:
            raise HTTPException(422,str(e))
        forecast_result={"model":decision.selected,"head":req.head,"lead_steps":req.lead_steps,"point":point,"quantiles":None,"quantile_levels":None}
    else:
        forecast_result={"model":"persistence","head":req.head,"lead_steps":req.lead_steps,"point":max(0.0,last) if req.head in ("solar","wind") else last,"quantiles":None,"quantile_levels":None}
    ran_model=decision.selected if decision.selected in {"transformer","lstm","cnn1d","random_forest"} else "persistence"
    return {"selected_model":ran_model,"decision":decision.as_dict(),"forecast":forecast_result,"available_models":[c.name for c in candidates],"cost_profile":"illustrative development estimates; replace with measured device costs","risk_input":"user-supplied prototype estimate; not calibrated uncertainty"}

@app.get("/models/status")
def model_status():
    model_dir=os.getenv("ADAPTIVEGRID_MODEL_DIR")
    if not model_dir: return {"configured":False,"training_available":True,"status":"architecture-ready-no-checkpoint-configured"}
    run=Path(model_dir)/"run.json"
    if not run.exists(): return {"configured":False,"training_available":True,"status":"configured-path-has-no-run-metadata"}
    import json
    meta=json.loads(run.read_text()); checkpoint=Path(model_dir)/meta.get("checkpoint","")
    verified=bool(checkpoint.is_file() and meta.get("checkpoint_sha256") and hashlib.sha256(checkpoint.read_bytes()).hexdigest()==meta["checkpoint_sha256"])
    if not verified: return {"configured":False,"training_available":True,"status":"checkpoint_missing_or_integrity_check_failed"}
    available=["persistence"]+(["transformer"] if verified else [])
    candidate_dir=os.getenv("ADAPTIVEGRID_CANDIDATE_DIR")
    if candidate_dir:
        manifest=Path(candidate_dir)/"candidates.json"
        if manifest.is_file():
            candidates=json.loads(manifest.read_text())
            if candidates.get("feature_cols")==meta.get("feature_cols") and candidates.get("lookback")==meta.get("lookback") and candidates.get("lead_steps")==meta.get("lead_steps"):
                available.extend(name for name,info in candidates.get("models",{}).items() if (Path(candidate_dir)/info["file"]).is_file() and hashlib.sha256((Path(candidate_dir)/info["file"]).read_bytes()).hexdigest()==info.get("sha256"))
    return {"configured":True,"status":"trained-research-checkpoint","checkpoint_verified":verified,"model_version":meta.get("checkpoint_sha256"),"model":meta.get("model"),"features":meta.get("feature_cols"),"target_columns":meta.get("target_columns",{}),"lead_steps":meta.get("lead_steps"),"cadence_seconds":meta.get("sample_interval_seconds"),"quantiles":meta.get("quantiles"),"metrics_available":bool(meta.get("test_metrics_by_head_variable_lead")),"lookback":meta.get("lookback"),"available_models":available}

@app.get("/models/sample-window")
def model_sample_window():
    model_dir=os.getenv("ADAPTIVEGRID_MODEL_DIR")
    csv_path=os.getenv("ADAPTIVEGRID_DEMO_CSV")
    if not model_dir or not csv_path: raise HTTPException(503,"Set ADAPTIVEGRID_MODEL_DIR and ADAPTIVEGRID_DEMO_CSV for the local sample")
    try:
        import json
        meta=json.loads((Path(model_dir)/"run.json").read_text())
        frame=pd.read_csv(csv_path)
        for site_id,group in frame.sort_values("timestamp").groupby("site_id",sort=True):
            window=group.tail(meta["lookback"])[meta["feature_cols"]].to_numpy(dtype=float)
            if len(window)==meta["lookback"] and np.isfinite(window).all():
                return {"site_id":site_id,"features":window.tolist(),"feature_cols":meta["feature_cols"],"lookback":meta["lookback"]}
        raise ValueError("No complete example feature window found")
    except (OSError,KeyError,ValueError) as e: raise HTTPException(422,str(e))

@app.post("/forecast/model/window")
def model_window(req:WindowForecast):
    model_dir=os.getenv("ADAPTIVEGRID_MODEL_DIR")
    if not model_dir: raise HTTPException(503,"Set ADAPTIVEGRID_MODEL_DIR to a trained checkpoint folder")
    if sum(len(row) for row in req.features)>4096: raise HTTPException(413,"Feature payload too large")
    try:
        from adaptivegrid.models.training import predict_window
        return {"status":"model-output-not-operationally-validated","forecast":predict_window(req.features,model_dir)}
    except (ValueError,FileNotFoundError) as e: raise HTTPException(422,str(e))
