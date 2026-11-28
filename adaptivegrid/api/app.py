from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import hmac, os, hashlib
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
    return {"configured":True,"status":"trained-research-checkpoint","checkpoint_verified":verified,"model_version":meta.get("checkpoint_sha256"),"model":meta.get("model"),"features":meta.get("feature_cols"),"lead_steps":meta.get("lead_steps"),"cadence_seconds":meta.get("sample_interval_seconds"),"quantiles":meta.get("quantiles"),"metrics_available":bool(meta.get("test_metrics_by_head_variable_lead")),"lookback":meta.get("lookback")}

@app.post("/forecast/model/window")
def model_window(req:WindowForecast):
    model_dir=os.getenv("ADAPTIVEGRID_MODEL_DIR")
    if not model_dir: raise HTTPException(503,"Set ADAPTIVEGRID_MODEL_DIR to a trained checkpoint folder")
    if sum(len(row) for row in req.features)>4096: raise HTTPException(413,"Feature payload too large")
    try:
        from adaptivegrid.models.training import predict_window
        return {"status":"model-output-not-operationally-validated","forecast":predict_window(req.features,model_dir)}
    except (ValueError,FileNotFoundError) as e: raise HTTPException(422,str(e))
