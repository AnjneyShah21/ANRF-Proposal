from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from adaptivegrid.decision.gara import Candidate, select_action
from adaptivegrid.models.power import pv_power_kw
from adaptivegrid.edge.telemetry import validate_message

app=FastAPI(title="AdaptiveGrid AI Research API",version="0.1.0",description="Research prototype; simulation only, no grid control")
class PVRequest(BaseModel): ghi_w_m2: float=Field(ge=0); ambient_c: float; capacity_kw: float=Field(ge=0)
class Telemetry(BaseModel): site_id:str; device_id:str; timestamp:str; measurement:str; value:float; unit:str; source:str; quality:str
class CandidateRequest(BaseModel): candidates:list[dict]; max_latency_ms:float=30000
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
    try: return select_action([Candidate(**c) for c in req.candidates],max_latency_ms=req.max_latency_ms).as_dict()
    except (TypeError,ValueError) as e: raise HTTPException(422,str(e))
