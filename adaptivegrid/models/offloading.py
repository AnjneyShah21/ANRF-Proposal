"""Remote inference client with bounded retry and explicit local fallback."""
from __future__ import annotations
import json, time, urllib.request, urllib.error
from dataclasses import dataclass

@dataclass
class RemoteResult:
    ok: bool
    payload: dict | None
    status: str
    attempts: int

def remote_inference(url: str, token: str, payload: dict, *, timeout_s=4.0, retries=1, opener=urllib.request.urlopen):
    if not token: return RemoteResult(False,None,"missing-node-token",0)
    if not payload.get("request_id") or not payload.get("model_version"): return RemoteResult(False,None,"missing-request-or-model-version",0)
    if retries<0 or timeout_s<=0: raise ValueError("timeout must be positive and retries nonnegative")
    body=json.dumps(payload).encode(); attempts=0
    for attempt in range(retries+1):
        attempts+=1
        req=urllib.request.Request(url,data=body,headers={"Authorization":f"Bearer {token}","Content-Type":"application/json"},method="POST")
        try:
            with opener(req,timeout=timeout_s) as response:
                if response.status!=200: return RemoteResult(False,None,f"http-{response.status}",attempts)
                result=json.loads(response.read())
                if result.get("request_id")!=payload.get("request_id"): return RemoteResult(False,None,"request-id-mismatch",attempts)
                if result.get("model_version")!=payload.get("model_version"): return RemoteResult(False,None,"model-version-mismatch",attempts)
                return RemoteResult(True,result,"remote-ok",attempts)
        except (TimeoutError, urllib.error.URLError, OSError, ValueError):
            if attempt<retries: time.sleep(min(.1*(2**attempt),.5))
    return RemoteResult(False,None,"remote-failed-use-local-fallback",attempts)

def infer_with_fallback(remote_result, local_infer):
    """Execute local inference when a remote attempt failed, preserving reason and attempts."""
    if remote_result.ok:
        return {"execution":"remote","status":remote_result.status,"attempts":remote_result.attempts,"forecast":remote_result.payload}
    return {"execution":"local-fallback","status":remote_result.status,"attempts":remote_result.attempts,"forecast":local_infer()}
