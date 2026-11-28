"""In-memory registry for authenticated trusted inference nodes."""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

@dataclass
class Node:
    node_id:str
    region:str
    memory_mb:float
    cpu_percent:float
    model_versions:list[str]
    tasks:list[str]
    queue_length:int
    latency_ms:float
    bandwidth_mbps:float
    available_energy_wh:float
    last_seen:str

class NodeRegistry:
    def __init__(self, stale_after_s=90): self.nodes={}; self.stale_after_s=stale_after_s
    def heartbeat(self, data):
        required={"node_id","region","memory_mb","cpu_percent","model_versions","tasks","queue_length","latency_ms","bandwidth_mbps","available_energy_wh"}
        if not required<=data.keys(): raise ValueError(f"missing node fields: {sorted(required-data.keys())}")
        for key in ("memory_mb","cpu_percent","queue_length","latency_ms","bandwidth_mbps","available_energy_wh"):
            if float(data[key])<0: raise ValueError(f"{key} must be nonnegative")
        if data["cpu_percent"]>100: raise ValueError("cpu_percent must be 0..100")
        node=Node(**{k:data[k] for k in required},last_seen=datetime.now(timezone.utc).isoformat())
        self.nodes[node.node_id]=node
        return asdict(node)
    def online(self, now=None):
        now=now or datetime.now(timezone.utc); found=[]
        for node in self.nodes.values():
            age=(now-datetime.fromisoformat(node.last_seen)).total_seconds()
            if age<=self.stale_after_s: found.append(node)
        return [asdict(n) for n in sorted(found,key=lambda n:n.latency_ms)]
    def candidates(self, *, task, model_version):
        return [n for n in self.online() if task in n["tasks"] and model_version in n["model_versions"] and n["queue_length"]<8 and n["memory_mb"]>0]
