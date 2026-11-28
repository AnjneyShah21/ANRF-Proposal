"""Small synchronous FL round orchestration around compatible PyTorch clients."""
from __future__ import annotations
import copy, torch
from adaptivegrid.federated.aggregation import fedavg

def train_federated_round(global_model, clients, *, epochs=1, learning_rate=1e-3, participation=None, resource_budget_wh=None):
    """clients: mapping client_id -> (x_tensor, targets_by_head). No data leaves this process."""
    if not clients: raise ValueError("at least one client required")
    selected=list(participation) if participation is not None else list(clients)
    if not selected or any(cid not in clients for cid in selected): raise ValueError("invalid participant selection")
    if resource_budget_wh is not None:
        # Budget is a caller-supplied scheduling limit, not measured energy.
        estimated=float(sum(len(clients[c][0]) for c in selected))
        if estimated>resource_budget_wh: raise ValueError("client participation exceeds configured resource budget proxy")
    states=[]; counts=[]; losses={}
    for cid in selected:
        x,targets=clients[cid]; model=copy.deepcopy(global_model); opt=torch.optim.AdamW(model.parameters(),lr=learning_rate); model.train()
        for _ in range(epochs):
            out=model(x); loss=0.0
            for name,target in targets.items():
                if name not in out: raise ValueError(f"unknown forecast head {name}")
                loss=loss+torch.nn.functional.mse_loss(out[name]["point"],target)
            opt.zero_grad(); loss.backward(); opt.step()
        losses[cid]=float(loss.detach()); states.append(model.state_dict()); counts.append(len(x))
    global_model.load_state_dict(fedavg(states,counts))
    return {"participants":selected,"sample_counts":counts,"local_losses":losses,"aggregation":"sample-weighted FedAvg","raw_data_transferred":False}

def select_clients(capabilities, *, max_clients=None, minimum_energy_wh=0.0, maximum_cpu_percent=85.0, minimum_free_ram_mb=128.0):
    """Select eligible clients using advertised resources; forecasts have priority over training."""
    eligible=[]
    for c in capabilities:
        if not c.get("connected") or c.get("forecast_queue",0)>0: continue
        if c.get("available_energy_wh",0)<minimum_energy_wh or c.get("cpu_percent",100)>maximum_cpu_percent or c.get("free_ram_mb",0)<minimum_free_ram_mb: continue
        # Prefer spare energy/connectivity and low compute load; this is a heuristic to evaluate.
        score=(c.get("available_energy_wh",0)+1)/(1+c.get("cpu_percent",100))*(1-min(.99,max(0,c.get("packet_loss",1))))
        eligible.append((score,c["client_id"]))
    selected=[cid for _,cid in sorted(eligible,reverse=True)]
    return selected[:max_clients] if max_clients else selected
