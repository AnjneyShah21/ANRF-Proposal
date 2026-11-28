"""Weighted FedAvg for compatible tensor state dictionaries."""
import torch

def fedavg(client_states, sample_counts):
    if not client_states or len(client_states)!=len(sample_counts) or any(n<=0 for n in sample_counts): raise ValueError("provide states and positive sample counts")
    keys=set(client_states[0])
    if any(set(s)!=keys for s in client_states): raise ValueError("client model keys differ")
    total=float(sum(sample_counts)); out={}
    for k in keys:
        tensors=[s[k] for s in client_states]
        if any(t.shape!=tensors[0].shape for t in tensors): raise ValueError(f"incompatible tensor shape for {k}")
        if tensors[0].is_floating_point():
            out[k]=sum(t.detach().to(torch.float64)*n for t,n in zip(tensors,sample_counts)).div(total).to(tensors[0].dtype)
        else:
            if not all(torch.equal(t,tensors[0]) for t in tensors): raise ValueError(f"non-floating buffers differ for {k}")
            out[k]=tensors[0].clone()
    return out
