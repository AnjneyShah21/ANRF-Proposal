"""Compact shared multimodal spatiotemporal encoder research scaffold.

This is a trainable prototype architecture, not a pretrained or validated weather FM.
Input is [batch, time, variables]; missing channels are explicitly masked.
"""
import torch
from torch import nn

class SharedWeatherModel(nn.Module):
    def __init__(self, variables: int, width: int = 64, horizons: int = 8, quantiles=(.05,.1,.25,.5,.75,.9,.95)):
        super().__init__()
        if variables < 1 or horizons < 1: raise ValueError("variables and horizons must be positive")
        self.quantiles = tuple(float(q) for q in quantiles)
        if tuple(sorted(set(self.quantiles)))!=self.quantiles or not self.quantiles or self.quantiles[0]!=0.05 or self.quantiles[-1]!=0.95 or 0.5 not in self.quantiles:
            raise ValueError("quantiles must be unique/increasing, include 0.5, and span 0.05 to 0.95")
        self.input = nn.Linear(variables * 2, width)
        layer = nn.TransformerEncoderLayer(width, 4, batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, 2)
        self.norm = nn.LayerNorm(width)
        self.weather_head = nn.Linear(width, horizons * variables * (1 + len(quantiles)))
        self.solar_head = nn.Linear(width, horizons * (1 + len(quantiles)))
        self.wind_head = nn.Linear(width, horizons * (1 + len(quantiles)))
        self.load_head = nn.Linear(width, horizons * (1 + len(quantiles)))
        self.horizons, self.variables = horizons, variables
    def forward(self, x, mask=None):
        if x.ndim != 3 or x.shape[-1] != self.variables: raise ValueError("x must be [batch,time,variables]")
        mask = torch.isfinite(x) if mask is None else mask.bool() & torch.isfinite(x)
        clean = torch.nan_to_num(x, nan=0.0)
        h = self.temporal(self.input(torch.cat([clean, mask.float()], -1)))
        z = self.norm(h[:, -1])
        def shape(head, n):
            y=head(z).reshape(x.shape[0],self.horizons,n,1+len(self.quantiles))
            point=y[...,0]
            # Construct monotonic quantiles around median by cumulative positive gaps.
            raw=y[...,1:]; mid=len(self.quantiles)//2
            q=[None]*len(self.quantiles); q[mid]=point
            for i in range(mid-1,-1,-1): q[i]=q[i+1]-torch.nn.functional.softplus(raw[...,i])
            for i in range(mid+1,len(q)): q[i]=q[i-1]+torch.nn.functional.softplus(raw[...,i])
            return {"point":point,"quantiles":torch.stack(q,-1)}
        return {"weather":shape(self.weather_head,self.variables),"solar":shape(self.solar_head,1),"wind":shape(self.wind_head,1),"net_load":shape(self.load_head,1)}
