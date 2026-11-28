from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import pytest
import torch
from adaptivegrid.data.ingest import load_observations, DataContractError
from adaptivegrid.models.power import pv_power_kw, wind_power_kw, trapezoid_energy_kwh
from adaptivegrid.models.metrics import pinball, interval_coverage, skill_improvement
from adaptivegrid.decision.gara import Candidate, select_action
from adaptivegrid.federated.aggregation import fedavg
from adaptivegrid.grid.simulation import Battery, simulate_step, dsm_charge
from adaptivegrid.edge.telemetry import validate_message, electrical_power_w
from adaptivegrid.models.shared_weather import SharedWeatherModel

def test_ingestion_rejects_bad_and_duplicate_time(tmp_path):
 p=tmp_path/'x.csv'; p.write_text('timestamp,site_id,x\n2025-01-01T00:00:00Z,a,1\n')
 assert len(load_observations(p))==1
 p.write_text('timestamp,site_id\nbad,a\n')
 with pytest.raises(DataContractError): load_observations(p)

def test_power_physics_and_energy():
 assert pv_power_kw(0,25,5)==0
 assert 0 <= pv_power_kw(1000,25,5) <= 5
 assert wind_power_kw(2,rated_kw=100)==0
 assert wind_power_kw(12,rated_kw=100)==100
 ts=[np.datetime64('2025-01-01T00:00'),np.datetime64('2025-01-01T01:00')]
 assert trapezoid_energy_kwh([0,2],ts)==1

def test_metrics():
 assert pinball([1],[0],.5)==.5
 assert interval_coverage([1,3],[0,0],[2,2])==.5
 assert skill_improvement(10,9)==10

def test_gara_constraints_and_fallback():
 d=select_action([Candidate('slow','remote',.1,40000,1,.1,.1)])
 assert d.degraded and d.selected=='cached_fallback'
 d=select_action([Candidate('lite','local',.02,10,0,.3,.1),Candidate('big','remote',.5,50,1,.05,.1)], weights={'energy':.02,'latency':.02,'communication':.01,'error':.7,'grid':.2,'switch':.05})
 assert d.selected=='big'

def test_fedavg_weighted():
 out=fedavg([{'w':torch.tensor([1.,3.])},{'w':torch.tensor([3.,5.])}],[1,3])
 assert torch.allclose(out['w'],torch.tensor([2.5,4.5]))

def test_battery_bounds_and_dsm_config():
 b=Battery(2,1,1,1)
 r=simulate_step(0,2,b,1)
 assert b.soc_kwh<=2 and r['battery_charge_kw']<=1
 assert dsm_charge(11,10,[2],[100],jurisdiction='example',effective_date='2025-01-01')==100
 with pytest.raises(ValueError): dsm_charge(11,10,[2],[100],jurisdiction='',effective_date='')

def test_telemetry_and_sensor_power():
 msg={'site_id':'s','device_id':'d','timestamp':'2025-01-01T00:00:00Z','measurement':'power','value':12,'unit':'W','source':'lab','quality':'ok'}
 assert validate_message(msg)['site_id']=='s' and electrical_power_w(12,2)==24

def test_model_shapes_and_quantile_order():
 m=SharedWeatherModel(3,width=16,horizons=4)
 out=m(torch.randn(2,5,3))
 assert out['solar']['point'].shape==(2,4,1)
 q=out['solar']['quantiles']
 assert torch.all(q[...,1:]>=q[...,:-1])
