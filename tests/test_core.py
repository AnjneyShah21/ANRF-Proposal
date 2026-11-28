from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import pytest
import torch
from adaptivegrid.data.ingest import load_observations, DataContractError
from adaptivegrid.models.power import pv_power_kw, wind_power_kw, trapezoid_energy_kwh
from adaptivegrid.models.metrics import pinball, interval_coverage, skill_improvement, bias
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
 assert bias([1,2],[2,4])==1.5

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

def test_train_predict_temporal_pipeline(tmp_path):
 from adaptivegrid.models.training import train_csv,predict_latest
 rows=[]
 for i in range(100):
  ghi=float((i*37)%900); temp=15+(i%20); rows.append({'timestamp':f'2024-01-{1+i//24:02d}T{i%24:02d}:00:00Z','site_id':'fixture','ghi':ghi,'temp':temp,'solar_kw':max(0,ghi/200)})
 csv=tmp_path/'fixture.csv'; pd.DataFrame(rows).to_csv(csv,index=False)
 result=train_csv(csv,tmp_path/'model',feature_cols=['ghi','temp'],solar_col='solar_kw',lookback=4,leads=[1,2],epochs=1,width=16,batch_size=16)
 assert result['splits']['train']>result['splits']['validation']>0 and result['splits']['test']>0
 predictions=predict_latest(csv,tmp_path/'model')
 assert predictions and predictions[0]['head']=='weather'
 for row in predictions:
  if row['head']=='weather':
   assert row['point'][0]>=0
 assert (tmp_path/'model'/'checkpoint.pt').exists()
 assert result['checkpoint_sha256'] and result['environment']['device']=='cpu'
 with open(tmp_path/'model'/'checkpoint.pt','ab') as f: f.write(b'corruption')
 with pytest.raises(ValueError,match='SHA-256'): predict_latest(csv,tmp_path/'model')

def test_federated_training_and_participant_selection():
 from adaptivegrid.federated.trainer import train_federated_round,select_clients
 model=SharedWeatherModel(2,width=16,horizons=1)
 clients={}
 for cid in ['a','b']:
  x=torch.randn(3,4,2); targets={'weather':torch.randn(3,1,2)}; clients[cid]=(x,targets)
 result=train_federated_round(model,clients,epochs=1)
 assert set(result['participants'])=={'a','b'} and result['raw_data_transferred'] is False
 caps=[{'client_id':'busy','connected':True,'forecast_queue':1,'available_energy_wh':99,'cpu_percent':1,'free_ram_mb':1000,'packet_loss':0},{'client_id':'idle','connected':True,'forecast_queue':0,'available_energy_wh':10,'cpu_percent':20,'free_ram_mb':512,'packet_loss':.01}]
 assert select_clients(caps)==['idle']

def test_remote_inference_fallback_and_node_registry():
 from adaptivegrid.models.offloading import RemoteResult,infer_with_fallback
 from adaptivegrid.edge.nodes import NodeRegistry
 out=infer_with_fallback(RemoteResult(False,None,'timeout-fallback',2),lambda:{'p':1})
 assert out['execution']=='local-fallback' and out['forecast']=={'p':1}
 reg=NodeRegistry(stale_after_s=30)
 hb={'node_id':'n1','region':'south','memory_mb':2048,'cpu_percent':10,'model_versions':['v1'],'tasks':['solar'],'queue_length':0,'latency_ms':20,'bandwidth_mbps':100,'available_energy_wh':5}
 reg.heartbeat(hb)
 assert reg.candidates(task='solar',model_version='v1')[0]['node_id']=='n1'
 from datetime import datetime,timezone,timedelta
 assert reg.online(datetime.now(timezone.utc)+timedelta(minutes=2))==[]

def test_gara_rejects_invalid_risk():
 with pytest.raises(ValueError): select_action([Candidate('bad','local',0,1,0,2,0)])

def test_configured_dsm_report_requires_verified_rules(tmp_path):
 import json
 from adaptivegrid.financial.dsm import assess_site
 frame=pd.DataFrame([{'site_id':'site-a','timestamp':'2025-01-01T00:15:00Z','duration_hours':.25,'capacity_mw':10,'actual_mw':8,'model_schedule_mw':10,'ifs_schedule_mw':9.5,'climatology_schedule_mw':9,'contract_price_inr_per_mwh':10000}])
 csv=tmp_path/'settlement.csv'; frame.to_csv(csv,index=False)
 rules={'verified':False,'jurisdiction':'test','regulation_id':'test','version':'1','effective_from':'2025-01-01','effective_to':'2025-12-31','source_url':'https://example.invalid/order','band_basis':'installed_capacity_percent','application':'whole_deviation_rate','exempt_below_percent':0,'bands':[{'upper_percent':10,'rate_inr_per_mwh':100},{'upper_percent':None,'rate_inr_per_mwh':200}]}
 with pytest.raises(ValueError,match='independently verified'): assess_site(csv,rules,tmp_path/'out')
 rules['verified']=True; report=assess_site(csv,rules,tmp_path/'out')
 model=next(x for x in report['site_summaries'] if x['policy']=='model')
 assert model['dsm_charge_inr']==100.0
 assert model['estimated_shortfall_revenue_inr']==5000.0
 assert (tmp_path/'out'/'financial_impact.svg').exists()

def test_nasa_power_downloader_guards_eval_year_and_preserves_metadata(tmp_path):
 import json
 from contextlib import closing
 from adaptivegrid.data.nasa_power import download_year
 with pytest.raises(ValueError,match='2025 is reserved'):
  download_year(2025,12.97,77.59,output_dir=tmp_path)
 payload={'properties':{'parameter':{'T2M':{'2024010100':20.0,'2024010101':-999.0}}},'parameters':{'T2M':{'units':'C'}},'geometry':{'coordinates':[77.6,13.0,800]}}
 class Response:
  status=200
  def __enter__(self): return self
  def __exit__(self,*args): return False
  def read(self): return json.dumps(payload).encode()
 out=download_year(2024,12.97,77.59,site_id='test',parameters=['T2M'],output_dir=tmp_path,opener=lambda *a,**k:Response())
 frame=pd.read_csv(out['csv'])
 assert len(frame)==2 and pd.isna(frame.loc[1,'T2M'])
 assert frame.loc[0,'source'].startswith('NASA POWER')

def test_api_routes_and_packaged_dashboard_exist():
 from adaptivegrid.api.app import app
 paths={r.path for r in app.routes}
 assert {'/health','/forecast/solar','/gara/select','/nodes/heartbeat','/nodes/inference','/forecast/model/window','/forecast/adaptive/window','/models/status','/models/sample-window'}<=paths
 from pathlib import Path
 assert (Path(__file__).parents[1]/'adaptivegrid'/'dashboard'/'index.html').exists()
 assert '/dashboard' in paths

def test_mqtt_gateway_rejects_duplicates_and_accepts_current_message():
 import json
 from types import SimpleNamespace
 from datetime import datetime,timezone
 from adaptivegrid.edge.mqtt_gateway import TelemetryGateway
 seen=[]; gateway=TelemetryGateway(lambda topic,payload:seen.append((topic,payload)))
 payload={'site_id':'s','device_id':'d','timestamp':datetime.now(timezone.utc).isoformat(),'measurement':'pv_power','value':10.0,'unit':'W','source':'lab','quality':'calibrated','sequence':1}
 msg=SimpleNamespace(payload=json.dumps(payload).encode(),topic='adaptivegrid/sites/s/generation')
 gateway.callback(None,None,msg);gateway.callback(None,None,msg)
 assert len(seen)==1

def test_remote_client_checks_request_id():
 from adaptivegrid.models.offloading import remote_inference
 class Response:
  status=200
  def __enter__(self): return self
  def __exit__(self,*args): return False
  def read(self): return b'{"request_id":"wrong","model_version":"model-sha"}'
 result=remote_inference('https://example.invalid/infer','test-token',{'request_id':'expected','model_version':'model-sha'},retries=0,opener=lambda *a,**k:Response())
 assert not result.ok and result.status=='request-id-mismatch'

def test_chronological_target_splits_and_irregular_cadence_rejected(tmp_path):
 from adaptivegrid.models.training import _split_masks,train_csv
 times=np.arange(100,dtype=np.int64)
 tr,va,te=_split_masks(times)
 assert tr.sum()>0 and va.sum()>0 and te.sum()>0
 assert times[tr].max()<times[va].min()<times[te].min()
 rows=[]
 for i in range(60): rows.append({'timestamp':pd.Timestamp('2024-01-01T00:00Z')+pd.Timedelta(hours=i+(1 if i>25 else 0)),'site_id':'x','a':float(i),'b':float(i*2)})
 csv=tmp_path/'gaps.csv';pd.DataFrame(rows).to_csv(csv,index=False)
 with pytest.raises(ValueError,match='irregular site timestamps'): train_csv(csv,tmp_path/'bad',feature_cols=['a','b'],epochs=1,width=16,lookback=3)


def test_weather_physical_projection():
 from adaptivegrid.models.training import _physical_projection
 point,q=_physical_projection('weather',['WS10M','RH2M','T2M'],np.array([[-1.,120.,-50.]]),np.array([[[-2.,-1.],[101.,120.],[-51.,-49.]]]))
 assert point.tolist()==[[0.0,100.0,-50.0]]
 assert np.all(q[0,0]>=0) and np.all((q[0,1]>=0)&(q[0,1]<=100))


def test_netcdf_gridded_extract_nearest_without_interpolation(tmp_path):
 import importlib.util
 if importlib.util.find_spec('xarray') is None: pytest.skip('install adaptivegrid-ai[weather] for NetCDF adapter tests')
 import xarray as xr
 from adaptivegrid.data.gridded import inspect_netcdf,extract_nearest_point,convert_explicit
 times=pd.date_range('2024-01-01',periods=2,freq='h')
 ds=xr.Dataset({'T2M':(('time','lat','lon'),np.array([[[280.,281.],[282.,283.]],[[284.,285.],[286.,287.]]]))},coords={'time':times,'lat':[12.,13.],'lon':[77.,78.]})
 ds['T2M'].attrs.update({'units':'K','standard_name':'air_temperature'})
 path=tmp_path/'gridded.nc';ds.to_netcdf(path,engine='scipy')
 info=inspect_netcdf(path);assert info['time_count']==2 and info['coordinate_spacing_estimate']['is_product_resolution_claim'] is False
 frame,meta=extract_nearest_point(path,site_id='fixture',latitude=12.9,longitude=77.9,variable_map={'temperature':'T2M'})
 assert frame['temperature'].tolist()==[283.0,287.0] and meta['spatial_transform'].startswith('nearest grid cell')
 c,record=convert_explicit(frame['temperature'],source_unit='K',target_unit='degC')
 assert np.allclose(c,[9.85,13.85]) and record['operation']=='subtract 273.15'
