import argparse, json
from adaptivegrid.models.power import pv_power_kw, wind_power_kw
from adaptivegrid.decision.gara import Candidate, select_action

def main():
 p=argparse.ArgumentParser(prog="adaptivegrid"); sub=p.add_subparsers(dest="cmd",required=True)
 s=sub.add_parser("solar-baseline"); s.add_argument("--ghi",type=float,required=True); s.add_argument("--temp",type=float,required=True); s.add_argument("--capacity-kw",type=float,required=True)
 w=sub.add_parser("wind-baseline"); w.add_argument("--speed",type=float,required=True); w.add_argument("--rated-kw",type=float,required=True)
 a=sub.add_parser("gara-demo"); a.add_argument("--uncertainty",type=float,default=.2); a.add_argument("--grid-risk",type=float,default=.1)
 t=sub.add_parser("train-csv"); t.add_argument("csv"); t.add_argument("--features",required=True); t.add_argument("--output",required=True); t.add_argument("--solar-col"); t.add_argument("--wind-col"); t.add_argument("--net-load-col"); t.add_argument("--lookback",type=int,default=16); t.add_argument("--leads",default="1"); t.add_argument("--epochs",type=int,default=20); t.add_argument("--width",type=int,default=64); t.add_argument("--threads",type=int,default=1); t.add_argument("--batch-size",type=int,default=128); t.add_argument("--quantiles",default="0.05,0.1,0.25,0.5,0.75,0.9,0.95"); t.add_argument("--train-end"); t.add_argument("--validation-end"); t.add_argument("--test-start"); t.add_argument("--test-end")
 q=sub.add_parser("predict-csv"); q.add_argument("csv"); q.add_argument("--model-dir",required=True)
 n=sub.add_parser("download-nasa-year"); n.add_argument("--year",type=int,required=True); n.add_argument("--latitude",type=float,default=12.9716); n.add_argument("--longitude",type=float,default=77.5946); n.add_argument("--site-id",default="bengaluru_dev"); n.add_argument("--output-dir",default="data/raw")
 d=sub.add_parser("dsm-assess"); d.add_argument("csv"); d.add_argument("--rules",required=True); d.add_argument("--output",required=True)
 g=sub.add_parser("netcdf-inspect"); g.add_argument("path")
 e=sub.add_parser("netcdf-extract"); e.add_argument("path"); e.add_argument("--site-id",required=True); e.add_argument("--latitude",type=float,required=True); e.add_argument("--longitude",type=float,required=True); e.add_argument("--variables",required=True,help="Comma-separated canonical_name=netcdf_variable pairs"); e.add_argument("--output",required=True)
 x=p.parse_args()
 if x.cmd=="train-csv":
  from adaptivegrid.models.training import train_csv
  result=train_csv(x.csv,x.output,feature_cols=[v.strip() for v in x.features.split(",")],solar_col=x.solar_col,wind_col=x.wind_col,net_load_col=x.net_load_col,lookback=x.lookback,leads=[int(v) for v in x.leads.split(",")],epochs=x.epochs,width=x.width,num_threads=x.threads,batch_size=x.batch_size,quantiles=tuple(float(v) for v in x.quantiles.split(",")),train_end=x.train_end,validation_end=x.validation_end,test_start=x.test_start,test_end=x.test_end)
 elif x.cmd=="predict-csv":
  from adaptivegrid.models.training import predict_latest
  result=predict_latest(x.csv,x.model_dir)
 elif x.cmd=="download-nasa-year":
  from adaptivegrid.data.nasa_power import download_year
  result=download_year(x.year,x.latitude,x.longitude,site_id=x.site_id,output_dir=x.output_dir)
 elif x.cmd=="dsm-assess":
  from adaptivegrid.financial.dsm import assess_site
  with open(x.rules) as f: rules=json.load(f)
  result=assess_site(x.csv,rules,x.output)
 elif x.cmd=="netcdf-inspect":
  from adaptivegrid.data.gridded import inspect_netcdf
  result=inspect_netcdf(x.path)
 elif x.cmd=="netcdf-extract":
  from adaptivegrid.data.gridded import extract_nearest_point
  from pathlib import Path
  mapping={}
  for item in x.variables.split(","):
   if "=" not in item: raise ValueError("each --variables entry must be canonical_name=netcdf_variable")
   canonical,source=item.split("=",1); mapping[canonical.strip()]=source.strip()
  frame,metadata=extract_nearest_point(x.path,site_id=x.site_id,latitude=x.latitude,longitude=x.longitude,variable_map=mapping)
  output=Path(x.output); output.parent.mkdir(parents=True,exist_ok=True); frame.to_csv(output,index=False)
  metadata["output_csv"]=output.name; output.with_suffix(".metadata.json").write_text(json.dumps(metadata,indent=2))
  result={"csv":str(output),"metadata":str(output.with_suffix('.metadata.json')),"rows":len(frame),"spatial_transform":metadata["spatial_transform"]}
 elif x.cmd=="solar-baseline": result={"power_kw":float(pv_power_kw(x.ghi,x.temp,x.capacity_kw)),"status":"physics-baseline"}
 elif x.cmd=="wind-baseline": result={"power_kw":float(wind_power_kw(x.speed,rated_kw=x.rated_kw)),"status":"illustrative-power-curve"}
 else: result=select_action([Candidate("light","local",.01,100,.01,x.uncertainty,x.grid_risk),Candidate("advanced","remote",.2,800,2,.08,x.grid_risk,.03,available=True)]).as_dict()
 print(json.dumps(result,indent=2))
if __name__=="__main__": main()
