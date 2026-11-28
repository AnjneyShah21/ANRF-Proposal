import argparse, json
from adaptivegrid.models.power import pv_power_kw, wind_power_kw
from adaptivegrid.decision.gara import Candidate, select_action

def main():
 p=argparse.ArgumentParser(prog="adaptivegrid"); sub=p.add_subparsers(dest="cmd",required=True)
 s=sub.add_parser("solar-baseline"); s.add_argument("--ghi",type=float,required=True); s.add_argument("--temp",type=float,required=True); s.add_argument("--capacity-kw",type=float,required=True)
 w=sub.add_parser("wind-baseline"); w.add_argument("--speed",type=float,required=True); w.add_argument("--rated-kw",type=float,required=True)
 a=sub.add_parser("gara-demo"); a.add_argument("--uncertainty",type=float,default=.2); a.add_argument("--grid-risk",type=float,default=.1)
 x=p.parse_args()
 if x.cmd=="solar-baseline": result={"power_kw":float(pv_power_kw(x.ghi,x.temp,x.capacity_kw)),"status":"physics-baseline"}
 elif x.cmd=="wind-baseline": result={"power_kw":float(wind_power_kw(x.speed,rated_kw=x.rated_kw)),"status":"illustrative-power-curve"}
 else: result=select_action([Candidate("light","local",.01,100,.01,x.uncertainty,x.grid_risk),Candidate("advanced","remote",.2,800,2,.08,x.grid_risk,.03,available=True)]).as_dict()
 print(json.dumps(result,indent=2))
if __name__=="__main__": main()
