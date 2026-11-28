"""Config-driven, auditable DSM/shortfall assessment.

This is not legal advice and contains no default tariff. It runs only with a caller-
verified, source-linked effective ruleset. Supported charges are explicitly defined
by that ruleset's bands and formula, and must be checked against the applicable order.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime
import json
import pandas as pd

POLICIES={"model":"model_schedule_mw","ifs":"ifs_schedule_mw","climatology":"climatology_schedule_mw"}
REQUIRED={"site_id","timestamp","duration_hours","capacity_mw","actual_mw","model_schedule_mw","ifs_schedule_mw","climatology_schedule_mw"}

def _validate_rules(rules):
    must=("verified","jurisdiction","regulation_id","version","effective_from","effective_to","source_url","band_basis","application","bands","exempt_below_percent")
    missing=[x for x in must if x not in rules]
    if missing: raise ValueError(f"ruleset missing required fields: {missing}")
    if rules["verified"] is not True: raise ValueError("ruleset must be independently verified and marked true")
    if not str(rules["source_url"]).startswith("https://"): raise ValueError("ruleset requires an HTTPS primary source URL")
    if rules["band_basis"] not in ("installed_capacity_percent",): raise ValueError("unsupported band basis; explicitly map jurisdictional rule before use")
    if float(rules["exempt_below_percent"])<0: raise ValueError("exemption threshold must be nonnegative")
    if rules["application"] not in ("whole_deviation_rate",): raise ValueError("unsupported charge formula; explicitly implement and validate jurisdictional method")
    bands=rules["bands"]
    if not bands: raise ValueError("ruleset needs deviation bands")
    prev=0
    for i,b in enumerate(bands):
        upper=b.get("upper_percent")
        rate=b.get("rate_inr_per_mwh")
        if rate is None or float(rate)<0: raise ValueError("each band needs a nonnegative configured rate")
        if upper is None and i!=len(bands)-1: raise ValueError("only the final deviation band may be open-ended")
        if upper is not None:
            if float(upper)<=prev: raise ValueError("band thresholds must increase")
            prev=float(upper)
    if bands[-1].get("upper_percent") is not None: raise ValueError("final band must have upper_percent=null for uncapped deviations")
    datetime.fromisoformat(str(rules["effective_from"]))
    datetime.fromisoformat(str(rules["effective_to"]))

def _charge(deviation_mwh, deviation_pct, rules):
    if deviation_pct<float(rules["exempt_below_percent"]): return 0.0
    for band in rules["bands"]:
        top=band.get("upper_percent")
        if top is None or deviation_pct<=float(top):
            return deviation_mwh*float(band["rate_inr_per_mwh"])
    return 0.0

def assess_site(csv_path, rules, output_dir):
    _validate_rules(rules)
    frame=pd.read_csv(csv_path)
    missing=REQUIRED-set(frame)
    if missing: raise ValueError(f"settlement CSV missing columns: {sorted(missing)}")
    frame["timestamp"]=pd.to_datetime(frame["timestamp"],utc=True,errors="coerce")
    if frame.timestamp.isna().any(): raise ValueError("timestamps must be valid ISO-8601")
    start=pd.Timestamp(rules["effective_from"],tz="UTC") if pd.Timestamp(rules["effective_from"]).tzinfo is None else pd.Timestamp(rules["effective_from"]).tz_convert("UTC")
    end=pd.Timestamp(rules["effective_to"],tz="UTC") if pd.Timestamp(rules["effective_to"]).tzinfo is None else pd.Timestamp(rules["effective_to"]).tz_convert("UTC")
    if len(str(rules["effective_to"]))==10: end=end+pd.Timedelta(days=1)-pd.Timedelta(nanoseconds=1)
    if (frame.timestamp<start).any() or (frame.timestamp>end).any(): raise ValueError("settlement records fall outside ruleset effective dates")
    numeric=["duration_hours","capacity_mw","actual_mw","model_schedule_mw","ifs_schedule_mw","climatology_schedule_mw"]
    if frame[numeric].isna().any().any(): raise ValueError("settlement power/time fields cannot be missing")
    if (frame.duration_hours<=0).any() or (frame.capacity_mw<=0).any(): raise ValueError("duration and installed capacity must be positive")
    if (frame[["actual_mw","model_schedule_mw","ifs_schedule_mw","climatology_schedule_mw"]]<0).any().any(): raise ValueError("generation and schedules cannot be negative")
    if "contract_price_inr_per_mwh" not in frame: frame["contract_price_inr_per_mwh"]=float("nan")
    elif (frame.contract_price_inr_per_mwh.dropna()<0).any(): raise ValueError("contract price cannot be negative")
    rows=[]
    for _,r in frame.iterrows():
        for policy,schedule_col in POLICIES.items():
            schedule=float(r[schedule_col]); actual=float(r.actual_mw); duration=float(r.duration_hours); cap=float(r.capacity_mw)
            dev_mwh=abs(actual-schedule)*duration; pct=abs(actual-schedule)/cap*100
            penalty=_charge(dev_mwh,pct,rules)
            shortfall=max(schedule-actual,0.0)*duration
            price=r.contract_price_inr_per_mwh
            revenue_loss=shortfall*float(price) if pd.notna(price) else None
            scheduled_revenue=schedule*duration*float(price) if pd.notna(price) else None
            rows.append({"site_id":r.site_id,"timestamp":r.timestamp.isoformat(),"season":_season(r.timestamp.month),"policy":policy,"schedule_mw":schedule,"actual_mw":actual,"deviation_mwh":dev_mwh,"deviation_percent_capacity":pct,"dsm_charge_inr":penalty,"estimated_shortfall_revenue_mwh":shortfall,"estimated_shortfall_revenue_inr":revenue_loss,"scheduled_revenue_inr":scheduled_revenue,"estimated_shortfall_revenue_percent":(100*revenue_loss/scheduled_revenue if revenue_loss is not None and scheduled_revenue>0 else None),"jurisdiction":rules["jurisdiction"],"regulation_id":rules["regulation_id"],"regulation_version":rules["version"],"rules_source_url":rules["source_url"],"effective_from":rules["effective_from"],"effective_to":rules["effective_to"]})
    detail=pd.DataFrame(rows)
    summ=[]
    groupcols=["site_id","policy"]
    for (site,policy),g in detail.groupby(groupcols):
        revenue=g.estimated_shortfall_revenue_inr.sum(min_count=1)
        summ.append({"site_id":site,"policy":policy,"dsm_charge_inr":float(g.dsm_charge_inr.sum()),"estimated_shortfall_revenue_inr":(float(revenue) if pd.notna(revenue) else None),"estimated_shortfall_revenue_mwh":float(g.estimated_shortfall_revenue_mwh.sum()),"records":len(g)})
    summary=pd.DataFrame(summ)
    byseason=detail.groupby(["site_id","season","policy"],as_index=False).agg(dsm_charge_inr=("dsm_charge_inr","sum"),estimated_shortfall_revenue_inr=("estimated_shortfall_revenue_inr",lambda x:x.sum(min_count=1)))
    byseason=byseason.astype(object).where(pd.notna(byseason),None)
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    detail.to_csv(out/"per_interval_assessment.csv",index=False); summary.to_csv(out/"site_summary.csv",index=False); byseason.to_csv(out/"seasonal_summary.csv",index=False)
    report={"ruleset":{"jurisdiction":rules["jurisdiction"],"regulation_id":rules["regulation_id"],"version":rules["version"],"effective_from":rules["effective_from"],"effective_to":rules["effective_to"],"source_url":rules["source_url"],"verified_by_user":True,"formula":"absolute schedule error MWh multiplied by selected whole-deviation band rate; per caller-provided config"},"status":"configured calculation; not independently legal-reviewed","site_summaries":summary.to_dict(orient="records"),"seasonal":byseason.to_dict(orient="records"),"baseline_reductions":_reductions(summary)}
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    for site,site_summary in summary.groupby("site_id"):
        safe="".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(site))
        (out/f"financial_impact_{safe}.svg").write_text(_svg(site_summary,site=str(site)))
    if summary.site_id.nunique()==1:
        first=next(iter(summary.site_id.unique())); safe="".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(first))
        (out/"financial_impact.svg").write_text((out/f"financial_impact_{safe}.svg").read_text())
    else:
        (out/"financial_impact_consolidated.svg").write_text(_svg(summary,site="all sites consolidated"))
    return report

def _season(month):
    if month in (6,7,8,9): return "monsoon"
    if month in (10,11): return "post_monsoon"
    if month in (12,1,2): return "winter"
    return "pre_monsoon"

def _reductions(summary):
    out={}
    for site,g in summary.groupby("site_id"):
        by={r.policy:r for r in g.itertuples()}; site_result={}
        if "model" in by:
            for baseline in ("ifs","climatology"):
                if baseline in by:
                    b=by[baseline].dsm_charge_inr; m=by["model"].dsm_charge_inr
                    site_result[baseline]=(100*(b-m)/b if b>0 else None)
        out[str(site)]=site_result
    return out

def _svg(summary,site="site"):
    order=["model","ifs","climatology"]; names={r.policy:r for r in summary.itertuples()}
    vals=[(names[n].dsm_charge_inr if n in names else 0.0) for n in order]
    rev=[(names[n].estimated_shortfall_revenue_inr if n in names and pd.notna(names[n].estimated_shortfall_revenue_inr) else 0.0) for n in order]
    width=760; height=360; max1=max(vals+[1]); max2=max(rev+[1]); svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">','<rect width="100%" height="100%" fill="#111815"/>',f'<text x="28" y="28" fill="#eff5ef" font-family="sans-serif" font-size="17">Financial impact · {site} (INR)</text>']
    colors=["#9be3b3","#9caea2","#788a7e"]
    for panel,(title,data,maxv,top) in enumerate((("DSM deviation charges",vals,max1,65),("Estimated shortfall revenue (separate)",rev,max2,220))):
        svg.append(f'<text x="28" y="{top}" fill="#a8b7ad" font-family="sans-serif" font-size="12">{title}</text>')
        for i,(lab,value) in enumerate(zip(order,data)):
            y=top+22+i*28; bar=value/maxv*430
            svg.append(f'<text x="28" y="{y+12}" fill="#d9e3dc" font-family="sans-serif" font-size="11">{lab}</text>')
            svg.append(f'<rect x="115" y="{y}" width="{bar:.2f}" height="16" rx="4" fill="{colors[i]}"/>')
            svg.append(f'<text x="{min(120+bar,600):.2f}" y="{y+12}" fill="#eaf1eb" font-family="monospace" font-size="10">{value:,.2f}</text>')
    svg.append('<text x="28" y="345" fill="#7f9085" font-family="sans-serif" font-size="10">Caller-configured rates and schedules; confirm regulation and source before financial use.</text></svg>')
    return ''.join(svg)
