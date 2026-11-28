"""Leakage-aware temporal training/evaluation for user-supplied site CSVs.

Expected model task: shared weather variables plus optional solar/wind/net-load site targets.
Data are not fabricated or downloaded here. Evaluation is chronological by target time.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from adaptivegrid.models.shared_weather import SharedWeatherModel
from adaptivegrid.models.metrics import rmse, mae, bias, pinball

@dataclass
class DatasetArrays:
    x: np.ndarray
    y: dict[str,np.ndarray]
    target_time: np.ndarray
    persistence: dict[str,np.ndarray]
    seasonal_naive: dict[str,np.ndarray]

def make_windows(frame, *, feature_cols, weather_cols, solar_col=None, wind_col=None, net_load_col=None, lookback=16, leads=(1,)):
    if list(feature_cols)!=list(weather_cols):
        raise ValueError("This compact shared head currently requires weather_cols to match feature_cols in order")
    if lookback<1 or not leads or min(leads)<1: raise ValueError("lookback/leads must be positive")
    targets={"weather":weather_cols}
    for head,col in (("solar",solar_col),("wind",wind_col),("net_load",net_load_col)):
        if col: targets[head]=[col]
    xs=[]; ys={k:[] for k in targets}; baseline={k:[] for k in targets}; seasonal={k:[] for k in targets}; valid=[]
    for _, group in frame.sort_values("timestamp").groupby("site_id",sort=False):
        group=group.reset_index(drop=True)
        vals=group[feature_cols].to_numpy(dtype=float)
        all_cols=list(dict.fromkeys(c for cols in targets.values() for c in cols))
        tvals=group[all_cols].to_numpy(dtype=float); pos={c:i for i,c in enumerate(all_cols)}
        for i in range(lookback-1,len(group)-max(leads)):
            indices=[i+l for l in leads]
            if not np.isfinite(vals[i-lookback+1:i+1]).all(): continue
            if not np.isfinite(tvals[indices]).all(): continue
            xs.append(vals[i-lookback+1:i+1])
            for head,cols in targets.items():
                ys[head].append(tvals[np.ix_(indices,[pos[c] for c in cols])])
                baseline[head].append(np.tile(group.loc[i,cols].to_numpy(dtype=float),(len(leads),1)))
                seasonal_indices=[k-365 for k in indices]
                seasonal_values=[]
                for si in seasonal_indices:
                    if si < 0:
                        seasonal_values.append(np.full(len(cols),np.nan,dtype=float))
                    else:
                        seasonal_values.append(group.loc[si,cols].to_numpy(dtype=float))
                seasonal[head].append(np.asarray(seasonal_values,dtype=float))
            valid.append([pd.Timestamp(group.loc[j,"timestamp"]).value for j in indices])
    if not xs: raise ValueError("No complete windows; check columns, missing values, lookback and leads")
    return DatasetArrays(np.asarray(xs,dtype=np.float32),{k:np.asarray(v,dtype=np.float32) for k,v in ys.items()},np.asarray(valid,dtype=np.int64),{k:np.asarray(v,dtype=np.float32) for k,v in baseline.items()},{k:np.asarray(v,dtype=np.float32) for k,v in seasonal.items()})

def _split_masks(times):
    times=np.asarray(times)
    if times.ndim==1: times=times[:,None]
    reference=times[:,-1]
    cut1,cut2=np.quantile(reference,[.70,.85])
    return np.all(times<=cut1,axis=1),np.all((times>cut1)&(times<=cut2),axis=1),np.all(times>cut2,axis=1)


def _physical_projection(head, variable_names, point, quantiles):
    """Project clear support constraints after inverse normalization."""
    point=np.asarray(point).copy(); quantiles=np.asarray(quantiles).copy()
    if head in ("solar","wind"):
        return np.maximum(point,0.0),np.maximum(quantiles,0.0)
    if head=="weather":
        for j,name in enumerate(variable_names):
            key=str(name).lower()
            if key in {"ws10m","ws2m","wind_speed","wind_speed_ms","ghi","ghi_w_m2","allsky_sfc_sw_dwn","precipitation","precipitation_mm_h","prectot","prectotcorr","rainfall"}:
                point[...,j]=np.maximum(point[...,j],0.0); quantiles[...,j,:]=np.maximum(quantiles[...,j,:],0.0)
            elif key in {"rh2m","relative_humidity","relative_humidity_percent"}:
                point[...,j]=np.clip(point[...,j],0.0,100.0); quantiles[...,j,:]=np.clip(quantiles[...,j,:],0.0,100.0)
    return point,quantiles

def train_csv(csv_path, output_dir, *, feature_cols, solar_col=None, wind_col=None, net_load_col=None, lookback=16, leads=(1,), epochs=20, batch_size=32, learning_rate=1e-3, seed=7, width=64, num_threads=1, quantiles=(.05,.1,.25,.5,.75,.9,.95), train_end=None, validation_end=None, test_start=None, test_end=None):
    frame=pd.read_csv(csv_path); frame["timestamp"]=pd.to_datetime(frame["timestamp"],utc=True,errors="coerce")
    if frame.timestamp.isna().any() or not {"site_id","timestamp"}<=set(frame): raise ValueError("CSV needs valid timestamp and site_id columns")
    if frame.duplicated(["site_id","timestamp"]).any(): raise ValueError("duplicate site/timestamp rows")
    if not feature_cols or epochs<1 or batch_size<1 or width<4: raise ValueError("features, positive epochs/batch size, and width >= 4 are required")
    if not leads or tuple(sorted(set(leads)))!=tuple(leads): raise ValueError("leads must be unique, positive and increasing")
    if not quantiles or tuple(sorted(set(quantiles)))!=tuple(quantiles) or quantiles[0]!=.05 or quantiles[-1]!=.95 or .5 not in quantiles: raise ValueError("quantiles must increase from 0.05 to 0.95 and include 0.5")
    required=set(feature_cols)|{x for x in (solar_col,wind_col,net_load_col) if x}
    if not required<=set(frame): raise ValueError(f"Missing data columns: {sorted(required-set(frame))}")
    cadences=[]
    for _,g in frame.sort_values("timestamp").groupby("site_id"):
        ds=g.timestamp.diff().dropna().dt.total_seconds().to_numpy()
        if len(ds) and not np.allclose(ds,np.median(ds),rtol=0,atol=1e-6): raise ValueError("irregular site timestamps; resample explicitly and retain a transformation record")
        if len(ds): cadences.append(float(np.median(ds)))
    if not cadences or not np.allclose(cadences,cadences[0],rtol=0,atol=1e-6): raise ValueError("sites must share one regular sampling interval for row-step lead semantics")
    sample_interval_seconds=cadences[0]
    arrays=make_windows(frame,feature_cols=feature_cols,weather_cols=feature_cols,solar_col=solar_col,wind_col=wind_col,net_load_col=net_load_col,lookback=lookback,leads=leads)
    explicit_dates=(train_end,validation_end,test_start,test_end)
    if any(v is not None for v in explicit_dates):
        if any(v is None for v in explicit_dates): raise ValueError("fixed date splits require train_end, validation_end, test_start and test_end")
        boundaries=[pd.to_datetime(v,utc=True).value for v in explicit_dates]
        if not boundaries[0]<boundaries[1]<boundaries[2]<=boundaries[3]: raise ValueError("fixed split dates must satisfy train_end < validation_end < test_start <= test_end")
        train_mask=np.all(arrays.target_time<=boundaries[0],axis=1)
        val_mask=np.all((arrays.target_time>boundaries[0])&(arrays.target_time<=boundaries[1]),axis=1)
        test_mask=np.all((arrays.target_time>=boundaries[2])&(arrays.target_time<=boundaries[3]),axis=1)
        split_policy={"mode":"fixed_target_time","train_end":pd.to_datetime(boundaries[0],utc=True).isoformat(),"validation_end":pd.to_datetime(boundaries[1],utc=True).isoformat(),"test_start":pd.to_datetime(boundaries[2],utc=True).isoformat(),"test_end":pd.to_datetime(boundaries[3],utc=True).isoformat()}
    else:
        train_mask,val_mask,test_mask=_split_masks(arrays.target_time)
        split_policy={"mode":"chronological_70_15_15"}
    if min(train_mask.sum(),val_mask.sum(),test_mask.sum())<1: raise ValueError("Need enough chronological windows for train/validation/test splits")
    # Input normalization uses training examples only.
    xmean=arrays.x[train_mask].reshape(-1,len(feature_cols)).mean(0); xstd=arrays.x[train_mask].reshape(-1,len(feature_cols)).std(0); xstd[xstd<1e-8]=1
    x=(arrays.x-xmean)/xstd
    ystats={}; yn={}
    for name,y in arrays.y.items():
        mu=y[train_mask].reshape(-1,y.shape[-1]).mean(0); sd=y[train_mask].reshape(-1,y.shape[-1]).std(0); sd[sd<1e-8]=1
        ystats[name]={'mean':mu.tolist(),'std':sd.tolist()}; yn[name]=(y-mu)/sd
    torch.set_num_threads(max(1,int(num_threads)))
    torch.manual_seed(seed); np.random.seed(seed)
    model=SharedWeatherModel(len(feature_cols),width=width,horizons=len(leads),quantiles=quantiles)
    opt=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    idx=np.flatnonzero(train_mask); loader=DataLoader(TensorDataset(torch.from_numpy(x[idx]),*(torch.from_numpy(yn[k][idx]) for k in yn)),batch_size=batch_size,shuffle=True)
    head_index={k:i for i,k in enumerate(yn)}
    for _ in range(epochs):
        model.train()
        for batch in loader:
            xb=batch[0]; out=model(xb); loss=0
            for name in yn:
                truth=batch[1+head_index[name]]
                loss=loss+torch.nn.functional.mse_loss(out[name]['point'],truth)
                q=out[name]['quantiles']; err=truth.unsqueeze(-1)-q
                qloss=0.0
                for qi,tau in enumerate(model.quantiles): qloss=qloss+torch.maximum(tau*err[...,qi],(tau-1)*err[...,qi]).mean()
                loss=loss+qloss/len(model.quantiles)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    model.eval(); metrics={}
    with torch.no_grad():
        ii=np.flatnonzero(test_mask); out=model(torch.from_numpy(x[ii]))
        target_columns={"weather":list(feature_cols)}
        for head,col in (("solar",solar_col),("wind",wind_col),("net_load",net_load_col)):
            if col: target_columns[head]=[col]
        for name,y in arrays.y.items():
            mu=np.array(ystats[name]['mean']); sd=np.array(ystats[name]['std'])
            pred=out[name]['point'].numpy()*sd+mu; truth=y[ii]
            q=out[name]['quantiles'].numpy()*sd[None,None,:,None]+mu[None,None,:,None]
            pred,q=_physical_projection(name,target_columns[name],pred,q)
            base=arrays.persistence[name][ii]
            if name in ("solar","wind"): base=np.maximum(base,0.0)
            per_variable={}
            for j,var in enumerate(target_columns[name]):
                by_lead={}
                for h,lead in enumerate(leads):
                    ytrue=truth[:,h,j]; ypred=pred[:,h,j]; ybase=base[:,h,j]; yq=q[:,h,j,:]
                    model_rmse=rmse(ytrue,ypred); baseline_rmse=rmse(ytrue,ybase)
                    seasonal_base=arrays.seasonal_naive[name][ii,h,j]; seasonal_ok=np.isfinite(seasonal_base)
                    seasonal_rmse=rmse(ytrue[seasonal_ok],seasonal_base[seasonal_ok]) if seasonal_ok.any() else None
                    model_rmse_seasonal_subset=rmse(ytrue[seasonal_ok],ypred[seasonal_ok]) if seasonal_ok.any() else None
                    seasonal_skill=(100*(seasonal_rmse-model_rmse_seasonal_subset)/seasonal_rmse if seasonal_rmse is not None and seasonal_rmse>0 else None)
                    by_lead[str(lead)]={"rmse":model_rmse,"mae":mae(ytrue,ypred),"bias":bias(ytrue,ypred),"persistence_rmse":baseline_rmse,"persistence_mae":mae(ytrue,ybase),"rmse_skill_vs_persistence_percent":(100*(baseline_rmse-model_rmse)/baseline_rmse if baseline_rmse>0 else None),"seasonal_naive_365d_rmse":seasonal_rmse,"seasonal_naive_365d_mae":(mae(ytrue[seasonal_ok],seasonal_base[seasonal_ok]) if seasonal_ok.any() else None),"model_rmse_on_seasonal_naive_subset":model_rmse_seasonal_subset,"rmse_skill_vs_seasonal_naive_365d_percent":seasonal_skill,"seasonal_naive_n":int(seasonal_ok.sum()),"pinball":{str(t):pinball(ytrue,yq[:,k],t) for k,t in enumerate(model.quantiles)},"coverage_05_95":float(np.mean((ytrue>=yq[:,0])&(ytrue<=yq[:,-1]))),"interval_width_05_95":float(np.mean(yq[:,-1]-yq[:,0])),"n":int(len(ii))}
                per_variable[var]={"by_lead_steps":by_lead}
            metrics[name]={"variables":per_variable,"samples":int(len(ii))}
    validation_metrics={}
    with torch.no_grad():
        vi=np.flatnonzero(val_mask)
        validation_output=model(torch.from_numpy(x[vi]))
        target_columns_for_validation={"weather":list(feature_cols)}
        for head,col in (("solar",solar_col),("wind",wind_col),("net_load",net_load_col)):
            if col: target_columns_for_validation[head]=[col]
        for name,y in arrays.y.items():
            mu=np.asarray(ystats[name]["mean"]); sd=np.asarray(ystats[name]["std"])
            val_pred=validation_output[name]["point"].numpy()*sd+mu
            val_truth=y[vi]
            val_base=arrays.persistence[name][vi]
            val_pred,_=_physical_projection(name,target_columns_for_validation[name],val_pred,validation_output[name]["quantiles"].numpy()*sd[None,None,:,None]+mu[None,None,:,None])
            if name in ("solar","wind"): val_base=np.maximum(val_base,0.0)
            variables={}
            for j,var in enumerate(target_columns_for_validation[name]):
                by_lead={}
                for h,lead in enumerate(leads):
                    by_lead[str(lead)]={"rmse":rmse(val_truth[:,h,j],val_pred[:,h,j]),"persistence_rmse":rmse(val_truth[:,h,j],val_base[:,h,j]),"n":int(len(vi))}
                variables[var]={"by_lead_steps":by_lead}
            validation_metrics[name]={"variables":variables,"samples":int(len(vi))}
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    model_path=output_dir/"checkpoint.pt"
    torch.save({"state_dict":model.state_dict(),"variables":len(feature_cols),"width":width,"horizons":len(leads),"quantiles":model.quantiles},model_path)
    checkpoint_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest()
    source_sidecar=Path(csv_path).with_suffix(".metadata.json")
    split_summary={}
    for name,mask in (("train",train_mask),("validation",val_mask),("test",test_mask)):
        ts=arrays.target_time[mask]
        split_summary[name]={"target_time_start":pd.to_datetime(ts.min(),utc=True).isoformat(),"target_time_end":pd.to_datetime(ts.max(),utc=True).isoformat(),"samples":int(mask.sum())}
    metadata={"model":"SharedWeatherModel","checkpoint":"checkpoint.pt","checkpoint_sha256":checkpoint_sha256,"feature_cols":feature_cols,"solar_col":solar_col,"wind_col":wind_col,"net_load_col":net_load_col,"lookback":lookback,"lead_steps":list(leads),"sample_interval_seconds":sample_interval_seconds,"x_mean":xmean.tolist(),"x_std":xstd.tolist(),"target_stats":ystats,"target_columns":target_columns,"split_policy":split_policy,"splits":{"train":int(train_mask.sum()),"validation":int(val_mask.sum()),"test":int(test_mask.sum())},"split_target_time_utc":split_summary,"validation_metrics_by_head_variable_lead":validation_metrics,"test_metrics_by_head_variable_lead":metrics,"quantiles":list(model.quantiles),"seed":seed,"epochs":epochs,"batch_size":batch_size,"learning_rate":learning_rate,"width":width,"environment":{"python":sys.version.split()[0],"torch":torch.__version__,"numpy":np.__version__,"pandas":pd.__version__,"device":"cpu"},"input_csv_name":Path(csv_path).name,"input_csv_sha256":hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),"data_provenance":sorted(frame.source.dropna().astype(str).unique().tolist()) if "source" in frame else ["user-supplied CSV; source not declared"],"data_metadata_sidecar":str(source_sidecar.name) if source_sidecar.exists() else None}
    (output_dir/"run.json").write_text(json.dumps(metadata,indent=2))
    return metadata

def _verified_checkpoint(model_dir, meta):
    checkpoint=Path(model_dir)/meta["checkpoint"]
    if not checkpoint.is_file(): raise FileNotFoundError(f"checkpoint not found: {checkpoint.name}")
    expected=meta.get("checkpoint_sha256")
    if not expected: raise ValueError("run metadata has no checkpoint SHA-256")
    actual=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if actual!=expected: raise ValueError("checkpoint SHA-256 does not match run metadata")
    return torch.load(checkpoint,map_location="cpu",weights_only=True)

def predict_latest(csv_path, model_dir):
    p=Path(model_dir); meta=json.loads((p/"run.json").read_text()); state=_verified_checkpoint(p,meta)
    model=SharedWeatherModel(state["variables"],state["width"],state["horizons"],state["quantiles"]); model.load_state_dict(state["state_dict"]); model.eval()
    frame=pd.read_csv(csv_path); frame["timestamp"]=pd.to_datetime(frame["timestamp"],utc=True,errors="raise")
    rows=[]
    for site,g in frame.sort_values("timestamp").groupby("site_id"):
        g=g.tail(meta["lookback"])
        if len(g)<meta["lookback"]: continue
        arr=g[meta["feature_cols"]].to_numpy(dtype=np.float32)
        if not np.isfinite(arr).all(): continue
        x=((arr-np.array(meta["x_mean"]))/np.array(meta["x_std"])).astype(np.float32)
        with torch.no_grad(): out=model(torch.from_numpy(x[None]))
        issue=g.timestamp.iloc[-1]
        for name in out:
            stats=meta["target_stats"].get(name)
            if not stats: continue
            mu=np.array(stats["mean"]); sd=np.array(stats["std"]); pred=out[name]["point"].numpy()[0]*sd+mu
            qs=out[name]["quantiles"].numpy()[0]*sd[None,:,None]+mu[None,:,None]
            var_names=meta.get("target_columns",{}).get(name,meta["feature_cols"] if name=="weather" else [name])
            pred,qs=_physical_projection(name,var_names,pred,qs)
            interval_seconds=float(meta["sample_interval_seconds"])
            for h,lead in enumerate(meta["lead_steps"]):
                valid=issue+pd.to_timedelta(interval_seconds*lead,unit="s")
                rows.append({"site_id":site,"issue_time":issue.isoformat(),"valid_time":valid.isoformat(),"lead_steps":lead,"head":name,"point":pred[h].tolist(),"quantiles":qs[h].tolist(),"quantile_levels":list(state["quantiles"])})
    return rows

def predict_window(features, model_dir):
    """Predict from exactly one `[lookback, feature_count]` numeric window."""
    p=Path(model_dir); meta=json.loads((p/"run.json").read_text()); x=np.asarray(features,dtype=np.float32)
    if x.shape!=(meta["lookback"],len(meta["feature_cols"])) or not np.isfinite(x).all(): raise ValueError("feature window shape/value mismatch")
    state=_verified_checkpoint(p,meta)
    model=SharedWeatherModel(state["variables"],state["width"],state["horizons"],state["quantiles"]); model.load_state_dict(state["state_dict"]); model.eval()
    z=((x-np.array(meta["x_mean"]))/np.array(meta["x_std"])).astype(np.float32)
    with torch.no_grad(): out=model(torch.from_numpy(z[None]))
    result={}
    for name,v in out.items():
        stats=meta["target_stats"].get(name)
        if stats:
            mu=np.array(stats["mean"]); sd=np.array(stats["std"])
            point=v["point"].numpy()[0]*sd+mu; quant=v["quantiles"].numpy()[0]*sd[None,:,None]+mu[None,:,None]
            var_names=meta.get("target_columns",{}).get(name,meta["feature_cols"] if name=="weather" else [name])
            point,quant=_physical_projection(name,var_names,point,quant)
            result[name]={"point":point.tolist(),"quantiles":quant.tolist()}
    return result
