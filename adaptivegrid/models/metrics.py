import numpy as np

def rmse(y, pred): return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(pred))**2)))
def mae(y,pred): return float(np.mean(np.abs(np.asarray(y)-np.asarray(pred))))
def pinball(y,q,tau):
    e=np.asarray(y)-np.asarray(q); return float(np.mean(np.maximum(tau*e,(tau-1)*e)))
def interval_coverage(y,lower,upper): return float(np.mean((np.asarray(y)>=lower)&(np.asarray(y)<=upper)))
def skill_improvement(baseline_rmse, model_rmse):
    if baseline_rmse<=0: raise ValueError("baseline RMSE must be positive")
    return 100*(baseline_rmse-model_rmse)/baseline_rmse

def bias(y,pred):
    """Mean forecast error (prediction minus observation) in the target's units."""
    return float(np.mean(np.asarray(pred)-np.asarray(y)))
