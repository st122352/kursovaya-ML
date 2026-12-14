"""Paired seed sensitivity with depth reselected on training angles."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_squared_error
from joblib import Parallel, delayed
from analysis import angular

ROOT = Path(__file__).resolve().parent


def run_seed(x,y,seed,model):
    features = angular(x) if model=="RF angles" else x
    rows = []
    splits = LeaveOneGroupOut()
    for tr, te in splits.split(x,groups=x[:,1]):
        def predict(a,b,depth):
            return RandomForestRegressor(n_estimators=100,random_state=seed,max_depth=depth,
                n_jobs=1).fit(features[a],y[a]).predict(features[b])
        inner = list(splits.split(x[tr],groups=x[tr,1]))
        def loss(d):
            return np.mean([mean_squared_error(y[tr[b]],predict(tr[a],tr[b],d)) for a,b in inner])
        best = min([1,2,3,5],key=loss)
        for i,p in zip(te,predict(tr,te,best)):
            rows.append(dict(model=model,seed=seed,angle_deg=x[i,1],glass_wt_pct=x[i,0],
                             depth=best,observed=y[i],predicted=p,error=p-y[i]))
    return rows


if __name__ == "__main__":
    data=pd.read_csv(ROOT/"data"/"pa6.csv")
    data["E_GPa"]=data.E_MPa/1000
    cells=data.groupby(["glass_wt_pct","angle_deg"]).E_GPa.mean().reset_index()
    x=cells[["glass_wt_pct","angle_deg"]].to_numpy(float)
    y=cells.E_GPa.to_numpy()
    predictions = Parallel(n_jobs=4)(delayed(run_seed)(x,y,s,model) for s in range(40,50)
                                    for model in ["Random Forest","RF angles"])
    df=pd.DataFrame([r for batch in predictions for r in batch])
    df.to_csv(ROOT/"results"/"seed_predictions.csv",index=False)
    edge=df.angle_deg.isin([0,90])
    summary=pd.concat({k:g.groupby(["model","seed"]).error.agg(MAE=lambda e:e.abs().mean(),
             RMSE=lambda e:np.sqrt((e**2).mean()), bias="mean")
             for k,g in [("all",df),("interior",df[~edge]),("edges",df[edge])]}, names=["scope"])
    summary.to_csv(ROOT/"results"/"seed_metrics.csv")
    print(summary.groupby(["scope","model"]).MAE.agg(["mean","min","max"]))
