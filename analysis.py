"""Nested validation by specimen angle for short-glass-fibre reinforced PA6."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, FunctionTransformer
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 42
KEY = ["glass_wt_pct", "angle_deg"]
TARGETS = ["E_GPa", "nu_in", "nu_out"]
TREES = ["Random Forest", "Gradient Boosting", "XGBoost", "CatBoost"]


def orientation(x):
    # A two-parameter cos² approximation for each composition.
    w = (x[:, 0] - 15) / 15
    c = np.cos(np.deg2rad(x[:, 1])) ** 2
    return np.column_stack((w, c, w*c))


def angular(x):
    a = np.deg2rad(x[:, 1])
    c, s = np.cos(a)**2, np.sin(a)**2
    return np.column_stack((x, c*c, s, s*c))


def basis(angle):
    a = np.deg2rad(angle)
    c, s = np.cos(a)**2, np.sin(a)**2
    return np.column_stack((c*c, s*s, c*s))


def orthotropic(train, test, log, angle):
    # Fedorov et al. (2012), p. 128, eq. (1): regress 1/E, not E.
    # A=1/E1, B=1/E2, C=1/G12-2*nu21/E2. C is identifiable as a whole.
    values = []
    for w, a in test[KEY].to_numpy():
        sub = train[train.glass_wt_pct == w]
        assert angle not in sub.angle_deg.values and a == angle
        coeff, _, rank, _ = np.linalg.lstsq(basis(sub.angle_deg.to_numpy()),
                                              1/sub.E_GPa.to_numpy(), rcond=None)
        A, B, C = coeff
        if rank != 3 or min(A, B) <= 0 or C <= -2*np.sqrt(A*B):
            raise ValueError("Nonpositive compliance or unidentifiable coefficients")
        log.append(dict(held_angle=angle, glass_wt_pct=w, A=A, B=B, C=C,
                        E1_GPa=1/A, E2_GPa=1/B))
        values.append(1/(basis([a]) @ coeff).item())
    return values


def candidates():
    models = {
        "Mean": (DummyRegressor(), {}),
        "OLS": (LinearRegression(), {}),
        "cos2": (make_pipeline(FunctionTransformer(orientation), LinearRegression()), {}),
        "Random Forest": (RandomForestRegressor(n_estimators=100, random_state=SEED,
                            n_jobs=1), {"max_depth": [1, 2, 3, 5]}),
        "RF angles": (make_pipeline(FunctionTransformer(angular),
                       RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1)),
                       {"randomforestregressor__max_depth": [1, 2, 3, 5]}),
        "Gradient Boosting": (GradientBoostingRegressor(learning_rate=0.08, random_state=SEED),
                              {"max_depth": [1, 2], "n_estimators": [30, 100]}),
        "XGBoost": (XGBRegressor(learning_rate=0.08, random_state=SEED, n_jobs=1,
                    objective="reg:squarederror", tree_method="hist"),
                    {"max_depth": [1, 2], "n_estimators": [30, 100]}),
        "CatBoost": (CatBoostRegressor(random_seed=SEED, verbose=False, thread_count=1,
                     allow_writing_files=False, learning_rate=0.08, loss_function="RMSE"),
                     {"depth": [1, 2], "iterations": [30, 100]})
    }
    for name, reg in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=50000)),
                      ("Elastic Net", ElasticNet(l1_ratio=.5, max_iter=50000))]:
        pipe = make_pipeline(PolynomialFeatures(include_bias=False), StandardScaler(), reg)
        models[name] = (pipe, {"polynomialfeatures__degree": [1, 2],
                                pipe.steps[-1][0]+"__alpha": [0.0001, .001, .01, .1, 1.]})
    return models


def scores(y, pred):
    return {"MAE":mean_absolute_error(y, pred), "RMSE":mean_squared_error(y, pred)**.5,
            "R2":r2_score(y, pred), "bias":float(np.mean(pred-y))}


def estimate(train, test, target, fold, log):
    x, y = train[KEY].to_numpy(float), train[target].to_numpy()
    xt = test[KEY].to_numpy(float)
    cv = list(LeaveOneGroupOut().split(x, y, groups=x[:, 1]))
    preds = {}
    for name, (model, grid) in candidates().items():
        search = GridSearchCV(model, grid, scoring="neg_mean_squared_error", cv=cv,
                              error_score="raise", return_train_score=True, n_jobs=1).fit(x,y)
        res = search.cv_results_
        for i, params in enumerate(res["params"]):
            log.append(dict(target=target, held_angle=fold, model=name,
                       parameters=json.dumps(params,sort_keys=True),
                       inner_rmse=(-res["mean_test_score"][i])**.5,
                       train_rmse=(-res["mean_train_score"][i])**.5,
                       selected=i==search.best_index_))
        preds[name] = search.predict(xt)
    # Linear interpolation with nearest endpoint extension outside the known range.
    preds["Interpolation"] = [np.interp(a, x[x[:,0]==w,1], y[x[:,0]==w]) for w,a in xt]
    return preds


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT/"data"/"pa6.csv")
    data["E_GPa"] = data.E_MPa / 1000
    if data.duplicated(KEY+["replicate"]).any() or not np.isfinite(data.to_numpy()).all():
        raise ValueError("Invalid specimen table")
    cells = data.groupby(KEY)[TARGETS].mean().reset_index()
    stats = data.groupby(KEY)[TARGETS].agg(["mean","std","size"])
    stats.columns = ["_".join(c) for c in stats.columns]
    stats.to_csv(OUT/"measurements.csv")
    predictions, log, fit_log = [], [], []
    for target in TARGETS:
        for i,j in LeaveOneGroupOut().split(cells, groups=cells.angle_deg):
            train, test = cells.iloc[i], cells.iloc[j]
            angle = int(test.angle_deg.iloc[0])
            assert set(train.angle_deg).isdisjoint(test.angle_deg)
            guesses = estimate(train, test, target, angle, log)
            if target == "E_GPa":
                guesses["Orthotropic"] = orthotropic(train, test, fit_log, angle)
            for name, p in guesses.items():
                for (w,a), obs, pred in zip(test[KEY].values,test[target],p):
                    predictions.append(dict(target=target,model=name,glass_wt_pct=w,
                        angle_deg=a,observed=obs,predicted=pred,error=pred-obs))
        print("Completed",target,flush=True)
    df = pd.DataFrame(predictions)
    pd.DataFrame(fit_log).to_csv(OUT/"compliance.csv", index=False)
    df.to_csv(OUT/"predictions.csv",index=False)
    grid = pd.DataFrame(log)
    grid.to_csv(OUT/"search.csv",index=False)
    rf = grid[grid.model=="Random Forest"].copy()
    rf["depth"] = rf.parameters.map(lambda s:json.loads(s)["max_depth"])
    rf.groupby(["target","depth"]).agg(train_rmse=("train_rmse","mean"),
        validation_rmse=("inner_rmse","mean"), chosen=("selected","sum")).to_csv(OUT/"depth.csv")
    metrics = []
    for (target,name), part in df.groupby(["target","model"],sort=False):
        for label, rows in [("all",part),("interior",part[part.angle_deg.between(15,75)]),
                            ("edges",part[part.angle_deg.isin([0,90])])]:
            metrics.append(dict(target=target,model=name,scope=label,n=len(rows),
                                **scores(rows.observed,rows.predicted)))
        samples = data.merge(part[KEY+["predicted"]],on=KEY,validate="many_to_one")
        metrics.append(dict(target=target,model=name,scope="specimens",n=len(samples),
                            **scores(samples[target],samples.predicted)))
    pd.DataFrame(metrics).to_csv(OUT/"metrics.csv",index=False)
    from figures import draw
    draw(data,df,OUT)


if __name__ == "__main__":
    main()
