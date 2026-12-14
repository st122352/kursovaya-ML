"""Independent checks, including the three-direction calibration in the paper."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
out = root / "results"
p = pd.read_csv(out / "predictions.csv")
metrics = pd.read_csv(out / "metrics.csv")
seeds = pd.read_csv(out / "seed_predictions.csv")
key = ["glass_wt_pct", "angle_deg"]
data = pd.read_csv(root / "data/pa6.csv")
data["E_GPa"] = data.E_MPa/1000
avg = data.groupby(key).mean()
assert len(data)==48 and len(avg)==14
assert len(p)==518 and not p.duplicated(key+["model","target"]).any()
assert len(metrics)==148 and len(seeds)==280
assert set(seeds.seed)==set(range(40,50))
for m in metrics.itertuples():
    a = p[(p.target==m.target)&(p.model==m.model)]
    np.testing.assert_allclose(a.observed,avg[m.target].reindex(a.set_index(key).index))
    if m.scope == "specimens":
        a = data.merge(a[key+["predicted"]],on=key)
        a["observed"] = a[m.target]
    elif m.scope != "all":
        a = a[a.angle_deg.isin([0,90])==(m.scope=="edges")]
    assert len(a)==m.n
    err = a.predicted-a.observed
    r2 = 1-err.pow(2).sum()/((a.observed-a.observed.mean())**2).sum()
    np.testing.assert_allclose([m.MAE,m.RMSE,m.R2,m.bias],
         [err.abs().mean(),np.sqrt((err**2).mean()),r2,err.mean()],atol=1e-12)

mod = p[p.target=="E_GPa"]
for name, group in seeds[seeds.seed==42].groupby("model"):
    np.testing.assert_allclose(group.sort_values(key).predicted,
                               mod[mod.model==name].sort_values(key).predicted,atol=1e-12)
# Independent parametrization of the quadratic in sin², trained on six angles.
for r in mod[mod.model=="Orthotropic"].itertuples():
    y = avg.E_GPa.loc[r.glass_wt_pct].drop(r.angle_deg)
    z = np.sin(np.deg2rad(y.index))**2
    coef = np.polyfit(z,1/y,2)
    np.testing.assert_allclose(1/np.polyval(coef,np.sin(np.deg2rad(r.angle_deg))**2),r.predicted)
# Additional experiment. Use 0°, 45°, 90° for calibration, never score those rows.
rows = []
for w in (15,30):
    E = avg.E_GPa.loc[w]
    A, B = 1/E.at[0], 1/E.at[90]
    C = 4/E.at[45]-A-B
    for angle in (15,30,60,75):
        c = np.cos(np.deg2rad(angle))**2
        pred = 1/(A*c*c+B*(1-c)**2+C*c*(1-c))
        nearby = np.interp(angle,[0,45,90],E.loc[[0,45,90]])
        rows.append([w,angle,E.at[angle],pred,nearby])
three = pd.DataFrame(rows,columns=key+["observed","formula","linear"])
three.to_csv(out/"three_angles.csv",index=False)
for col in ["formula","linear"]:
    print(col,(three[col]-three.observed).abs().mean())
print("Checked all predictions, errors, repeatability and excluded-angle fits.")
