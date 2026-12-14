"""Build the numerical tables for LaTeX from the external predictions."""
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent
def read(name):
    return pd.read_csv(base/"results"/(name+".csv"))

def fmt(v):
    return f"{v:.3f}".replace(".",",")

def table(file,title,header,rows):
    cols = "l"+"r"*(len(header)-1)
    tex = [r"\begin{center}",r"\captionof{table}{"+title+"}",r"\small\singlespacing",
           r"\begin{tabular}{"+cols+"}",r"\hline"]
    for i,row in enumerate([header]+rows):
        assert len(row)==len(header)
        tex.append(" & ".join(map(str,row))+r" \\")
        if not i: tex.append(r"\hline")
    tex.extend([r"\hline",r"\end{tabular}",r"\end{center}"])
    folder=base/"tables"
    folder.mkdir(exist_ok=True)
    (folder/(file+".tex")).write_text("\n".join(tex)+"\n",encoding="utf-8")

m = read("metrics").set_index(["target","model","scope"])
e = m.loc["E_GPa"]
labels = {"Mean":"Среднее","OLS":"Линейная модель","cos2":r"Модель с $\cos^2\varphi$",
          "Random Forest":"Исходный лес","RF angles":"Лес с функциями угла",
          "Interpolation":"По соседним углам","Orthotropic":"Формула (1)"}
def label(n): return labels.get(n,n)
def mae(t,n):
    return [fmt(m.loc[(t,n,s),"MAE"]) for s in ["interior","edges","all"]]
rows=[]
for n in ["Mean","OLS","Ridge","Lasso","Elastic Net","cos2","Random Forest","RF angles",
          "Gradient Boosting","XGBoost","CatBoost","Interpolation","Orthotropic"]:
    rows.append([label(n),*mae("E_GPa",n),fmt(e.loc[(n,"all"),"RMSE"]),fmt(e.loc[(n,"all"),"R2"])])
table("modulus","Ошибки прогноза модуля Юнга, ГПа, и коэффициент детерминации",
      ["Метод","Внутри","Края","Все","RMSE",r"$R^2$"],rows)
rows=[]
for a,g in read("measurements").groupby("angle_deg"):
    rows.append([str(a)+"°"]+[fmt(v) for t in ["E_GPa","nu_in","nu_out"] for v in g[t+"_mean"]])
table("data","Средние характеристики образцов при двух массовых долях стекла",
      ["Угол"]+[t+" "+str(w)+r"\%" for t in ["$E$",r"$\nu_b$",r"$\nu_h$"] for w in [15,30]],rows)
p=read("predictions")
q=p[p.target=="E_GPa"].pivot(index=["glass_wt_pct","angle_deg","observed"],columns="model",values="predicted")
rows=[]
for (w,a,y),r in q.iterrows():
    rows.append([w,str(a)+"°",fmt(y)]+[fmt(r[n]) for n in ["Random Forest","RF angles","Interpolation","Orthotropic"]])
table("angles","Средний модуль Юнга и прогнозы для исключённых углов, ГПа",
      [r"Стекло, \%","Угол","Опыт","Лес","Лес с функциями","Соседи","Формула (1)"],rows)
rows=[]
for n in ["Random Forest","RF angles","Gradient Boosting","XGBoost","CatBoost","Interpolation"]:
    rows.append([label(n),*mae("nu_in",n),*mae("nu_out",n)])
table("poisson","Средняя абсолютная ошибка коэффициентов Пуассона",
      ["Метод",r"$\nu_b$ внутр.",r"$\nu_b$ края",r"$\nu_b$ все",r"$\nu_h$ внутр.",r"$\nu_h$ края",r"$\nu_h$ все"],rows)
seeds=read("seed_metrics").pivot(index=["scope","seed"],columns="model",values="MAE")
rows=[]
for s,title in [("interior","Внутри"),("edges","Края"),("all","Все углы")]:
    f=seeds.loc[s]
    rows.append([title,*[fmt(f[n].mean()) for n in ["Random Forest","RF angles"]],
                 str((f["RF angles"]<f["Random Forest"]).sum())+" из 10"])
table("runs","Средняя MAE модуля по десяти запускам, ГПа",
      ["Участок","Лес","Лес с функциями угла","Улучшений"],rows)
rows=[[str(int(r.glass_wt_pct)),str(int(r.angle_deg))+"°",fmt(r.observed),fmt(r.formula),fmt(r.linear)]
      for r in read("three_angles").itertuples()]
table("three","Проверка по четырём направлениям для каждого состава, ГПа",
      [r"Стекло, \%","Угол","Опыт","Формула (1)","Интерполяция"],rows)
